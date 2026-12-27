//! Turn restrictions and access rules, compiled into an ordinary graph.
//!
//! The CH answers queries on a plain node graph, where a path has no memory of
//! how it arrived. "No left turn" and "residents only" both need that memory.
//! Instead of making the whole graph edge-based (2–3× the nodes), this module
//! copies nodes only where history matters:
//!
//! * **Access zones.** Roads you may only use to reach an address on them
//!   (`access=private|destination|…`) are entered through an *arrival* copy
//!   that has no way back out to the public network. The original nodes keep
//!   their way out, so routes may start or end in a zone but never cut through.
//!   Barrier nodes (bollards …) are one-node zones nobody can pass.
//! * **Turn restrictions.** Driving an approach that starts a restriction leads
//!   to a *state* copy, "at y, having come from x", whose exits omit the banned
//!   turn. Banning the turn alone would invite the router to carry on ten
//!   metres, turn round in the road and come back, so states also forbid
//!   U-turns (except at dead ends) and are continued until coming back that way
//!   costs more than the best legal alternative.
//!
//! A destination can then be reached at its original node or at any copy, so
//! every copied node gets a *sink* that all of them feed at zero distance.
//! [`Copies::detect`] recovers sinks and copies from the finished CH, which
//! keeps the cache formats unchanged and lets older caches load as before.

use crate::ch::ContractionHierarchy;

/// Time to turn round at a dead end.
pub(crate) const U_TURN_S: f32 = 20.0;

/// Weight of the edge original → sink. Sink edges are the only ones with zero
/// distance and time (real edges are clamped above 0).
const SINK_W_ORIGINAL: f32 = 0.0;
/// Weight of the edge copy → sink: also zero, so it never shows up in a
/// duration, but with the sign bit set so the two can be told apart by bits.
const SINK_W_COPY: f32 = -0.0;

/// Where copied nodes live in a loaded graph (all ids are input/CSR ids).
pub struct Copies {
    /// Original node → the node routes to it end at: its sink, or itself.
    pub sink_of: Vec<u32>,
    /// True for every state/arrival copy and sink, i.e. never snap to these.
    pub hidden: Vec<bool>,
}

impl Copies {
    pub fn detect(ch: &ContractionHierarchy, inv_perm: &[u32]) -> Copies {
        let n = ch.graph_fwd.n;
        let mut out = Copies { sink_of: (0..n as u32).collect(), hidden: vec![false; n] };
        if ch.edge_dist_fwd.len() != ch.graph_fwd.edge_to.len() {
            return out;
        }
        for u in 0..n {
            for k in ch.graph_fwd.head[u] as usize..ch.graph_fwd.head[u + 1] as usize {
                if ch.edge_dist_fwd[k] != 0.0 || ch.via_fwd[k] != u32::MAX {
                    continue;
                }
                let (from, sink) = (inv_perm[u], inv_perm[ch.graph_fwd.edge_to[k] as usize]);
                let bits = ch.graph_fwd.edge_w[k].to_bits();
                if bits == SINK_W_ORIGINAL.to_bits() {
                    out.sink_of[from as usize] = sink;
                    out.hidden[sink as usize] = true;
                } else if bits == SINK_W_COPY.to_bits() {
                    out.hidden[from as usize] = true;
                }
            }
        }
        out
    }
}

#[cfg(feature = "native")]
pub use build::*;

#[cfg(feature = "native")]
mod build {
    use super::{SINK_W_COPY, SINK_W_ORIGINAL, U_TURN_S};
    use rayon::prelude::*;
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    /// Longest detour (seconds) searched for a legal way round a restriction.
    const MAX_DETOUR_S: f32 = 900.0;
    /// … and the most states one such search may settle.
    const MAX_DETOUR_STATES: usize = 60_000;

    const UNSEEN: u32 = u32::MAX;
    const MANY: u32 = u32::MAX - 1;

    /// `(from, to, seconds, metres)`.
    pub type Edge = (u32, u32, f32, f32);

    pub struct Expanded {
        pub edges: Vec<Edge>,
        /// Original node of every node; `base[v] == v` for the first `n`.
        pub base: Vec<u32>,
    }

    /// Compile access zones and banned node paths into a plain graph.
    /// `local_only[i]` marks `edges[i]` as usable only to reach/leave places on
    /// it; `barriers` cannot be passed; each entry of `banned` is a node path
    /// (≥ 3 nodes) that must not be driven in full.
    pub fn expand(
        n: usize,
        edges: &[Edge],
        local_only: &[bool],
        barriers: &HashSet<u32>,
        banned: &[Vec<u32>],
    ) -> Expanded {
        let mut base: Vec<u32> = (0..n as u32).collect();
        let edges = split_zones(&mut base, edges, local_only, barriers);
        let mut edges = split_turns(&mut base, edges, banned);

        let mut sink: HashMap<u32, u32> = HashMap::new();
        for copy in n..base.len() {
            let b = base[copy];
            let t = *sink.entry(b).or_insert_with(|| {
                let t = base.len() as u32;
                base.push(b);
                edges.push((b, t, SINK_W_ORIGINAL, 0.0));
                t
            });
            edges.push((copy as u32, t, SINK_W_COPY, 0.0));
        }
        Expanded { edges, base }
    }

    fn split_zones(
        base: &mut Vec<u32>,
        edges: &[Edge],
        local_only: &[bool],
        barriers: &HashSet<u32>,
    ) -> Vec<Edge> {
        if barriers.is_empty() && !local_only.contains(&true) {
            return edges.to_vec();
        }
        let n = base.len();
        // The public network is the largest component joined by unrestricted
        // roads. Everything else — private roads, but also ordinary streets
        // that can only be reached through them — is a zone.
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(p: &mut [u32], mut v: u32) -> u32 {
            while p[v as usize] != v {
                p[v as usize] = p[p[v as usize] as usize];
                v = p[v as usize];
            }
            v
        }
        for (e, &local) in edges.iter().zip(local_only) {
            if !local && !barriers.contains(&e.0) && !barriers.contains(&e.1) {
                let (a, b) = (find(&mut parent, e.0), find(&mut parent, e.1));
                parent[a as usize] = b;
            }
        }
        let mut size = vec![0u32; n];
        for v in 0..n as u32 {
            size[find(&mut parent, v) as usize] += 1;
        }
        let main = (0..n).max_by_key(|&v| size[v]).unwrap_or(0) as u32;
        let zone: Vec<bool> = (0..n as u32).map(|v| find(&mut parent, v) != main).collect();

        let mut zone_out: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, e) in edges.iter().enumerate() {
            if zone[e.0 as usize] {
                zone_out.entry(e.0).or_default().push(i);
            }
        }
        let mut out = Vec::with_capacity(edges.len());
        let mut arrival: HashMap<u32, u32> = HashMap::new();
        let mut todo: Vec<u32> = Vec::new();
        let mut arrive = |v: u32, base: &mut Vec<u32>, todo: &mut Vec<u32>| {
            *arrival.entry(v).or_insert_with(|| {
                base.push(v);
                todo.push(v);
                base.len() as u32 - 1
            })
        };
        for (&(u, v, w, d), &local) in edges.iter().zip(local_only) {
            let (uz, vz) = (zone[u as usize], zone[v as usize]);
            if (!uz && vz) || barriers.contains(&v) {
                out.push((u, arrive(v, base, &mut todo), w, d));
            } else if uz || !local {
                out.push((u, v, w, d));
            } // else: a local-only shortcut between two public nodes
        }
        while let Some(u) = todo.pop() {
            if barriers.contains(&u) {
                continue;
            }
            let from = arrive(u, base, &mut todo);
            for &i in zone_out.get(&u).map_or(&[][..], |v| v) {
                let (_, v, w, d) = edges[i];
                if zone[v as usize] {
                    out.push((from, arrive(v, base, &mut todo), w, d));
                }
            }
        }
        out
    }

    /// "At `at`, having come from original node `prev`", plus how far along
    /// each partly driven banned path (path id, index of `at` in it) we are.
    #[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
    struct State {
        prev: u32,
        at: u32,
        active: Vec<(u32, u32)>,
    }

    struct Net<'a> {
        base: &'a [u32],
        edges: &'a [Edge],
        head: Vec<u32>,
        order: Vec<u32>,
        banned: &'a [Vec<u32>],
        /// Per original node: its neighbour if it has just one, else `MANY`.
        /// Counts incoming roads too — a two-way road running into the exit of
        /// a one-way is a no-entry sign, not a place to turn round.
        only_neighbour: Vec<u32>,
        /// First two nodes of a banned path → path ids.
        starts: HashMap<(u32, u32), Vec<u32>>,
    }

    impl Net<'_> {
        fn out(&self, v: u32) -> impl Iterator<Item = &Edge> + '_ {
            let r = self.head[v as usize] as usize..self.head[v as usize + 1] as usize;
            self.order[r].iter().map(|&i| &self.edges[i as usize])
        }

        fn entry(&self, e: &Edge) -> Option<State> {
            let prev = self.base[e.0 as usize];
            let ids = self.starts.get(&(prev, self.base[e.1 as usize]))?;
            Some(State { prev, at: e.1, active: ids.iter().map(|&p| (p, 1)).collect() })
        }

        /// Legal continuations of a state.
        fn next(&self, s: &State) -> Vec<(State, f32, f32)> {
            let here = self.base[s.at as usize];
            let dead_end = self.only_neighbour[here as usize] == s.prev;
            let mut res = Vec::new();
            'edges: for e in self.out(s.at) {
                let to = self.base[e.1 as usize];
                if to == s.prev && !dead_end {
                    continue;
                }
                let mut active = Vec::new();
                for &(p, i) in &s.active {
                    let path = &self.banned[p as usize];
                    if path[i as usize + 1] == to {
                        if i as usize + 2 == path.len() {
                            continue 'edges;
                        }
                        active.push((p, i + 1));
                    }
                }
                if let Some(ids) = self.starts.get(&(here, to)) {
                    active.extend(ids.iter().map(|&p| (p, 1)));
                }
                active.sort_unstable();
                let turning = if to == s.prev { U_TURN_S } else { 0.0 };
                res.push((State { prev: here, at: e.1, active }, e.2 + turning, e.3));
            }
            res
        }

        /// Half the time of the slowest legal detour from `entry` to a node its
        /// restrictions keep us from. Turning round any later than that can
        /// never beat the detour.
        fn horizon(&self, entry: &State) -> f32 {
            let mut goals: HashSet<u32> = entry
                .active
                .iter()
                .map(|&(p, _)| *self.banned[p as usize].last().unwrap())
                .filter(|&g| g != entry.prev)
                .collect();
            let mut heap = BinaryHeap::from([(Reverse(0u64), entry.clone())]);
            let mut seen: HashSet<State> = HashSet::new();
            while let Some((Reverse(ms), s)) = heap.pop() {
                if !seen.insert(s.clone()) {
                    continue;
                }
                let t = ms as f32 / 1e6;
                goals.remove(&self.base[s.at as usize]);
                if goals.is_empty() || t > MAX_DETOUR_S || seen.len() > MAX_DETOUR_STATES {
                    return t / 2.0;
                }
                for (ns, w, _) in self.next(&s) {
                    heap.push((Reverse(ms + (w as f64 * 1e6) as u64), ns));
                }
            }
            // Ran out of road: there is no legal way at all, so never forget.
            MAX_DETOUR_S
        }
    }

    fn split_turns(base: &mut Vec<u32>, mut edges: Vec<Edge>, banned: &[Vec<u32>]) -> Vec<Edge> {
        if banned.is_empty() {
            return edges;
        }
        let n = base.len();
        let mut head = vec![0u32; n + 1];
        for e in &edges {
            head[e.0 as usize + 1] += 1;
        }
        for i in 0..n {
            head[i + 1] += head[i];
        }
        let mut cur = head.clone();
        let mut order = vec![0u32; edges.len()];
        for (i, e) in edges.iter().enumerate() {
            order[cur[e.0 as usize] as usize] = i as u32;
            cur[e.0 as usize] += 1;
        }
        let mut starts: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (i, p) in banned.iter().enumerate() {
            debug_assert!(p.len() >= 3);
            starts.entry((p[0], p[1])).or_default().push(i as u32);
        }
        let mut only_neighbour = vec![UNSEEN; n];
        for e in &edges {
            let (a, b) = (base[e.0 as usize], base[e.1 as usize]);
            for (v, nb) in [(a, b), (b, a)] {
                let slot = &mut only_neighbour[v as usize];
                *slot = if *slot == UNSEEN || *slot == nb { nb } else { MANY };
            }
        }
        let net = Net { base, edges: &edges, head, order, banned, only_neighbour, starts };

        let entries: Vec<(usize, State)> = (0..edges.len())
            .filter_map(|i| net.entry(&edges[i]).map(|s| (i, s)))
            .collect();
        let horizons: Vec<f32> = entries.par_iter().map(|(_, s)| net.horizon(s)).collect();

        // Which states are needed: the largest remaining horizon wins, so a
        // state shared by several restrictions serves the most demanding one.
        let mut left: HashMap<State, u64> = HashMap::new();
        let mut heap: BinaryHeap<(u64, State)> = BinaryHeap::new();
        for ((_, s), h) in entries.iter().zip(&horizons) {
            heap.push(((h * 1e6) as u64 + 1, s.clone()));
        }
        while let Some((r, s)) = heap.pop() {
            if left.get(&s).is_some_and(|&old| old >= r) {
                continue;
            }
            for (ns, w, _) in net.next(&s) {
                let nr = r.saturating_sub((w as f64 * 1e6) as u64);
                // Mid-restriction we may not forget where we are.
                let nr = if ns.active.is_empty() { nr } else { nr.max(1) };
                if nr > 0 {
                    heap.push((nr, ns));
                }
            }
            left.insert(s, r);
        }

        let mut states: Vec<State> = left.into_keys().collect();
        states.sort_unstable(); // deterministic ids → reproducible caches
        let id: HashMap<&State, u32> =
            states.iter().enumerate().map(|(i, s)| (s, (n + i) as u32)).collect();
        let mut extra: Vec<Edge> = Vec::new();
        for s in &states {
            for (ns, w, d) in net.next(s) {
                extra.push((id[s], id.get(&ns).copied().unwrap_or(ns.at), w, d));
            }
        }
        let redirect: Vec<(usize, u32)> = entries.iter().map(|(i, s)| (*i, id[s])).collect();
        let copies: Vec<u32> = states.iter().map(|s| net.base[s.at as usize]).collect();
        for (i, to) in redirect {
            edges[i].1 = to;
        }
        edges.extend(extra);
        base.extend(copies);
        edges
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::graph::CsrGraph;
        use crate::routing::RoutingService;

        /// Node `i` sits at longitude `i`/1000 so snapping picks it exactly.
        fn service(n: usize, ex: &Expanded) -> RoutingService {
            assert!(ex.base.len() >= n);
            let (g, dist) = CsrGraph::from_edges_with_dist(ex.base.len(), &ex.edges);
            let ch = crate::ch::build_with_dist(&g, &dist);
            let coords: Vec<(f32, f32)> =
                ex.base.iter().map(|&b| (0.0, b as f32 / 1000.0)).collect();
            RoutingService::new(ch, coords.into())
        }

        fn path(svc: &RoutingService, a: u32, b: u32) -> Option<Vec<u32>> {
            let r = svc.route(0.0, a as f32 / 1000.0, 0.0, b as f32 / 1000.0)?;
            // The matrix must agree with the route it stands for.
            let m = svc.matrix(&[(0.0, a as f32 / 1000.0)], &[(0.0, b as f32 / 1000.0)]).0;
            assert!((m[0] - r.duration_s).abs() < 1e-2);
            assert!(a != b || m[0] == 0.0);
            Some(r.geometry.iter().map(|p| (p.1 * 1000.0).round() as u32).collect())
        }

        fn two_way(list: &[(u32, u32, f32)]) -> Vec<Edge> {
            list.iter().flat_map(|&(a, b, w)| [(a, b, w, w), (b, a, w, w)]).collect()
        }

        fn via(svc: &RoutingService, stops: &[u32]) -> Vec<Vec<u32>> {
            let pts: Vec<_> = stops.iter().map(|&s| (0.0, s as f32 / 1000.0)).collect();
            let legs = svc.route_via(&pts).unwrap();
            legs.iter()
                .map(|l| l.geometry.iter().map(|p| (p.1 * 1000.0).round() as u32).collect())
                .collect()
        }

        #[test]
        fn stops_are_passed_without_turning_round() {
            let e = block();
            let local = vec![false; e.len()];
            let plain = service(7, &expand(7, &e, &local, &HashSet::new(), &[]));
            // Back to 5 after stopping at 2: on round the block, though turning
            // in the road at 2 (or just past it, at 3) would be far shorter.
            assert_eq!(via(&plain, &[0, 2, 5]), [vec![0, 1, 2], vec![2, 3, 4, 6, 5]]);
            // Nothing to avoid: the same as separate routes.
            assert_eq!(via(&plain, &[0, 1, 5]), [vec![0, 1], vec![1, 5]]);
            // 0 is a dead end, so turning there is fine; same stop twice too.
            assert_eq!(via(&plain, &[1, 0, 0, 5]), [vec![1, 0], vec![0], vec![0, 1, 5]]);
            // Stopping in the junction doesn't lift its restriction.
            let ex = expand(7, &e, &local, &HashSet::new(), &[vec![0, 1, 5]]);
            assert_eq!(via(&service(7, &ex), &[0, 1, 5])[1], [1, 2, 3, 4, 6, 5]);
        }

        #[test]
        fn no_u_turn_just_beyond_a_restriction_either() {
            // A long ring 1─2─…─9─1 with 0 and 10 off node 1. Arriving at the
            // stop in 1 from 0 with 0→1→10 banned, then on to 0: the way back
            // is all the way round, however far the restriction reaches.
            let mut l: Vec<(u32, u32, f32)> = (1..9).map(|i| (i, i + 1, 10.)).collect();
            l.extend([(9, 1, 10.), (0, 1, 10.), (1, 10, 10.), (0, 10, 10.)]);
            let e = two_way(&l);
            let ex = expand(11, &e, &vec![false; e.len()], &HashSet::new(), &[vec![0, 1, 10]]);
            let legs = via(&service(11, &ex), &[0, 2, 1]);
            assert_eq!(legs[1], [2, 3, 4, 5, 6, 7, 8, 9, 1]);
        }

        #[test]
        fn a_stop_on_a_private_road_can_be_left_again() {
            let e = two_way(&[(0, 1, 20.), (1, 3, 20.), (0, 4, 5.), (4, 3, 5.)]);
            let local: Vec<bool> = (0..e.len()).map(|i| i >= 4).collect();
            let svc = service(5, &expand(5, &e, &local, &HashSet::new(), &[]));
            assert_eq!(via(&svc, &[0, 4, 3]), [vec![0, 4], vec![4, 3]]);
            assert_eq!(via(&svc, &[0, 4, 1]), [vec![0, 4], vec![4, 3, 1]]);
        }

        // 0 ─ 1 ─ 2 ─ 3 ─ 4     1→5 is the turn; 4─6─5 is the long way round.
        //     5 ─────── 6 ┘
        fn block() -> Vec<Edge> {
            two_way(&[(0, 1, 10.), (1, 2, 5.), (2, 3, 5.), (3, 4, 30.), (4, 6, 30.), (6, 5, 30.), (1, 5, 5.)])
        }

        #[test]
        fn banned_turn_takes_the_legal_detour_not_a_u_turn() {
            let e = block();
            let local = vec![false; e.len()];
            let none = HashSet::new();
            let free = service(7, &expand(7, &e, &local, &none, &[]));
            assert_eq!(path(&free, 0, 5).unwrap(), [0, 1, 5]);
            let svc = service(7, &expand(7, &e, &local, &none, &[vec![0, 1, 5]]));
            assert_eq!(path(&svc, 0, 5).unwrap(), [0, 1, 2, 3, 4, 6, 5]);
            // Other movements through the junction are untouched.
            assert_eq!(path(&svc, 2, 5).unwrap(), [2, 1, 5]);
            assert_eq!(path(&svc, 5, 0).unwrap(), [5, 1, 0]);
            assert_eq!(path(&svc, 0, 1).unwrap(), [0, 1]);
            assert_eq!(path(&svc, 1, 5).unwrap(), [1, 5]);
            assert_eq!(path(&svc, 1, 1).unwrap(), [1]);
        }

        #[test]
        fn restriction_over_a_via_way() {
            // No 0→1→2→3 (a U-turn across a dual carriageway), 1→2 itself is fine.
            let e = two_way(&[(0, 1, 5.), (1, 2, 5.), (2, 3, 5.), (2, 4, 40.), (4, 3, 40.)]);
            let e = [e, vec![(5, 1, 5., 5.), (3, 5, 50., 50.)]].concat(); // 1→5 is not a road
            let ex = expand(6, &e, &vec![false; e.len()], &HashSet::new(), &[vec![0, 1, 2, 3]]);
            let svc = service(6, &ex);
            assert_eq!(path(&svc, 0, 3).unwrap(), [0, 1, 2, 4, 3]);
            assert_eq!(path(&svc, 5, 3).unwrap(), [5, 1, 2, 3]);
            assert_eq!(path(&svc, 0, 2).unwrap(), [0, 1, 2]);
        }

        #[test]
        fn u_turn_is_allowed_at_a_dead_end() {
            let e = two_way(&[(0, 1, 5.), (1, 2, 5.), (1, 3, 5.)]);
            let ex = expand(4, &e, &vec![false; e.len()], &HashSet::new(), &[vec![0, 1, 3]]);
            assert_eq!(path(&service(4, &ex), 0, 3).unwrap(), [0, 1, 2, 1, 3]);
        }

        #[test]
        fn facing_one_way_is_not_a_dead_end() {
            // 1─2 is two-way, but 4→2 comes the other way: no turning at 2.
            let e = [two_way(&[(0, 1, 5.), (1, 2, 5.), (1, 3, 5.), (0, 3, 90.)]), vec![(4, 2, 5., 5.)]].concat();
            let ex = expand(5, &e, &vec![false; e.len()], &HashSet::new(), &[vec![0, 1, 3]]);
            assert_eq!(path(&service(5, &ex), 0, 3).unwrap(), [0, 3]);
        }

        #[test]
        fn private_road_is_for_arriving_not_passing() {
            // 0─1─2─3 public and slow; 0─4─3 private and fast; 5 is an ordinary
            // street reachable only through 4.
            let e = two_way(&[(0, 1, 20.), (1, 2, 20.), (2, 3, 20.), (0, 4, 5.), (4, 3, 5.), (4, 5, 5.)]);
            let local: Vec<bool> = (0..e.len()).map(|i| (6..10).contains(&i)).collect();
            let svc = service(6, &expand(6, &e, &local, &HashSet::new(), &[]));
            assert_eq!(path(&svc, 0, 3).unwrap(), [0, 1, 2, 3]);
            assert_eq!(path(&svc, 0, 4).unwrap(), [0, 4]);
            assert_eq!(path(&svc, 4, 3).unwrap(), [4, 3]);
            assert_eq!(path(&svc, 0, 5).unwrap(), [0, 4, 5]);
            assert_eq!(path(&svc, 5, 3).unwrap(), [5, 4, 3]);
        }

        #[test]
        fn barrier_cannot_be_passed() {
            let e = two_way(&[(0, 1, 20.), (1, 2, 20.), (2, 3, 20.), (0, 4, 5.), (4, 3, 5.)]);
            let ex = expand(5, &e, &vec![false; e.len()], &HashSet::from([4]), &[]);
            let svc = service(5, &ex);
            assert_eq!(path(&svc, 0, 3).unwrap(), [0, 1, 2, 3]);
            assert_eq!(path(&svc, 0, 4).unwrap(), [0, 4]);
            assert_eq!(path(&svc, 4, 3).unwrap(), [4, 3]);
        }
    }
}

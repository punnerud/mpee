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
//!   Barrier nodes (bollards …) are one-node zones nobody can pass; there is a
//!   copy per road leading up to them, from which one can only turn round.
//! * **Turn restrictions.** Driving an approach that starts a restriction leads
//!   to a *state* copy, "at y, having come from x", whose exits omit the banned
//!   turn. Banning the turn alone would invite the router to carry on ten
//!   metres, turn round in the road and come back, so states also forbid
//!   U-turns (except at dead ends) and are continued until coming back that way
//!   costs more than the best legal alternative.
//!
//! * **Delay per turn**, if the profile asks for it. What a turn costs depends on
//!   where one came from too, so then every way into every junction has a state
//!   of its own, and the graph is a good deal larger.
//!
//! A destination can then be reached at its original node or at any copy, so
//! every copied node gets a *sink* that all of them feed at zero distance.
//! `streets::Net::streets` can recover sinks and copies from the graph alone.

/// Time to turn round at a dead end.
pub(crate) const U_TURN_S: f32 = 20.0;

/// Weight of the edge original → sink. Sink edges are the only ones with zero
/// distance and time (real edges are clamped above 0).
const SINK_W_ORIGINAL: f32 = 0.0;
/// Weight of the edge copy → sink: also zero, so it never shows up in a
/// duration, but with the sign bit set so the two can be told apart by bits.
const SINK_W_COPY: f32 = -0.0;

#[cfg(feature = "native")]
pub use build::*;

#[cfg(feature = "native")]
mod build {
    use super::{SINK_W_COPY, SINK_W_ORIGINAL, U_TURN_S};
    use rayon::prelude::*;
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    /// Longest detour (seconds) searched for a legal way round a restriction.
    pub const MAX_DETOUR_S: f32 = 900.0;
    /// … and the most states one such search may settle.
    const MAX_DETOUR_STATES: usize = 60_000;

    const UNSEEN: u32 = u32::MAX;
    const MANY: u32 = u32::MAX - 1;

    /// What turning costs at junctions, as in OSRM's car profile.
    pub struct Delay<'a> {
        /// Seconds the sharpest turn takes.
        pub most: f32,
        pub left_hand: bool,
        /// Of the original nodes, in 1e-6 degrees.
        pub pos: &'a [(i32, i32)],
    }

    impl Delay<'_> {
        fn of(&self, prev: u32, at: u32, to: u32) -> f32 {
            let [a, b, c] = [prev, at, to].map(|v| self.pos[v as usize]);
            let narrow = (b.0 as f64 / 1e6).to_radians().cos();
            let bearing = |p: (i32, i32), q: (i32, i32)| ((q.1 - p.1) as f64 * narrow).atan2((q.0 - p.0) as f64);
            // Degrees to the right; to the left negative.
            let angle = ((bearing(b, c) - bearing(a, b)).to_degrees() + 540.0).rem_euclid(360.0) - 180.0;
            // Turning across the traffic takes longer.
            let bias = if (angle >= 0.0) != self.left_hand { 1.075 } else { 1.0 / 1.075 };
            self.most / (1.0 + (6.5 * bias - 13.0 / bias * angle.abs() / 180.0).exp()) as f32
        }
    }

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
        longest_detour: f32,
        delay: Option<&Delay>,
    ) -> Expanded {
        let mut base: Vec<u32> = (0..n as u32).collect();
        let edges = split_zones(&mut base, edges, local_only, barriers);
        let mut edges = split_turns(&mut base, edges, barriers, banned, longest_detour, delay);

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
        // An island no restricted road leads to has nothing to be cut through.
        let mut near = vec![false; n];
        for (e, &local) in edges.iter().zip(local_only) {
            if local || barriers.contains(&e.0) || barriers.contains(&e.1) {
                near[find(&mut parent, e.0) as usize] = true;
                near[find(&mut parent, e.1) as usize] = true;
            }
        }
        let zone: Vec<bool> = (0..n as u32)
            .map(|v| {
                let part = find(&mut parent, v);
                part != main && near[part as usize]
            })
            .collect();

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
        let mut back: HashMap<(u32, u32), (f32, f32)> = HashMap::new();
        for &(u, v, w, d) in edges.iter().filter(|e| barriers.contains(&e.0)) {
            let known = back.entry((u, v)).or_insert((w, d));
            if w < known.0 {
                *known = (w, d);
            }
        }
        // Up to a barrier and, for the time it takes to turn, back again.
        let up_to = |from: u32, (u, v, w, d): Edge, base: &mut Vec<u32>, out: &mut Vec<Edge>| {
            base.push(v);
            let copy = base.len() as u32 - 1;
            out.push((from, copy, w, d));
            if let Some(&(w, d)) = back.get(&(v, u)) {
                out.push((copy, from, w + U_TURN_S, d));
            }
        };
        for (&(u, v, w, d), &local) in edges.iter().zip(local_only) {
            let (uz, vz) = (zone[u as usize], zone[v as usize]);
            if barriers.contains(&v) {
                up_to(u, (u, v, w, d), base, &mut out);
            } else if !uz && vz {
                out.push((u, arrive(v, base, &mut todo), w, d));
            } else if uz || !local {
                out.push((u, v, w, d));
            } // else: a local-only shortcut between two public nodes
        }
        while let Some(u) = todo.pop() {
            let from = arrive(u, base, &mut todo);
            for &i in zone_out.get(&u).map_or(&[][..], |v| v) {
                let (_, v, w, d) = edges[i];
                if barriers.contains(&v) {
                    up_to(from, edges[i], base, &mut out);
                } else if zone[v as usize] {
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
        barriers: &'a HashSet<u32>,
        /// Per original node: its neighbour if it has just one, else `MANY`.
        /// Counts incoming roads too — a two-way road running into the exit of
        /// a one-way is a no-entry sign, not a place to turn round.
        only_neighbour: Vec<u32>,
        /// First two nodes of a banned path → path ids.
        starts: HashMap<(u32, u32), Vec<u32>>,
        longest_detour: f32,
        delay: Option<&'a Delay<'a>>,
        /// Per original node: do three roads or more meet there? Only with `delay`.
        junction: Vec<bool>,
    }

    impl Net<'_> {
        fn out(&self, v: u32) -> impl Iterator<Item = &Edge> + '_ {
            let r = self.head[v as usize] as usize..self.head[v as usize + 1] as usize;
            self.order[r].iter().map(|&i| &self.edges[i as usize])
        }

        fn entry(&self, e: &Edge) -> Option<State> {
            let prev = self.base[e.0 as usize];
            let here = self.base[e.1 as usize];
            let ids = self.starts.get(&(prev, here));
            if ids.is_none() && !self.junction.get(here as usize).is_some_and(|&j| j) {
                return None;
            }
            Some(State { prev, at: e.1, active: ids.into_iter().flatten().map(|&p| (p, 1)).collect() })
        }

        fn delay(&self, prev: u32, here: u32, to: u32) -> f32 {
            match self.delay {
                Some(d) if self.junction[here as usize] && to != prev => d.of(prev, here, to),
                _ => 0.0,
            }
        }

        /// Legal continuations of a state.
        fn next(&self, s: &State) -> Vec<(State, f32, f32)> {
            let here = self.base[s.at as usize];
            let barrier = self.barriers.contains(&here);
            let dead_end = barrier || self.only_neighbour[here as usize] == s.prev;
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
                let turning = if to == s.prev && !barrier { U_TURN_S } else { 0.0 };
                let turning = turning + self.delay(s.prev, here, to);
                res.push((State { prev: here, at: e.1, active }, e.2 + turning, e.3));
            }
            res
        }

        /// Half the time of the slowest legal detour from `entry` to a node its
        /// restrictions keep us from. Turning round any later than that can
        /// never beat the detour.
        fn horizon(&self, entry: &State) -> f32 {
            // Nor must it pay to go past a costly turn, turn round and take it
            // from the other side.
            let here = self.base[entry.at as usize];
            let costly = self.next(entry).iter().map(|n| self.delay(entry.prev, here, self.base[n.0.at as usize])).fold(0.0, f32::max);
            if entry.active.is_empty() {
                return costly / 2.0;
            }
            self.detour(entry).max(costly / 2.0)
        }

        fn detour(&self, entry: &State) -> f32 {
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
                if goals.is_empty() || t > self.longest_detour || seen.len() > MAX_DETOUR_STATES {
                    return t / 2.0;
                }
                for (ns, w, _) in self.next(&s) {
                    heap.push((Reverse(ms + (w as f64 * 1e6) as u64), ns));
                }
            }
            // Ran out of road: there is no legal way at all, so never forget.
            self.longest_detour
        }
    }

    fn split_turns(
        base: &mut Vec<u32>,
        mut edges: Vec<Edge>,
        barriers: &HashSet<u32>,
        banned: &[Vec<u32>],
        longest_detour: f32,
        delay: Option<&Delay>,
    ) -> Vec<Edge> {
        if banned.is_empty() && delay.is_none() {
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
        let mut junction = Vec::new();
        if delay.is_some() {
            let mut met: Vec<(u32, u32)> =
                edges.iter().map(|e| (base[e.0 as usize], base[e.1 as usize])).flat_map(|(a, b)| [(a, b), (b, a)]).collect();
            met.par_sort_unstable();
            met.dedup();
            junction = vec![false; n];
            met.chunk_by(|a, b| a.0 == b.0).filter(|c| c.len() > 2).for_each(|c| junction[c[0].0 as usize] = true);
        }
        let net =
            Net { base, edges: &edges, head, order, banned, barriers, only_neighbour, starts, longest_detour, delay, junction };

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

        fn expand(n: usize, e: &[Edge], local: &[bool], shut: &HashSet<u32>, banned: &[Vec<u32>]) -> Expanded {
            super::expand(n, e, local, shut, banned, MAX_DETOUR_S, None)
        }
        use crate::graph::CsrGraph;
        use crate::routing::RoutingService;

        /// Nodes sit on a curve, so that no road passes through a node that
        /// isn't on it and snapping to a node's position picks it exactly.
        fn at(i: u32) -> (f32, f32) {
            (i as f32 * i as f32 / 20000.0, i as f32 / 1000.0)
        }

        fn service(n: usize, ex: &Expanded) -> RoutingService {
            assert!(ex.base.len() >= n);
            let (g, dist) = CsrGraph::from_edges_with_dist(ex.base.len(), &ex.edges);
            let ch = crate::ch::build_with_dist(&g, &dist);
            let coords: Vec<(f32, f32)> =
                ex.base.iter().map(|&b| at(b)).collect();
            RoutingService::new(ch, coords.into())
        }

        fn path(svc: &RoutingService, a: u32, b: u32) -> Option<Vec<u32>> {
            let r = svc.route(at(a).0, at(a).1, at(b).0, at(b).1)?;
            // The matrix must agree with the route it stands for.
            let m = svc.matrix(&[at(a)], &[at(b)]).0;
            assert!((m[0] - r.duration_s).abs() < 1e-2);
            assert!(a != b || m[0] == 0.0);
            Some(r.geometry.iter().map(|p| (p.1 * 1000.0).round() as u32).collect())
        }

        fn two_way(list: &[(u32, u32, f32)]) -> Vec<Edge> {
            list.iter().flat_map(|&(a, b, w)| [(a, b, w, w), (b, a, w, w)]).collect()
        }

        fn via(svc: &RoutingService, stops: &[u32]) -> Vec<Vec<u32>> {
            let pts: Vec<_> = stops.iter().map(|&s| at(s)).collect();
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
        fn turns_take_time_and_going_past_to_turn_round_does_not_help() {
            // 1 is a crossroads: 0 south, 2 north, 3 east, 4 west of it. A
            // shape point, 5, is just north of it.
            let pos = [(-1000, 0), (0, 0), (1000, 0), (0, 1000), (0, -1000), (20, 0)];
            let e = two_way(&[(0, 1, 10.), (1, 5, 0.2), (5, 2, 10.), (1, 3, 10.), (1, 4, 10.)]);
            for left_hand in [false, true] {
                let delay = Delay { most: 7.5, left_hand, pos: &pos };
                let ex = super::super::expand(6, &e, &vec![false; e.len()], &HashSet::new(), &[], MAX_DETOUR_S, Some(&delay));
                let svc = service(6, &ex);
                let secs = |a, b| svc.route(at(a).0, at(a).1, at(b).0, at(b).1).unwrap().duration_s;
                assert!((secs(0, 2) - 20.2).abs() < 0.05);
                let (right, left) = (secs(0, 3) - 20.0, secs(0, 4) - 20.0);
                let (near, across) = if left_hand { (left, right) } else { (right, left) };
                // OSRM's for 90 degrees.
                assert!((near - 2.1).abs() < 0.05 && (across - 5.4).abs() < 0.05, "{near} {across}");
                assert_eq!(path(&svc, 0, 4).unwrap(), [0, 1, 4]);
                assert_eq!(path(&svc, 0, 3).unwrap(), [0, 1, 3]);
                // Starting in the junction there is no turn to take.
                assert!((secs(1, 4) - 10.0).abs() < 0.01);
            }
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

        #[test]
        fn one_can_turn_round_at_a_barrier() {
            // The road past 1 is closed at 2, and 0→1→3 banned.
            let e = two_way(&[(0, 1, 5.), (1, 2, 5.), (2, 4, 5.), (1, 3, 5.), (4, 3, 90.), (0, 3, 200.)]);
            let local = vec![false; e.len()];
            let shut = HashSet::from([2]);
            let svc = service(5, &expand(5, &e, &local, &shut, &[vec![0, 1, 3]]));
            assert_eq!(path(&svc, 0, 3).unwrap(), [0, 1, 2, 1, 3]);
            assert_eq!(path(&svc, 0, 4).unwrap(), [0, 1, 2, 1, 3, 4]);
            // The same after a stop, and it takes time.
            let svc = service(5, &expand(5, &e, &local, &shut, &[]));
            assert_eq!(via(&svc, &[0, 1, 0]), [vec![0, 1], vec![1, 2, 1, 0]]);
            assert_eq!(svc.route(at(0).0, at(0).1, at(3).0, at(3).1).unwrap().duration_s, 10.0);
            let legs = svc.route_via(&[at(0), at(1), at(0)]).unwrap();
            assert!((legs[1].duration_s - 35.0).abs() < 0.1);
            // Nobody gets past it that way.
            assert_eq!(path(&svc, 1, 4).unwrap(), [1, 3, 4]);
        }
    }
}

//! Routes, tables and trips between places on the road — the layer every API
//! (Rust, Python, CLI, HTTP, C) shares, so they all give the same answers.
//!
//! A place is a position along a road segment ([`Snap`]). To the search it is
//! a handful of [`Seed`]s: the ends of the segment, and the time from the
//! place to each. The N×N engine and point-to-point queries take the same
//! seeds, which is why a table cell always equals the route it stands for.

use crate::ch::{self, ContractionHierarchy, PathScratch};
use crate::mmm::{self, Ends, Plan};
use crate::routing::RoutingService;
use crate::search::{Seed, ToGo};
use crate::streets::Snap;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// The way from one place to the next.
#[derive(Clone, Debug)]
pub struct Leg {
    pub secs: f32,
    pub metres: f32,
    pub from: Snap,
    pub to: Snap,
    /// Graph nodes passed on the way (possibly turn-restriction copies: see
    /// `Streets::base`). Empty when both places are on the same segment.
    pub nodes: Vec<u32>,
}

/// A stretch of a leg along one segment.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub seg: u32,
    /// Driven from the segment's `a` end towards `b`.
    pub forward: bool,
    pub secs: f32,
    /// Seconds spent at its end: signals, turning round.
    pub wait: f32,
    pub metres: f32,
    /// Where it ends, 1e-6 degrees.
    pub to: (i32, i32),
    /// The graph node there, unless it is the destination.
    pub node: Option<u32>,
}

/// How the last leg arrived: the node before the stop, the node (or node
/// ahead) to leave from, and the cost from the stop to it.
#[derive(Clone, Copy)]
struct Heading {
    prev: u32,
    from: Seed,
}

impl RoutingService {
    fn seed(&self, ch: &ContractionHierarchy, node: u32, secs: f32, metres: f32) -> Seed {
        Seed { node: ch.perm[node as usize], dur: secs, dist: metres }
    }

    /// Ends of a segment in the direction of travel.
    fn dir(&self, seg: u32, to_b: bool) -> (u32, u32) {
        let (a, b) = self.streets.ends[seg as usize];
        if to_b { (a, b) } else { (b, a) }
    }

    /// Whether this service stays off the road from `u` to `v`.
    fn is_excluded(&self, u: u32, v: u32) -> bool {
        self.exclude != 0 && self.streets.between(u, v).is_some_and(|(s, _)| self.streets.flags(s) & self.exclude != 0)
    }

    /// Drive on from a place in one direction.
    fn leave(&self, ch: &ContractionHierarchy, p: &Snap, to_b: bool) -> Option<Seed> {
        let st = &self.streets;
        let secs = st.travel(p.seg, to_b);
        if !(if to_b { p.to_b } else { p.to_a }) || !secs.is_finite() {
            return None;
        }
        let (u, v) = self.dir(p.seg, to_b);
        let left = if to_b { 1.0 - p.ratio } else { p.ratio } as f32;
        let (node, wait) = match self.net.head_of(u, v, &st.base) {
            Some((_, w)) if st.starts_plain(p.seg, to_b) => (v, w - secs),
            Some((head, w)) => (head, w - secs),
            None => (v, 0.0),
        };
        Some(self.seed(ch, node, left * secs + wait.max(0.0), left * st.metres[p.seg as usize]))
    }

    fn departures(&self, ch: &ContractionHierarchy, p: &Snap) -> Vec<Seed> {
        match p.node {
            Some(v) => vec![self.seed(ch, v, 0.0, 0.0)],
            None => [true, false].iter().filter_map(|&d| self.leave(ch, p, d)).collect(),
        }
    }

    /// Reach a place driving in one direction.
    fn arrive(&self, ch: &ContractionHierarchy, p: &Snap, to_b: bool, out: &mut Vec<Seed>) {
        let st = &self.streets;
        let secs = st.travel(p.seg, to_b);
        if !(if to_b { p.to_b } else { p.to_a }) || !secs.is_finite() {
            return;
        }
        let (u, v) = self.dir(p.seg, to_b);
        let part = if to_b { p.ratio } else { 1.0 - p.ratio } as f32;
        let (secs, metres) = (part * secs, part * st.metres[p.seg as usize]);
        // Any copy of `u` from which the turn onto the segment is legal.
        let (from, sink) = (out.len(), st.sink[u as usize]);
        if sink == u {
            out.push(self.seed(ch, u, secs, metres));
            return;
        }
        let r = self.net.reverse.head[sink as usize] as usize..self.net.reverse.head[sink as usize + 1] as usize;
        for &x in &self.net.reverse.edge_to[r] {
            if self.net.head_of(x, v, &st.base).is_some() {
                out.push(self.seed(ch, x, secs, metres));
            }
        }
        if out.len() == from {
            // A road through routes stay off altogether: no turn onto it is
            // known to be banned.
            out.push(self.seed(ch, sink, secs, metres));
        }
    }

    fn arrivals(&self, ch: &ContractionHierarchy, p: &Snap) -> Vec<Seed> {
        let mut out = Vec::new();
        match p.node {
            Some(v) => out.push(self.seed(ch, self.streets.sink[v as usize], 0.0, 0.0)),
            None => [true, false].iter().for_each(|&d| self.arrive(ch, p, d, &mut out)),
        }
        out
    }

    /// Straight along the segment both places are on: `(secs, metres, to_b)`.
    fn direct(&self, a: &Snap, b: &Snap) -> Option<(f32, f32, bool)> {
        if a.seg != b.seg {
            return None;
        }
        let to_b = b.ratio >= a.ratio;
        let secs = self.streets.travel(a.seg, to_b);
        let ok = if to_b { a.to_b && b.to_b } else { a.to_a && b.to_a };
        let part = (b.ratio - a.ratio).abs() as f32;
        if part == 0.0 {
            return Some((0.0, 0.0, to_b));
        }
        (ok && secs.is_finite()).then(|| (part * secs, part * self.streets.metres[a.seg as usize], to_b))
    }

    /// Unpacked search path → graph nodes, without the hop into a sink.
    fn graph_nodes(&self, path: &[u32]) -> Vec<u32> {
        let mut v: Vec<u32> = path.iter().map(|&i| self.inv_perm[i as usize]).collect();
        if let [.., x, last] = v[..] {
            if self.streets.sink[self.streets.base[x as usize] as usize] == last && x != last {
                v.pop();
            }
        }
        v
    }

    /// Fastest way between two places.
    pub fn leg(&self, from: &Snap, to: &Snap, scratch: &mut PathScratch) -> Option<Leg> {
        let ch = self.ch.as_ref()?;
        let direct = self.direct(from, to).map(|(secs, metres, _)| Leg {
            secs,
            metres,
            from: *from,
            to: *to,
            nodes: Vec::new(),
        });
        if direct.as_ref().is_some_and(|d| d.secs == 0.0) {
            return direct;
        }
        let around = scratch.route(ch, &self.departures(ch, from), &self.arrivals(ch, to));
        match (direct, around) {
            (Some(d), Some(m)) if d.secs <= m.dur => Some(d),
            (Some(d), None) => Some(d),
            (_, m) => m.map(|m| Leg {
                secs: m.dur,
                metres: m.dist,
                from: *from,
                to: *to,
                nodes: self.graph_nodes(&scratch.path),
            }),
        }
    }

    /// Up to `alts` alternatives after the fastest leg.
    pub fn leg_alternatives(&self, from: &Snap, to: &Snap, alts: usize, stretch: f32, share: f32) -> Vec<Leg> {
        let mut scratch = PathScratch::default();
        let Some(best) = self.leg(from, to, &mut scratch) else { return Vec::new() };
        let ch = self.ch.as_ref().unwrap();
        if best.nodes.is_empty() || alts == 0 {
            return vec![best];
        }
        let (s, t) = (self.departures(ch, from), self.arrivals(ch, to));
        ch::alternatives(ch, &s, &t, &mut scratch, alts, stretch, share)
            .into_iter()
            .map(|(m, path)| Leg { secs: m.dur, metres: m.dist, from: *from, to: *to, nodes: self.graph_nodes(&path) })
            .collect()
    }

    /// Route through `stops` in order. When `straight`, the vehicle carries on
    /// in the direction it arrived in: no U-turn at a stop unless it is at a
    /// dead end or there is no other way on. Which side to arrive from is
    /// chosen for the route as a whole.
    pub fn legs(&self, stops: &[Snap], straight: bool) -> Option<Vec<Leg>> {
        let ch = self.ch.as_ref()?;
        let mut scratch = PathScratch::default();
        if !straight || stops.len() < 3 {
            return stops.windows(2).map(|w| self.leg(&w[0], &w[1], &mut scratch)).collect();
        }
        // Per way of arriving at the current stop: total time, the legs so
        // far (as links into `chain`), and the heading.
        struct State {
            time: f32,
            link: usize,
            heading: Option<Heading>,
        }
        let mut chain: Vec<(usize, Leg)> = Vec::new();
        let mut states = vec![State { time: 0.0, link: usize::MAX, heading: None }];
        for (i, w) in stops.windows(2).enumerate() {
            let (from, to) = (&w[0], &w[1]);
            let last = i + 2 == stops.len();
            // Ways of arriving that matter for what follows.
            let sides: Vec<Vec<Seed>> = if to.node.is_some() || last {
                vec![self.arrivals(ch, to)]
            } else {
                [true, false]
                    .iter()
                    .map(|&d| {
                        let mut v = Vec::new();
                        self.arrive(ch, to, d, &mut v);
                        v
                    })
                    .filter(|v| !v.is_empty())
                    .collect()
            };
            let mut next: Vec<State> = Vec::new();
            for (side, targets) in sides.iter().enumerate() {
                let mut best: Option<(f32, usize, Option<Heading>, Leg)> = None;
                for s in &states {
                    let leg = match s.heading {
                        _ if from.seg == to.seg && from.ratio == to.ratio => {
                            Some(Leg { secs: 0.0, metres: 0.0, from: *from, to: *to, nodes: Vec::new() })
                        }
                        Some(h) => self.onward(ch, h, from, to, targets, &mut scratch),
                        None => scratch.route(ch, &self.departures(ch, from), targets).map(|m| Leg {
                            secs: m.dur,
                            metres: m.dist,
                            from: *from,
                            to: *to,
                            nodes: self.graph_nodes(&scratch.path),
                        }),
                    };
                    // Along the shared segment, if that doesn't mean turning.
                    let direct = self.direct(from, to).filter(|&(_, _, to_b)| {
                        let same = s.heading.is_none_or(|h| {
                            from.node.is_some() || self.streets.base[h.prev as usize] == self.dir(from.seg, to_b).0
                        });
                        same && (to.node.is_some() || last || targets.contains(&{
                            let mut v = Vec::new();
                            self.arrive(ch, to, to_b, &mut v);
                            v[0]
                        }))
                    });
                    let leg = match (leg, direct) {
                        (Some(l), Some((secs, ..))) if l.secs <= secs => l,
                        (_, Some((secs, metres, _))) => {
                            Leg { secs, metres, from: *from, to: *to, nodes: Vec::new() }
                        }
                        (Some(l), None) => l,
                        (None, None) => continue,
                    };
                    let time = s.time + leg.secs;
                    if best.as_ref().is_none_or(|b| time < b.0) {
                        let heading = if leg.secs == 0.0 { s.heading } else { self.heading(ch, &leg) };
                        best = Some((time, s.link, heading, leg));
                    }
                }
                if let Some((time, link, heading, leg)) = best {
                    // Two sides may turn out to be the same way of arriving.
                    if side == 0 || next.iter().all(|n| n.time != time) {
                        chain.push((link, leg));
                        next.push(State { time, link: chain.len() - 1, heading });
                    }
                }
            }
            if next.is_empty() {
                // Nowhere to go without turning in the road: allow it.
                let leg = self.leg(from, to, &mut scratch)?;
                let s = states.iter().min_by(|a, b| a.time.total_cmp(&b.time)).unwrap();
                let (time, link) = (s.time + leg.secs, s.link);
                let heading = self.heading(ch, &leg);
                chain.push((link, leg));
                next.push(State { time, link: chain.len() - 1, heading });
            }
            states = next;
        }
        let mut at = states.iter().min_by(|a, b| a.time.total_cmp(&b.time))?.link;
        let mut legs = Vec::with_capacity(stops.len() - 1);
        while at != usize::MAX {
            legs.push(chain[at].1.clone());
            at = chain[at].0;
        }
        legs.reverse();
        Some(legs)
    }

    /// Which way the vehicle faces after a leg.
    fn heading(&self, ch: &ContractionHierarchy, leg: &Leg) -> Option<Heading> {
        let st = &self.streets;
        let last = self.pieces(leg).pop()?;
        let (u, v) = self.dir(last.seg, last.forward);
        if leg.to.node.is_none() {
            // Mid-road: on towards the end ahead. When that isn't allowed the
            // stop's rules are to blame, so turn.
            let from = self.leave(ch, &leg.to, last.forward)?;
            return Some(Heading { prev: u, from });
        }
        // At a node: leave from where the path ended, which knows the turns
        // banned from here — unless passers-by have no way out of there.
        let at = match leg.nodes.last() {
            Some(&x) if st.base[x as usize] == v => x,
            _ => self.net.head_of(u, v, &st.base).map_or(v, |h| h.0),
        };
        let stuck = self.net.out(at).all(|(to, _, d)| d == 0.0 || st.base[to as usize] == u);
        Some(Heading { prev: u, from: self.seed(ch, if stuck { v } else { at }, 0.0, 0.0) })
    }

    /// Fastest way on from a stop without turning round in the road, other than
    /// at a dead end. Mostly that is simply the fastest way; when it isn't, A*
    /// over (came from, at) states, guided by the exact time to go.
    fn onward(
        &self,
        ch: &ContractionHierarchy,
        heading: Heading,
        from: &Snap,
        to: &Snap,
        targets: &[Seed],
        scratch: &mut PathScratch,
    ) -> Option<Leg> {
        const MAX_STATES: usize = 5_000;
        let st = &self.streets;
        let base = |v: u32| st.base[v as usize];
        let dead_end = |prev: u32, at: u32| st.at(at).all(|(_, w, _)| w == base(prev));
        // Driven after the last node of the leg.
        let (a, b) = st.ends[to.seg as usize];
        let beyond = |last: u32| to.node.is_none().then(|| if base(last) == a { b } else { a });
        // Turning at a stop itself costs nothing extra: the vehicle is parked.
        let start = self.inv_perm[heading.from.node as usize];
        let turn_cost = |prev: u32, at: u32, parked: bool| {
            // Copies (see `turns`) have it in their edges already.
            if !dead_end(prev, at) {
                f32::INFINITY
            } else if parked || base(at) != at {
                0.0
            } else {
                crate::turns::U_TURN_S
            }
        };

        let m = scratch.route(ch, &[self.seed(ch, start, 0.0, 0.0)], targets)?;
        let nodes = self.graph_nodes(&scratch.path);
        let mut way = vec![base(heading.prev)];
        way.extend(nodes.iter().map(|&v| base(v)));
        way.extend(nodes.last().and_then(|&v| beyond(v)));
        if way.windows(3).all(|w| w[0] != w[2]) {
            return Some(Leg {
                secs: heading.from.dur + m.dur,
                metres: heading.from.dist + m.dist,
                from: *from,
                to: *to,
                nodes,
            });
        }

        struct Visit {
            prev: u32,
            at: u32,
            secs: f32,
            metres: f32,
            parent: usize,
            /// The stop is reached: nothing more to drive.
            done: bool,
        }
        let mut to_go = ToGo::new(ch, targets);
        let mut visits = vec![Visit {
            prev: heading.prev,
            at: start,
            secs: heading.from.dur,
            metres: heading.from.dist,
            parent: usize::MAX,
            done: false,
        }];
        // Among equals the newest first, which walks straight to the stop.
        let mut heap: BinaryHeap<(std::cmp::Reverse<u64>, usize)> = BinaryHeap::from([(std::cmp::Reverse(0), 0)]);
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        while let Some((_, i)) = heap.pop() {
            let Visit { prev, at, secs, metres, parent, done } = visits[i];
            if done {
                let mut nodes = vec![at];
                let mut j = parent;
                while j != usize::MAX {
                    nodes.push(visits[j].at);
                    j = visits[j].parent;
                }
                // The visit that reached the stop repeats its node.
                nodes.remove(0);
                nodes.reverse();
                return Some(Leg { secs, metres, from: *from, to: *to, nodes });
            }
            if !seen.insert((prev, at)) {
                continue;
            }
            if seen.len() > MAX_STATES {
                break;
            }
            let parked = parent == usize::MAX && from.node.is_some();
            let mut push = |v: Visit, left: f32| {
                let total = v.secs + left;
                if total.is_finite() {
                    heap.push((std::cmp::Reverse((total as f64 * 1e3) as u64), visits.len()));
                    visits.push(v);
                }
            };
            let (here, sink) = (ch.perm[at as usize], ch.perm[st.sink[base(at) as usize] as usize]);
            let last = beyond(at);
            for t in targets.iter().filter(|t| t.node == here || t.node == sink) {
                let turn = if last == Some(base(prev)) { turn_cost(prev, at, parked) } else { 0.0 };
                let done = Visit { prev, at, secs: secs + turn + t.dur, metres: metres + t.dist, parent: i, done: true };
                push(done, 0.0);
            }
            for (next, w, d) in self.net.out(at) {
                if d == 0.0 || seen.contains(&(at, next)) || self.is_excluded(at, next) {
                    continue;
                }
                let turn = if base(next) == base(prev) { turn_cost(prev, at, parked) } else { 0.0 };
                if turn.is_finite() {
                    let left = to_go.secs(ch.perm[next as usize]);
                    push(Visit { prev: at, at: next, secs: secs + turn + w, metres: metres + d, parent: i, done: false }, left);
                }
            }
        }
        None
    }

    /// The segments a leg is made of. Zero-length ends are left out.
    pub fn pieces(&self, leg: &Leg) -> Vec<Piece> {
        let st = &self.streets;
        let piece = |seg: u32, forward: bool, part: f64, to: (i32, i32), node: Option<u32>| Piece {
            seg,
            forward,
            secs: st.travel(seg, forward) * part as f32,
            wait: 0.0,
            metres: st.metres[seg as usize] * part as f32,
            to,
            node,
        };
        let mut out = Vec::with_capacity(leg.nodes.len() + 1);
        let end = (leg.to.lat, leg.to.lon);
        let Some((&first, &last)) = leg.nodes.first().zip(leg.nodes.last()) else {
            if let Some((secs, metres, to_b)) = self.direct(&leg.from, &leg.to) {
                if leg.metres > 0.0 {
                    out.push(Piece { seg: leg.from.seg, forward: to_b, secs, wait: 0.0, metres, to: end, node: None });
                }
            }
            return out;
        };
        if leg.from.node.is_none() {
            let to_b = st.ends[leg.from.seg as usize].1 == st.base[first as usize];
            let part = if to_b { 1.0 - leg.from.ratio } else { leg.from.ratio };
            if part > 0.0 {
                out.push(piece(leg.from.seg, to_b, part, st.position(first), Some(first)));
            }
        }
        for w in leg.nodes.windows(2) {
            if let Some((seg, forward)) = st.between(w[0], w[1]) {
                let mut p = piece(seg, forward, 1.0, st.position(w[1]), Some(w[1]));
                let edge = self.net.out(w[0]).filter(|e| e.0 == w[1]).map(|e| e.1).fold(f32::INFINITY, f32::min);
                p.wait = if edge.is_finite() { (edge - p.secs).max(0.0) } else { 0.0 };
                out.push(p);
            }
        }
        if leg.to.node.is_none() {
            let to_b = st.ends[leg.to.seg as usize].0 == st.base[last as usize];
            let part = if to_b { leg.to.ratio } else { 1.0 - leg.to.ratio };
            if part > 0.0 {
                out.push(piece(leg.to.seg, to_b, part, end, None));
            }
        }
        // The rest was spent where the first stretch ends.
        let known: f32 = out.iter().map(|p| p.secs + p.wait).sum();
        if let Some(p) = out.first_mut().filter(|_| leg.secs - known > 0.05) {
            p.wait += leg.secs - known;
        }
        out
    }

    /// Get a table ready to be computed, whole or in blocks of rows.
    pub fn table<'a>(&'a self, srcs: &'a [Snap], dsts: &'a [Snap]) -> Option<Table<'a>> {
        let ch = self.ch.as_ref()?;
        let ends = |places: &[Snap], seeds: &dyn Fn(&Snap) -> Vec<Seed>| {
            let mut e = Ends::new();
            for p in places {
                e.push_at(p.lat as f64 / 1e6, p.lon as f64 / 1e6, seeds(p));
            }
            e
        };
        let s = ends(srcs, &|p| self.departures(ch, p));
        let t = ends(dsts, &|p| self.arrivals(ch, p));
        let mut on_seg: HashMap<u32, Vec<u32>> = HashMap::new();
        for (j, p) in dsts.iter().enumerate() {
            on_seg.entry(p.seg).or_default().push(j as u32);
        }
        Some(Table { svc: self, ch, srcs, dsts, s, t, on_seg })
    }
}

/// An N×N problem between places. The result is the same however it is
/// computed: in one go, or streamed.
pub struct Table<'a> {
    svc: &'a RoutingService,
    ch: &'a ContractionHierarchy,
    srcs: &'a [Snap],
    dsts: &'a [Snap],
    s: Ends,
    t: Ends,
    on_seg: HashMap<u32, Vec<u32>>,
}

impl Table<'_> {
    /// Places on the same segment may go straight there.
    fn patch(&self, first: usize, dur: &mut [f32], dist: &mut [f32]) {
        let n = self.dsts.len();
        for (row, cells) in dur.chunks_mut(n).enumerate() {
            let a = &self.srcs[first + row];
            for &j in self.on_seg.get(&a.seg).into_iter().flatten() {
                if let Some((secs, metres, _)) = self.svc.direct(a, &self.dsts[j as usize]) {
                    if secs <= cells[j as usize] {
                        cells[j as usize] = secs;
                        if let Some(d) = dist.get_mut(row * n + j as usize) {
                            *d = metres;
                        }
                    }
                }
            }
        }
    }

    /// `(seconds, metres)`, row-major; infinite where there is no route. The
    /// metres are left empty unless asked for.
    pub fn compute(&self, with_dist: bool) -> (Vec<f32>, Vec<f32>) {
        let (mut dur, mut dist) = mmm::matrix(self.ch, &self.s, &self.t, with_dist);
        self.patch(0, &mut dur, &mut dist);
        (dur, dist)
    }

    /// Hand out blocks of rows — `(from, to, seconds, metres)` — keeping the
    /// engine's working memory, output blocks included, within `budget` bytes
    /// where at all possible.
    pub fn stream(&self, budget: usize, mut on_rows: impl FnMut(usize, usize, &[f32], &[f32]) + Send) {
        let (ns, nt) = (self.srcs.len(), self.dsts.len());
        if ns * nt == 0 {
            return;
        }
        let plan = Plan::new(self.ch, &self.s, &self.t);
        let (shared, per_thread) = plan.memory();
        let (row, spare) = (nt * 8, budget.saturating_sub(shared));
        // Two batches of rows per thread keep them all busy.
        #[cfg(feature = "native")]
        let most = rayon::current_num_threads();
        #[cfg(not(feature = "native"))]
        let most = 1;
        let threads = (spare / (per_thread + 2 * mmm::LANES * row)).clamp(1, most);
        let block = (spare.saturating_sub(threads * per_thread) / row).clamp(mmm::LANES, 4096.max(2 * mmm::LANES * threads));
        let mut run = || {
            mmm::stream(&plan, block, |from, to, dur, dist| {
                self.patch(from, dur, dist);
                on_rows(from, to, dur, dist);
            })
        };
        #[cfg(feature = "native")]
        if threads < most {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                return pool.install(run);
            }
        }
        run()
    }
}

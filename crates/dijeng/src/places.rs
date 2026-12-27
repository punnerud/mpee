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
use crate::search::{IdMap, IdSet, NONE, Seed};
use crate::streets::Snap;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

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

/// See `RoutingService::onward`.
#[derive(Clone, Copy)]
struct State {
    at: u32,
    /// The node before (near the start) or after (near the end).
    other: u32,
    /// To get here from the start, or from here to the end.
    secs: f32,
    metres: f32,
    parent: u32,
    /// Not replaced by the states beyond it.
    open: bool,
}

#[derive(Default)]
struct Fringe {
    states: Vec<State>,
    by_node: IdMap<u32, Vec<usize>>,
}

impl Fringe {
    /// Unless there is one as good.
    fn add(&mut self, s: State) -> Option<usize> {
        let here = self.by_node.entry(s.at).or_default();
        if here.iter().any(|&k| self.states[k].other == s.other && self.states[k].secs <= s.secs) {
            return None;
        }
        here.push(self.states.len());
        self.states.push(s);
        Some(self.states.len() - 1)
    }

    fn seeds(&self, ch: &ContractionHierarchy, out: &mut Vec<Seed>) {
        out.clear();
        let open = self.states.iter().filter(|s| s.open);
        out.extend(open.map(|s| Seed { node: ch.perm[s.at as usize], dur: s.secs, dist: s.metres }));
    }

    /// The state a search that starts or ends at `node` used.
    fn cheapest(&self, node: u32) -> Option<usize> {
        let here = self.by_node.get(&node)?.iter().copied().filter(|&k| self.states[k].open);
        here.min_by(|&a, &b| self.states[a].secs.total_cmp(&self.states[b].secs))
    }

    /// From a state back to where its side began.
    fn nodes(&self, k: usize) -> Vec<u32> {
        let next = |&k: &usize| Some(self.states[k].parent as usize).filter(|&p| p != NONE as usize);
        std::iter::successors(Some(k), next).map(|k| self.states[k].at).collect()
    }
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
        let free: Vec<Leg> =
            stops.windows(2).map(|w| self.leg(&w[0], &w[1], &mut scratch)).collect::<Option<_>>()?;
        if !straight || stops.len() < 3 {
            return Some(free);
        }
        // Best first over (stop, heading). Nothing beats the legs taken one by
        // one, so they bound what is left; where they happen not to turn, they
        // are also the answer, and nothing more is searched.
        let mut left = vec![0f64; stops.len()];
        for i in (0..free.len()).rev() {
            left[i] = left[i + 1] + free[i].secs as f64;
        }
        /// Added where there is no way but to turn in the road.
        const LAST_RESORT: f64 = 1e7;
        struct Visit {
            stop: usize,
            time: f64,
            heading: Option<Heading>,
            leg: Option<Leg>,
            parent: usize,
        }
        /// Look at a state, or for the best way from it to the next stop that
        /// arrives in the direction given.
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        enum Todo {
            Side(bool),
            Next,
        }
        let mut states = vec![Visit { stop: 0, time: 0.0, heading: None, leg: None, parent: usize::MAX }];
        let rank = |time: f64, stop: usize| (Reverse((time * 1e3).round() as u64), stop);
        // Among equals the furthest along first.
        let mut heap = BinaryHeap::from([(rank(left[0], 0), Todo::Next, 0usize)]);
        let mut seen: IdSet<(usize, u32, u32)> = IdSet::default();
        while let Some((_, todo, k)) = heap.pop() {
            let Visit { stop: i, time, heading, parent, .. } = states[k];
            let side = match todo {
                Todo::Side(d) => Some(d),
                Todo::Next => {
                    if i + 1 == stops.len() {
                        let mut legs = Vec::with_capacity(i);
                        legs.push(states[k].leg.take()?);
                        let mut at = parent;
                        while let Some(leg) = states[at].leg.take() {
                            legs.push(leg);
                            at = states[at].parent;
                        }
                        legs.reverse();
                        return Some(legs);
                    }
                    let key = heading.map_or((NONE, NONE), |h| (h.prev, h.from.node));
                    if !seen.insert((i, key.0, key.1)) {
                        continue;
                    }
                    None
                }
            };
            let (from, to) = (&stops[i], &stops[i + 1]);
            let leg = if side.is_none() && self.carries_on(heading, &free[i]) {
                Some(free[i].clone())
            } else {
                let targets = match side {
                    None => self.arrivals(ch, to),
                    Some(d) => {
                        let mut v = Vec::new();
                        self.arrive(ch, to, d, &mut v);
                        v
                    }
                };
                let around = match heading {
                    _ if targets.is_empty() => None,
                    Some(h) => self.onward(ch, h, from, to, &targets, &mut scratch),
                    None => scratch.route(ch, &self.departures(ch, from), &targets).map(|m| Leg {
                        secs: m.dur,
                        metres: m.dist,
                        from: *from,
                        to: *to,
                        nodes: self.graph_nodes(&scratch.path),
                    }),
                };
                // Along the shared segment, if that doesn't mean turning.
                let direct = self
                    .direct(from, to)
                    .filter(|&(_, _, to_b)| side.is_none_or(|d| d == to_b) && self.faces(heading, from, to_b))
                    .map(|(secs, metres, _)| Leg { secs, metres, from: *from, to: *to, nodes: Vec::new() });
                match (around, direct) {
                    (Some(a), Some(d)) => Some(if a.secs <= d.secs { a } else { d }),
                    (a, d) => a.or(d),
                }
            };
            let (leg, extra) = match leg {
                Some(l) => (l, 0.0),
                None if side.is_none() => (free[i].clone(), LAST_RESORT),
                None => continue,
            };
            let time = time + leg.secs as f64 + extra;
            // Arriving from the other side takes no less.
            if side.is_none() && i + 2 < stops.len() && to.node.is_none() && leg.secs > 0.0 {
                if let Some((u, _)) = self.last_stretch(&leg) {
                    let other = self.dir(to.seg, true).0 != u;
                    heap.push((rank(time + left[i + 1], i), Todo::Side(other), k));
                }
            }
            let heading = if leg.secs == 0.0 { heading } else { self.heading(ch, &leg) };
            heap.push((rank(time + left[i + 1], i + 1), Todo::Next, states.len()));
            states.push(Visit { stop: i + 1, time, heading, leg: Some(leg), parent: k });
        }
        None
    }

    /// Whether driving off along the segment of `from` keeps the heading.
    fn faces(&self, heading: Option<Heading>, from: &Snap, to_b: bool) -> bool {
        heading.is_none_or(|h| {
            let (behind, ahead) = self.dir(from.seg, to_b);
            let prev = self.streets.base[h.prev as usize];
            match from.node {
                None => prev == behind,
                Some(at) => prev != ahead || self.turn_cost(prev, at, true) == 0.0,
            }
        })
    }

    /// Whether a leg can follow on the heading without any turning round.
    fn carries_on(&self, heading: Option<Heading>, leg: &Leg) -> bool {
        let Some(h) = heading else { return true };
        let st = &self.streets;
        let Some(&first) = leg.nodes.first() else {
            return leg.secs == 0.0
                || self.direct(&leg.from, &leg.to).is_some_and(|(_, _, to_b)| {
                    leg.from.node.is_none() && self.faces(heading, &leg.from, to_b)
                });
        };
        if first != self.inv_perm[h.from.node as usize] {
            return false;
        }
        let next = leg.nodes.get(1).copied().or_else(|| self.beyond(&leg.to, first));
        next.is_none_or(|v| {
            st.base[v as usize] != st.base[h.prev as usize]
                || self.turn_cost(h.prev, first, leg.from.node.is_some()) == 0.0
        })
    }

    /// The node ahead when driving on past the end of a leg to `to` whose last
    /// node is `last`; none if it ends right there.
    fn beyond(&self, to: &Snap, last: u32) -> Option<u32> {
        let (a, b) = self.streets.ends[to.seg as usize];
        to.node.is_none().then(|| if self.streets.base[last as usize] == a { b } else { a })
    }

    /// The nodes (without copies) last driven from and towards.
    fn last_stretch(&self, leg: &Leg) -> Option<(u32, u32)> {
        let st = &self.streets;
        let Some(&last) = leg.nodes.last() else {
            let (_, _, to_b) = self.direct(&leg.from, &leg.to)?;
            return Some(self.dir(leg.from.seg, to_b));
        };
        if let Some(ahead) = self.beyond(&leg.to, last) {
            return Some((st.base[last as usize], ahead));
        }
        let stretch = leg.nodes.windows(2).rev().find_map(|w| st.between(w[0], w[1]));
        if let Some((seg, forward)) = stretch {
            return Some(self.dir(seg, forward));
        }
        // Only the rest of the road it started on.
        let (a, b) = st.ends[leg.from.seg as usize];
        leg.from.node.is_none().then(|| if st.base[last as usize] == b { (a, b) } else { (b, a) })
    }

    /// Which way the vehicle faces after a leg.
    fn heading(&self, ch: &ContractionHierarchy, leg: &Leg) -> Option<Heading> {
        let st = &self.streets;
        let (u, v) = self.last_stretch(leg)?;
        if leg.to.node.is_none() {
            // Mid-road: on towards the end ahead. When that isn't allowed the
            // stop's rules are to blame, so turn.
            let from = self.leave(ch, &leg.to, self.dir(leg.to.seg, true).0 == u)?;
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

    /// What turning round at `at`, having come from `prev`, costs. Nothing for
    /// a parked vehicle; copies (see `turns`) have it in their edges already.
    fn turn_cost(&self, prev: u32, at: u32, parked: bool) -> f32 {
        let base = |v: u32| self.streets.base[v as usize];
        // In front of a barrier the only way on is back, for the time of the
        // road and of turning.
        let met = if parked && base(at) == at {
            self.net.head_of(base(prev), at, &self.streets.base).map_or(at, |h| h.0)
        } else {
            at
        };
        let mut on = self.net.out(met).filter(|e| e.2 != 0.0);
        let barrier = base(met) != met
            && on.next().is_some_and(|(to, secs, _)| {
                base(to) == base(prev)
                    && on.next().is_none()
                    && self.streets.between(met, to).is_some_and(|(s, f)| secs >= self.streets.travel(s, f) + crate::turns::U_TURN_S - 0.01)
            });
        if barrier {
            0.0
        } else if !self.streets.at(at).all(|(_, w, _)| w == base(prev)) {
            f32::INFINITY
        } else if parked || base(at) != at {
            0.0
        } else {
            crate::turns::U_TURN_S
        }
    }

    /// Fastest way on from a stop without turning round there, or right before
    /// the next one, other than at a dead end.
    ///
    /// Only the first and last few streets are special, so the search starts
    /// from *states* there — a node, and where the vehicle came from or goes
    /// next. While the fastest way turns round at a state, that one is replaced
    /// by the ways on from it that don't.
    fn onward(
        &self,
        ch: &ContractionHierarchy,
        heading: Heading,
        from: &Snap,
        to: &Snap,
        targets: &[Seed],
        scratch: &mut PathScratch,
    ) -> Option<Leg> {
        const MOST_ROUNDS: usize = 200;
        let start = self.inv_perm[heading.from.node as usize];
        let mut near = [Fringe::default(), Fringe::default()];
        let mut met: Option<(f32, f32, usize, usize)> = None;
        for t in targets {
            let at = self.inv_perm[t.node as usize];
            let beyond = self.beyond(to, at).unwrap_or(NONE);
            near[1].add(State { at, other: beyond, secs: t.dur, metres: t.dist, parent: NONE, open: true });
        }
        let parked = from.node.is_some();
        let first =
            State { at: start, other: heading.prev, secs: heading.from.dur, metres: heading.from.dist, parent: NONE, open: true };
        self.add(&mut near, 0, first, parked, &mut met);
        let (mut srcs, mut dsts) = (Vec::new(), Vec::new());
        for _ in 0..MOST_ROUNDS {
            near[0].seeds(ch, &mut srcs);
            near[1].seeds(ch, &mut dsts);
            let m = scratch.meet(ch, &srcs, &dsts);
            if let Some((secs, metres, f, b)) = met {
                if m.is_none_or(|m| secs <= m.dur) {
                    let mut nodes = near[0].nodes(f);
                    let end = near[1].nodes(b);
                    nodes.reverse();
                    nodes.extend(end.iter().skip(1).copied());
                    return Some(Leg { secs, metres, from: *from, to: *to, nodes });
                }
            }
            let m = m?;
            let node = |v: u32| self.inv_perm[v as usize];
            let [(first, second), (last, before)] = scratch.ends(ch, m);
            let (first, last) = (node(first), node(last));
            let f = near[0].cheapest(first)?;
            // At a node there is nothing to arrive at but the node.
            let b = if to.node.is_some() { 0 } else { near[1].cheapest(last)? };
            let base = |v: u32| self.streets.base[v as usize];
            let (sf, sb) = (near[0].states[f], near[1].states[b]);
            let after = second.map_or(sb.other, node);
            let turns = |prev: u32, at: u32, next: u32, parked: bool| {
                prev != NONE && next != NONE && base(prev) == base(next) && self.turn_cost(prev, at, parked) > 0.0
            };
            if turns(sf.other, sf.at, after, parked && sf.parent == NONE) {
                self.expand(&mut near, 0, f, parked, &mut met);
            } else if before.is_some_and(|v| turns(node(v), sb.at, sb.other, false)) {
                self.expand(&mut near, 1, b, parked, &mut met);
            } else {
                let mut nodes = near[0].nodes(f);
                nodes.reverse();
                nodes.pop();
                nodes.append(&mut self.graph_nodes(&scratch.unpack(ch, m)));
                if to.node.is_none() {
                    nodes.extend(near[1].nodes(b).iter().skip(1));
                }
                return Some(Leg { secs: m.dur, metres: m.dist, from: *from, to: *to, nodes });
            }
        }
        None
    }

    /// Add a state on one side, and see whether that completes a way to one on
    /// the other: once the two have grown past each other no search finds it.
    fn add(
        &self,
        near: &mut [Fringe; 2],
        side: usize,
        s: State,
        parked: bool,
        met: &mut Option<(f32, f32, usize, usize)>,
    ) -> Option<usize> {
        let base = |v: u32| self.streets.base[v as usize];
        let k = near[side].add(s)?;
        let sink = self.streets.sink[base(s.at) as usize];
        let opposite = &near[1 - side];
        for at in [s.at, sink] {
            for &o in opposite.by_node.get(&at).into_iter().flatten() {
                let t = opposite.states[o];
                // A sink is where routes to the node itself end.
                if at != s.at && t.other != NONE {
                    continue;
                }
                let (f, b) = if side == 0 { (s, t) } else { (t, s) };
                let turn = if b.other != NONE && base(f.other) == base(b.other) {
                    self.turn_cost(f.other, f.at, parked && f.parent == NONE)
                } else {
                    0.0
                };
                let secs = f.secs + turn + b.secs;
                if secs.is_finite() && met.is_none_or(|m| secs < m.0) {
                    let (f, b) = if side == 0 { (k, o) } else { (o, k) };
                    *met = Some((secs, s.metres + t.metres, f, b));
                }
            }
            if sink == s.at {
                break;
            }
        }
        Some(k)
    }

    /// Replace a state by those a few crossings further.
    fn expand(
        &self,
        near: &mut [Fringe; 2],
        side: usize,
        k: usize,
        parked: bool,
        met: &mut Option<(f32, f32, usize, usize)>,
    ) {
        const CROSSINGS: u32 = 4;
        let base = |v: u32| self.streets.base[v as usize];
        let mut todo = vec![(k, CROSSINGS)];
        let mut ways: Vec<(u32, f32, f32)> = Vec::new();
        while let Some((k, left)) = todo.pop() {
            let s = near[side].states[k];
            near[side].states[k].open = false;
            ways.clear();
            let mut way = |next: u32, w: f32, d: f32, excluded: bool| {
                if d == 0.0 || excluded {
                    return;
                }
                let turn = match (base(next) == base(s.other), side) {
                    (false, _) => 0.0,
                    (true, 0) => self.turn_cost(s.other, s.at, parked && s.parent == NONE),
                    (true, _) => self.turn_cost(next, s.at, false),
                };
                if (w + turn).is_finite() {
                    ways.push((next, w + turn, d));
                }
            };
            if side == 0 {
                self.net.out(s.at).for_each(|(v, w, d)| way(v, w, d, self.is_excluded(s.at, v)));
            } else {
                let g = &self.net.reverse;
                for e in g.head[s.at as usize] as usize..g.head[s.at as usize + 1] as usize {
                    let u = g.edge_to[e];
                    let d = self.net.out(u).filter(|x| x.0 == s.at && x.1 == g.edge_w[e]).map(|x| x.2).next();
                    way(u, g.edge_w[e], d.unwrap_or(0.0), self.is_excluded(u, s.at));
                }
            }
            let left = if ways.len() > 1 { left - 1 } else { left };
            for &(at, w, d) in &ways {
                let next = State {
                    at,
                    other: s.at,
                    secs: s.secs + w,
                    metres: s.metres + d,
                    parent: k as u32,
                    open: left == 0,
                };
                if let Some(k) = self.add(near, side, next, parked, met) {
                    if left > 0 {
                        todo.push((k, left));
                    }
                }
            }
        }
    }

    /// The positions a leg passes, without its start: what [`pieces`] gives as
    /// `to`, for much less work.
    ///
    /// [`pieces`]: Self::pieces
    pub fn line(&self, leg: &Leg, out: &mut Vec<(i32, i32)>) {
        let st = &self.streets;
        let end = (leg.to.lat, leg.to.lon);
        let (Some(&first), Some(&last)) = (leg.nodes.first(), leg.nodes.last()) else {
            if leg.metres > 0.0 {
                out.push(end);
            }
            return;
        };
        let part = |s: &Snap, b_end: bool| if b_end { 1.0 - s.ratio } else { s.ratio };
        let away = leg.from.node.is_none() && part(&leg.from, st.ends[leg.from.seg as usize].1 == st.base[first as usize]) > 0.0;
        out.extend(leg.nodes[!away as usize..].iter().map(|&n| st.position(n)));
        if leg.to.node.is_none() && part(&leg.to, st.ends[leg.to.seg as usize].0 != st.base[last as usize]) > 0.0 {
            out.push(end);
        }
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

    /// Metres of the fastest way between places close to each other (row-major,
    /// infinite where there is none), as [`Table`] has them. Looking around the
    /// sources takes a few dozen nodes, against the hundreds of any trip up the
    /// hierarchy; those that don't find everything nearby are left to that.
    pub(crate) fn metres_nearby(&self, srcs: &[Snap], dsts: &[Snap]) -> Option<Vec<f32>> {
        /// Nodes to look at per source, and sources to give up on, at most.
        const NODES: usize = 250;
        const FAILURES: usize = 2;
        let ch = self.ch.as_ref()?;
        let mut targets: IdMap<u32, Vec<(usize, Seed)>> = IdMap::default();
        for (j, p) in dsts.iter().enumerate() {
            for t in self.arrivals(ch, p) {
                targets.entry(self.inv_perm[t.node as usize]).or_default().push((j, t));
            }
        }
        let mut out = vec![f32::INFINITY; srcs.len() * dsts.len()];
        let mut far: Vec<usize> = Vec::new();
        let mut labels: IdMap<u32, (f32, f32)> = IdMap::default();
        let mut heap: BinaryHeap<(Reverse<u64>, u32)> = BinaryHeap::new();
        // Order by time; the bits of a non-negative float sort like it.
        let key = |t: f32| Reverse(t.to_bits() as u64);
        for (i, p) in srcs.iter().enumerate() {
            if far.len() > FAILURES {
                far.push(i);
                continue;
            }
            labels.clear();
            heap.clear();
            let mut best: Vec<(f32, f32)> = dsts
                .iter()
                .map(|q| self.direct(p, q).map_or((f32::INFINITY, f32::INFINITY), |d| (d.0, d.1)))
                .collect();
            for s in self.departures(ch, p) {
                let v = self.inv_perm[s.node as usize];
                if labels.get(&v).is_none_or(|l| s.dur < l.0) {
                    labels.insert(v, (s.dur, s.dist));
                    heap.push((key(s.dur), v));
                }
            }
            let mut worst = best.iter().fold(0.0, |w: f32, b| w.max(b.0));
            let mut left = NODES;
            while let Some((Reverse(t), v)) = heap.pop() {
                let (secs, metres) = labels[&v];
                if t > secs.to_bits() as u64 {
                    continue;
                }
                if secs >= worst {
                    break;
                }
                if left == 0 {
                    far.push(i);
                    break;
                }
                left -= 1;
                if let Some(here) = targets.get(&v) {
                    for &(j, t) in here {
                        if secs + t.dur < best[j].0 {
                            best[j] = (secs + t.dur, metres + t.dist);
                        }
                    }
                    worst = best.iter().fold(0.0, |w: f32, b| w.max(b.0));
                }
                for (to, w, d) in self.net.out(v) {
                    let new = secs + w;
                    if new < worst && labels.get(&to).is_none_or(|l| new < l.0) && !self.is_excluded(v, to) {
                        labels.insert(to, (new, metres + d));
                        heap.push((key(new), to));
                    }
                }
            }
            for (cell, b) in out[i * dsts.len()..].iter_mut().zip(&best) {
                *cell = b.1;
            }
        }
        if !far.is_empty() {
            let from: Vec<Snap> = far.iter().map(|&i| srcs[i]).collect();
            let (_, metres) = self.table(&from, dsts)?.compute(true);
            for (row, &i) in metres.chunks(dsts.len()).zip(&far) {
                out[i * dsts.len()..][..dsts.len()].copy_from_slice(row);
            }
        }
        Some(out)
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

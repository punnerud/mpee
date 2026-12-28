//! The road graph with the shape points of its roads taken out: every stretch
//! between two junctions becomes one edge. Four out of five nodes of a road
//! map are such points, and a hierarchy has no use for them. Nor for the sinks
//! of [`turns`](crate::turns): what leads to one is where the way ends.

use crate::graph::CsrGraph;
use crate::search::NONE;
use crate::streets::Net;

pub struct Junctions {
    /// The nodes that remain, by their old ids.
    pub kept: Vec<u32>,
    /// Old id to new; `u32::MAX` for shape points and sinks.
    pub id: Vec<u32>,
    pub graph: CsrGraph,
    /// Metres per edge of `graph`.
    pub dist: Vec<f32>,
}

impl Junctions {
    /// `rev` is `g` transposed, `dist` the metres per edge of `g`.
    pub fn new(g: &CsrGraph, rev: &CsrGraph, dist: &[f32]) -> Junctions {
        let n = g.n;
        let mut sink = vec![false; n];
        (0..g.m()).filter(|&k| dist[k] == 0.0).for_each(|k| sink[g.edge_to[k] as usize] = true);
        let out = |v: u32| (g.head[v as usize] as usize..g.head[v as usize + 1] as usize).filter(|&k| dist[k] != 0.0);
        let into = |v: u32| rev.head[v as usize] as usize..rev.head[v as usize + 1] as usize;
        // A shape point only passes traffic on: from one neighbour to one
        // other, in one direction or both.
        let passes = |v: u32| {
            let i = into(v);
            let mut on = [NONE; 2];
            let mut roads = 0;
            for k in out(v) {
                if let Some(x) = on.get_mut(roads) {
                    *x = g.edge_to[k];
                }
                roads += 1;
            }
            if roads != i.len() || !(1..=2).contains(&roads) {
                return false;
            }
            let (a, b) = (&on[..roads], &rev.edge_to[i]);
            if a.iter().chain(b).any(|&x| x == v) {
                return false;
            }
            match (a, b) {
                (&[a], &[b]) => a != b,
                (&[a, c], &[b, d]) => a != c && (a, c) == (b, d) || a != c && (a, c) == (d, b),
                _ => false,
            }
        };
        let mut keep: Vec<bool> = (0..n as u32).map(|v| !sink[v as usize] && !passes(v)).collect();
        // A ring of road without any junction keeps one of its points.
        let mut met = vec![false; n];
        let follow = |u: u32, keep: &[bool], met: &mut [bool]| {
            for k in out(u) {
                let (mut prev, mut at) = (u, g.edge_to[k]);
                while !keep[at as usize] {
                    met[at as usize] = true;
                    let next = out(at).find(|&k| g.edge_to[k] != prev).expect("a way on");
                    (prev, at) = (at, g.edge_to[next]);
                }
            }
        };
        (0..n as u32).filter(|&u| keep[u as usize]).collect::<Vec<_>>().into_iter().for_each(|u| follow(u, &keep, &mut met));
        for v in 0..n {
            if !keep[v] && !met[v] && !sink[v] {
                keep[v] = true;
                follow(v as u32, &keep, &mut met);
            }
        }
        let mut id = vec![u32::MAX; n];
        let mut kept = Vec::new();
        for v in (0..n).filter(|&v| keep[v]) {
            id[v] = kept.len() as u32;
            kept.push(v as u32);
        }
        let (mut head, mut to, mut w, mut d) = (vec![0u32], vec![], vec![], vec![]);
        for &u in &kept {
            for k in out(u) {
                let (mut prev, mut at) = (u, g.edge_to[k]);
                let (mut secs, mut metres) = (g.edge_w[k] as f64, dist[k] as f64);
                while id[at as usize] == u32::MAX {
                    let next = out(at).find(|&k| g.edge_to[k] != prev).expect("a way on");
                    secs += g.edge_w[next] as f64;
                    metres += dist[next] as f64;
                    (prev, at) = (at, g.edge_to[next]);
                }
                if at != u {
                    to.push(id[at as usize]);
                    w.push(secs as f32);
                    d.push(metres as f32);
                }
            }
            head.push(to.len() as u32);
        }
        let graph = CsrGraph { n: kept.len(), head: head.into(), edge_to: to.into(), edge_w: w.into() };
        Junctions { kept, id, graph, dist: d }
    }
}

/// An order of the nodes in which places near each other have ids near each
/// other, and the points along a stretch of road follow one another right
/// after a junction at its end: old id to new.
pub fn order(g: &CsrGraph, rev: &CsrGraph, dist: &[f32], coords: &[(f32, f32)]) -> Vec<u32> {
    let j = Junctions::new(g, rev, dist);
    let is_junction = |v: u32| j.id[v as usize] != u32::MAX;
    let spread = |deg: f32, span: f32| {
        let mut x = ((deg / span + 0.5).clamp(0.0, 1.0) as f64 * u32::MAX as f64) as u64;
        for (s, m) in [
            (16, 0x0000_FFFF_0000_FFFFu64),
            (8, 0x00FF_00FF_00FF_00FF),
            (4, 0x0F0F_0F0F_0F0F_0F0F),
            (2, 0x3333_3333_3333_3333),
            (1, 0x5555_5555_5555_5555),
        ] {
            x = (x | x << s) & m;
        }
        x
    };
    let mut kept: Vec<(u64, u32)> = j
        .kept
        .iter()
        .map(|&v| {
            let (lat, lon) = coords[v as usize];
            (spread(lat, 180.0) << 1 | spread(lon, 360.0), v)
        })
        .collect();
    kept.sort_unstable();
    let mut new = vec![u32::MAX; g.n];
    let mut next = 0u32;
    let mut give = |v: u32, new: &mut [u32]| {
        let sink = (g.head[v as usize] as usize..g.head[v as usize + 1] as usize).find(|&k| dist[k] == 0.0);
        for v in std::iter::once(v).chain(sink.map(|k| g.edge_to[k])) {
            if new[v as usize] == NONE {
                new[v as usize] = next;
                next += 1;
            }
        }
    };
    let out = |v: u32| (g.head[v as usize] as usize..g.head[v as usize + 1] as usize).filter(|&k| dist[k] != 0.0);
    for i in 0..kept.len() {
        let u = kept[i].1;
        give(u, &mut new);
        for k in out(u) {
            let (mut prev, mut at) = (u, g.edge_to[k]);
            while !is_junction(at) && new[at as usize] == u32::MAX {
                give(at, &mut new);
                let on = out(at).find(|&k| g.edge_to[k] != prev).expect("a way on");
                (prev, at) = (at, g.edge_to[on]);
            }
        }
    }
    new
}

/// From a shape point along its road to the junction at one end.
#[derive(Clone, Debug, PartialEq)]
pub struct Way {
    /// The junction, and the cost of getting there (or from there to the point).
    pub end: u32,
    pub secs: f32,
    pub metres: f32,
    /// The shape points in between, in order from the point, with their costs.
    /// Another place on the same stretch is among them: such a pair meets no
    /// junction, so no search in the hierarchy finds the way between them.
    pub passed: Vec<(u32, f32, f32)>,
}

/// The ways from `v` (or to it, unless `forward`) along its road: one per
/// direction that may be driven. A junction is its own way. `open` tells
/// whether the road from one node to the next is in the hierarchy.
pub fn ways(net: &Net, is_junction: impl Fn(u32) -> bool, open: impl Fn(u32, u32) -> bool, v: u32, forward: bool) -> Vec<Way> {
    if is_junction(v) {
        return vec![Way { end: v, secs: 0.0, metres: 0.0, passed: Vec::new() }];
    }
    roads(net, is_junction, open, v, forward)
}

/// Steps along the road from `at`, or back along it: `(node, seconds, metres)`.
fn steps<'a>(net: &'a Net, open: &'a impl Fn(u32, u32) -> bool, at: u32, forward: bool) -> impl Iterator<Item = (u32, f32, f32)> + 'a {
    let g = if forward { &net.graph } else { &net.reverse };
    (g.head[at as usize] as usize..g.head[at as usize + 1] as usize).filter_map(move |k| {
        let (to, secs) = (g.edge_to[k], g.edge_w[k]);
        // No way leads on through a sink.
        let ok = secs.is_finite() && !(forward && net.dist[k] == 0.0) && if forward { open(at, to) } else { open(to, at) };
        ok.then(|| {
            let metres = if forward {
                net.dist[k]
            } else {
                net.out(to).find(|e| e.0 == at && e.1 == secs).map_or(0.0, |e| e.2)
            };
            (to, secs, metres)
        })
    })
}

/// From `v` over the step `first` to the next junction; `pass` is told of the
/// shape points on the way. Gives `(junction, seconds, metres)`.
fn follow(
    net: &Net,
    is_junction: &impl Fn(u32) -> bool,
    open: &impl Fn(u32, u32) -> bool,
    v: u32,
    first: (u32, f32, f32),
    forward: bool,
    mut pass: impl FnMut(u32, f32, f32),
) -> Option<(u32, f32, f32)> {
    let (mut prev, mut at, mut secs, mut metres) = (v, first.0, first.1 as f64, first.2 as f64);
    while !is_junction(at) {
        pass(at, secs as f32, metres as f32);
        let (next, w, d) = steps(net, open, at, forward).find(|e| e.0 != prev)?;
        secs += w as f64;
        metres += d as f64;
        (prev, at) = (at, next);
    }
    Some((at, secs as f32, metres as f32))
}

fn roads(net: &Net, is_junction: impl Fn(u32) -> bool, open: impl Fn(u32, u32) -> bool, v: u32, forward: bool) -> Vec<Way> {
    steps(net, &open, v, forward)
        .filter_map(|first| {
            let mut passed = Vec::new();
            let (end, secs, metres) =
                follow(net, &is_junction, &open, v, first, forward, |n, s, m| passed.push((n, s, m)))?;
            Some(Way { end, secs, metres, passed })
        })
        .collect()
}

/// Add the shape points of the fastest road from junction `u` to the next
/// junction `v`; `before` is the node the path came to `u` from.
pub fn draw(
    net: &Net,
    is_junction: impl Fn(u32) -> bool,
    open: impl Fn(u32, u32) -> bool,
    before: Option<u32>,
    u: u32,
    v: u32,
    out: &mut Vec<u32>,
) {
    let (from, mut best) = (out.len(), f32::INFINITY);
    // Paths hardly ever go back where they came from; look there last.
    for back in [false, true] {
        for first in steps(net, &open, u, true).filter(|e| (Some(e.0) == before) == back) {
            let start = out.len();
            match follow(net, &is_junction, &open, u, first, true, |n, _, _| out.push(n)) {
                Some((end, secs, _)) if end == v && secs < best => {
                    best = secs;
                    out.drain(from..start);
                }
                _ => out.truncate(start),
            }
        }
        if best.is_finite() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bidir, ch, dijeng::INF, mmm, search::Seed};

    /// Junctions in a grid with 0–4 shape points along every road, some roads
    /// one-way, a loop back to where it began, two parallel roads, dead ends,
    /// and two rings of their own without a junction.
    fn country() -> Net {
        let mut x = 88172645463325252u64;
        let mut draw = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        const SIDE: u32 = 6;
        let mut n = SIDE * SIDE;
        let mut edges = Vec::new();
        let mut road = |a: u32, b: u32, points: u32, oneway: bool, n: &mut u32| {
            let mut at = a;
            for i in 0..=points {
                let to = if i == points { b } else { *n };
                *n += (i < points) as u32;
                let (secs, metres) = ((1 + draw(50)) as f32, (1 + draw(900)) as f32);
                edges.push((at, to, secs, metres));
                if !oneway {
                    edges.push((to, at, secs + draw(3) as f32, metres));
                }
                at = to;
            }
        };
        for v in 0..SIDE * SIDE {
            if v % SIDE + 1 < SIDE {
                road(v, v + 1, v % 5, v % 7 == 3, &mut n);
            }
            if v + SIDE < SIDE * SIDE {
                road(v, v + SIDE, (v + 2) % 5, v % 11 == 5, &mut n);
            }
        }
        road(0, 0, 3, false, &mut n);
        road(8, 8, 4, true, &mut n);
        road(14, 15, 2, false, &mut n);
        let end = n;
        n += 1;
        road(20, end, 3, false, &mut n);
        for oneway in [false, true] {
            let start = n;
            n += 1;
            road(start, start, 4, oneway, &mut n);
        }
        let (graph, dist) = CsrGraph::from_edges_with_dist(n as usize, &edges);
        let (reverse, _) = bidir::transpose_with_dist(&graph, &dist);
        Net { graph, reverse, dist: dist.into() }
    }

    #[test]
    fn stretches_are_numbered_in_a_row() {
        let net = country();
        let n = net.graph.n;
        let coords: Vec<(f32, f32)> = (0..n).map(|v| ((v * 37 % 50) as f32, (v * 11 % 90) as f32)).collect();
        let new = order(&net.graph, &net.reverse, &net.dist, &coords);
        let mut all = new.clone();
        all.sort_unstable();
        assert!(all.iter().copied().eq(0..n as u32));
        let j = Junctions::new(&net.graph, &net.reverse, &net.dist);
        let is_junction = |v: u32| j.id[v as usize] != u32::MAX;
        for v in (0..n as u32).filter(|&v| !is_junction(v)) {
            for w in ways(&net, is_junction, |_, _| true, v, true) {
                let ids: Vec<u32> = std::iter::once(v).chain(w.passed.iter().map(|p| p.0)).map(|v| new[v as usize]).collect();
                assert!(ids.windows(2).all(|w| w[0].abs_diff(w[1]) == 1), "{ids:?}");
            }
        }
    }

    #[test]
    fn a_hierarchy_of_junctions_answers_for_every_point() {
        let net = country();
        let n = net.graph.n;
        let j = Junctions::new(&net.graph, &net.reverse, &net.dist);
        assert!(j.kept.len() < n / 2, "{} of {n} kept", j.kept.len());
        let table = |h: &ch::ContractionHierarchy, s: &mmm::Ends, t: &mmm::Ends| {
            let (mut secs, mut metres) = (vec![0f32; n * n], vec![0f32; n * n]);
            mmm::Plan::new(h, s, t).fill(0, &mut secs, &mut metres);
            secs
        };
        let whole = ch::build_with_dist(&net.graph, &net.dist);
        let all = mmm::Ends::nodes(&whole.perm);
        let truth = table(&whole, &all, &all);

        let h = ch::build_with_dist(&j.graph, &j.dist);
        let lift = |v: u32, forward| ways(&net, |v| j.id[v as usize] != u32::MAX, |_, _| true, v, forward);
        let ends = |forward| {
            let mut e = mmm::Ends::new();
            for v in 0..n as u32 {
                e.push(lift(v, forward).iter().map(|w| Seed { node: h.perm[j.id[w.end as usize] as usize], dur: w.secs, dist: w.metres }));
            }
            e
        };
        let mut got = table(&h, &ends(true), &ends(false));
        for v in 0..n as u32 {
            got[v as usize * (n + 1)] = 0.0;
            for (to, secs, _) in lift(v, true).into_iter().flat_map(|w| w.passed) {
                let cell = &mut got[v as usize * n + to as usize];
                *cell = cell.min(secs);
            }
        }
        // Whole seconds, so sums are exact.
        assert_eq!(truth, got);
        assert!(truth.iter().any(|&s| s == INF) && truth.iter().filter(|s| s.is_finite()).count() > n * n / 2);
    }
}

//! The road graph with the shape points of its roads taken out: every stretch
//! between two junctions becomes one edge. Four out of five nodes of a road
//! map are such points, and a hierarchy has no use for them.

use crate::graph::CsrGraph;
use crate::streets::Net;

pub struct Junctions {
    /// The nodes that remain, by their old ids.
    pub kept: Vec<u32>,
    /// Old id to new; `u32::MAX` for shape points.
    pub id: Vec<u32>,
    pub graph: CsrGraph,
    /// Metres per edge of `graph`.
    pub dist: Vec<f32>,
}

impl Junctions {
    /// `rev` is `g` transposed, `dist` the metres per edge of `g`.
    pub fn new(g: &CsrGraph, rev: &CsrGraph, dist: &[f32]) -> Junctions {
        let n = g.n;
        let out = |v: u32| g.head[v as usize] as usize..g.head[v as usize + 1] as usize;
        let into = |v: u32| rev.head[v as usize] as usize..rev.head[v as usize + 1] as usize;
        // A shape point only passes traffic on: from one neighbour to one
        // other, in one direction or both. Edges without length lead to the
        // sinks of `turns`.
        let passes = |v: u32| {
            let (o, i) = (out(v), into(v));
            if o.len() != i.len() || !(1..=2).contains(&o.len()) || o.clone().any(|k| dist[k] == 0.0) {
                return false;
            }
            let (a, b) = (&g.edge_to[o], &rev.edge_to[i]);
            if a.iter().chain(b).any(|&x| x == v) {
                return false;
            }
            match (a, b) {
                (&[a], &[b]) => a != b,
                (&[a, c], &[b, d]) => a != c && (a, c) == (b, d) || a != c && (a, c) == (d, b),
                _ => false,
            }
        };
        let mut keep: Vec<bool> = (0..n as u32).map(|v| !passes(v)).collect();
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
            if !keep[v] && !met[v] {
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
    let steps = |at: u32| -> Vec<(u32, f32, f32)> {
        if forward {
            net.out(at).filter(|e| e.1.is_finite() && open(at, e.0)).collect()
        } else {
            let g = &net.reverse;
            (g.head[at as usize] as usize..g.head[at as usize + 1] as usize)
                .map(|k| (g.edge_to[k], g.edge_w[k]))
                .filter(|&(u, w)| w.is_finite() && open(u, at))
                .map(|(u, w)| (u, w, net.out(u).find(|e| e.0 == at && e.1 == w).map_or(0.0, |e| e.2)))
                .collect()
        }
    };
    steps(v)
        .into_iter()
        .filter_map(|(first, secs, metres)| {
            let (mut prev, mut at, mut secs, mut metres) = (v, first, secs as f64, metres as f64);
            let mut passed = Vec::new();
            while !is_junction(at) {
                passed.push((at, secs as f32, metres as f32));
                let (next, w, d) = steps(at).into_iter().find(|e| e.0 != prev)?;
                secs += w as f64;
                metres += d as f64;
                (prev, at) = (at, next);
            }
            Some(Way { end: at, secs: secs as f32, metres: metres as f32, passed })
        })
        .collect()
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

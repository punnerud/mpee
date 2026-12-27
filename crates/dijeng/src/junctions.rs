//! The road graph with the shape points of its roads taken out: every stretch
//! between two junctions becomes one edge. Four out of five nodes of a road
//! map are such points, and a hierarchy has no use for them.

use crate::graph::CsrGraph;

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
        let mut id = vec![u32::MAX; n];
        let mut kept = Vec::new();
        for v in 0..n as u32 {
            if !passes(v) {
                id[v as usize] = kept.len() as u32;
                kept.push(v);
            }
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

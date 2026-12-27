//! The N×N engine: travel times and distances between many places.
//!
//! One implementation serves everything that needs a matrix — `table`, `trip`,
//! map matching, and the matrices the VRP solver runs on, in one piece or
//! streamed in rows.
//!
//! Method (RPHAST, Delling et al. 2011): the part of the hierarchy from which
//! the destinations can be reached going down is copied out once, in
//! importance order. Then [`LANES`] sources at a time are swept up through the
//! few thousand nodes above them and down through that subgraph, all lanes
//! together with SIMD and without a priority queue. Compared with the classic bucket
//! method the cost per matrix cell is several times lower on large matrices,
//! and complete rows come out one batch at a time, so memory is the subgraph
//! plus a few rows per thread — never the matrix.

use crate::ch::ContractionHierarchy;
use crate::dijeng::INF;
use crate::search::{Seed, Side, NONE};
#[cfg(feature = "native")]
use rayon::prelude::*;

/// Sources handled per sweep.
pub const LANES: usize = 16;
type Lanes = [f32; LANES];

/// The seeds of each place, stored back to back.
#[derive(Default, Clone)]
pub struct Ends {
    head: Vec<u32>,
    seeds: Vec<Seed>,
    /// Sort key that puts nearby places together, so that lanes share most of
    /// their sweep. Optional; results don't depend on it.
    near: Vec<u64>,
}

impl Ends {
    pub fn new() -> Ends {
        Ends { head: vec![0], ..Default::default() }
    }
    /// Places that are nodes of the hierarchy (internal ids).
    pub fn nodes(nodes: &[u32]) -> Ends {
        Ends { head: (0..=nodes.len() as u32).collect(), seeds: nodes.iter().map(|&v| Seed::at(v)).collect(), near: Vec::new() }
    }
    pub fn push(&mut self, seeds: impl IntoIterator<Item = Seed>) {
        self.seeds.extend(seeds);
        self.head.push(self.seeds.len() as u32);
    }
    /// Add a place with its position, which speeds up large matrices.
    pub fn push_at(&mut self, lat: f64, lon: f64, seeds: impl IntoIterator<Item = Seed>) {
        self.push(seeds);
        let spread = |deg: f64| {
            let mut x = ((deg + 180.0) / 360.0 * u32::MAX as f64) as u64;
            for (s, m) in [
                (16, 0x0000_FFFF_0000_FFFF),
                (8, 0x00FF_00FF_00FF_00FF),
                (4, 0x0F0F_0F0F_0F0F_0F0F),
                (2, 0x3333_3333_3333_3333),
                (1, 0x5555_5555_5555_5555u64),
            ] {
                x = (x | x << s) & m;
            }
            x
        };
        self.near.push(spread(lat) << 1 | spread(lon));
    }
    /// Indices `from..to`, neighbours next to each other.
    fn order(&self, from: usize, to: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (from as u32..to as u32).collect();
        if self.near.len() == self.len() {
            v.sort_unstable_by_key(|&i| self.near[i as usize]);
        }
        v
    }
    pub fn len(&self) -> usize {
        self.head.len() - 1
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, i: usize) -> &[Seed] {
        &self.seeds[self.head[i] as usize..self.head[i + 1] as usize]
    }
}

/// The part of the hierarchy above a set of places, copied out compactly.
struct Cone {
    /// Hierarchy nodes in it, most important first. Position = local id.
    nodes: Vec<u32>,
    head: Vec<u32>,
    /// Upward edges: `(local id of the higher end, seconds, metres)`.
    edges: Vec<(u32, f32, f32)>,
    /// The places, with `node` as local id.
    ends: Ends,
}

impl Cone {
    fn new(side: Side, ends: &Ends) -> Cone {
        let mut seen = Bits::new(side.up.n);
        let mut nodes: Vec<u32> = Vec::new();
        for s in &ends.seeds {
            if seen.insert(s.node) {
                nodes.push(s.node);
            }
        }
        let mut i = 0;
        while i < nodes.len() {
            for k in side.edges(nodes[i]) {
                let v = side.up.edge_to[k];
                if seen.insert(v) {
                    nodes.push(v);
                }
            }
            i += 1;
        }
        // Hierarchies are stored in rank order, so sorting by id puts the
        // higher end of every edge before the lower one.
        nodes.sort_unstable();
        let rank = seen.ranks();
        let mut head = Vec::with_capacity(nodes.len() + 1);
        let mut edges = Vec::with_capacity(nodes.len() * 4);
        head.push(0);
        for &u in &nodes {
            for k in side.edges(u) {
                let m = side.dist.get(k).copied().unwrap_or(0.0);
                edges.push((seen.index(&rank, side.up.edge_to[k]), side.up.edge_w[k], m));
            }
            head.push(edges.len() as u32);
        }
        let mut ends = ends.clone();
        for s in &mut ends.seeds {
            s.node = seen.index(&rank, s.node);
        }
        Cone { nodes, head, edges, ends }
    }

    #[inline]
    fn above(&self, u: usize) -> &[(u32, f32, f32)] {
        &self.edges[self.head[u] as usize..self.head[u + 1] as usize]
    }

    fn bytes(&self) -> usize {
        self.nodes.len() * 8 + self.edges.len() * 12 + self.ends.seeds.len() * 12
    }
}

/// A matrix that is ready to be computed, all at once or a few rows at a time.
pub struct Plan {
    src: Cone,
    dst: Cone,
    /// Local id in `src` → the same node in `dst`, or `NONE`.
    link: Vec<u32>,
}

impl Plan {
    pub fn new(ch: &ContractionHierarchy, srcs: &Ends, dsts: &Ends) -> Plan {
        Plan::on(Side::forward(ch), Side::backward(ch), srcs, dsts)
    }

    fn on(up: Side, down: Side, srcs: &Ends, dsts: &Ends) -> Plan {
        let (src, dst) = (Cone::new(up, srcs), Cone::new(down, dsts));
        let mut at = 0;
        let link = src
            .nodes
            .iter()
            .map(|&v| {
                while at < dst.nodes.len() && dst.nodes[at] < v {
                    at += 1;
                }
                if dst.nodes.get(at) == Some(&v) { at as u32 } else { NONE }
            })
            .collect();
        Plan { src, dst, link }
    }

    /// Bytes shared by all threads, and needed per thread on top of that.
    /// Independent of how many rows the matrix has beyond the first few.
    pub fn memory(&self) -> (usize, usize) {
        let lanes = 2 * size_of::<Lanes>();
        (
            self.src.bytes() + self.dst.bytes() + self.link.len() * 4,
            (self.src.nodes.len() + self.dst.nodes.len()) * lanes,
        )
    }

    /// Compute rows from `first` on, as many as fit in `dur` (`dist` must be
    /// as long, or empty to skip distances).
    pub fn fill(&self, first: usize, dur: &mut [f32], dist: &mut [f32]) {
        let nt = self.dst.ends.len();
        let order = self.src.ends.order(first, first + dur.len() / nt);
        let mut durs = in_order(dur, nt, first, &order);
        let mut dists = in_order(dist, nt, first, &order);
        let mut dists = dists.chunks_mut(LANES);
        let jobs: Vec<_> = order
            .chunks(LANES)
            .zip(durs.chunks_mut(LANES))
            .map(|(which, d)| (which, d, dists.next().unwrap_or_default()))
            .collect();
        // Small ones are done before other threads have woken up.
        #[cfg(feature = "native")]
        if jobs.len() > 1 && jobs.len() * self.dst.nodes.len() > 20_000 {
            jobs.into_par_iter()
                .for_each_init(Worker::default, |w, (which, d, m)| rows(self, which, w, d, m));
            return;
        }
        let mut w = Worker::default();
        for (which, d, m) in jobs {
            rows(self, which, &mut w, d, m);
        }
    }
}

/// Bit set with rank queries: maps hierarchy nodes to local ids in n/8 bytes.
struct Bits(Vec<u64>);

impl Bits {
    fn new(n: usize) -> Bits {
        Bits(vec![0; n / 64 + 1])
    }
    #[inline]
    fn insert(&mut self, v: u32) -> bool {
        let (w, b) = (&mut self.0[v as usize / 64], 1u64 << (v % 64));
        let new = *w & b == 0;
        *w |= b;
        new
    }
    fn ranks(&self) -> Vec<u32> {
        let mut sum = 0;
        self.0
            .iter()
            .map(|w| {
                let r = sum;
                sum += w.count_ones();
                r
            })
            .collect()
    }
    #[inline]
    fn index(&self, ranks: &[u32], v: u32) -> u32 {
        let w = v as usize / 64;
        ranks[w] + (self.0[w] & ((1u64 << (v % 64)) - 1)).count_ones()
    }
}

/// Per-thread working memory.
#[derive(Default)]
struct Worker {
    /// Labels in the source cone; `FRESH` except while in use.
    up: Vec<[Lanes; 2]>,
    /// Source-cone nodes that have a label, as a bit set.
    marked: Vec<u64>,
    down: Vec<[Lanes; 2]>,
}

const FRESH: [Lanes; 2] = [[INF; LANES], [0.0; LANES]];

/// Matrix rows for the sources `which` (at most [`LANES`]). Without `dist`
/// only times are computed.
fn rows(plan: &Plan, which: &[u32], w: &mut Worker, dur: &mut [&mut [f32]], dist: &mut [&mut [f32]]) {
    let Plan { src, dst, link } = plan;
    w.up.resize(src.nodes.len(), FRESH);
    w.marked.resize(src.nodes.len() / 64 + 1, 0);
    w.down.clear();
    w.down.resize(dst.nodes.len(), FRESH);
    // Up, least important first, touching only what these sources reach.
    let mut first = 0;
    for (lane, &p) in which.iter().enumerate() {
        for s in src.ends.get(p as usize) {
            let v = s.node as usize;
            let [d, m] = &mut w.up[v];
            if s.dur < d[lane] {
                (d[lane], m[lane]) = (s.dur, s.dist);
            }
            w.marked[v / 64] |= 1 << (v % 64);
            first = first.max(v / 64);
        }
    }
    for word in (0..=first).rev() {
        while w.marked[word] != 0 {
            let bit = 63 - w.marked[word].leading_zeros() as usize;
            w.marked[word] ^= 1 << bit;
            let u = word * 64 + bit;
            let from = std::mem::replace(&mut w.up[u], FRESH);
            for &(v, t, m) in src.above(u) {
                w.marked[v as usize / 64] |= 1 << (v % 64);
                relax(&mut w.up[v as usize], &from, t, m);
            }
            if link[u] != NONE {
                w.down[link[u] as usize] = from;
            }
        }
    }
    // … and down through the destinations' cone.
    if dist.is_empty() {
        for u in 0..dst.nodes.len() {
            let (done, rest) = w.down.split_at_mut(u);
            let ud = &mut rest[0][0];
            for &(v, t, _) in dst.above(u) {
                let vd = &done[v as usize][0];
                for l in 0..LANES {
                    ud[l] = ud[l].min(vd[l] + t);
                }
            }
        }
    } else {
        for u in 0..dst.nodes.len() {
            let (done, rest) = w.down.split_at_mut(u);
            for &(v, t, m) in dst.above(u) {
                relax(&mut rest[0], &done[v as usize], t, m);
            }
        }
    }
    for j in 0..dst.ends.len() {
        let mut best = [[INF; LANES], [INF; LANES]];
        for s in dst.ends.get(j) {
            relax(&mut best, &w.down[s.node as usize], s.dur, s.dist);
        }
        for (l, row) in dur.iter_mut().enumerate() {
            row[j] = best[0][l];
        }
        for (l, row) in dist.iter_mut().enumerate() {
            row[j] = best[1][l];
        }
    }
}

/// `to = min(to, from + (t, m))` by time, in every lane.
#[inline(always)]
fn relax(to: &mut [Lanes; 2], from: &[Lanes; 2], t: f32, m: f32) {
    let ([td, tm], [fd, fm]) = (to, from);
    for l in 0..LANES {
        let d = fd[l] + t;
        let better = d < td[l];
        tm[l] = if better { fm[l] + m } else { tm[l] };
        td[l] = if better { d } else { td[l] };
    }
}

/// The whole matrix, row-major. With `with_dist` false the second vector is
/// empty.
pub fn matrix(
    ch: &ContractionHierarchy,
    srcs: &Ends,
    dsts: &Ends,
    with_dist: bool,
) -> (Vec<f32>, Vec<f32>) {
    let (ns, nt) = (srcs.len(), dsts.len());
    let cells = ns * nt;
    if cells == 0 {
        return (Vec::new(), Vec::new());
    }
    // Lanes run over the sources; with few destinations it pays to turn the
    // problem round so that they are full.
    if ns > nt && nt < LANES {
        let (d, m) = run(Side::backward(ch), Side::forward(ch), dsts, srcs, with_dist);
        let flip = |v: Vec<f32>| -> Vec<f32> {
            if v.is_empty() {
                return v;
            }
            (0..cells).map(|c| v[(c % nt) * ns + c / nt]).collect()
        };
        return (flip(d), flip(m));
    }
    run(Side::forward(ch), Side::backward(ch), srcs, dsts, with_dist)
}

fn run(up: Side, down: Side, srcs: &Ends, dsts: &Ends, with_dist: bool) -> (Vec<f32>, Vec<f32>) {
    let cells = srcs.len() * dsts.len();
    let mut dur = vec![INF; cells];
    let mut dist = vec![INF; if with_dist { cells } else { 0 }];
    Plan::on(up, down, srcs, dsts).fill(0, &mut dur, &mut dist);
    (dur, dist)
}

/// The rows of `cells`, row `order[i] - first` at position `i`.
fn in_order<'a>(cells: &'a mut [f32], nt: usize, first: usize, order: &[u32]) -> Vec<&'a mut [f32]> {
    let mut rows: Vec<Option<&mut [f32]>> = cells.chunks_mut(nt).map(Some).collect();
    if rows.is_empty() {
        return Vec::new();
    }
    order.iter().map(|&i| rows[i as usize - first].take().unwrap()).collect()
}

/// Stream the matrix in blocks of at most `chunk` rows (rounded up to a
/// multiple of [`LANES`]): `on_chunk(from, to, durations, distances)`.
pub fn stream(plan: &Plan, chunk: usize, mut on_chunk: impl FnMut(usize, usize, &mut [f32], &mut [f32])) {
    let (ns, nt) = (plan.src.ends.len(), plan.dst.ends.len());
    if ns * nt == 0 {
        return;
    }
    let chunk = chunk.max(1).next_multiple_of(LANES).min(ns);
    let (mut dur, mut dist) = (vec![INF; chunk * nt], vec![INF; chunk * nt]);
    let mut from = 0;
    while from < ns {
        let to = (from + chunk).min(ns);
        let cells = (to - from) * nt;
        plan.fill(from, &mut dur[..cells], &mut dist[..cells]);
        on_chunk(from, to, &mut dur[..cells], &mut dist[..cells]);
        from = to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ch, graph::{CsrGraph, Rng}};

    #[test]
    fn agrees_with_point_to_point_queries() {
        let (n, mut rng) = (400u32, Rng(5));
        let mut edges = Vec::new();
        for v in 0..n {
            for _ in 0..3 {
                let w = 1.0 + rng.range(900) as f32 / 10.0;
                edges.push((v, (v + 1 + rng.range(30)) % n, w, w * 7.0));
            }
        }
        // Cut some nodes off to get unreachable pairs.
        edges.retain(|e| e.1 % 41 != 0);
        let (g, d) = CsrGraph::from_edges_with_dist(n as usize, &edges);
        let h = ch::build_with_dist(&g, &d);
        let mut ends = |k: usize, most: u32| {
            let mut e = Ends::new();
            for i in 0..k {
                let seeds: Vec<Seed> = (0..1 + rng.range(most))
                    .map(|_| Seed { node: rng.range(n), dur: rng.range(50) as f32, dist: rng.range(300) as f32 })
                    .collect();
                e.push_at(i as f64 % 7.0, i as f64 % 5.0, seeds);
            }
            e
        };
        for (ns, nt) in [(1, 1), (40, 3), (3, 40), (50, 33)] {
            let (s, t) = (ends(ns, 3), ends(nt, 3));
            let (dur, dist) = matrix(&h, &s, &t, true);
            assert_eq!(matrix(&h, &s, &t, false).0, dur);
            let mut streamed = Vec::new();
            stream(&Plan::new(&h, &s, &t), 16, |a, b, d, _| {
                assert_eq!(d.len(), (b - a) * nt);
                streamed.extend_from_slice(d);
            });
            let mut scratch = ch::PathScratch::default();
            for c in 0..ns * nt {
                let one = scratch.route(&h, s.get(c / nt), t.get(c % nt));
                let (a, b) = one.map_or((INF, INF), |m| (m.dur, m.dist));
                assert!(a == dur[c] || (a - dur[c]).abs() < 0.01, "{a} {}", dur[c]);
                assert!(b == dist[c] || (b - dist[c]).abs() < 0.1, "{b} {}", dist[c]);
                assert!(streamed[c] == dur[c] || (streamed[c] - dur[c]).abs() < 0.01);
            }
        }
    }
}

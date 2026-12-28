//! Contraction Hierarchies (CH) — Geisberger et al. 2008-stil.
//!
//! Two-phase approach:
//!
//!   * **Preprocessing**: assign each vertex a `rank` (lowest first). For
//!     each vertex being contracted, check every pair of (incoming, outgoing)
//!     neighbors and add a *shortcut* edge if there is no existing shorter
//!     "witness" path between them that avoids the contracted vertex.
//!
//!   * **Query**: bidirectional Dijeng on the augmented graph, but
//!     relax **only** edges that go upward in the hierarchy (from low rank to
//!     high). This limits the search dramatically — typically <1000 nodes each
//!     way on road networks.
//!
//! This is a CORRECT, not necessarily highly tuned implementation. We
//! prioritize mathematical correctness (verified against full Dijeng) before
//! any performance tuning.

use crate::buffer::Buffer;
use crate::dijeng::INF;
use crate::graph::CsrGraph;
use crate::mmm::{self, Ends};
#[cfg(feature = "native")]
use crate::paged::{ChLayout, PagedMmap, TouchBuf};
use crate::search::{Search, Seed, Side, NONE};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::time::Instant;

/// Default hops limit in witness search. Lower → faster preprocessing,
/// more shortcuts. Higher → slower, fewer shortcuts.
const WITNESS_HOPS_LIMIT: u32 = 5;

/// Stall-on-demand master switch (A/B: set DIJENG_NO_STALL=1 at process start,
/// or toggle programmatically with [`set_stall`] — used by `ch_verify` to
/// compare both modes in one process). A relaxed atomic load per query is
/// noise next to the stall scans themselves.
static STALL_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static STALL_ENV_APPLIED: std::sync::Once = std::sync::Once::new();

#[inline]
pub(crate) fn stall_enabled() -> bool {
    STALL_ENV_APPLIED.call_once(|| {
        if std::env::var("DIJENG_NO_STALL").is_ok() {
            STALL_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    STALL_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Override the stall-on-demand switch (returns the previous value).
pub fn set_stall(enabled: bool) -> bool {
    STALL_ENV_APPLIED.call_once(|| {});
    STALL_ON.swap(enabled, std::sync::atomic::Ordering::Relaxed)
}

/// The fully built Contraction Hierarchy.
pub struct ContractionHierarchy {
    /// Augmented forward graph (originals + shortcuts), with every vertex's
    /// out-edges sorted so "upward" (rank[v] > rank[u]) comes first.
    pub graph_fwd: CsrGraph,
    /// The transposed augmented graph.
    pub graph_bwd: CsrGraph,
    /// Number of *upward* edges per vertex in `graph_fwd`. The remaining
    /// edges of u (after `up_count_fwd[u]`) are "downward" and must never
    /// be relaxed in a forward search.
    pub up_count_fwd: Buffer<u32>,
    /// Likewise for backward.
    pub up_count_bwd: Buffer<u32>,
    /// `rank[v]` = position in the contraction order (0 = first, n-1 = last).
    /// In a rank-ordered (SSSPCH1B) layout, `rank[v] = n-1-v`.
    pub rank: Buffer<u32>,
    /// For every shortcut edge: the original vertex ID of the contracted
    /// midpoint (in the *internal* numbering — same as `edge_to`). `u32::MAX`
    /// for original (non-shortcut) edges. Co-allocated with `graph_fwd.edge_to`.
    pub via_fwd: Buffer<u32>,
    pub via_bwd: Buffer<u32>,
    /// Per-edge distance (metres). Length equals `graph_fwd.edge_to.len()`.
    /// For original edges this is the OSM haversine distance; for shortcut
    /// edges it's the sum of sub-shortcut distances. Empty when the input
    /// graph carried no distance channel.
    pub edge_dist_fwd: Buffer<f32>,
    pub edge_dist_bwd: Buffer<f32>,
    /// Maps a vertex ID from the *input* CSR graph to the internal
    /// rank-ordered ID used by `query`; `u32::MAX` for shape points left out
    /// of the hierarchy (see `junctions`). For SSSPCH1A caches and freshly
    /// built CHs that haven't been reordered, this is the identity.
    pub perm: Buffer<u32>,
    /// The way back: input graph id per internal id. Empty when not stored.
    pub back: Buffer<u32>,
}

/// Build CH from a (typically directed) CSR graph. Returns the augmented
/// hierarchy. `edge_dist` is an optional parallel-to-`g.edge_w` slice
/// carrying a second metric (e.g. distance in metres while `g.edge_w` is
/// duration in seconds). Pass `&[]` to omit; if non-empty it's threaded
/// through shortcuts so `ch::matrix` can return both metrics in one MMM.
pub fn build(g: &CsrGraph) -> ContractionHierarchy {
    build_with_dist(g, &[])
}

pub fn build_with_dist(g: &CsrGraph, edge_dist: &[f32]) -> ContractionHierarchy {
    build_ordered(g, edge_dist, None).0
}

/// How hard a node may be to contract and still belong to its region's part of
/// the hierarchy; harder ones go to the shared top.
const REGION_PRIORITY: i32 = 4;

/// The same for an area of [`REGIONS_IN_AREA`] neighbouring regions, in which
/// what the regions left is contracted before the top.
const AREA_PRIORITY: i32 = 32;
const REGIONS_IN_AREA: u32 = 8;

/// A hierarchy in which the inside of every region is contracted without
/// regard to the others, and what is left is a top shared by all: from a node
/// in a region, everything upwards is in that region, in its area if there are
/// several, or in the top. Returns the size of the top; its nodes come first
/// (ids `0..top`).
pub fn build_in_regions(g: &CsrGraph, edge_dist: &[f32], region: &[u32]) -> (ContractionHierarchy, usize) {
    build_in_regions_kept(g, edge_dist, region, None)
}

/// The same, with what the inside of the regions comes to kept in the file
/// `kept`, made if there is none. Next time only regions with other roads or
/// speeds are contracted again, and the top.
pub fn build_in_regions_kept(
    g: &CsrGraph,
    edge_dist: &[f32],
    region: &[u32],
    kept: Option<&std::path::Path>,
) -> (ContractionHierarchy, usize) {
    assert_eq!(region.len(), g.n);
    build_ordered(g, edge_dist, Some((region, kept)))
}

/// `(other end, seconds, metres, node a shortcut goes past)`; the last is
/// `NONE` for a road.
type Edge = (u32, f32, f32, u32);

/// Lists of edges, one after the other.
#[derive(Default)]
struct Fans {
    ends: Vec<usize>,
    edges: Vec<Edge>,
}

impl Fans {
    fn push(&mut self, edges: &[Edge], id: impl Fn(u32) -> u32) {
        self.edges.extend(edges.iter().map(|&(v, w, d, via)| (id(v), w, d, via)));
        self.ends.push(self.edges.len());
    }

    fn of(&self, i: usize) -> &[Edge] {
        &self.edges[i.checked_sub(1).map_or(0, |i| self.ends[i])..self.ends[i]]
    }
}

/// Contracted nodes in order, with their edges to those contracted later.
#[derive(Default)]
struct Shell {
    nodes: Vec<u32>,
    out: Fans,
    into: Fans,
    shortcuts: usize,
}

/// A graph being contracted. Its nodes are numbered from 0; `name` is what
/// they are called outside. Contracted nodes are taken out of all lists.
struct Work {
    name: Vec<u32>,
    fwd: Vec<Vec<Edge>>,
    bwd: Vec<Vec<Edge>>,
    /// Neighbours already contracted, per node.
    gone: Vec<u32>,
}

impl Work {
    fn new(name: Vec<u32>, gone: Vec<u32>, edges: impl Iterator<Item = (u32, Edge)>) -> Self {
        let n = name.len();
        let mut w = Work { name, fwd: vec![Vec::new(); n], bwd: vec![Vec::new(); n], gone };
        for (u, (v, secs, metres, via)) in edges.filter(|e| e.0 != e.1.0) {
            w.fwd[u as usize].push((v, secs, metres, via));
            w.bwd[v as usize].push((u, secs, metres, via));
        }
        w
    }

    fn priorities(&self) -> Vec<i32> {
        let n = self.name.len();
        if !use_edge_diff_order() {
            return (0..n as u32).map(|v| degree_priority(&self.fwd, &self.bwd, v)).collect();
        }
        let of = |ws: &mut WitnessState, v: usize| edge_diff_priority(&self.fwd, &self.bwd, &self.gone, v as u32, ws);
        // One small search per node over a graph that stands still. (Without
        // `native` there are no threads.)
        #[cfg(feature = "native")]
        {
            use rayon::prelude::*;
            (0..n).into_par_iter().map_init(|| WitnessState::new(n), of).collect()
        }
        #[cfg(not(feature = "native"))]
        {
            let mut ws = WitnessState::new(n);
            (0..n).map(|v| of(&mut ws, v)).collect()
        }
    }

    /// Contract everything, or what is not to `wait` and no harder than
    /// `limit`. If `alone`, use all processors and tell how it goes.
    fn contract(&mut self, wait: &[bool], limit: i32, alone: bool) -> Shell {
        let n = self.name.len();
        let mut priority = self.priorities();
        let waits = |v: u32| wait.get(v as usize).is_some_and(|&w| w);
        let mut queue: BinaryHeap<(Reverse<i32>, u32)> =
            (0..n as u32).filter(|&v| !waits(v)).map(|v| (Reverse(priority[v as usize]), v)).collect();
        let edge_diff = use_edge_diff_order();
        let mut done = vec![false; n];
        let mut witness = WitnessState::new(n);
        let mut shell = Shell::default();
        let mut around: Vec<u32> = Vec::with_capacity(64);
        let mut fresh: Vec<i32> = Vec::with_capacity(64);
        #[cfg(feature = "native")]
        let mut helpers: Vec<std::sync::Mutex<Option<WitnessState>>> = Vec::new();
        let mut last = Instant::now();
        while let Some((Reverse(p), v)) = queue.pop() {
            if p > limit {
                break;
            }
            if done[v as usize] || p != priority[v as usize] {
                continue;
            }
            shell.shortcuts += contract_vertex(&mut self.fwd, &mut self.bwd, v, self.name[v as usize], &mut witness);
            done[v as usize] = true;
            let (out, into) = (std::mem::take(&mut self.fwd[v as usize]), std::mem::take(&mut self.bwd[v as usize]));
            around.clear();
            for e in &out {
                self.bwd[e.0 as usize].retain(|x| x.0 != v);
                around.push(e.0);
            }
            for e in &into {
                self.fwd[e.0 as usize].retain(|x| x.0 != v);
                around.push(e.0);
            }
            shell.nodes.push(self.name[v as usize]);
            shell.out.push(&out, |x| self.name[x as usize]);
            shell.into.push(&into, |x| self.name[x as usize]);

            around.sort_unstable();
            around.dedup();
            around.iter().for_each(|&u| self.gone[u as usize] += 1);
            let now = |u: u32, witness: &mut WitnessState| {
                if edge_diff {
                    edge_diff_priority(&self.fwd, &self.bwd, &self.gone, u, witness)
                } else {
                    degree_priority(&self.fwd, &self.bwd, u)
                }
            };
            fresh.clear();
            #[cfg(feature = "native")]
            if alone && around.len() >= MANY {
                use rayon::prelude::*;
                // One state per thread, made when first needed.
                let threads = rayon::current_num_threads();
                helpers.resize_with(threads, || std::sync::Mutex::new(None));
                let of = |&u: &u32| {
                    let mut own = helpers[rayon::current_thread_index().unwrap_or(0)].lock().unwrap();
                    now(u, own.get_or_insert_with(|| WitnessState::new(n)))
                };
                around.par_iter().with_min_len(2).map(of).collect_into_vec(&mut fresh);
            }
            if fresh.is_empty() {
                fresh.extend(around.iter().map(|&u| now(u, &mut witness)));
            }
            for (&u, &p) in around.iter().zip(&fresh) {
                priority[u as usize] = p;
                if !waits(u) {
                    queue.push((Reverse(p), u));
                }
            }
            if alone && last.elapsed().as_secs_f64() > 3.0 {
                let share = shell.nodes.len() as f64 / n as f64 * 100.0;
                println!("[ch] {share:.1}% of {n}  shortcuts={}", shell.shortcuts);
                last = Instant::now();
            }
        }
        // What is left keeps its place in the lists.
        self.name.iter_mut().zip(&done).filter(|x| *x.1).for_each(|x| *x.0 = NONE);
        shell
    }
}

/// What the inside of a region came to: its part of the hierarchy, and the
/// nodes left for later, with how many neighbours of each are gone, and the
/// edges between them.
#[derive(Default)]
struct Inside {
    shell: Shell,
    left: Vec<(u32, u32)>,
    edges: Vec<(u32, Edge)>,
}

/// A region to contract. The ends of `edges` are places in `nodes`.
#[derive(Default)]
struct Part {
    /// With how many neighbours of each are gone.
    nodes: Vec<(u32, u32)>,
    /// Nodes with a road out of the region, which have to wait.
    wait: Vec<bool>,
    edges: Vec<(u32, Edge)>,
}

impl Part {
    /// Contract what doesn't wait and is no harder than `limit`.
    fn contract(&self, limit: i32) -> Inside {
        let (names, gone) = self.nodes.iter().copied().unzip();
        let mut work = Work::new(names, gone, self.edges.iter().copied());
        let shell = work.contract(&self.wait, limit, false);
        let (mut left, mut edges) = (Vec::new(), Vec::new());
        for (i, &u) in work.name.iter().enumerate().filter(|x| *x.1 != NONE) {
            left.push((u, work.gone[i]));
            edges.extend(work.fwd[i].iter().map(|e| (u, (work.name[e.0 as usize], e.1, e.2, e.3))));
        }
        Inside { shell, left, edges }
    }

    /// Tells whether a region is as it was.
    fn key(&self, limit: i32) -> u64 {
        use std::hash::Hasher;
        #[allow(deprecated)] // the same in every version, which `DefaultHasher` need not be
        let mut h = std::hash::SipHasher::new();
        h.write(b"2");
        h.write_u8(use_edge_diff_order() as u8);
        h.write_i32(limit);
        h.write_usize(self.nodes.len());
        for (x, &w) in self.nodes.iter().zip(&self.wait) {
            h.write_u64((x.0 as u64) << 32 | x.1 as u64);
            h.write_u8(w as u8);
        }
        for (u, e) in &self.edges {
            h.write_u64((*u as u64) << 32 | e.0 as u64);
            h.write_u64((e.1.to_bits() as u64) << 32 | e.2.to_bits() as u64);
            h.write_u32(e.3);
        }
        h.finish()
    }
}

impl Inside {
    /// As little-endian words: key, how many of each, then those.
    fn write(&self, key: u64, to: &mut Vec<u8>) {
        let s = &self.shell;
        let counts = [s.nodes.len(), s.out.edges.len(), s.into.edges.len(), self.left.len(), self.edges.len(), s.shortcuts];
        let mut put = |x: u32| to.extend_from_slice(&x.to_le_bytes());
        put(key as u32);
        put((key >> 32) as u32);
        counts.iter().for_each(|&c| put(c as u32));
        s.nodes.iter().for_each(|&v| put(v));
        for f in [&s.out, &s.into] {
            f.ends.iter().for_each(|&e| put(e as u32));
            f.edges.iter().for_each(|e| [e.0, e.1.to_bits(), e.2.to_bits(), e.3].into_iter().for_each(&mut put));
        }
        self.left.iter().for_each(|x| [x.0, x.1].into_iter().for_each(&mut put));
        for (u, e) in &self.edges {
            [*u, e.0, e.1.to_bits(), e.2.to_bits(), e.3].into_iter().for_each(&mut put);
        }
    }

    /// The words an `Inside` with these counts takes, those before included.
    fn words(c: &[usize]) -> usize {
        8 + 3 * c[0] + 4 * (c[1] + c[2]) + 2 * c[3] + 5 * c[4]
    }

    fn read(from: &[u8]) -> Self {
        let mut words = from.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let mut next = || words.next().unwrap_or(0);
        next();
        next();
        let c: Vec<usize> = (0..6).map(|_| next() as usize).collect();
        let mut done = Inside::default();
        let f = f32::from_bits;
        done.shell.shortcuts = c[5];
        done.shell.nodes = (0..c[0]).map(|_| next()).collect();
        for (fans, m) in [(&mut done.shell.out, c[1]), (&mut done.shell.into, c[2])] {
            fans.ends = (0..c[0]).map(|_| next() as usize).collect();
            fans.edges = (0..m).map(|_| (next(), f(next()), f(next()), next())).collect();
        }
        done.left = (0..c[3]).map(|_| (next(), next())).collect();
        done.edges = (0..c[4]).map(|_| (next(), (next(), f(next()), f(next()), next()))).collect();
        done
    }
}

/// What a file of regions contracted before starts with.
const KEPT: &[u8; 8] = b"mpee k 2";

/// Regions contracted before, by `key`.
#[derive(Default)]
struct Kept {
    #[cfg(feature = "native")]
    file: Option<memmap2::Mmap>,
    at: std::collections::HashMap<u64, std::ops::Range<usize>>,
}

impl Kept {
    fn bytes(&self) -> &[u8] {
        #[cfg(feature = "native")]
        return self.file.as_deref().unwrap_or(&[]);
        #[cfg(not(feature = "native"))]
        &[]
    }

    fn open(path: &std::path::Path) -> Self {
        #[allow(unused_mut)]
        let mut kept = Kept::default();
        #[cfg(feature = "native")]
        {
            kept.file = std::fs::File::open(path).ok().and_then(|f| unsafe { memmap2::Mmap::map(&f) }.ok());
        }
        #[cfg(not(feature = "native"))]
        let _ = path;
        let mut at = std::collections::HashMap::new();
        // Not from this version: as good as none.
        let mut from = if kept.bytes().starts_with(KEPT) { KEPT.len() } else { kept.bytes().len() };
        while let Some(h) = kept.bytes().get(from..from + 32) {
            let w: Vec<usize> =
                h.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
            let to = from + 4 * Inside::words(&w[2..]);
            if to > kept.bytes().len() {
                break;
            }
            at.insert(w[0] as u64 | (w[1] as u64) << 32, from..to);
            from = to;
        }
        kept.at = at;
        kept
    }

    fn get(&self, key: u64) -> Option<Inside> {
        self.at.get(&key).map(|r| Inside::read(&self.bytes()[r.clone()]))
    }
}

fn roads<'a>(g: &'a CsrGraph, dist: &'a [f32], u: u32) -> impl Iterator<Item = Edge> + 'a {
    let r = g.head[u as usize] as usize..g.head[u as usize + 1] as usize;
    r.map(move |k| (g.edge_to[k], g.edge_w[k], dist.get(k).copied().unwrap_or(0.0), NONE))
}

/// Neighbours of a contracted node that are worth sharing out among threads.
#[cfg(feature = "native")]
const MANY: usize = 16;

/// Junctions worked on at the same time, at most, unless one region has more.
/// Each takes some hundred bytes.
const AT_ONCE: usize = 8_000_000;

fn build_ordered(g: &CsrGraph, edge_dist: &[f32], region: Option<(&[u32], Option<&std::path::Path>)>) -> (ContractionHierarchy, usize) {
    let n = g.n;
    let t = Instant::now();
    let has_dist = edge_dist.len() == g.m();
    let dist = if has_dist { edge_dist } else { &[] };
    // From the bottom up.
    let mut levels: Vec<Vec<Shell>> = Vec::new();
    let mut left: Vec<(u32, u32)> = (0..n as u32).map(|v| (v, 0)).collect();
    let mut edges: Vec<(u32, Edge)> = (0..n as u32).flat_map(|u| roads(g, dist, u).map(move |e| (u, e))).collect();
    if let Some((region, kept)) = region {
        let known = kept.map(Kept::open).unwrap_or_default();
        let mut new = kept.filter(|_| known.at.is_empty()).map(|_| KEPT.to_vec());
        let mut same = 0;
        let regions = region.iter().max().map_or(0, |&r| r + 1);
        for (size, limit) in [(1, REGION_PRIORITY), (REGIONS_IN_AREA, AREA_PRIORITY)] {
            if size > 1 && regions <= size {
                break;
            }
            let of = |v: u32| (region[v as usize] / size) as usize;
            let mut parts: Vec<Part> = (0..regions.div_ceil(size)).map(|_| Part::default()).collect();
            let mut at = vec![0u32; n];
            for x in std::mem::take(&mut left) {
                let part = &mut parts[of(x.0)];
                at[x.0 as usize] = part.nodes.len() as u32;
                part.nodes.push(x);
                part.wait.push(false);
            }
            let mut across = Vec::new();
            for (u, e) in std::mem::take(&mut edges) {
                let (from, to) = (at[u as usize], at[e.0 as usize]);
                if of(u) == of(e.0) {
                    parts[of(u)].edges.push((from, (to, e.1, e.2, e.3)));
                } else {
                    parts[of(u)].wait[from as usize] = true;
                    parts[of(e.0)].wait[to as usize] = true;
                    across.push((u, e));
                }
            }
            drop(at);
            let count = parts.len();
            let mut shells = Vec::with_capacity(count);
            while !parts.is_empty() {
                let mut sum = 0;
                let fit = |p: &&Part| {
                    sum += p.nodes.len();
                    sum <= AT_ONCE
                };
                let now = parts.iter().take_while(fit).count().max(1);
                let batch: Vec<Part> = parts.drain(..now).collect();
                let work = |part: Part| {
                    let key = part.key(limit);
                    let before = known.get(key);
                    (key, before.is_some(), before.unwrap_or_else(|| part.contract(limit)))
                };
                #[cfg(feature = "native")]
                let done: Vec<(u64, bool, Inside)> = {
                    use rayon::prelude::*;
                    batch.into_par_iter().map(work).collect()
                };
                #[cfg(not(feature = "native"))]
                let done: Vec<(u64, bool, Inside)> = batch.into_iter().map(work).collect();
                for (key, before, part) in done {
                    same += before as usize;
                    if let Some(new) = &mut new {
                        part.write(key, new);
                    }
                    left.extend(part.left);
                    edges.extend(part.edges);
                    shells.push(part.shell);
                }
                let what = if size == 1 { "regions" } else { "areas" };
                println!("[ch] {} of {count} {what}, {} nodes left, {:.1} s", shells.len(), left.len(), t.elapsed().as_secs_f64());
            }
            edges.append(&mut across);
            levels.push(shells);
        }
        if let Some((path, new)) = kept.zip(new) {
            // Only saves time later, so not worth failing for.
            let beside = path.with_extension("kept.new");
            if let Err(e) = std::fs::write(&beside, new).and_then(|_| std::fs::rename(&beside, path)) {
                eprintln!("[ch] {}: {e}", path.display());
            }
        } else if kept.is_some() {
            println!("[ch] {same} regions and areas as before");
        }
    }
    let top = left.len();
    let mut at = vec![0u32; n];
    left.iter().enumerate().for_each(|(i, x)| at[x.0 as usize] = i as u32);
    let (names, gone) = left.into_iter().unzip();
    let local = edges.into_iter().map(|(u, (v, w, d, via))| (at[u as usize], (at[v as usize], w, d, via)));
    levels.push(vec![Work::new(names, gone, local).contract(&[], i32::MAX, true)]);
    // The top first; below it each region keeps together.
    let shells: Vec<Shell> = levels.into_iter().rev().flatten().collect();
    let shortcuts: usize = shells.iter().map(|s| s.shortcuts).sum();
    println!(
        "[ch] preprocessing done: {:.1} s, {shortcuts} shortcuts ({:.2}× original m)",
        t.elapsed().as_secs_f64(),
        (shortcuts + g.m()) as f64 / g.m() as f64
    );
    let t = Instant::now();
    let h = layout(n, &shells, has_dist);
    println!("[ch] rank-ordered layout: {:.2} s", t.elapsed().as_secs_f64());
    (h, top)
}

/// Put shells together, topmost first. Node 0 is the very top: every
/// search passes there, so what most searches read is together at the start
/// of the file. Below the top each region keeps together.
fn layout(n: usize, shells: &[Shell], has_dist: bool) -> ContractionHierarchy {
    let mut perm = vec![NONE; n];
    let nodes = || shells.iter().flat_map(|s| (0..s.nodes.len()).rev().map(move |i| (s, i)));
    for (new, (s, i)) in nodes().enumerate() {
        perm[s.nodes[i] as usize] = new as u32;
    }
    // A node's own edges go up; those down are the others' edges to it.
    let side = |own: fn(&Shell) -> &Fans, others: fn(&Shell) -> &Fans| {
        let mut up_count = vec![0u32; n];
        let mut head = vec![0u32; n + 1];
        for (v, (s, i)) in nodes().enumerate() {
            up_count[v] = own(s).of(i).len() as u32;
            head[v + 1] += up_count[v];
            others(s).of(i).iter().for_each(|e| head[perm[e.0 as usize] as usize + 1] += 1);
        }
        for v in 0..n {
            head[v + 1] += head[v];
        }
        let m = head[n] as usize;
        let mut next: Vec<u32> = (0..n).map(|v| head[v] + up_count[v]).collect();
        let (mut to, mut secs, mut pass) = (vec![0u32; m], vec![0f32; m], vec![NONE; m]);
        let mut metres = vec![0f32; if has_dist { m } else { 0 }];
        let mut put = |k: usize, v: u32, e: &Edge| {
            to[k] = v;
            secs[k] = e.1;
            if has_dist {
                metres[k] = e.2;
            }
            pass[k] = if e.3 == NONE { NONE } else { perm[e.3 as usize] };
        };
        for (v, (s, i)) in nodes().enumerate() {
            for (k, e) in own(s).of(i).iter().enumerate() {
                put(head[v] as usize + k, perm[e.0 as usize], e);
            }
            for e in others(s).of(i) {
                let k = &mut next[perm[e.0 as usize] as usize];
                put(*k as usize, v as u32, e);
                *k += 1;
            }
        }
        let graph = CsrGraph { n, head: head.into(), edge_to: to.into(), edge_w: secs.into() };
        (graph, Buffer::from(up_count), Buffer::from(pass), Buffer::from(metres))
    };
    let (graph_fwd, up_count_fwd, via_fwd, edge_dist_fwd) = side(|s| &s.out, |s| &s.into);
    let (graph_bwd, up_count_bwd, via_bwd, edge_dist_bwd) = side(|s| &s.into, |s| &s.out);
    ContractionHierarchy {
        graph_fwd,
        graph_bwd,
        up_count_fwd,
        up_count_bwd,
        rank: (0..n as u32).rev().collect::<Vec<_>>().into(),
        via_fwd,
        via_bwd,
        edge_dist_fwd,
        edge_dist_bwd,
        perm: perm.into(),
        back: Vec::new().into(),
    }
}

/// After a rank-ordered build (`SSSPCH1B`), the *internal* vertex ID for an
/// original CSR vertex `old_id` is `n-1-rank[old_id]`. This holds because
/// `rank[perm[i]] = n-1-i` (highest rank at new_id 0). Callers that build
/// the CH from CSR can use this to translate (src, dst) pairs from CSR-IDs
/// to CH-internal IDs.
///
/// For caches loaded from disk, callers should remember the permutation
/// from build-time, or recompute via `argsort_by(rank, descending)`.
#[inline]
pub fn old_to_new_id(rank_of_old: u32, n: usize) -> u32 {
    (n as u32) - 1 - rank_of_old
}

/// Reusable state for point-to-point queries (see [`crate::search`]): small,
/// and independent of the size of the graph.
#[derive(Default)]
pub struct PathScratch {
    fwd: Search,
    bwd: Search,
    /// Output path (caller may copy or borrow).
    pub path: Vec<u32>,
}

/// Where the two halves of a query met: label indices, total time, metres.
#[derive(Clone, Copy)]
pub(crate) struct Meeting {
    f: u32,
    b: u32,
    pub dur: f32,
    pub dist: f32,
}

impl PathScratch {
    /// `n` is no longer needed; kept so existing callers compile.
    pub fn new(_n: usize) -> Self {
        Self::default()
    }

    /// Bidirectional upward search between two sets of seeds. With `stretch`
    /// above zero it carries on past the optimum and `meets` collects every
    /// node reached from both sides (candidates for alternatives).
    fn run(
        &mut self,
        ch: &ContractionHierarchy,
        srcs: &[Seed],
        dsts: &[Seed],
        stretch: f32,
        meets: &mut Vec<Meeting>,
    ) -> Option<Meeting> {
        let (up, down) = (Side::forward(ch), Side::backward(ch));
        let stall = stall_enabled();
        self.path.clear();
        self.fwd.start(srcs);
        self.bwd.start(dsts);
        let mut best = Meeting { f: 0, b: 0, dur: INF, dist: INF };
        loop {
            let tf = self.fwd.next_time().unwrap_or(INF);
            let tb = self.bwd.next_time().unwrap_or(INF);
            let limit = best.dur * (1.0 + stretch);
            if tf.min(tb) >= limit || (tf == INF && tb == INF) {
                break;
            }
            let forward = tf <= tb;
            let (this, side, other) = if forward {
                (&mut self.fwd, &up, &self.bwd)
            } else {
                (&mut self.bwd, &down, &self.fwd)
            };
            let Some(i) = this.settle(side, stall) else { continue };
            let l = this.labels[i as usize];
            if let Some((j, o)) = other.lookup(l.node) {
                let (f, b) = if forward { (i, j) } else { (j, i) };
                let m = Meeting { f, b, dur: l.dur + o.dur, dist: l.dist + o.dist };
                if m.dur < best.dur {
                    best = m;
                }
                if stretch > 0.0 {
                    meets.push(m);
                }
            }
        }
        best.dur.is_finite().then_some(best)
    }

    /// Fastest way from any of `srcs` to any of `dsts`. Node path in `path`:
    /// from the seed node it starts at to the seed node it ends at.
    pub(crate) fn route(&mut self, ch: &ContractionHierarchy, srcs: &[Seed], dsts: &[Seed]) -> Option<Meeting> {
        let m = self.run(ch, srcs, dsts, 0.0, &mut Vec::new())?;
        self.path = self.unpack(ch, m);
        Some(m)
    }

    /// The search of [`Self::route`] alone; the path is had from `unpack`,
    /// which takes as long again.
    pub(crate) fn meet(&mut self, ch: &ContractionHierarchy, srcs: &[Seed], dsts: &[Seed]) -> Option<Meeting> {
        self.run(ch, srcs, dsts, 0.0, &mut Vec::new())
    }

    /// Unpacked node path through a meeting point.
    pub(crate) fn unpack(&self, ch: &ContractionHierarchy, m: Meeting) -> Vec<u32> {
        let mut out = Vec::with_capacity(256);
        let mut chain: Vec<u32> = Vec::with_capacity(64);
        let mut i = m.f;
        while i != NONE {
            chain.push(i);
            i = self.fwd.labels[i as usize].parent;
        }
        let mut prev = self.fwd.labels[*chain.last().unwrap() as usize].node;
        out.push(prev);
        for &i in chain.iter().rev().skip(1) {
            let l = &self.fwd.labels[i as usize];
            unpack_edge_fwd(ch, prev, l.edge as usize, l.node, &mut out);
            out.push(l.node);
            prev = l.node;
        }
        let mut l = &self.bwd.labels[m.b as usize];
        while l.parent != NONE {
            let up = &self.bwd.labels[l.parent as usize];
            let from = out.len();
            unpack_edge_bwd(ch, up.node, l.edge as usize, l.node, &mut out);
            out[from..].reverse();
            out.push(up.node);
            l = up;
        }
        out
    }
}

/// CH p2p query with full path. Returns (distance, path) where path is the
/// sequence of *internal* CH vertices (shortcuts unpacked recursively).
pub fn query_with_path(ch: &ContractionHierarchy, src: u32, dst: u32) -> Option<(f32, Vec<u32>)> {
    let mut scratch = PathScratch::default();
    let dist = query_with_path_into(ch, src, dst, &mut scratch)?;
    Some((dist, std::mem::take(&mut scratch.path)))
}

/// Same as `query_with_path` but reuses caller-provided scratch buffers.
/// On return the path is in `scratch.path`.
pub fn query_with_path_into(
    ch: &ContractionHierarchy,
    src: u32,
    dst: u32,
    scratch: &mut PathScratch,
) -> Option<f32> {
    scratch.route(ch, &[Seed::at(src)], &[Seed::at(dst)]).map(|m| m.dur)
}

/// Distance-only p2p query: no path unpacking. The cheapest exact
/// point-to-point call for consumers that only need the cost.
pub fn query_dist_into(
    ch: &ContractionHierarchy,
    src: u32,
    dst: u32,
    scratch: &mut PathScratch,
) -> Option<f32> {
    scratch.run(ch, &[Seed::at(src)], &[Seed::at(dst)], 0.0, &mut Vec::new()).map(|m| m.dur)
}

/// CH p2p query: time only.
pub fn query(ch: &ContractionHierarchy, src: u32, dst: u32) -> Option<f32> {
    query_dist_into(ch, src, dst, &mut PathScratch::default())
}

/// Alternative routes via the PLATEAU/via-node method (Abraham et al.):
/// every vertex settled in both directions of the bidirectional search is a
/// candidate "via"; its route is the best src→via→dst path. Candidates are
/// kept when they are (a) not much longer than the optimum
/// (`total ≤ best × (1 + max_stretch)`) and (b) sufficiently different from
/// every already-accepted route (edge sharing ≤ `max_share`).
///
/// Returns `(distance, path)` per route, best first — `alts + 1` routes max.
pub fn query_alternatives(
    ch: &ContractionHierarchy,
    src: u32,
    dst: u32,
    scratch: &mut PathScratch,
    alts: usize,
    max_stretch: f32,
    max_share: f32,
) -> Vec<(f32, Vec<u32>)> {
    alternatives(ch, &[Seed::at(src)], &[Seed::at(dst)], scratch, alts, max_stretch, max_share)
        .into_iter()
        .map(|(m, path)| (m.dur, path))
        .collect()
}

pub(crate) fn alternatives(
    ch: &ContractionHierarchy,
    srcs: &[Seed],
    dsts: &[Seed],
    scratch: &mut PathScratch,
    alts: usize,
    max_stretch: f32,
    max_share: f32,
) -> Vec<(Meeting, Vec<u32>)> {
    let mut meets = Vec::new();
    let stretch = if alts == 0 { 0.0 } else { max_stretch };
    let Some(best) = scratch.run(ch, srcs, dsts, stretch, &mut meets) else { return Vec::new() };
    // Best route first, then candidate vias by total time.
    let mut seen: Vec<HashSet<(u32, u32)>> = Vec::new();
    let mut routes = Vec::with_capacity(alts + 1);
    let edges = |p: &[u32]| p.windows(2).map(|w| (w[0], w[1])).collect::<HashSet<_>>();
    let path = scratch.unpack(ch, best);
    seen.push(edges(&path));
    routes.push((best, path));
    meets.sort_by(|a, b| a.dur.total_cmp(&b.dur));
    let mut tried: HashSet<(u32, u32)> = HashSet::from([(best.f, best.b)]);
    for m in meets {
        if routes.len() > alts || m.dur > best.dur * (1.0 + max_stretch) {
            break;
        }
        if !tried.insert((m.f, m.b)) {
            continue;
        }
        let path = scratch.unpack(ch, m);
        let es = edges(&path);
        // A detour that visits a node twice is no route anyone would drive.
        let mut nodes = path.clone();
        nodes.sort_unstable();
        let loops = nodes.windows(2).any(|w| w[0] == w[1]);
        let shared = |acc: &HashSet<_>| es.iter().filter(|e| acc.contains(*e)).count() as f32;
        if path.len() < 2 || loops || seen.iter().any(|a| shared(a) / es.len() as f32 > max_share) {
            continue;
        }
        seen.push(es);
        routes.push((m, path));
    }
    routes
}

/// Find the edge `from → target` in the half of `from`'s adjacency where the
/// CH invariant says it must live: a shortcut's midpoint has LOWER rank than
/// both endpoints, so `from → via` is a DOWNWARD edge of `from` and
/// `via → to` is an UPWARD edge of `via`. Scanning only the right section
/// halves the unpack probes. Falls back to the other section defensively
/// (never expected; keeps unpacking correct even if an edge was misfiled).
#[inline]
fn find_edge(g: &CsrGraph, up_count: &[u32], from: u32, target: u32, upward: bool) -> Option<usize> {
    let s = g.head[from as usize] as usize;
    let e = g.head[from as usize + 1] as usize;
    let mid = s + up_count[from as usize] as usize;
    let (first, second) = if upward { (s..mid, mid..e) } else { (mid..e, s..mid) };
    for k in first {
        if g.edge_to[k] == target {
            return Some(k);
        }
    }
    for k in second {
        if g.edge_to[k] == target {
            return Some(k);
        }
    }
    None
}

/// Recursively unpack a forward shortcut. Appends INTERMEDIATE vertices
/// (excluding endpoints) to `out`.
fn unpack_edge_fwd(
    ch: &ContractionHierarchy,
    from: u32,
    edge_idx: usize,
    to: u32,
    out: &mut Vec<u32>,
) {
    let via = ch.via_fwd[edge_idx];
    if via == u32::MAX {
        // original edge — no intermediate
        return;
    }
    // The shortcut went from→via→to: from→via is downward, via→to is upward.
    if let Some(k) = find_edge(&ch.graph_fwd, &ch.up_count_fwd, from, via, false) {
        unpack_edge_fwd(ch, from, k, via, out);
    }
    out.push(via);
    if let Some(k) = find_edge(&ch.graph_fwd, &ch.up_count_fwd, via, to, true) {
        unpack_edge_fwd(ch, via, k, to, out);
    }
}

fn unpack_edge_bwd(
    ch: &ContractionHierarchy,
    from: u32,
    edge_idx: usize,
    to: u32,
    out: &mut Vec<u32>,
) {
    let via = ch.via_bwd[edge_idx];
    if via == u32::MAX {
        return;
    }
    if let Some(k) = find_edge(&ch.graph_bwd, &ch.up_count_bwd, from, via, false) {
        unpack_edge_bwd(ch, from, k, via, out);
    }
    out.push(via);
    if let Some(k) = find_edge(&ch.graph_bwd, &ch.up_count_bwd, via, to, true) {
        unpack_edge_bwd(ch, via, k, to, out);
    }
}

/// CH p2p query with batched page-cache tracking. Stages page accesses into
/// `buf` and commits them once at the end of the query. Use this in hot
/// loops (especially under rayon parallelism) — it cuts shard-lock
/// acquisitions from O(touches/query) to O(N_SHARDS/query).
#[cfg(feature = "native")]
pub fn query_paged_buf(
    ch: &ContractionHierarchy,
    layout: &ChLayout,
    pm: &PagedMmap,
    buf: &mut TouchBuf,
    src: u32,
    dst: u32,
) -> Option<f32> {
    let r = run_query_paged(ch, layout, pm, buf, src, dst);
    pm.commit(buf);
    r
}

/// CH p2p query that *also* touches the page-cache tracker on every read,
/// enabling memory-budgeted operation. Algorithmically identical to
/// `query()`; only the access bookkeeping differs.
///
/// Allocates a fresh `TouchBuf` per call. For batch workloads use
/// `query_paged_buf` with a reusable buffer.
#[cfg(feature = "native")]
pub fn query_paged(
    ch: &ContractionHierarchy,
    layout: &ChLayout,
    pm: &PagedMmap,
    src: u32,
    dst: u32,
) -> Option<f32> {
    let mut buf = TouchBuf::new();
    query_paged_buf(ch, layout, pm, &mut buf, src, dst)
}

#[cfg(feature = "native")]
fn run_query_paged(
    ch: &ContractionHierarchy,
    layout: &ChLayout,
    pm: &PagedMmap,
    buf: &mut TouchBuf,
    src: u32,
    dst: u32,
) -> Option<f32> {
    if src == dst {
        return Some(0.0);
    }
    let n = ch.graph_fwd.n;
    let mut dist_f = vec![INF; n];
    let mut dist_b = vec![INF; n];
    dist_f[src as usize] = 0.0;
    dist_b[dst as usize] = 0.0;

    let mut hf: Vec<HItem> = Vec::new();
    let mut hb: Vec<HItem> = Vec::new();
    push(&mut hf, 0.0, src);
    push(&mut hb, 0.0, dst);

    let mut best = INF;

    loop {
        let tf = hf.first().map(|h| h.d).unwrap_or(INF);
        let tb = hb.first().map(|h| h.d).unwrap_or(INF);
        if tf >= best && tb >= best {
            break;
        }
        if hf.is_empty() && hb.is_empty() {
            break;
        }

        if tf <= tb && !hf.is_empty() {
            let HItem { d, v: u } = pop(&mut hf).unwrap();
            if d > dist_f[u as usize] {
                continue;
            }
            pm.stage(buf, layout.head_fwd_off + (u as usize) * 4, 8);
            pm.stage(buf, layout.up_count_fwd_off + (u as usize) * 4, 4);

            let total = d + dist_b[u as usize];
            if total < best {
                best = total;
            }
            if d >= best {
                continue;
            }
            let s = ch.graph_fwd.head[u as usize] as usize;
            let up_end = s + ch.up_count_fwd[u as usize] as usize;
            let n_edges = up_end - s;
            if n_edges > 0 {
                pm.stage(buf, layout.edge_to_fwd_off + s * 4, n_edges * 4);
                pm.stage(buf, layout.edge_w_fwd_off + s * 4, n_edges * 4);
            }
            for k in s..up_end {
                let v = ch.graph_fwd.edge_to[k];
                let nd = d + ch.graph_fwd.edge_w[k];
                if nd < dist_f[v as usize] {
                    dist_f[v as usize] = nd;
                    push(&mut hf, nd, v);
                }
            }
        } else if !hb.is_empty() {
            let HItem { d, v: u } = pop(&mut hb).unwrap();
            if d > dist_b[u as usize] {
                continue;
            }
            pm.stage(buf, layout.head_bwd_off + (u as usize) * 4, 8);
            pm.stage(buf, layout.up_count_bwd_off + (u as usize) * 4, 4);

            let total = d + dist_f[u as usize];
            if total < best {
                best = total;
            }
            if d >= best {
                continue;
            }
            let s = ch.graph_bwd.head[u as usize] as usize;
            let up_end = s + ch.up_count_bwd[u as usize] as usize;
            let n_edges = up_end - s;
            if n_edges > 0 {
                pm.stage(buf, layout.edge_to_bwd_off + s * 4, n_edges * 4);
                pm.stage(buf, layout.edge_w_bwd_off + s * 4, n_edges * 4);
            }
            for k in s..up_end {
                let v = ch.graph_bwd.edge_to[k];
                let nd = d + ch.graph_bwd.edge_w[k];
                if nd < dist_b[v as usize] {
                    dist_b[v as usize] = nd;
                    push(&mut hb, nd, v);
                }
            }
        } else {
            break;
        }
    }

    if best.is_finite() {
        Some(best)
    } else {
        None
    }
}

/// Many-to-many times and distances between hierarchy nodes, row-major
/// (`out[s * dsts.len() + t]`). See [`crate::mmm`], the engine behind it.
pub fn matrix_with_dist(ch: &ContractionHierarchy, srcs: &[u32], dsts: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let (dur, mut dist) = mmm::matrix(ch, &Ends::nodes(srcs), &Ends::nodes(dsts), true);
    if ch.edge_dist_fwd.len() != ch.graph_fwd.m() {
        dist.fill(INF);
    }
    (dur, dist)
}

/// [`matrix_with_dist`] a block of rows at a time, for matrices that don't fit
/// in memory: `on_chunk(from, to, durations, distances)`.
pub fn matrix_with_dist_chunked<F>(
    ch: &ContractionHierarchy,
    srcs: &[u32],
    dsts: &[u32],
    src_chunk: usize,
    mut on_chunk: F,
) where
    F: FnMut(usize, usize, &[f32], &[f32]),
{
    mmm::stream(&mmm::Plan::new(ch, &Ends::nodes(srcs), &Ends::nodes(dsts)), src_chunk, |a, b, d, m| on_chunk(a, b, d, m));
}

/// Many-to-many times only.
pub fn matrix(ch: &ContractionHierarchy, srcs: &[u32], dsts: &[u32]) -> Vec<f32> {
    mmm::matrix(ch, &Ends::nodes(srcs), &Ends::nodes(dsts), false).0
}

// =============================================================================
// Internals: contraction, witness search, priority
// =============================================================================

/// Witness search state (reused to avoid allocation per call).
struct WitnessState {
    dist: Vec<f32>,
    timestamp: Vec<u64>,
    current_ts: u64,
    heap: Vec<HItem3>,
    touched: Vec<u32>, // to reset only the touched ones
    /// Limits of the targets that [`WitnessState::search_all`] still looks for.
    want: Vec<f32>,
}

#[derive(Clone, Copy)]
struct HItem3 {
    d: f32,
    v: u32,
    h: u32,
}

impl WitnessState {
    fn new(n: usize) -> Self {
        Self {
            // All zero, so that memory is only taken where a search has been.
            dist: vec![0.0; n],
            timestamp: vec![0; n],
            current_ts: 0,
            heap: Vec::new(),
            touched: Vec::new(),
            want: vec![0.0; n],
        }
    }

    /// [`WitnessState::search`] for many targets at once, each with a limit of
    /// its own: `without` is told about those without such a path.
    fn search_all(
        &mut self,
        fwd: &[Vec<(u32, f32, f32, u32)>],
        src: u32,
        targets: impl Iterator<Item = (u32, f32)> + Clone,
        exclude: u32,
        hops_limit: u32,
        mut without: impl FnMut(u32),
    ) {
        let (mut limit, mut missing) = (0f32, 0);
        for (w, l) in targets.clone() {
            missing += (self.want[w as usize] == 0.0) as usize;
            self.want[w as usize] = l;
            limit = limit.max(l);
        }
        self.current_ts += 1;
        self.touched.clear();
        let ts = self.current_ts;
        self.heap.clear();
        self.dist[src as usize] = 0.0;
        self.timestamp[src as usize] = ts;
        self.heap.push(HItem3 { d: 0.0, v: src, h: 0 });
        'search: while let Some(top) = pop_h3(&mut self.heap) {
            if missing == 0 {
                break;
            }
            if top.d > self.dist[top.v as usize] || top.h >= hops_limit {
                continue;
            }
            for &(w, ew, _, _) in &fwd[top.v as usize] {
                let (i, nd) = (w as usize, top.d + ew);
                if w == exclude || nd > limit || (self.timestamp[i] == ts && nd >= self.dist[i]) {
                    continue;
                }
                self.dist[i] = nd;
                self.timestamp[i] = ts;
                self.heap.push(HItem3 { d: nd, v: w, h: top.h + 1 });
                let last = self.heap.len() - 1;
                sift_up_h3(&mut self.heap, last);
                if self.want[i] > 0.0 && nd <= self.want[i] {
                    self.want[i] = 0.0;
                    missing -= 1;
                    if missing == 0 {
                        break 'search;
                    }
                }
            }
        }
        for (w, _) in targets {
            if std::mem::take(&mut self.want[w as usize]) > 0.0 {
                without(w);
            }
        }
    }

    /// Returns true if there's a path from `src` to `target` (avoiding `exclude`)
    /// of length ≤ `limit`, using at most `hops_limit` edges.
    fn search(
        &mut self,
        fwd: &[Vec<(u32, f32, f32, u32)>],
        src: u32,
        target: u32,
        exclude: u32,
        limit: f32,
        hops_limit: u32,
    ) -> bool {
        // Reset only the touched cells.
        for &v in &self.touched {
            self.timestamp[v as usize] = self.current_ts; // will be < current_ts+1
        }
        self.touched.clear();
        self.current_ts += 1;
        let ts = self.current_ts;
        self.heap.clear();

        self.dist[src as usize] = 0.0;
        self.timestamp[src as usize] = ts;
        self.touched.push(src);
        self.heap.push(HItem3 {
            d: 0.0,
            v: src,
            h: 0,
        });
        let last = self.heap.len() - 1;
        sift_up_h3(&mut self.heap, last);

        while let Some(top) = pop_h3(&mut self.heap) {
            if top.d > limit {
                return false; // sorted by dist; none can be smaller.
            }
            if top.v == target {
                return true;
            }
            // Stale (slipped through due to lazy delete).
            if self.timestamp[top.v as usize] != ts || top.d > self.dist[top.v as usize] {
                continue;
            }
            if top.h >= hops_limit {
                continue;
            }
            for &(w, ew, _, _via) in &fwd[top.v as usize] {
                if w == exclude {
                    continue;
                }
                let nd = top.d + ew;
                if nd > limit {
                    continue;
                }
                let prev = if self.timestamp[w as usize] == ts {
                    self.dist[w as usize]
                } else {
                    f32::INFINITY
                };
                if nd < prev {
                    self.dist[w as usize] = nd;
                    if self.timestamp[w as usize] != ts {
                        self.timestamp[w as usize] = ts;
                        self.touched.push(w);
                    }
                    self.heap.push(HItem3 {
                        d: nd,
                        v: w,
                        h: top.h + 1,
                    });
                    let last = self.heap.len() - 1;
                    sift_up_h3(&mut self.heap, last);
                    if w == target && nd <= limit {
                        // Ikke sleng tilbake umiddelbart; la heap bekrefte at det
                        // er korteste — men for witness-test holder det at vi vet
                        // det er en lovlig vei innen limits.
                        return true;
                    }
                }
            }
        }
        false
    }
}

fn sift_up_h3(h: &mut Vec<HItem3>, mut i: usize) {
    while i > 0 {
        let p = (i - 1) >> 2;
        if h[p].d <= h[i].d {
            break;
        }
        h.swap(p, i);
        i = p;
    }
}
fn pop_h3(h: &mut Vec<HItem3>) -> Option<HItem3> {
    let n = h.len();
    if n == 0 {
        return None;
    }
    let top = h[0];
    let last = h.pop().unwrap();
    if n == 1 {
        return Some(top);
    }
    h[0] = last;
    let len = h.len();
    let mut i = 0usize;
    loop {
        let first = 4 * i + 1;
        if first >= len {
            break;
        }
        let mut s = first;
        let mut sd = h[first].d;
        let last_c = (first + 4).min(len);
        for c in (first + 1)..last_c {
            let dc = h[c].d;
            if dc < sd {
                s = c;
                sd = dc;
            }
        }
        if sd >= h[i].d {
            break;
        }
        h.swap(i, s);
        i = s;
    }
    Some(top)
}

/// Contract v: for hvert par (u, w) av in/out-naboer, sjekk om vi trenger
/// shortcut. Legg til shortcuts in-place i `fwd`/`bwd`. Returnerer antall
/// nye shortcuts.
/// Dry-run of `contract_vertex`: count the shortcuts contraction of `v` would
/// add, without mutating the graph. Used by the edge-difference ordering.
/// (May differ marginally from the real count because shortcuts added mid-
/// contraction are invisible to later witness searches here — fine for a
/// priority heuristic.)
fn simulate_contract(
    fwd: &[Vec<(u32, f32, f32, u32)>],
    bwd: &[Vec<(u32, f32, f32, u32)>],
    v: u32,
    wstate: &mut WitnessState,
) -> usize {
    let mut added = 0;
    for &(u, wuv, _, _) in &bwd[v as usize] {
        let ways_on = fwd[v as usize].iter().filter(|e| e.0 != u).map(|e| (e.0, wuv + e.1));
        wstate.search_all(fwd, u, ways_on, v, WITNESS_HOPS_LIMIT, |_| added += 1);
    }
    added
}

/// Edge-difference ordering priority (RoutingKit/OSRM-style): how much does
/// contracting `v` grow the graph, weighted, plus a spatial-uniformity term.
///   ED        = simulated shortcuts − active degree (edges removed)
///   deleted   = #already-contracted neighbours (spreads contraction evenly,
///               avoiding deep "towers" in one region)
/// Lower = contract earlier. The witness-limited simulation makes this far
/// more accurate than the degree product, at the cost of running a small
/// witness search per (re-)evaluation — the lazy-update loop keeps the total
/// number of evaluations near-linear.
fn edge_diff_priority(
    fwd: &[Vec<(u32, f32, f32, u32)>],
    bwd: &[Vec<(u32, f32, f32, u32)>],
    deleted_neighbors: &[u32],
    v: u32,
    wstate: &mut WitnessState,
) -> i32 {
    let shortcuts = simulate_contract(fwd, bwd, v, wstate) as i32;
    let (din, dout) = (bwd[v as usize].len() as i32, fwd[v as usize].len() as i32);
    4 * (2 * shortcuts - (din + dout)) + deleted_neighbors[v as usize] as i32
}

/// Which node-ordering heuristic the CH build uses. Default is the
/// edge-difference ordering (measured: fewer shortcuts, smaller query search
/// space); `DIJENG_CH_ORDER=degree` restores the old degree product.
fn use_edge_diff_order() -> bool {
    match std::env::var("DIJENG_CH_ORDER") {
        Ok(s) => s != "degree",
        Err(_) => true,
    }
}

fn contract_vertex(
    fwd: &mut Vec<Vec<(u32, f32, f32, u32)>>,
    bwd: &mut Vec<Vec<(u32, f32, f32, u32)>>,
    v: u32,
    name: u32,
    wstate: &mut WitnessState,
) -> usize {
    let v_us = v as usize;
    let bwd_v = bwd[v_us].clone();
    let fwd_v = fwd[v_us].clone();

    let mut added = 0usize;
    let mut without = Vec::new();
    for &(u, wuv, duv, _) in &bwd_v {
        // Most are ruled out together; the shortcuts added on the way may do
        // so for some of the others.
        without.clear();
        let ways_on = fwd_v.iter().filter(|e| e.0 != u).map(|e| (e.0, wuv + e.1));
        wstate.search_all(fwd, u, ways_on, v, WITNESS_HOPS_LIMIT, |w| without.push(w));
        for &(w, wvw, dvw, _) in &fwd_v {
            if w == u || !without.contains(&w) {
                continue;
            }
            let shortcut_w = wuv + wvw;
            let shortcut_d = duv + dvw;
            let mut existing_better = false;
            for &(t, ew, _, _) in &fwd[u as usize] {
                if t == w && ew <= shortcut_w {
                    existing_better = true;
                    break;
                }
            }
            if existing_better {
                continue;
            }
            let has_witness = wstate.search(
                fwd,
                u,
                w,
                v,
                shortcut_w,
                WITNESS_HOPS_LIMIT,
            );
            if has_witness {
                continue;
            }
            update_or_add(&mut fwd[u as usize], w, shortcut_w, shortcut_d, name);
            update_or_add(&mut bwd[w as usize], u, shortcut_w, shortcut_d, name);
            added += 1;
        }
    }
    added
}

/// Hvis det allerede finnes en kant fra source til target, og den nye vekten
/// er bedre, oppdater. Ellers legg til ny kant. `dist` is the parallel
/// distance metric carried alongside `w` (e.g. metres while `w` is seconds).
fn update_or_add(adj: &mut Vec<(u32, f32, f32, u32)>, target: u32, w: f32, dist: f32, via: u32) {
    for e in adj.iter_mut() {
        if e.0 == target {
            if w < e.1 {
                e.1 = w;
                e.2 = dist;
                e.3 = via;
            }
            return;
        }
    }
    adj.push((target, w, dist, via));
}

/// Lett degree-basert priority — ingen witness search. Brukes for initial
/// ordering og oppdatering av naboer (rask).
fn degree_priority(
    fwd: &[Vec<(u32, f32, f32, u32)>],
    bwd: &[Vec<(u32, f32, f32, u32)>],
    v: u32,
) -> i32 {
    // Heuristic: in-degree × out-degree is a good estimate of the number of
    // potential shortcuts (worst case). We want to contract first where
    // this number is lowest.
    let din = bwd[v as usize].len() as i32;
    let dout = fwd[v as usize].len() as i32;
    din * dout - (din + dout)
}

// `priority` (edge-difference) was an alternative ordering heuristic — kept
// historically but not used since `degree_priority` performs well enough on
// road networks. Removed during the dual-channel refactor.

#[derive(Clone, Copy)]
struct HItem {
    d: f32,
    v: u32,
}

#[inline]
fn push(h: &mut Vec<HItem>, d: f32, v: u32) {
    let mut i = h.len();
    h.push(HItem { d, v });
    while i > 0 {
        let p = (i - 1) >> 2;
        if h[p].d <= h[i].d {
            break;
        }
        h.swap(p, i);
        i = p;
    }
}
#[inline]
fn pop(h: &mut Vec<HItem>) -> Option<HItem> {
    let n = h.len();
    if n == 0 {
        return None;
    }
    let top = h[0];
    let last = h.pop().unwrap();
    if n == 1 {
        return Some(top);
    }
    h[0] = last;
    let len = h.len();
    let mut i = 0usize;
    loop {
        let first = 4 * i + 1;
        if first >= len {
            break;
        }
        let mut s = first;
        let mut sd = h[first].d;
        let last_c = (first + 4).min(len);
        for c in (first + 1)..last_c {
            let dc = h[c].d;
            if dc < sd {
                s = c;
                sd = dc;
            }
        }
        if sd >= h[i].d {
            break;
        }
        h.swap(i, s);
        i = s;
    }
    Some(top)
}

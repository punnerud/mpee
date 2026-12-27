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
use crate::search::{Label, Search, Seed, Side, NONE};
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
    /// rank-ordered ID used by `query`. For SSSPCH1A caches and freshly
    /// built CHs that haven't been reordered, this is the identity.
    pub perm: Buffer<u32>,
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

/// A hierarchy in which the inside of every region is contracted without
/// regard to the others, and what is left is a top shared by all: from a node
/// in a region, everything upwards is in that region or in the top. Returns
/// the size of the top; its nodes come first (ids `0..top`).
pub fn build_in_regions(g: &CsrGraph, edge_dist: &[f32], region: &[u32]) -> (ContractionHierarchy, usize) {
    assert_eq!(region.len(), g.n);
    build_ordered(g, edge_dist, Some(region))
}

fn build_ordered(g: &CsrGraph, edge_dist: &[f32], region: Option<&[u32]>) -> (ContractionHierarchy, usize) {
    let n = g.n;
    // Nodes with a road to another region wait for the top.
    let mut border = vec![false; if region.is_some() { n } else { 0 }];
    if let Some(region) = region {
        for u in 0..n {
            for &v in &g.edge_to[g.head[u] as usize..g.head[u + 1] as usize] {
                if region[u] != region[v as usize] {
                    border[u] = true;
                    border[v as usize] = true;
                }
            }
        }
    }
    let mut inside = region.is_some();
    let mut top = n;
    let t_total = Instant::now();
    let has_dist = edge_dist.len() == g.m();

    // Internal working graphs. Tuple = (target, weight=duration, dist, via).
    // `dist` is meaningful iff has_dist; otherwise it's left at 0.
    let mut fwd: Vec<Vec<(u32, f32, f32, u32)>> = vec![Vec::new(); n];
    let mut bwd: Vec<Vec<(u32, f32, f32, u32)>> = vec![Vec::new(); n];
    for u in 0..n {
        let s = g.head[u] as usize;
        let e = g.head[u + 1] as usize;
        for k in s..e {
            let v = g.edge_to[k];
            let w = g.edge_w[k];
            let d = if has_dist { edge_dist[k] } else { 0.0 };
            fwd[u].push((v, w, d, u32::MAX));
            bwd[v as usize].push((u as u32, w, d, u32::MAX));
        }
    }
    let mut contracted: Vec<bool> = vec![false; n];
    let mut rank = vec![0u32; n];

    let mut wstate = WitnessState::new(n);

    let edge_diff = use_edge_diff_order();
    let mut deleted_neighbors: Vec<u32> = vec![0; n];

    let mut pq: BinaryHeap<(Reverse<i32>, u32)> = BinaryHeap::with_capacity(n);
    let t_init = Instant::now();
    let mut current_priority = vec![0i32; n];
    if edge_diff {
        // The initial edge-difference pass runs one witness-limited simulation
        // per vertex — embarrassingly parallel over the read-only base graph.
        // (Serial under non-native builds: wasm never builds a CH in practice,
        // but the path must compile without rayon.)
        #[cfg(feature = "native")]
        {
            use rayon::prelude::*;
            let contracted_ro = &contracted;
            let fwd_ro = &fwd;
            let bwd_ro = &bwd;
            let dn_ro = &deleted_neighbors;
            current_priority = (0..n)
                .into_par_iter()
                .map_init(
                    || WitnessState::new(n),
                    |ws, v| edge_diff_priority(fwd_ro, bwd_ro, contracted_ro, dn_ro, v as u32, ws),
                )
                .collect();
        }
        #[cfg(not(feature = "native"))]
        {
            let mut ws = WitnessState::new(n);
            for v in 0..n {
                current_priority[v] =
                    edge_diff_priority(&fwd, &bwd, &contracted, &deleted_neighbors, v as u32, &mut ws);
            }
        }
        for v in 0..n {
            pq.push((Reverse(current_priority[v]), v as u32));
        }
        println!(
            "[ch] initial edge-difference priority (parallel): {:.2} s",
            t_init.elapsed().as_secs_f64()
        );
    } else {
        for v in 0..n {
            let p = degree_priority(&fwd, &bwd, v as u32);
            current_priority[v] = p;
            pq.push((Reverse(p), v as u32));
        }
        println!(
            "[ch] initial degree-priority: {:.2} s",
            t_init.elapsed().as_secs_f64()
        );
    }

    let mut next_rank: u32 = 0;
    let mut total_shortcuts: u64 = 0;
    let mut last_progress = Instant::now();
    let mut last_progress_rank: u32 = 0;
    let mut neighbor_set: Vec<u32> = Vec::with_capacity(64);

    loop {
        let next = pq.pop();
        if inside && next.map_or(true, |(Reverse(p), _)| p > REGION_PRIORITY) {
            inside = false;
            top = n - next_rank as usize;
            pq.clear();
            pq.extend((0..n).filter(|&v| !contracted[v]).map(|v| (Reverse(current_priority[v]), v as u32)));
            continue;
        }
        let Some((Reverse(p_old), v)) = next else { break };
        if contracted[v as usize] || inside && border[v as usize] {
            continue;
        }
        if p_old != current_priority[v as usize] {
            continue;
        }
        let new_shortcuts = contract_vertex(&mut fwd, &mut bwd, &contracted, v, &mut wstate);
        contracted[v as usize] = true;
        rank[v as usize] = next_rank;
        next_rank += 1;
        total_shortcuts += new_shortcuts as u64;

        neighbor_set.clear();
        for &(u, _, _, _) in &bwd[v as usize] {
            if !contracted[u as usize] {
                neighbor_set.push(u);
            }
        }
        for &(u, _, _, _) in &fwd[v as usize] {
            if !contracted[u as usize] {
                neighbor_set.push(u);
            }
        }
        neighbor_set.sort_unstable();
        neighbor_set.dedup();
        for &u in &neighbor_set {
            deleted_neighbors[u as usize] += 1;
            let p_u = if edge_diff {
                edge_diff_priority(&fwd, &bwd, &contracted, &deleted_neighbors, u, &mut wstate)
            } else {
                degree_priority(&fwd, &bwd, u)
            };
            current_priority[u as usize] = p_u;
            pq.push((Reverse(p_u), u));
        }

        if last_progress.elapsed().as_secs_f64() > 3.0 {
            let pct = next_rank as f64 / n as f64 * 100.0;
            let rate = (next_rank - last_progress_rank) as f64
                / last_progress.elapsed().as_secs_f64();
            println!(
                "[ch] {:.1}%  rank={}/{}  shortcuts={}  ({:.0} v/s)",
                pct, next_rank, n, total_shortcuts, rate
            );
            last_progress = Instant::now();
            last_progress_rank = next_rank;
        }
    }
    let preprocess_secs = t_total.elapsed().as_secs_f64();
    println!(
        "[ch] preprocessing done: {:.1} s, {} shortcuts ({:.2}× original m)",
        preprocess_secs,
        total_shortcuts,
        (total_shortcuts as f64 + g.m() as f64) / g.m() as f64
    );

    // ---- Build augmented CSR from fwd[] and bwd[] ----
    // For each vertex sort so that upward edges (rank[target] > rank[u])
    // come FIRST. up_count_fwd[u] = number of upward edges.
    let m_aug: usize = fwd.iter().map(|v| v.len()).sum();

    let mut head_fwd = vec![0u32; n + 1];
    let mut head_bwd = vec![0u32; n + 1];
    for u in 0..n {
        head_fwd[u + 1] = fwd[u].len() as u32;
        head_bwd[u + 1] = bwd[u].len() as u32;
    }
    for u in 1..=n {
        head_fwd[u] += head_fwd[u - 1];
        head_bwd[u] += head_bwd[u - 1];
    }

    let mut edge_to_fwd = vec![0u32; m_aug];
    let mut edge_w_fwd = vec![0.0f32; m_aug];
    let mut edge_dist_fwd_vec: Vec<f32> = if has_dist { vec![0.0; m_aug] } else { Vec::new() };
    let mut via_fwd = vec![u32::MAX; m_aug];
    let mut up_count_fwd = vec![0u32; n];

    for u in 0..n {
        let mut adj = std::mem::take(&mut fwd[u]);
        let ru = rank[u];
        adj.sort_by_key(|&(v, _, _, _)| !(rank[v as usize] > ru));
        let off = head_fwd[u] as usize;
        let mut up = 0u32;
        for (i, &(v, w, d, via)) in adj.iter().enumerate() {
            edge_to_fwd[off + i] = v;
            edge_w_fwd[off + i] = w;
            if has_dist {
                edge_dist_fwd_vec[off + i] = d;
            }
            via_fwd[off + i] = via;
            if rank[v as usize] > ru {
                up += 1;
            }
        }
        up_count_fwd[u] = up;
    }

    let mut edge_to_bwd = vec![0u32; m_aug];
    let mut edge_w_bwd = vec![0.0f32; m_aug];
    let mut edge_dist_bwd_vec: Vec<f32> = if has_dist { vec![0.0; m_aug] } else { Vec::new() };
    let mut via_bwd = vec![u32::MAX; m_aug];
    let mut up_count_bwd = vec![0u32; n];

    for u in 0..n {
        let mut adj = std::mem::take(&mut bwd[u]);
        let ru = rank[u];
        adj.sort_by_key(|&(v, _, _, _)| !(rank[v as usize] > ru));
        let off = head_bwd[u] as usize;
        let mut up = 0u32;
        for (i, &(v, w, d, via)) in adj.iter().enumerate() {
            edge_to_bwd[off + i] = v;
            edge_w_bwd[off + i] = w;
            if has_dist {
                edge_dist_bwd_vec[off + i] = d;
            }
            via_bwd[off + i] = via;
            if rank[v as usize] > ru {
                up += 1;
            }
        }
        up_count_bwd[u] = up;
    }

    // ---- Rank-ordered renumbering (SSSPCH1B layout) ----
    //
    // Renumber vertices so that new_id 0 has the highest rank and new_id n-1
    // the lowest. After this, every CSR section starts with the data for
    // the topmost vertices in the hierarchy. Since CH queries traverse
    // upward, those bytes are touched on essentially every query — placing
    // them at low file offsets means they cluster on the same OS pages and
    // an LRU-bounded page cache naturally keeps them resident.
    let t_reorder = Instant::now();
    let mut perm: Vec<u32> = (0..n as u32).collect();
    perm.sort_by_key(|&v| std::cmp::Reverse(rank[v as usize]));
    // perm[new_id] = old_id;  inv[old_id] = new_id
    let mut inv = vec![0u32; n];
    for (new_id, &old_id) in perm.iter().enumerate() {
        inv[old_id as usize] = new_id as u32;
    }

    let mut new_head_fwd = vec![0u32; n + 1];
    let mut new_head_bwd = vec![0u32; n + 1];
    let mut new_up_count_fwd = vec![0u32; n];
    let mut new_up_count_bwd = vec![0u32; n];
    let mut new_rank = vec![0u32; n];
    for new_id in 0..n {
        let old_id = perm[new_id] as usize;
        let deg_f = head_fwd[old_id + 1] - head_fwd[old_id];
        let deg_b = head_bwd[old_id + 1] - head_bwd[old_id];
        new_head_fwd[new_id + 1] = deg_f;
        new_head_bwd[new_id + 1] = deg_b;
        new_up_count_fwd[new_id] = up_count_fwd[old_id];
        new_up_count_bwd[new_id] = up_count_bwd[old_id];
        new_rank[new_id] = rank[old_id];
    }
    for u in 1..=n {
        new_head_fwd[u] += new_head_fwd[u - 1];
        new_head_bwd[u] += new_head_bwd[u - 1];
    }

    let mut new_edge_to_fwd = vec![0u32; m_aug];
    let mut new_edge_w_fwd = vec![0.0f32; m_aug];
    let mut new_via_fwd = vec![u32::MAX; m_aug];
    let mut new_edge_to_bwd = vec![0u32; m_aug];
    let mut new_edge_w_bwd = vec![0.0f32; m_aug];
    let mut new_via_bwd = vec![u32::MAX; m_aug];
    let mut new_edge_dist_fwd: Vec<f32> = if has_dist { vec![0.0; m_aug] } else { Vec::new() };
    let mut new_edge_dist_bwd: Vec<f32> = if has_dist { vec![0.0; m_aug] } else { Vec::new() };

    for new_id in 0..n {
        let old_id = perm[new_id] as usize;
        let s_old = head_fwd[old_id] as usize;
        let e_old = head_fwd[old_id + 1] as usize;
        let s_new = new_head_fwd[new_id] as usize;
        for (i, k) in (s_old..e_old).enumerate() {
            new_edge_to_fwd[s_new + i] = inv[edge_to_fwd[k] as usize];
            new_edge_w_fwd[s_new + i] = edge_w_fwd[k];
            if has_dist {
                new_edge_dist_fwd[s_new + i] = edge_dist_fwd_vec[k];
            }
            let via = via_fwd[k];
            new_via_fwd[s_new + i] = if via == u32::MAX {
                u32::MAX
            } else {
                inv[via as usize]
            };
        }

        let s_old = head_bwd[old_id] as usize;
        let e_old = head_bwd[old_id + 1] as usize;
        let s_new = new_head_bwd[new_id] as usize;
        for (i, k) in (s_old..e_old).enumerate() {
            new_edge_to_bwd[s_new + i] = inv[edge_to_bwd[k] as usize];
            new_edge_w_bwd[s_new + i] = edge_w_bwd[k];
            if has_dist {
                new_edge_dist_bwd[s_new + i] = edge_dist_bwd_vec[k];
            }
            let via = via_bwd[k];
            new_via_bwd[s_new + i] = if via == u32::MAX {
                u32::MAX
            } else {
                inv[via as usize]
            };
        }
    }

    println!(
        "[ch] rank-ordered layout: {:.2} s",
        t_reorder.elapsed().as_secs_f64()
    );

    let h = ContractionHierarchy {
        graph_fwd: CsrGraph {
            n,
            head: new_head_fwd.into(),
            edge_to: new_edge_to_fwd.into(),
            edge_w: new_edge_w_fwd.into(),
        },
        graph_bwd: CsrGraph {
            n,
            head: new_head_bwd.into(),
            edge_to: new_edge_to_bwd.into(),
            edge_w: new_edge_w_bwd.into(),
        },
        up_count_fwd: new_up_count_fwd.into(),
        up_count_bwd: new_up_count_bwd.into(),
        rank: new_rank.into(),
        via_fwd: new_via_fwd.into(),
        via_bwd: new_via_bwd.into(),
        edge_dist_fwd: new_edge_dist_fwd.into(),
        edge_dist_bwd: new_edge_dist_bwd.into(),
        perm: inv.into(),
    };
    (h, top)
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
    /// which takes as long again, or in part from `ends`.
    pub(crate) fn meet(&mut self, ch: &ContractionHierarchy, srcs: &[Seed], dsts: &[Seed]) -> Option<Meeting> {
        self.run(ch, srcs, dsts, 0.0, &mut Vec::new())
    }

    /// First two nodes of the path, and the last two in reverse; the second is
    /// missing when the path is a single node.
    pub(crate) fn ends(&self, ch: &ContractionHierarchy, m: Meeting) -> [(u32, Option<u32>); 2] {
        let (fwd, bwd) = (&self.fwd.labels, &self.bwd.labels);
        // Climb to the seed; the last step taken from it, as (seed, edge, to).
        let climb = |labels: &[Label], i: u32| {
            let (mut l, mut step) = (labels[i as usize], None);
            while l.parent != NONE {
                let up = labels[l.parent as usize];
                step = Some((up.node, l.edge as usize, l.node));
                l = up;
            }
            (l.node, step)
        };
        let ((first, out), (last, back)) = (climb(fwd, m.f), climb(bwd, m.b));
        // The step that reached the meeting point.
        let top = |labels: &[Label], i: u32| {
            let l = labels[i as usize];
            (l.parent != NONE).then(|| (labels[l.parent as usize].node, l.edge as usize, l.node))
        };
        let f = (&ch.graph_fwd, &ch.up_count_fwd[..], &ch.via_fwd[..]);
        let b = (&ch.graph_bwd, &ch.up_count_bwd[..], &ch.via_bwd[..]);
        let second = out.map(|s| hop(f, s, true)).or_else(|| top(bwd, m.b).map(|s| hop(b, s, false)));
        let before = back.map(|s| hop(b, s, true)).or_else(|| top(fwd, m.f).map(|s| hop(f, s, false)));
        [(first, second), (last, before)]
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

/// The node next to one end of an edge `(from, edge, to)` once unpacked: next
/// to `from` if `start`, otherwise next to `to`.
fn hop(
    (g, up_count, via): (&CsrGraph, &[u32], &[u32]),
    (mut from, mut edge, mut to): (u32, usize, u32),
    start: bool,
) -> u32 {
    loop {
        let v = via[edge];
        let inner = match (v, start) {
            (u32::MAX, _) => None,
            (_, true) => find_edge(g, up_count, from, v, false),
            (_, false) => find_edge(g, up_count, v, to, true),
        };
        match (inner, start) {
            (Some(e), true) => (edge, to) = (e, v),
            (Some(e), false) => (edge, from) = (e, v),
            // Not a shortcut, or one whose halves are missing.
            (None, true) => return if v == u32::MAX { to } else { v },
            (None, false) => return if v == u32::MAX { from } else { v },
        }
    }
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
    hops: Vec<u32>,
    timestamp: Vec<u64>,
    current_ts: u64,
    heap: Vec<HItem3>,
    touched: Vec<u32>, // to reset only the touched ones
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
            dist: vec![f32::INFINITY; n],
            hops: vec![0; n],
            timestamp: vec![0; n],
            current_ts: 0,
            heap: Vec::new(),
            touched: Vec::new(),
        }
    }

    /// Returns true if there's a path from `src` to `target` (avoiding `exclude`)
    /// of length ≤ `limit`, using at most `hops_limit` edges.
    fn search(
        &mut self,
        fwd: &[Vec<(u32, f32, f32, u32)>],
        contracted: &[bool],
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
        self.hops[src as usize] = 0;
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
                if w == exclude || contracted[w as usize] {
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
                    self.hops[w as usize] = top.h + 1;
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
    contracted: &[bool],
    v: u32,
    wstate: &mut WitnessState,
) -> usize {
    let v_us = v as usize;
    let mut added = 0usize;
    for &(u, wuv, _, _) in &bwd[v_us] {
        if u == v || contracted[u as usize] {
            continue;
        }
        for &(w, wvw, _, _) in &fwd[v_us] {
            if w == v || w == u || contracted[w as usize] {
                continue;
            }
            let shortcut_w = wuv + wvw;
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
            if wstate.search(fwd, contracted, u, w, v, shortcut_w, WITNESS_HOPS_LIMIT) {
                continue;
            }
            added += 1;
        }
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
    contracted: &[bool],
    deleted_neighbors: &[u32],
    v: u32,
    wstate: &mut WitnessState,
) -> i32 {
    let shortcuts = simulate_contract(fwd, bwd, contracted, v, wstate) as i32;
    let din = bwd[v as usize]
        .iter()
        .filter(|&&(u, _, _, _)| !contracted[u as usize])
        .count() as i32;
    let dout = fwd[v as usize]
        .iter()
        .filter(|&&(u, _, _, _)| !contracted[u as usize])
        .count() as i32;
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
    contracted: &[bool],
    v: u32,
    wstate: &mut WitnessState,
) -> usize {
    let v_us = v as usize;
    let bwd_v = bwd[v_us].clone();
    let fwd_v = fwd[v_us].clone();

    let mut max_out_w: f32 = 0.0;
    for &(_, w, _, _) in &fwd_v {
        if w > max_out_w {
            max_out_w = w;
        }
    }

    let mut added = 0usize;
    for &(u, wuv, duv, _) in &bwd_v {
        if u == v || contracted[u as usize] {
            continue;
        }
        let limit_global = wuv + max_out_w;
        let _ = limit_global;
        for &(w, wvw, dvw, _) in &fwd_v {
            if w == v || w == u || contracted[w as usize] {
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
                contracted,
                u,
                w,
                v,
                shortcut_w,
                WITNESS_HOPS_LIMIT,
            );
            if has_witness {
                continue;
            }
            update_or_add(&mut fwd[u as usize], w, shortcut_w, shortcut_d, v);
            update_or_add(&mut bwd[w as usize], u, shortcut_w, shortcut_d, v);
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

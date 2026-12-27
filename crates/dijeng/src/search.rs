//! The upward CH search every query is made of: point-to-point routes, the
//! N×N engine (`mmm`) and map matching all start here.
//!
//! A search starts from one or more *seeds* — `(node, seconds, metres)` — so a
//! point in the middle of a road is simply two seeds, one per direction, with
//! the time it takes to reach each end.
//!
//! Search spaces are ~10³ nodes on graphs of 10⁶–10⁹, so labels live in a small
//! open-addressing table instead of arrays over the whole graph: no
//! per-query or per-thread memory proportional to the map.

use crate::ch::ContractionHierarchy;
use crate::graph::CsrGraph;

/// A place to start (or end) a search: CH-internal node, and what it costs to
/// get there from the actual point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seed {
    pub node: u32,
    pub dur: f32,
    pub dist: f32,
}

impl Seed {
    pub fn at(node: u32) -> Seed {
        Seed { node, dur: 0.0, dist: 0.0 }
    }
}

/// One direction of the hierarchy.
#[derive(Clone, Copy)]
pub struct Side<'a> {
    pub up: &'a CsrGraph,
    pub up_count: &'a [u32],
    /// Metres per edge; empty when the hierarchy has no distance channel.
    pub dist: &'a [f32],
    opp: &'a CsrGraph,
    opp_count: &'a [u32],
}

impl<'a> Side<'a> {
    pub fn forward(ch: &'a ContractionHierarchy) -> Side<'a> {
        Side {
            up: &ch.graph_fwd,
            up_count: &ch.up_count_fwd,
            dist: &ch.edge_dist_fwd,
            opp: &ch.graph_bwd,
            opp_count: &ch.up_count_bwd,
        }
    }
    pub fn backward(ch: &'a ContractionHierarchy) -> Side<'a> {
        Side {
            up: &ch.graph_bwd,
            up_count: &ch.up_count_bwd,
            dist: &ch.edge_dist_bwd,
            opp: &ch.graph_fwd,
            opp_count: &ch.up_count_fwd,
        }
    }
    #[inline]
    pub fn edges(&self, v: u32) -> std::ops::Range<usize> {
        let s = self.up.head[v as usize] as usize;
        s..s + self.up_count[v as usize] as usize
    }
}

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Label {
    pub node: u32,
    pub dur: f32,
    pub dist: f32,
    /// Label it was reached from (index into `labels`), `NONE` for seeds.
    pub parent: u32,
    /// Edge it was reached by.
    pub edge: u32,
}

/// Reusable state of one search direction.
pub struct Search {
    /// Hash table of indices into `labels`; `NONE` = free. Power-of-two size.
    table: Vec<u32>,
    shift: u32,
    pub labels: Vec<Label>,
    heap: Vec<(f32, u32)>,
}

impl Default for Search {
    fn default() -> Self {
        Self::new()
    }
}

impl Search {
    pub fn new() -> Search {
        Search { table: vec![NONE; 1 << 12], shift: 32 - 12, labels: Vec::new(), heap: Vec::new() }
    }

    pub fn start(&mut self, seeds: &[Seed]) {
        if self.labels.len() * 8 > self.table.len() {
            self.table.fill(NONE);
        } else {
            for i in 0..self.labels.len() {
                // Clear exactly the slots in use: walk each label's probe run.
                let mut s = self.slot(self.labels[i].node);
                while self.table[s] != NONE {
                    self.table[s] = NONE;
                    s = (s + 1) & (self.table.len() - 1);
                }
            }
        }
        self.labels.clear();
        self.heap.clear();
        for s in seeds {
            self.relax(s.node, s.dur, s.dist, NONE, NONE);
        }
    }

    #[inline]
    fn slot(&self, node: u32) -> usize {
        (node.wrapping_mul(0x9E37_79B1) >> self.shift) as usize
    }

    #[inline]
    fn find(&self, node: u32) -> Result<u32, usize> {
        let mask = self.table.len() - 1;
        let mut s = self.slot(node);
        loop {
            let i = self.table[s];
            if i == NONE {
                return Err(s);
            }
            if self.labels[i as usize].node == node {
                return Ok(i);
            }
            s = (s + 1) & mask;
        }
    }

    #[inline]
    pub fn get(&self, node: u32) -> Option<&Label> {
        self.find(node).ok().map(|i| &self.labels[i as usize])
    }

    #[inline]
    pub fn lookup(&self, node: u32) -> Option<(u32, Label)> {
        self.find(node).ok().map(|i| (i, self.labels[i as usize]))
    }

    #[inline]
    fn relax(&mut self, node: u32, dur: f32, dist: f32, parent: u32, edge: u32) {
        let new = Label { node, dur, dist, parent, edge };
        let i = match self.find(node) {
            Ok(i) => {
                if self.labels[i as usize].dur <= dur {
                    return;
                }
                self.labels[i as usize] = new;
                i
            }
            Err(slot) => {
                let i = self.labels.len() as u32;
                self.table[slot] = i;
                self.labels.push(new);
                if self.labels.len() * 2 > self.table.len() {
                    self.grow();
                }
                i
            }
        };
        push(&mut self.heap, (dur, i));
    }

    #[cold]
    fn grow(&mut self) {
        let size = self.table.len() * 4;
        self.shift -= 2;
        self.table.clear();
        self.table.resize(size, NONE);
        for i in 0..self.labels.len() {
            let mut s = self.slot(self.labels[i].node);
            while self.table[s] != NONE {
                s = (s + 1) & (size - 1);
            }
            self.table[s] = i as u32;
        }
    }

    /// Time of the next node to settle.
    #[inline]
    pub fn next_time(&self) -> Option<f32> {
        self.heap.first().map(|h| h.0)
    }

    /// Settle the next node; returns its label index, or `None` when the queue
    /// entry was stale or the node is provably on no shortest path (stalled) —
    /// some higher node reaches it faster.
    #[inline]
    pub fn settle(&mut self, side: &Side, stall: bool) -> Option<u32> {
        let (d, i) = pop(&mut self.heap)?;
        let l = self.labels[i as usize];
        if d > l.dur {
            return None;
        }
        if stall {
            let s = side.opp.head[l.node as usize] as usize;
            for k in s..s + side.opp_count[l.node as usize] as usize {
                if let Some(x) = self.get(side.opp.edge_to[k]) {
                    if x.dur + side.opp.edge_w[k] < d {
                        return None;
                    }
                }
            }
        }
        for k in side.edges(l.node) {
            let m = side.dist.get(k).copied().unwrap_or(0.0);
            self.relax(side.up.edge_to[k], d + side.up.edge_w[k], l.dist + m, i, k as u32);
        }
        Some(i)
    }
}

/// Exact times from any node to a fixed set of targets: one search back from
/// the targets, then each node's answer from those of the nodes above it,
/// worked out when first asked for ("CH potentials", Strasser & Zeitz 2021).
/// For searches with rules of their own that want a perfect lower bound.
pub struct ToGo<'a> {
    down: Side<'a>,
    back: Search,
    known: std::collections::HashMap<u32, f32>,
    todo: Vec<u32>,
}

impl<'a> ToGo<'a> {
    pub fn new(ch: &'a ContractionHierarchy, targets: &[Seed]) -> Self {
        let mut back = Search::new();
        back.start(targets);
        let side = Side::backward(ch);
        while back.next_time().is_some() {
            back.settle(&side, false);
        }
        ToGo { down: Side::forward(ch), back, known: Default::default(), todo: Vec::new() }
    }

    /// Seconds from CH node `v` to the nearest target; infinite if none.
    pub fn secs(&mut self, v: u32) -> f32 {
        self.todo.push(v);
        while let Some(&u) = self.todo.last() {
            if !self.known.contains_key(&u) {
                let mut best = self.back.get(u).map_or(f32::INFINITY, |l| l.dur);
                let waiting = self.todo.len();
                for k in self.down.edges(u) {
                    let to = self.down.up.edge_to[k];
                    match self.known.get(&to) {
                        Some(h) => best = best.min(h + self.down.up.edge_w[k]),
                        None => self.todo.push(to),
                    }
                }
                if self.todo.len() > waiting {
                    continue;
                }
                self.known.insert(u, best);
            }
            self.todo.pop();
        }
        self.known[&v]
    }
}

#[inline]
fn push(h: &mut Vec<(f32, u32)>, item: (f32, u32)) {
    let mut i = h.len();
    h.push(item);
    while i > 0 {
        let p = (i - 1) / 4;
        if h[p].0 <= item.0 {
            break;
        }
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

#[inline]
fn pop(h: &mut Vec<(f32, u32)>) -> Option<(f32, u32)> {
    let last = h.pop()?;
    let Some(&top) = h.first() else { return Some(last) };
    let n = h.len();
    let mut i = 0;
    loop {
        let c = 4 * i + 1;
        if c >= n {
            break;
        }
        let mut m = c;
        for j in c + 1..(c + 4).min(n) {
            if h[j].0 < h[m].0 {
                m = j;
            }
        }
        if h[m].0 >= last.0 {
            break;
        }
        h[i] = h[m];
        i = m;
    }
    h[i] = last;
    Some(top)
}

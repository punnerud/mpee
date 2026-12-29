//! Cost-aware matrix broker (Stage A).
//!
//! When the travel-time matrix comes from a **paid/limited** provider, buying
//! the full N×N is wasteful: the solver only ever reads each node's K-nearest
//! (granular neighbourhood) plus depot rows. This broker wraps any
//! [`CellSource`] and:
//!
//!  1. computes a free Haversine prior to RANK candidates,
//!  2. buys EXACTLY the "skeleton" cells the solver will read — each node's
//!     `K_buy = granular_k + margin` nearest, the depot rows/cols, and a set of
//!     farthest-point landmark rows/cols (exact → no quality loss on what local
//!     search consults),
//!  3. DERIVES every other (long-range) cell with a min-plus bridge over the
//!     bought landmark rows/cols — `base(i,j) = minₗ d(i,l)+d(l,j)` — falling
//!     back to the Haversine estimate where no landmark path exists,
//!  4. gates derivation behind a triangle-inequality sanity check on the bought
//!     cells; if the data is badly non-metric it keeps the Haversine fill.
//!
//! The broker is itself a [`MatrixSource`], so it drops into
//! [`crate::solver::build_matrix`] transparently. Stage B adds a persistent
//! cell DB + frequency prune; Stage C adds PySpell pricing; Stage D adds batched
//! providers + a user surface; **Stage E1** adds temporal profiles.
//!
//! **Temporal profiles + congestion/uncertainty (Stage E1).** Travel times vary
//! by time-of-day and weekday, and some arcs deviate from "normal" (queues,
//! incidents) more than others. Set [`BrokerPolicy::departure`] to a
//! [`DepartureProfile`] (a weekday class + hour) and the broker keys the cell DB
//! by that window and bakes, per known arc, `mean + uncertainty_weight · std`
//! into the **static** matrix: the typical travel time for that window plus a
//! penalty proportional to how much the arc deviates from normal, so the solver
//! (unchanged — the O(1) local search still sees a static matrix) routes around
//! high-variance corridors and secures reliable ones. Weekday classes merge
//! Mon–Fri, so one representative workday's hourly profile is **reused offline**
//! for every weekday at that hour — buy a little live congestion once, replay it
//! for free. This is intentionally a static matrix *per departure window*; true
//! time-dependent (intra-route) travel times (TDVRP) would disable the fast
//! local search and are out of scope here.
//!
//! **Provider-agnostic.** The broker wraps ANY [`CellSource`] — the offline
//! `HaversineMatrix`, an `OsrmClient`, the `GoogleDistanceMatrix` (per-element
//! billing — where buying only the skeleton is a direct money saving), or your
//! own endpoint. They all reuse the same per-origin batching
//! ([`crate::matrix::per_origin_fetch`]); a new provider just supplies a row
//! fetcher. Google is one example, not a dependency.
//!
//! **Compressed graph + partial delay overlay (design note).** The base provider
//! can be a *compressed offline graph* (dijeng CH / a matcodec `.mtz`), giving
//! free, complete free-flow distances; the paid provider is then queried only for
//! a *partial "delay" overlay* on the cells that matter (hubs, congested
//! corridors — ranked by the frequency counter), and the broker fills the rest
//! from the offline base. That is the bridge to the temporal/forecast stage:
//! buy a little live congestion, reuse it offline across similar days.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use crate::constraint::Verdict;
use crate::error::Result;
use crate::matrix::{CellRequest, CellSource, HaversineMatrix, Matrix, MatrixSource};

/// A compiled cost/policy function over [`BrokerVars`] — produced by
/// `crate::pyspell::compile_broker_rust` (or any closure). The broker prices a
/// batch with it and trims buying to stay under `buy_budget`.
pub type BrokerCostFn = dyn Fn(&BrokerVars) -> Verdict + Send + Sync;

mod cell_db;
pub use cell_db::{CellDb, CellStat, TimeBucket};

/// Variables a PySpell cost/policy expression sees (the `broker.*` namespace).
/// Fed to a compiled spell to price a batch, cap a budget, or decide buy/derive.
/// (Stage C — see `crate::pyspell::compile_broker_rust`.)
#[derive(Debug, Clone, Copy)]
pub struct BrokerVars {
    /// Number of locations in this solve.
    pub n: i64,
    /// Cells in the batch being priced.
    pub batch_size: i64,
    /// Provider price tier (0 = base).
    pub tier: i64,
    /// Remaining buy budget before this batch.
    pub budget_remaining: f64,
    /// Cells already known (DB hits) this solve.
    pub cells_known: i64,
    /// How many times the candidate node has been seen across runs (frequency).
    pub crossing_count: i64,
    /// Straight-line km between the candidate pair (a cheap importance signal).
    pub haversine_km: f64,
    /// Departure hour-of-day (0–23) of the chosen window, or -1 when no temporal
    /// profile is set (Stage E1). Lets a cost spell buy live data only in rush
    /// hours and reuse the offline profile otherwise.
    pub departure_hour: i64,
    /// Weekday class of the chosen window: 0 = workday (Mon–Fri), 1 = weekend,
    /// or -1 when no temporal profile is set (Stage E1).
    pub weekday_class: i64,
}

impl Default for BrokerVars {
    fn default() -> Self {
        // The temporal fields default to -1 ("no profile set"), distinct from the
        // valid workday/midnight (0, 0) window, so a spell can branch on them.
        Self {
            n: 0,
            batch_size: 0,
            tier: 0,
            budget_remaining: 0.0,
            cells_known: 0,
            crossing_count: 0,
            haversine_km: 0.0,
            departure_hour: -1,
            weekday_class: -1,
        }
    }
}

/// Weekday class for a temporal profile (Stage E1). Mon–Fri are merged into one
/// `Workday` class so a single representative workday's hourly congestion profile
/// is reused offline for every weekday; the weekend is kept separate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeekdayClass {
    Workday,
    Weekend,
}

impl WeekdayClass {
    /// The DB/spell discriminant: 0 = workday, 1 = weekend.
    pub fn code(self) -> u8 {
        match self {
            WeekdayClass::Workday => 0,
            WeekdayClass::Weekend => 1,
        }
    }
    /// Class of an ISO weekday number (1 = Monday … 7 = Sunday).
    pub fn from_iso_weekday(dow: u8) -> Self {
        if dow >= 6 {
            WeekdayClass::Weekend
        } else {
            WeekdayClass::Workday
        }
    }
}

/// The departure window a temporal profile is built/queried for (Stage E1): a
/// weekday class plus an hour-of-day bucket. The broker keys the cell DB by this
/// window, so observing one workday's hourly cells lets every other workday at
/// the same hour be served offline (`offline_reuse`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepartureProfile {
    pub weekday_class: WeekdayClass,
    /// Hour-of-day bucket (0–23).
    pub hour: u8,
}

impl DepartureProfile {
    /// The `(weekday_class, hour)` bucket passed to the cell DB.
    fn bucket(self) -> (u8, u8) {
        (self.weekday_class.code(), self.hour)
    }
}

/// How aggressively to derive instead of buy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeriveMode {
    /// Buy the full matrix (baseline; no derivation). Useful for measurement.
    Off,
    /// Safe default: buy the skeleton exactly, derive only the cells the solver
    /// ignores.
    Skeleton,
}

/// Broker tuning. Defaults are the safe `Skeleton` policy.
#[derive(Debug, Clone)]
pub struct BrokerPolicy {
    /// Must be ≥ the solver's `granular_k` so every cell LS reads is bought.
    pub granular_k: usize,
    /// Extra neighbours bought on top of `granular_k` to absorb Haversine→true
    /// rank churn (the one quality knob).
    pub k_buy_margin: usize,
    pub derive: DeriveMode,
    /// Buy the depot's full row+column (index 0); it's on every route.
    pub buy_depot_full: bool,
    /// Number of farthest-point landmarks whose rows/cols are bought and used to
    /// derive the long-range cells.
    pub max_landmarks: usize,
    /// Frequency prune (Stage B): when > 0, skip BUYING long-range depot/landmark
    /// cells to a node seen fewer than this many times across runs (it's derived
    /// instead). 0 = off (safe default; never prunes). The K-nearest skeleton is
    /// never pruned, so local search always reads exact data.
    pub freq_threshold: u32,
    /// Hard cap on what may be spent buying cells, priced by the broker's
    /// `cost_fn` (Stage C). When the skeleton's buy cost would exceed this, the
    /// buy list is trimmed — keeping the K-nearest prefix (LS-critical) and
    /// demoting the rest to derivation. `None` = no cap (safe default). Requires
    /// a `cost_fn` (see `BrokerMatrixSource::with_cost_fn`).
    pub buy_budget: Option<f64>,
    /// Provider price tier passed to the cost spell.
    pub tier: i64,
    /// Temporal profile (Stage E1): the departure window to build/query the cell
    /// DB for. `Some` keys cells by `(weekday_class, hour)` and bakes the learned
    /// per-window mean travel time (plus an uncertainty penalty) into the static
    /// matrix. `None` = today's time-agnostic behaviour (Stages A–D).
    pub departure: Option<DepartureProfile>,
    /// Congestion/uncertainty weight (Stage E1): the matrix cell for a known arc
    /// becomes `mean_dur + uncertainty_weight · std_dur`, so arcs that deviate
    /// from "normal" (high variance — queues/incidents) cost more and the solver
    /// routes around them. `0` = bake the plain mean (no penalty; safe default).
    pub uncertainty_weight: f64,
    /// Offline reuse (Stage E1): with a warm temporal profile, serve the chosen
    /// window entirely from the DB and buy nothing new (the killer cost-saver —
    /// one workday's data answers every similar day). Informational; the actual
    /// reuse happens whenever a cell is already in the DB for the window.
    pub offline_reuse: bool,
}

impl Default for BrokerPolicy {
    fn default() -> Self {
        Self {
            granular_k: 20, // matches SolverConfig default
            k_buy_margin: 10,
            derive: DeriveMode::Skeleton,
            buy_depot_full: true,
            max_landmarks: 32,
            freq_threshold: 0,
            buy_budget: None,
            tier: 0,
            departure: None,
            uncertainty_weight: 0.0,
            offline_reuse: false,
        }
    }
}

/// What the last `build()` did — for measurement and the cost-vs-quality gate.
#[derive(Debug, Clone, Copy, Default)]
pub struct BrokerStats {
    pub n: usize,
    pub cells_total: usize,  // n*n
    pub cells_bought: usize, // requested from the provider (DB misses)
    pub db_hits: usize,      // skeleton cells served free from the persistent DB
    pub cells_derived: usize,
    pub landmarks: usize,
    /// True when the bought sub-matrix passed the triangle-inequality check and
    /// min-plus derivation was used; false ⇒ Haversine fill only.
    pub metric_ok: bool,
    /// Temporal hotspots (Stage E1): skeleton cells whose learned travel-time
    /// std-dev is a large fraction of the mean — congestion/uncertainty zones the
    /// uncertainty penalty steers the solver around. 0 without a temporal profile
    /// or a warm DB.
    pub hotspots: usize,
}

impl BrokerStats {
    pub fn saved_fraction(&self) -> f64 {
        if self.cells_total == 0 {
            return 0.0;
        }
        1.0 - self.cells_bought as f64 / self.cells_total as f64
    }
}

/// Wraps a paid/limited [`CellSource`], buying few cells and deriving the rest.
pub struct BrokerMatrixSource<S: CellSource> {
    inner: S,
    policy: BrokerPolicy,
    db: Option<Mutex<CellDb>>,
    cost_fn: Option<Arc<BrokerCostFn>>,
    stats: Mutex<BrokerStats>,
}

impl<S: CellSource> BrokerMatrixSource<S> {
    pub fn new(inner: S, policy: BrokerPolicy) -> Self {
        Self { inner, policy, db: None, cost_fn: None, stats: Mutex::new(BrokerStats::default()) }
    }

    /// With a persistent cell DB: bought cells are reused across runs and a
    /// per-node frequency counter accrues (Stage B). The DB is flushed at the
    /// end of each `build()`.
    pub fn with_db(inner: S, policy: BrokerPolicy, db: CellDb) -> Self {
        Self {
            inner,
            policy,
            db: Some(Mutex::new(db)),
            cost_fn: None,
            stats: Mutex::new(BrokerStats::default()),
        }
    }

    /// Attach a compiled cost/policy function (Stage C) used to price buys
    /// against `policy.buy_budget`. See `crate::pyspell::compile_broker_rust`.
    pub fn with_cost_fn(mut self, cost_fn: Arc<BrokerCostFn>) -> Self {
        self.cost_fn = Some(cost_fn);
        self
    }

    /// Stats from the most recent `build()`.
    pub fn last_stats(&self) -> BrokerStats {
        *self.stats.lock().unwrap()
    }

    fn k_buy(&self) -> usize {
        self.policy.granular_k + self.policy.k_buy_margin
    }
}

impl<S: CellSource> MatrixSource for BrokerMatrixSource<S> {
    /// Whole, from the provider: what is bought and remembered is the first
    /// profile's.
    fn build_for(&self, profile: &str, coords: &[[f64; 2]]) -> Result<Option<Matrix>> {
        self.inner.build_for(profile, coords)
    }

    fn build(&self, coords: &[[f64; 2]]) -> Result<Matrix> {
        let n = coords.len();
        // Tiny problems, or Off mode: just buy everything.
        if self.policy.derive == DeriveMode::Off || n <= self.k_buy() + 2 {
            let m = self.inner.build(coords)?;
            *self.stats.lock().unwrap() = BrokerStats {
                n,
                cells_total: n * n,
                cells_bought: n * n,
                db_hits: 0,
                cells_derived: 0,
                landmarks: 0,
                metric_ok: true,
                hotspots: 0,
            };
            return Ok(m);
        }

        // 1. Free Haversine prior (used to rank candidates + as the fallback).
        let prior = HaversineMatrix::default().build(coords)?;

        // 2. Skeleton selection: K_buy nearest per node + depot + landmark rows/cols.
        let landmarks = pick_landmarks(&prior, self.policy.max_landmarks);
        let req = self.skeleton(&prior, &landmarks, coords);

        // Assemble from the prior; we overwrite bought/known cells with truth.
        let mut dur = prior.durations.clone();
        let mut dist = prior.distances.clone();
        let mut bought: HashSet<u64> = HashSet::with_capacity(req.pairs.len());

        // Temporal window (Stage E1): the (weekday_class, hour) bucket the cell DB
        // is keyed by, or None for the time-agnostic Stages A–D behaviour.
        let when: cell_db::TimeBucket = self.policy.departure.map(|d| d.bucket());
        let w = self.policy.uncertainty_weight;
        // Bake a known cell's statistics into the static matrix: the typical
        // travel time plus a congestion/uncertainty penalty proportional to how
        // much it deviates from "normal". With no history (count<=1) std=0, so
        // this is just the mean — graceful degradation to Stage A/B.
        let bake = |s: cell_db::CellStat| -> i32 { (s.mean_dur as f64 + w * s.std_dur).round() as i32 };

        // 3a. Serve known cells free from the persistent DB; the rest go to fetch.
        let mut to_fetch: Vec<(u32, u32)> = Vec::with_capacity(req.pairs.len());
        let mut db_hits = 0usize;
        let mut hotspots = 0usize;
        if let Some(m) = &self.db {
            let db = m.lock().unwrap();
            for &(i, j) in &req.pairs {
                if let Some(s) = db.get(coords[i as usize], coords[j as usize], when) {
                    let idx = i as usize * n + j as usize;
                    dur[idx] = bake(s);
                    if let Some(o) = dist.as_mut() { o[idx] = s.mean_dist; }
                    if is_hotspot(&s) { hotspots += 1; }
                    bought.insert(cell_key(i, j));
                    db_hits += 1;
                } else {
                    to_fetch.push((i, j));
                }
            }
        } else {
            to_fetch.extend_from_slice(&req.pairs);
        }

        // 3a-bis. Budget trim (Stage C): if a cost_fn + buy_budget are set and the
        // miss list would exceed the budget, keep the largest affordable prefix
        // (K-nearest comes first in `req.pairs`, so the LS-critical cells survive)
        // and demote the rest to derivation.
        if let (Some(budget), Some(cf)) = (self.policy.buy_budget, &self.cost_fn) {
            let (dep_hour, dep_class) = match self.policy.departure {
                Some(d) => (d.hour as i64, d.weekday_class.code() as i64),
                None => (-1, -1),
            };
            let full = to_fetch.len();
            if batch_cost(cf.as_ref(), full, n, self.policy.tier, budget, db_hits, dep_hour, dep_class) > budget {
                let (mut lo, mut hi) = (0usize, full);
                while lo < hi {
                    let mid = (lo + hi + 1) / 2;
                    if batch_cost(cf.as_ref(), mid, n, self.policy.tier, budget, db_hits, dep_hour, dep_class) <= budget {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                to_fetch.truncate(lo);
            }
        }

        // 3b. Buy the misses from the provider.
        let fetch_req = CellRequest { pairs: to_fetch };
        let resp = self.inner.fetch_cells(coords, &fetch_req)?;
        let cells_bought = fetch_req.pairs.len();
        for (k, &(i, j)) in fetch_req.pairs.iter().enumerate() {
            let idx = i as usize * n + j as usize;
            dur[idx] = resp.dur[k];
            if let (Some(out), Some(rd)) = (dist.as_mut(), resp.dist.as_ref()) {
                out[idx] = rd[k];
            }
            bought.insert(cell_key(i, j));
        }

        // 3c. Persist freshly bought cells (a new observation in this window) +
        // bump node frequencies, then flush. Re-reading the accumulated stat and
        // baking it back means a freshly bought cell carries any congestion/
        // uncertainty learned on earlier days, not just today's single sample.
        if let Some(m) = &self.db {
            let mut db = m.lock().unwrap();
            for (k, &(i, j)) in fetch_req.pairs.iter().enumerate() {
                let mm = resp.dist.as_ref().map(|x| x[k]).unwrap_or(0);
                let (ci, cj) = (coords[i as usize], coords[j as usize]);
                db.observe(ci, cj, when, resp.dur[k], mm);
                if let Some(s) = db.get(ci, cj, when) {
                    let idx = i as usize * n + j as usize;
                    dur[idx] = bake(s);
                    if let Some(o) = dist.as_mut() { o[idx] = s.mean_dist; }
                    if is_hotspot(&s) { hotspots += 1; }
                }
            }
            let mut seen_nodes: HashSet<u32> = HashSet::new();
            for &(i, j) in &req.pairs {
                if seen_nodes.insert(i) { db.bump_node(coords[i as usize]); }
                if seen_nodes.insert(j) { db.bump_node(coords[j as usize]); }
            }
            db.flush();
        }

        for i in 0..n {
            dur[i * n + i] = 0;
            if let Some(d) = dist.as_mut() {
                d[i * n + i] = 0;
            }
        }

        // 4. Derive the unbought cells via the landmark min-plus bridge, if the
        //    bought data looks metric. Otherwise keep the Haversine fill.
        let metric_ok = metric_check(&dur, n, &landmarks, &bought);
        let mut cells_derived = 0;
        if metric_ok {
            derive_min_plus(&mut dur, n, &landmarks, &bought, &mut cells_derived);
            if let Some(d) = dist.as_mut() {
                let mut _c = 0;
                derive_min_plus(d, n, &landmarks, &bought, &mut _c);
            }
        }

        *self.stats.lock().unwrap() = BrokerStats {
            n,
            cells_total: n * n,
            cells_bought,
            db_hits,
            cells_derived,
            landmarks: landmarks.len(),
            metric_ok,
            hotspots,
        };
        Ok(Matrix::new(n, dur, dist))
    }
}

impl<S: CellSource> BrokerMatrixSource<S> {
    /// Build the must-buy cell set: each node's K_buy nearest (by the Haversine
    /// prior), the depot row+col, and every landmark's row+col. With a warm DB
    /// and `freq_threshold > 0`, long-range depot/landmark cells to rarely-seen
    /// nodes are skipped (derived instead); the K-nearest skeleton is never
    /// pruned, so local search always reads exact data.
    fn skeleton(&self, prior: &Matrix, landmarks: &[u32], coords: &[[f64; 2]]) -> CellRequest {
        let n = prior.n;
        let k = self.k_buy().min(n.saturating_sub(1));
        let mut set: HashSet<u64> = HashSet::new();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let push = |i: u32, j: u32, set: &mut HashSet<u64>, pairs: &mut Vec<(u32, u32)>| {
            if i != j && set.insert(cell_key(i, j)) {
                pairs.push((i, j));
            }
        };

        // K_buy nearest per node (by prior duration) — always bought.
        let mut buf: Vec<(i32, u32)> = Vec::with_capacity(n);
        for i in 0..n {
            buf.clear();
            for j in 0..n {
                if j != i {
                    buf.push((prior.durations[i * n + j], j as u32));
                }
            }
            if buf.len() > k {
                buf.select_nth_unstable_by_key(k - 1, |x| x.0);
                buf.truncate(k);
            }
            for &(_, j) in &buf {
                push(i as u32, j, &mut set, &mut pairs);
                push(j, i as u32, &mut set, &mut pairs); // both directions
            }
        }

        // Frequency prune for long-range depot/landmark cells: skip the far node
        // when it's been seen < T times across runs (rare = a one-off house).
        let t = self.policy.freq_threshold;
        let rare: Vec<bool> = if t > 0 {
            if let Some(m) = &self.db {
                let db = m.lock().unwrap();
                (0..n).map(|i| db.node_seen(coords[i]) < t).collect()
            } else {
                vec![false; n]
            }
        } else {
            vec![false; n]
        };

        // Depot row + column (index 0).
        if self.policy.buy_depot_full {
            for j in 0..n {
                if !rare[j] {
                    push(0, j as u32, &mut set, &mut pairs);
                    push(j as u32, 0, &mut set, &mut pairs);
                }
            }
        }

        // Landmark rows + columns (needed for min-plus derivation).
        for &l in landmarks {
            for j in 0..n {
                if !rare[j] {
                    push(l, j as u32, &mut set, &mut pairs);
                    push(j as u32, l, &mut set, &mut pairs);
                }
            }
        }

        CellRequest { pairs }
    }
}

#[inline]
fn cell_key(i: u32, j: u32) -> u64 {
    ((i as u64) << 32) | j as u64
}

/// A skeleton cell is a temporal hotspot (Stage E1) when its learned travel-time
/// std-dev is a meaningful fraction of the mean (≥15%) over ≥2 observations — a
/// congestion/uncertainty zone the uncertainty penalty steers the solver around.
#[inline]
fn is_hotspot(s: &cell_db::CellStat) -> bool {
    s.count >= 2 && s.std_dur >= 0.15 * (s.mean_dur as f64).max(1.0)
}

/// Price a batch of `batch` cells via the cost spell. Penalty → its value;
/// Feasible → free; Infeasible → unaffordable (∞).
fn batch_cost(
    cf: &BrokerCostFn,
    batch: usize,
    n: usize,
    tier: i64,
    budget: f64,
    known: usize,
    dep_hour: i64,
    dep_class: i64,
) -> f64 {
    let vars = BrokerVars {
        n: n as i64,
        batch_size: batch as i64,
        tier,
        budget_remaining: budget,
        cells_known: known as i64,
        departure_hour: dep_hour,
        weekday_class: dep_class,
        ..Default::default()
    };
    match cf(&vars) {
        Verdict::Penalty(x) => x,
        Verdict::Feasible => 0.0,
        Verdict::Infeasible => f64::INFINITY,
    }
}

/// Farthest-point landmark sampling on the prior (greedy max-min).
fn pick_landmarks(prior: &Matrix, l: usize) -> Vec<u32> {
    let n = prior.n;
    let l = l.min(n);
    if l == 0 {
        return Vec::new();
    }
    let sym = |i: usize, j: usize| -> i64 {
        (prior.durations[i * n + j] as i64 + prior.durations[j * n + i] as i64) / 2
    };
    // start at the point with the largest row-max (an extreme)
    let mut i0 = 0usize;
    let mut best = i64::MIN;
    for i in 0..n {
        let mut rm = i64::MIN;
        for j in 0..n {
            rm = rm.max(sym(i, j));
        }
        if rm > best {
            best = rm;
            i0 = i;
        }
    }
    let mut chosen = vec![i0 as u32];
    let mut mind: Vec<i64> = (0..n).map(|i| sym(i, i0)).collect();
    while chosen.len() < l {
        let mut nxt = 0usize;
        let mut bv = i64::MIN;
        for i in 0..n {
            if mind[i] > bv {
                bv = mind[i];
                nxt = i;
            }
        }
        if chosen.contains(&(nxt as u32)) {
            break;
        }
        chosen.push(nxt as u32);
        for i in 0..n {
            let s = sym(i, nxt);
            if s < mind[i] {
                mind[i] = s;
            }
        }
    }
    chosen
}

/// Sanity check that the bought cells respect the triangle inequality through
/// landmarks: `d(i,j) <= d(i,l)+d(l,j)` for bought (i,j). Many large violations
/// ⇒ non-metric data where min-plus derivation would underestimate, so derive
/// only when violations are rare.
fn metric_check(dur: &[i32], n: usize, landmarks: &[u32], bought: &HashSet<u64>) -> bool {
    if landmarks.is_empty() {
        return false;
    }
    let mut checked = 0usize;
    let mut violations = 0usize;
    'outer: for &(i, j) in bought_pairs(bought).iter() {
        if i == j {
            continue;
        }
        let dij = dur[i as usize * n + j as usize] as i64;
        for &l in landmarks {
            if l == i || l == j {
                continue;
            }
            let via = dur[i as usize * n + l as usize] as i64
                + dur[l as usize * n + j as usize] as i64;
            checked += 1;
            // tolerance: rounding + 1% slack
            if dij > via + 2 + dij / 100 {
                violations += 1;
            }
            if checked >= 5000 {
                break 'outer;
            }
        }
    }
    checked == 0 || (violations as f64) / (checked as f64) < 0.02
}

fn bought_pairs(bought: &HashSet<u64>) -> Vec<(u32, u32)> {
    bought
        .iter()
        .take(2000)
        .map(|&k| ((k >> 32) as u32, (k & 0xffff_ffff) as u32))
        .collect()
}

/// Fill unbought cells with `min over landmarks of d(i,l)+d(l,j)` (an upper
/// bound on the true distance; directional, so asymmetric data is fine). Cells
/// with no usable landmark path keep their (Haversine) value.
fn derive_min_plus(
    dur: &mut [i32],
    n: usize,
    landmarks: &[u32],
    bought: &HashSet<u64>,
    derived: &mut usize,
) {
    if landmarks.is_empty() {
        return;
    }
    // Snapshot landmark rows/cols (all bought) so we don't read partially-updated cells.
    let lrows: Vec<Vec<i32>> = landmarks
        .iter()
        .map(|&l| dur[l as usize * n..l as usize * n + n].to_vec())
        .collect();
    let lcols: Vec<Vec<i32>> = landmarks
        .iter()
        .map(|&l| (0..n).map(|i| dur[i * n + l as usize]).collect())
        .collect();
    for i in 0..n {
        for j in 0..n {
            if i == j || bought.contains(&cell_key(i as u32, j as u32)) {
                continue;
            }
            let mut base = i64::MAX;
            for a in 0..landmarks.len() {
                let v = lcols[a][i] as i64 + lrows[a][j] as i64; // d(i,l)+d(l,j)
                if v < base {
                    base = v;
                }
            }
            if base < i64::MAX {
                dur[i * n + j] = base.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                *derived += 1;
            }
        }
    }
}

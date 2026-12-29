//! Population-based Hybrid Genetic Search (Vidal/Prins) — CPU.
//!
//! This is the recombination lever the perturbation-based ILS cannot reach.
//! A warm-start hold test proved brooom's local search *holds* PyVRP's optima
//! at +0.00% but our search never *generates* a trajectory that reaches those
//! route structures. The missing mechanism is the classic HGS-CVRP triad:
//!
//!   giant tour (a permutation of all customers, no route delimiters)
//!     → **Split** (a Bellman DP that optimally partitions the giant tour into
//!        routes, deciding the route COUNT optimally for that ordering)
//!     → education (local search) + adaptive-penalty repair.
//!
//! Order crossover (OX) recombines two giant tours; Split turns the child
//! ordering into the cost-optimal multi-route solution. This is precisely the
//! global move ILS lacks — it reconstructs route partitions from scratch rather
//! than nudging an existing one.
//!
//! Scope (v1, gated): single-dimension capacity, job-only (no shipments),
//! no breaks / multi-trip, homogeneous fleet, time windows allowed. The caller
//! falls back to the existing search for anything outside this envelope, so this
//! is purely additive — best-of with the proven variants ⇒ non-regressing.

use crate::granular::Granular;
use crate::insertion::greedy_insertion_seeded;
use crate::local_search::{local_search, local_search_full};
use crate::matrix::Matrix;
use crate::problem::Problem;
use crate::solution::{evaluate_route, Route, Solution, TaskRef};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;
use web_time::Instant;

/// Education-depth escalation kill-switch for A/B comparison. Read per call
/// (once per generation) so tests can toggle it in-process.
fn edu_escalate_on() -> bool {
    std::env::var("BROOOM_NO_EDU_ESCALATE").is_err()
}

/// Escalation checkpoints as (generation, max-budget-fraction) pairs,
/// overridable via BROOOM_EDU_ESC="30:0.30,120:0.45,400:0.60" for tuning
/// sweeps without a rebuild. Any parse error falls back to the defaults;
/// an explicitly empty string means no escalation checkpoints.
fn edu_esc_schedule() -> Vec<(usize, f64)> {
    const DEFAULT: [(usize, f64); 3] = [(30, 0.30), (120, 0.45), (400, 0.60)];
    let Ok(raw) = std::env::var("BROOOM_EDU_ESC") else {
        return DEFAULT.to_vec();
    };
    if raw.trim().is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let Some((g, f)) = part.split_once(':') else {
            return DEFAULT.to_vec();
        };
        match (g.trim().parse::<usize>(), f.trim().parse::<f64>()) {
            (Ok(g), Ok(f)) if f.is_finite() => out.push((g, f)),
            _ => return DEFAULT.to_vec(),
        }
    }
    out
}

/// Whether this problem fits the v1 HGS envelope (see module docs). Outside it,
/// the caller keeps the proven search path.
pub fn hgs_applicable(problem: &Problem) -> bool {
    if problem.jobs.is_empty() || problem.vehicles.is_empty() {
        return false;
    }
    if !problem.shipments.is_empty() {
        return false;
    }
    if problem.any_multi_trip() {
        return false;
    }
    // Job-only: every task we Split is a plain Job. Reject backhaul-only mixes by
    // requiring deliveries (the Solomon-style envelope); pickups handled as load.
    if problem.vehicles.iter().any(|v| !v.breaks.is_empty()) {
        return false;
    }
    alike(problem) || kinds(problem).len() <= MOST_KINDS
}

/// Whether one Split cost model does for the whole fleet: identical capacity
/// and time window, so any vehicle can host any route at the same cost.
fn alike(problem: &Problem) -> bool {
    let v0 = &problem.vehicles[0];
    let cap0 = &v0.capacity;
    let tw0 = v0.time_window();
    problem.vehicles.iter().all(|v| {
        v.capacity == *cap0
            && v.profile == v0.profile
            && v.time_window().start == tw0.start
            && v.time_window().end == tw0.end
            && v.breaks.is_empty()
            && !v.is_multi_trip()
    })
}

/// With more kinds of vehicles than this, Split has too much to choose from.
const MOST_KINDS: usize = 8;

/// The vehicles, by index, grouped so that those in a group are alike in all
/// that matters to a route.
fn kinds(problem: &Problem) -> Vec<Vec<usize>> {
    // Where a job names its vehicles, no two of those are alike.
    let mut named: Vec<u64> = problem.jobs.iter().filter_map(|j| j.allowed_vehicles.as_ref()).flatten().copied().collect();
    named.sort_unstable();
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, v) in problem.vehicles.iter().enumerate() {
        let mut v = v.clone();
        if named.binary_search(&v.id).is_err() {
            v.id = 0;
        }
        v.description = None;
        let key = serde_json::to_string(&v).unwrap_or_else(|_| i.to_string());
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.1.push(i),
            None => groups.push((key, vec![i])),
        }
    }
    groups.into_iter().map(|g| g.1).collect()
}

/// The kinds of vehicles if there is more than one to tell apart.
fn mixed(problem: &Problem) -> Option<Vec<Vec<usize>>> {
    (!alike(problem)).then(|| kinds(problem))
}

/// Split for a fleet of several kinds: each route also gets a kind, of which
/// there are only so many. The cheapest few ways to serve the first `j`
/// customers are kept, so the plan is good rather than the best there is.
fn split_mixed(tour: &[usize], problem: &Problem, matrix: &Matrix, kinds: &[Vec<usize>]) -> Option<Solution> {
    const KEPT: usize = 6;
    #[derive(Clone)]
    struct Way {
        cost: f64,
        used: [u32; MOST_KINDS],
        /// Where its last route began, which way was gone there, and the kind.
        from: (usize, usize, usize),
    }
    let n = tour.len();
    let fast = split_fast_eligible(problem);
    let mut ways: Vec<Vec<Way>> = vec![Vec::new(); n + 1];
    ways[0].push(Way { cost: 0.0, used: [0; MOST_KINDS], from: (0, 0, 0) });
    let mut walks: Vec<SegWalk> = kinds.iter().map(|k| SegWalk::new(problem, matrix, &problem.vehicles[k[0]])).collect();
    let mut seg: Vec<TaskRef> = Vec::new();
    for i in 0..n {
        let (done, ahead) = ways.split_at_mut(i + 1);
        let here = &done[i];
        for (k, members) in kinds.iter().enumerate() {
            if here.iter().all(|w| w.used[k] as usize >= members.len()) {
                continue;
            }
            walks[k].reset();
            seg.clear();
            for j in i + 1..=n {
                let cost = if fast {
                    if !walks[k].append(tour[j - 1]) {
                        break;
                    }
                    walks[k].close()
                } else {
                    seg.push(TaskRef::Job(tour[j - 1]));
                    evaluate_route(problem, matrix, &problem.vehicles[members[0]], &seg).ok().map(|m| m.cost)
                };
                let Some(cost) = cost else { break };
                let there = &mut ahead[j - i - 1];
                for (w, way) in here.iter().enumerate().filter(|(_, w)| (w.used[k] as usize) < members.len()) {
                    let cost = way.cost + cost;
                    if there.len() == KEPT && cost >= there[KEPT - 1].cost {
                        continue;
                    }
                    let mut used = way.used;
                    used[k] += 1;
                    // No better than one that leaves as many of every kind.
                    if there.iter().any(|t| t.cost <= cost && (0..kinds.len()).all(|x| t.used[x] <= used[x])) {
                        continue;
                    }
                    there.retain(|t| t.cost < cost || (0..kinds.len()).any(|x| t.used[x] < used[x]));
                    let at = there.partition_point(|t| t.cost <= cost);
                    there.insert(at, Way { cost, used, from: (i, w, k) });
                    there.truncate(KEPT);
                }
            }
        }
    }
    let mut free: Vec<std::slice::Iter<usize>> = kinds.iter().map(|k| k.iter()).collect();
    let mut sol = Solution::default();
    let (mut j, mut w) = (n, 0);
    while j > 0 {
        let (i, before, k) = ways[j].get(w)?.from;
        let steps: Vec<TaskRef> = tour[i..j].iter().map(|&t| TaskRef::Job(t)).collect();
        let vehicle_idx = *free[k].next()?;
        let metrics = evaluate_route(problem, matrix, &problem.vehicles[vehicle_idx], &steps).ok()?;
        sol.routes.push(Route { vehicle_idx, steps, metrics });
        (j, w) = (i, before);
    }
    sol.routes.sort_by_key(|r| r.vehicle_idx);
    sol.recompute_summary(problem);
    Some(sol)
}

/// Flatten a solution into a giant tour: the job indices visited, route after
/// route, with route boundaries dropped. Only `TaskRef::Job` steps are kept
/// (the v1 envelope has no others). Unassigned jobs are appended so the giant
/// tour is a complete permutation of all jobs.
pub fn solution_to_giant_tour(sol: &Solution, problem: &Problem) -> Vec<usize> {
    let mut tour = Vec::with_capacity(problem.jobs.len());
    let mut seen = vec![false; problem.jobs.len()];
    for r in &sol.routes {
        for s in &r.steps {
            if let TaskRef::Job(j) = s {
                if !seen[*j] {
                    seen[*j] = true;
                    tour.push(*j);
                }
            }
        }
    }
    // Any job not in a route (unassigned / dropped) — append in index order so
    // Split still has every customer to place.
    for (j, &s) in seen.iter().enumerate() {
        if !s {
            tour.push(j);
        }
    }
    tour
}

/// **Split** — Prins/Vidal optimal partition of a giant tour into routes.
///
/// Builds the auxiliary shortest-path DP: `dp[j]` = min cost to serve the first
/// `j` customers of the tour using whole routes. An arc `(i → j)` means one
/// vehicle serves `tour[i..j]`. Both capacity and tail-TW infeasibility are
/// monotonic under append, so we break the inner extension as soon as a
/// segment turns infeasible.
///
/// Arc relaxation has two engines:
///   - **incremental** (the default inside the HGS envelope): per anchor `i`,
///     extending the segment by one customer updates a forward state (time,
///     load prefix extrema, travel/distance/service totals) in O(1) and mirrors
///     `evaluate_route`'s verdict + cost exactly. This is the Split hot path —
///     the eval-based engine re-walked the whole segment per extension, making
///     Split O(L) per arc instead of O(1) and capping HGS generations.
///   - **eval** (fallback): full `evaluate_route` per extension, used whenever
///     a feature outside the mirrored envelope is active (custom dimensions,
///     soft mode, code constraints, precedence, breaks).
///
/// The backtracked routes are ALWAYS re-validated by `evaluate_route`, so the
/// evaluator remains the authority for whatever Solution leaves this function.
///
/// Returns `None` if no feasible partition exists within the fleet size, or if
/// the optimal partition needs more routes than vehicles available.
pub fn split(tour: &[usize], problem: &Problem, matrix: &Matrix) -> Option<Solution> {
    split_for(tour, problem, matrix, mixed(problem).as_deref())
}

fn split_for(tour: &[usize], problem: &Problem, matrix: &Matrix, kinds: Option<&[Vec<usize>]>) -> Option<Solution> {
    if let Some(kinds) = kinds {
        return split_mixed(tour, problem, matrix, kinds);
    }
    let use_fast = split_fast_eligible(problem)
        && std::env::var("BROOOM_NO_FAST_SPLIT").is_err();
    split_with_engine(tour, problem, matrix, use_fast)
}

/// Reference Split that always uses the full-evaluator arc engine. Exposed for
/// equivalence tests (`tests/genetic_split.rs`) — not part of the public API.
#[doc(hidden)]
pub fn split_reference(tour: &[usize], problem: &Problem, matrix: &Matrix) -> Option<Solution> {
    split_with_engine(tour, problem, matrix, false)
}

/// The incremental arc engine mirrors `evaluate_route` exactly only when none
/// of the features it doesn't model are active. (Breaks/multi-trip/shipments
/// are already excluded by `hgs_applicable`; these are the rest.)
fn split_fast_eligible(problem: &Problem) -> bool {
    !crate::dimension::has_dimensions()
        && !crate::solution::soft_is_active()
        && !crate::constraint::has_constraints()
        && problem.precedence.is_empty()
        && problem.vehicles.iter().all(|v| v.breaks.is_empty())
}

fn split_with_engine(
    tour: &[usize],
    problem: &Problem,
    matrix: &Matrix,
    fast: bool,
) -> Option<Solution> {
    let n = tour.len();
    if n == 0 {
        return Some(Solution::default());
    }
    let fleet = problem.vehicles.len();
    let veh = &problem.vehicles[0]; // all alike, see `split_for`

    const INF: f64 = f64::INFINITY;
    let mut dp = vec![INF; n + 1];
    let mut pred = vec![0usize; n + 1];
    let mut nroutes = vec![usize::MAX; n + 1]; // routes used to reach j (for fleet cap)
    dp[0] = 0.0;
    nroutes[0] = 0;

    let mut relax = |dp: &mut Vec<f64>, pred: &mut Vec<usize>, nroutes: &mut Vec<usize>,
                     i: usize, j: usize, seg_cost: f64| {
        let cand = dp[i] + seg_cost;
        let cand_routes = nroutes[i] + 1;
        // Prefer lower cost; among equal cost prefer fewer routes.
        if cand < dp[j] - 1e-9 || (cand <= dp[j] + 1e-9 && cand_routes < nroutes[j]) {
            dp[j] = cand;
            pred[j] = i;
            nroutes[j] = cand_routes;
        }
    };

    if fast {
        let mut walk = SegWalk::new(problem, matrix, veh);
        for i in 0..n {
            if dp[i] == INF {
                continue;
            }
            walk.reset();
            for j in (i + 1)..=n {
                if !walk.append(tour[j - 1]) {
                    break; // monotonic: longer segment stays infeasible
                }
                match walk.close() {
                    Some(cost) => relax(&mut dp, &mut pred, &mut nroutes, i, j, cost),
                    None => break, // mirror of the eval engine: closing failure breaks too
                }
            }
        }
    } else {
        let mut seg: Vec<TaskRef> = Vec::with_capacity(32);
        for i in 0..n {
            if dp[i] == INF {
                continue;
            }
            seg.clear();
            for j in (i + 1)..=n {
                seg.push(TaskRef::Job(tour[j - 1]));
                match evaluate_route(problem, matrix, veh, &seg) {
                    Ok(m) => relax(&mut dp, &mut pred, &mut nroutes, i, j, m.cost),
                    Err(_) => break, // monotonic: longer segment stays infeasible
                }
            }
        }
    }

    if dp[n] == INF || nroutes[n] > fleet {
        return None;
    }

    // Backtrack the boundaries into routes, assigning distinct vehicles.
    let mut bounds = Vec::new();
    let mut j = n;
    while j > 0 {
        let i = pred[j];
        bounds.push((i, j));
        j = i;
    }
    bounds.reverse();

    let mut sol = Solution::default();
    for (vehicle_idx, (a, b)) in bounds.into_iter().enumerate() {
        let steps: Vec<TaskRef> = tour[a..b].iter().map(|&t| TaskRef::Job(t)).collect();
        let v = &problem.vehicles[vehicle_idx.min(fleet - 1)];
        match evaluate_route(problem, matrix, v, &steps) {
            Ok(metrics) => sol.routes.push(Route { vehicle_idx, steps, metrics }),
            Err(_) => return None, // shouldn't happen (segment was feasible on veh0)
        }
    }
    sol.recompute_summary(problem);
    Some(sol)
}

/// Incremental forward state for one Split segment (a candidate route serving
/// `tour[i..j]`). `append` extends the segment by one customer in O(1) per
/// capacity dimension; `close` adds the return-to-depot leg and the end-of-route
/// checks without mutating the walk, returning the route cost.
///
/// This mirrors `evaluate_route` for the envelope admitted by
/// `split_fast_eligible` + `hgs_applicable`: plain jobs, single trip, hard mode,
/// no breaks / custom dimensions / code constraints / precedence. The cost
/// formula and every arithmetic step (incl. the `f64` rounding of speed-scaled
/// arcs and the order of the cost summation) are copied from the evaluator so
/// the DP sees bit-identical segment costs.
///
/// Capacity over a growing segment: the evaluator loads the vehicle with the
/// FULL segment's deliveries up front, so appending customer `j` raises the
/// load at *every* earlier position by `delivery_j`. We therefore track, per
/// dimension, the running net flow after each served stop
/// (`net = pickups − deliveries` so far) and its prefix max/min; with
/// `d_total` = sum of all deliveries in the segment the evaluator's checks
/// become:
///   - start:      d_total ≤ cap
///   - mid (peak): d_total + net_max ≤ cap
///   - no negative: d_total + net_min ≥ 0
struct SegWalk<'a> {
    problem: &'a Problem,
    matrix: &'a Matrix,
    veh: &'a crate::problem::Vehicle,
    dim: usize,
    speed: f64,
    vw: crate::problem::TimeWindow,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    // walk state
    t: i64,
    prev: Option<usize>,
    travel: i64,
    distance: i64,
    service: i64,
    tasks: usize,
    seen_backhaul: bool,
    d_total: Vec<i64>,
    net: Vec<i64>,
    net_max: Vec<i64>,
    net_min: Vec<i64>,
}

/// Matrix legs at/above this are the routing engine's "no path" sentinel
/// (mirror of `solution::UNREACHABLE_LEG`, which is private).
const UNREACHABLE_LEG: i64 = 100_000_000;

impl<'a> SegWalk<'a> {
    fn new(problem: &'a Problem, matrix: &'a Matrix, veh: &'a crate::problem::Vehicle) -> Self {
        let dim = problem.capacity_dim().max(veh.capacity.len()).max(1);
        let start_idx = veh
            .start
            .as_ref()
            .and_then(|l| l.index)
            .or_else(|| veh.end.as_ref().and_then(|l| l.index));
        let end_idx = veh.end.as_ref().and_then(|l| l.index).or(start_idx);
        let vw = veh.time_window();
        Self {
            problem,
            matrix: matrix.of(veh),
            veh,
            dim,
            speed: veh.speed_factor.max(0.01),
            vw,
            start_idx,
            end_idx,
            t: vw.start,
            prev: start_idx,
            travel: 0,
            distance: 0,
            service: 0,
            tasks: 0,
            seen_backhaul: false,
            d_total: vec![0; dim],
            net: vec![0; dim],
            net_max: vec![i64::MIN; dim],
            net_min: vec![i64::MAX; dim],
        }
    }

    fn reset(&mut self) {
        self.t = self.vw.start;
        self.prev = self.start_idx;
        self.travel = 0;
        self.distance = 0;
        self.service = 0;
        self.tasks = 0;
        self.seen_backhaul = false;
        for v in &mut self.d_total {
            *v = 0;
        }
        for v in &mut self.net {
            *v = 0;
        }
        for v in &mut self.net_max {
            *v = i64::MIN;
        }
        for v in &mut self.net_min {
            *v = i64::MAX;
        }
    }

    /// Extend the segment with job `job_idx`. Returns false when the extended
    /// segment is infeasible (the caller must stop extending this anchor, the
    /// same break the eval engine takes).
    fn append(&mut self, job_idx: usize) -> bool {
        let task = TaskRef::Job(job_idx);
        let job = task.description(self.problem);
        if !self.veh.has_skills(task.skills(self.problem)) {
            return false;
        }
        if !job.allows_vehicle(self.veh.id) {
            return false;
        }
        let Some(here) = job.location.index else {
            return false;
        };

        // Backhaul ordering (linehaul-before-backhaul on a route).
        let backhaul = !job.pickup.is_empty() && job.delivery.is_empty();
        if backhaul {
            self.seen_backhaul = true;
        } else if !job.delivery.is_empty() && self.seen_backhaul {
            return false;
        }

        // Travel arc.
        if let Some(p) = self.prev {
            let raw = self.matrix.duration(p, here);
            if raw as i64 >= UNREACHABLE_LEG {
                return false;
            }
            let dur = ((raw as f64) * self.speed).round() as i64;
            self.t += dur;
            self.travel += dur;
            self.distance += self.matrix.distance(p, here);
        }

        // Setup, release, time window — same order as the evaluator.
        let do_setup = match self.prev {
            Some(p) => p != here && job.setup > 0,
            None => job.setup > 0,
        };
        if do_setup {
            self.t += job.setup;
        }
        if self.t < job.release {
            self.t = job.release;
        }
        let Some(tw) = crate::solution::pick_time_window(&job.time_windows, self.t) else {
            return false;
        };
        if self.t < tw.start {
            self.t = tw.start;
        }
        if self.t > tw.end {
            return false;
        }
        self.t += job.service;
        self.service += job.service;

        // Capacity: fold this job into the totals, then re-check the whole
        // segment via the prefix extrema (O(dim)).
        for i in 0..self.dim {
            let d = job.delivery.get(i).copied().unwrap_or(0);
            let p = job.pickup.get(i).copied().unwrap_or(0);
            self.d_total[i] += d;
            self.net[i] += p - d;
            if self.net[i] > self.net_max[i] {
                self.net_max[i] = self.net[i];
            }
            if self.net[i] < self.net_min[i] {
                self.net_min[i] = self.net[i];
            }
        }
        for (i, &cap_i) in self.veh.capacity.iter().enumerate() {
            if i >= self.dim {
                break;
            }
            if self.d_total[i] > cap_i {
                return false; // capacity exceeded at route start
            }
            if self.d_total[i] + self.net_max[i] > cap_i {
                return false; // capacity exceeded mid-route
            }
        }
        for i in 0..self.dim {
            if self.d_total[i] + self.net_min[i] < 0 {
                return false; // negative load (over-delivery)
            }
        }

        self.tasks += 1;
        if let Some(max) = self.veh.max_tasks {
            if self.tasks > max {
                return false;
            }
        }
        self.prev = Some(here);
        true
    }

    /// Close the current segment as a complete route (return leg + end-of-route
    /// checks) WITHOUT mutating the walk. Returns the route cost, or `None`
    /// when closing is infeasible.
    fn close(&self) -> Option<f64> {
        let mut t = self.t;
        let mut travel = self.travel;
        let mut distance = self.distance;
        if let (Some(p), Some(e)) = (self.prev, self.end_idx) {
            let raw = self.matrix.duration(p, e);
            if raw as i64 >= UNREACHABLE_LEG {
                return None;
            }
            let dur = ((raw as f64) * self.speed).round() as i64;
            t += dur;
            travel += dur;
            distance += self.matrix.distance(p, e);
        }
        if t > self.vw.end {
            return None;
        }
        if let Some(max) = self.veh.max_travel_time {
            if travel > max {
                return None;
            }
        }
        if let Some(max) = self.veh.max_distance {
            if distance > max {
                return None;
            }
        }
        // Bit-identical to the evaluator's cost summation.
        let cost_travel = self.veh.fixed
            + (travel as f64) * (self.veh.per_hour / 3600.0).max(0.0) * self.veh.time_weight
            + (distance as f64) * self.veh.distance_weight
            + (self.service as f64) * 1e-6;
        let cost_span = ((t - self.vw.start) as f64) * self.veh.span_cost.max(0.0);
        Some(cost_travel + cost_span)
    }
}

/// Order crossover (OX) on two giant tours of the same job set. Copies a random
/// contiguous slice from `pa`, then fills the remaining positions with the jobs
/// of `pb` in their order, skipping those already taken. Produces a valid
/// permutation of all jobs.
pub fn order_crossover(pa: &[usize], pb: &[usize], rng: &mut ChaCha8Rng) -> Vec<usize> {
    let n = pa.len();
    if n <= 2 {
        return pa.to_vec();
    }
    let mut a = rng.gen_range(0..n);
    let mut b = rng.gen_range(0..n);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    let mut child = vec![usize::MAX; n];
    let mut taken = vec![false; n.max(1)];
    // Map job id → taken needs a set sized to max job id; jobs are 0..n indices
    // into problem.jobs, and the tour is a permutation of those, so `n` slots
    // (indexed by job id) is exactly right.
    let mut in_child = vec![false; n];
    for k in a..=b {
        child[k] = pa[k];
        in_child[pa[k]] = true;
    }
    let mut fill = (b + 1) % n;
    for off in 0..n {
        let src = pb[(b + 1 + off) % n];
        if !in_child[src] {
            child[fill] = src;
            in_child[src] = true;
            fill = (fill + 1) % n;
        }
    }
    let _ = &mut taken;
    debug_assert!(child.iter().all(|&x| x != usize::MAX));
    child
}

// ── SREX crossover (Nagata 2010, the VRPTW crossover PyVRP uses) ────────────
//
// Order crossover + Split recombines *orderings* — it deliberately forgets the
// parents' route partitions, which is the right global move for CVRP but
// discards exactly the structure time windows shape. SREX instead exchanges
// whole ROUTES: the child keeps parent A's unselected routes intact and
// adopts parent B's most-overlapping routes intact, so two good partial
// partitions recombine without being re-derived. Running both operators side
// by side gives the population the CVRP-style reshuffle AND the VRPTW-style
// structure exchange.

/// Give each route the kind of vehicle that suits it: to one that stands free,
/// or by two routes changing vehicles, as long as that is cheaper. The stops of
/// the routes that changed.
fn rehost(problem: &Problem, matrix: &Matrix, kinds: &[Vec<usize>], sol: &mut Solution) -> HashSet<TaskRef> {
    let of = |v: usize| kinds.iter().position(|k| k.contains(&v)).unwrap_or(0);
    // Each route's cost on each kind, if it can be driven.
    let costs: Vec<Vec<Option<crate::solution::RouteMetrics>>> = sol
        .routes
        .iter()
        .map(|r| kinds.iter().map(|k| evaluate_route(problem, matrix, &problem.vehicles[k[0]], &r.steps).ok()).collect())
        .collect();
    let mut on: Vec<usize> = sol.routes.iter().map(|r| of(r.vehicle_idx)).collect();
    let cost = |r: usize, k: usize| costs[r][k].as_ref().map_or(f64::INFINITY, |m| m.cost);
    if (0..on.len()).any(|r| costs[r][on[r]].is_none()) {
        return HashSet::new();
    }
    let mut free: Vec<Vec<usize>> =
        kinds.iter().map(|k| k.iter().copied().filter(|v| sol.routes.iter().all(|r| r.vehicle_idx != *v)).collect()).collect();
    let mut moved = vec![false; on.len()];
    loop {
        let mut best = (-1e-6, 0, 0, None);
        for a in 0..on.len() {
            for (k, _) in free.iter().enumerate().filter(|(k, f)| *k != on[a] && !f.is_empty()) {
                let d = cost(a, k) - cost(a, on[a]);
                if d < best.0 {
                    best = (d, a, k, None);
                }
            }
            for b in (0..a).filter(|&b| on[b] != on[a]) {
                let d = cost(a, on[b]) + cost(b, on[a]) - cost(a, on[a]) - cost(b, on[b]);
                if d < best.0 {
                    best = (d, a, on[b], Some(b));
                }
            }
        }
        let (_, a, k, other) = best;
        if best.0 >= -1e-6 {
            break;
        }
        let had = sol.routes[a].vehicle_idx;
        match other {
            Some(b) => {
                sol.routes[a].vehicle_idx = sol.routes[b].vehicle_idx;
                sol.routes[b].vehicle_idx = had;
                on[b] = on[a];
                moved[b] = true;
            }
            None => {
                sol.routes[a].vehicle_idx = free[k].pop().expect("one is free");
                free[on[a]].push(had);
            }
        }
        on[a] = k;
        moved[a] = true;
    }
    let mut stops = HashSet::new();
    for r in (0..on.len()).filter(|&r| moved[r]) {
        sol.routes[r].metrics = costs[r][on[r]].clone().expect("it can be driven");
        stops.extend(sol.routes[r].steps.iter().copied());
    }
    if !stops.is_empty() {
        sol.recompute_summary(problem);
    }
    stops
}

/// The vehicle not taken that drives this route for least.
fn cheapest_free(problem: &Problem, matrix: &Matrix, kinds: &[Vec<usize>], taken: &[bool], steps: &[TaskRef]) -> Option<usize> {
    kinds
        .iter()
        .filter_map(|k| k.iter().copied().find(|&v| !taken[v]))
        .filter_map(|v| Some((v, evaluate_route(problem, matrix, &problem.vehicles[v], steps).ok()?.cost)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(v, _)| v)
}

/// Selective route exchange on two job-only solutions (the v1 HGS envelope).
/// Returns `None` when the child cannot host every job within the fleet.
fn srex_crossover(
    pa: &Solution,
    pb: &Solution,
    problem: &Problem,
    matrix: &Matrix,
    kinds: Option<&[Vec<usize>]>,
    rng: &mut ChaCha8Rng,
) -> Option<Solution> {
    let na = pa.routes.len();
    let nb = pb.routes.len();
    if na == 0 || nb == 0 {
        return None;
    }
    let fleet = problem.vehicles.len();
    let frac = rng.gen_range(0.3..=0.6);
    let n_select = ((na as f64 * frac).round() as usize).clamp(1, na.min(nb));

    // 1. Random A-routes to give up.
    let mut a_idx: Vec<usize> = (0..na).collect();
    for k in 0..n_select {
        let j = rng.gen_range(k..na);
        a_idx.swap(k, j);
    }
    let a_selected = &a_idx[..n_select];
    let mut is_a_selected = vec![false; na];
    for &i in a_selected {
        is_a_selected[i] = true;
    }

    // 2. Job set of A's selected routes.
    let mut in_va = vec![false; problem.jobs.len()];
    for &i in a_selected {
        for s in &pa.routes[i].steps {
            if let TaskRef::Job(j) = s {
                in_va[*j] = true;
            }
        }
    }

    // 3. B-routes with the highest overlap with V_A.
    let mut overlap: Vec<(usize, usize)> = pb
        .routes
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let ov = r
                .steps
                .iter()
                .filter(|s| matches!(s, TaskRef::Job(j) if in_va[*j]))
                .count();
            (i, ov)
        })
        .collect();
    overlap.sort_by(|a, b| b.1.cmp(&a.1));
    let b_selected: Vec<usize> = overlap.into_iter().take(n_select).map(|(i, _)| i).collect();

    // 4. Child = A's unselected routes + B's selected routes, deduped (first
    // occurrence wins, so A's preserved structures keep their jobs).
    let mut seen = vec![false; problem.jobs.len()];
    let mut child_steps: Vec<(usize, Vec<TaskRef>)> = Vec::with_capacity(na);
    for (i, r) in pa.routes.iter().enumerate() {
        if is_a_selected[i] {
            continue;
        }
        let steps: Vec<TaskRef> = r
            .steps
            .iter()
            .filter(|s| matches!(s, TaskRef::Job(j) if !std::mem::replace(&mut seen[*j], true)))
            .copied()
            .collect();
        if !steps.is_empty() {
            child_steps.push((r.vehicle_idx, steps));
        }
    }
    for &i in &b_selected {
        let steps: Vec<TaskRef> = pb.routes[i]
            .steps
            .iter()
            .filter(|s| matches!(s, TaskRef::Job(j) if !std::mem::replace(&mut seen[*j], true)))
            .copied()
            .collect();
        if !steps.is_empty() {
            child_steps.push((pb.routes[i].vehicle_idx, steps));
        }
    }
    if child_steps.len() > fleet {
        return None;
    }

    // 5. Re-evaluate every child route on sequentially assigned vehicles or,
    // where they differ, on the one it had, if that is free. A deduped route can turn
    // infeasible only via... it can't: removing stops keeps a feasible route
    // feasible in this envelope (capacity shrinks, arrivals only get earlier).
    // Still, the evaluator stays the authority — bail rather than trust that.
    let mut sol = Solution::default();
    let mut taken = vec![false; if kinds.is_some() { fleet } else { 0 }];
    for (nth, (had, steps)) in child_steps.into_iter().enumerate() {
        let vehicle_idx = match kinds {
            Some(kinds) if taken[had] => cheapest_free(problem, matrix, kinds, &taken, &steps)?,
            Some(_) => had,
            None => nth,
        };
        if kinds.is_some() {
            taken[vehicle_idx] = true;
        }
        let veh = &problem.vehicles[vehicle_idx];
        let metrics = evaluate_route(problem, matrix, veh, &steps).ok()?;
        sol.routes.push(Route { vehicle_idx, steps, metrics });
    }

    // 6. Reinsert missing jobs (in A's selected but not B's selected),
    // largest demand first, each at its cheapest feasible position; open a
    // fresh route when nothing fits.
    let mut missing: Vec<usize> = (0..problem.jobs.len()).filter(|&j| !seen[j]).collect();
    missing.sort_by_key(|&j| -(problem.jobs[j].delivery.first().copied().unwrap_or(0)));
    // The O(1) insertion probe is hard-mode only; under soft penalties (the
    // infeasible-track offspring) scan positions with the full evaluator so a
    // penalised-late insertion is still representable.
    let soft = crate::solution::soft_is_active();
    for j in missing {
        let task = TaskRef::Job(j);
        let mut best: Option<(usize, usize, f64)> = None; // (route, pos, delta)
        if soft {
            let mut cand: Vec<TaskRef> = Vec::new();
            for (ri, route) in sol.routes.iter().enumerate() {
                let veh = &problem.vehicles[route.vehicle_idx];
                for pos in 0..=route.steps.len() {
                    cand.clear();
                    cand.extend_from_slice(&route.steps[..pos]);
                    cand.push(task);
                    cand.extend_from_slice(&route.steps[pos..]);
                    if let Ok(m) = evaluate_route(problem, matrix, veh, &cand) {
                        let d = m.cost - route.metrics.cost;
                        if best.map_or(true, |(_, _, bd)| d < bd) {
                            best = Some((ri, pos, d));
                        }
                    }
                }
            }
        } else {
            for (ri, route) in sol.routes.iter().enumerate() {
                let veh = &problem.vehicles[route.vehicle_idx];
                let Some(pre) = crate::eval::precompute(problem, matrix, veh, route.vehicle_idx, &route.steps) else {
                    continue;
                };
                for pos in 1..=route.steps.len() + 1 {
                    if let Some(d) = crate::eval::try_insert_single(&pre, problem, matrix, veh, pos, task) {
                        if best.map_or(true, |(_, _, bd)| d < bd) {
                            best = Some((ri, pos - 1, d));
                        }
                    }
                }
            }
        }
        match best {
            Some((ri, pos, _)) => {
                let veh = &problem.vehicles[sol.routes[ri].vehicle_idx];
                let mut steps = sol.routes[ri].steps.clone();
                steps.insert(pos, task);
                // The O(1) probe is a pre-filter; the evaluator confirms.
                let Ok(metrics) = evaluate_route(problem, matrix, veh, &steps) else {
                    return None;
                };
                sol.routes[ri].steps = steps;
                sol.routes[ri].metrics = metrics;
            }
            None => {
                let steps = vec![task];
                let vehicle_idx = match kinds {
                    Some(kinds) => cheapest_free(problem, matrix, kinds, &taken, &steps)?,
                    None => sol.routes.len(),
                };
                if vehicle_idx >= fleet {
                    return None;
                }
                if kinds.is_some() {
                    taken[vehicle_idx] = true;
                }
                let veh = &problem.vehicles[vehicle_idx];
                let metrics = evaluate_route(problem, matrix, veh, &steps).ok()?;
                sol.routes.push(Route { vehicle_idx, steps, metrics });
            }
        }
    }
    sol.recompute_summary(problem);
    Some(sol)
}

/// Re-evaluate a (possibly soft-mode-built) solution in HARD mode. Returns the
/// hard-metric solution when every route is feasible, `None` when any route
/// carries a real violation. Must be called with soft penalties DISARMED.
fn reevaluate_hard(problem: &Problem, matrix: &Matrix, sol: &Solution) -> Option<Solution> {
    let mut out = Solution::default();
    for r in &sol.routes {
        if r.steps.is_empty() {
            continue;
        }
        let veh = &problem.vehicles[r.vehicle_idx];
        let metrics = evaluate_route(problem, matrix, veh, &r.steps).ok()?;
        out.routes.push(Route { vehicle_idx: r.vehicle_idx, steps: r.steps.clone(), metrics });
    }
    out.unassigned = sol.unassigned.clone();
    out.recompute_summary(problem);
    Some(out)
}

// ── Population HGS ──────────────────────────────────────────────────────────

/// One population member: its educated solution plus the giant tour and edge
/// fingerprint used for recombination and diversity.
struct Indiv {
    tour: Vec<usize>,
    sol: Solution,
    cost: f64,
    edges: HashSet<(u32, u32)>,
    /// Vidal biased fitness: cost_rank + DIV·div_rank over the current
    /// population (lower = better). Recomputed by `recompute_fitness`; parents
    /// are tournament-selected on THIS, not raw cost, so a diverse-but-decent
    /// individual still breeds — the mechanism that keeps the population from
    /// collapsing onto one basin.
    fitness: f64,
}

/// Directed consecutive-job edges of a solution (depot = sentinel `u32::MAX`).
/// Used for the broken-pairs diversity distance, à la Vidal HGS.
fn edge_set(sol: &Solution) -> HashSet<(u32, u32)> {
    let mut e = HashSet::new();
    const DEPOT: u32 = u32::MAX;
    for r in &sol.routes {
        let mut prev = DEPOT;
        for s in &r.steps {
            if let TaskRef::Job(j) = s {
                let cur = *j as u32;
                e.insert((prev, cur));
                prev = cur;
            }
        }
        e.insert((prev, DEPOT));
    }
    e
}

/// Broken-pairs distance in [0,1]: share of edges the two solutions disagree on.
fn edge_distance(a: &HashSet<(u32, u32)>, b: &HashSet<(u32, u32)>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let diff = a.symmetric_difference(b).count();
    diff as f64 / (a.len() + b.len()) as f64
}

fn make_indiv(sol: Solution, problem: &Problem) -> Indiv {
    let tour = solution_to_giant_tour(&sol, problem);
    let cost = sol.summary.cost;
    let edges = edge_set(&sol);
    Indiv { tour, sol, cost, edges, fitness: 0.0 }
}

const DIV: f64 = 0.4; // diversity weight on the rank sum

/// Recompute every member's biased fitness (cost_rank + DIV·div_rank) over the
/// CURRENT population. O(n²) broken-pairs distances — cheap (n ≤ µ+λ) next to
/// one education. Returns the index of the best-cost member.
fn recompute_fitness(pop: &mut [Indiv]) -> usize {
    let n = pop.len();
    if n == 0 {
        return 0;
    }
    let mut diversity = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            if i != j {
                acc += edge_distance(&pop[i].edges, &pop[j].edges);
            }
        }
        diversity[i] = if n > 1 { acc / (n - 1) as f64 } else { 0.0 };
    }
    // cost rank (0 = cheapest)
    let mut by_cost: Vec<usize> = (0..n).collect();
    by_cost.sort_by(|&a, &b| pop[a].cost.partial_cmp(&pop[b].cost).unwrap());
    let mut cost_rank = vec![0usize; n];
    for (r, &idx) in by_cost.iter().enumerate() {
        cost_rank[idx] = r;
    }
    // diversity rank (0 = most diverse)
    let mut by_div: Vec<usize> = (0..n).collect();
    by_div.sort_by(|&a, &b| diversity[b].partial_cmp(&diversity[a]).unwrap());
    for (r, &idx) in by_div.iter().enumerate() {
        pop[idx].fitness = cost_rank[idx] as f64 + DIV * r as f64;
    }
    by_cost[0]
}


/// Education seeding for SREX children: routes inherited *verbatim* from a
/// parent were LS-converged there — only the rebuilt/mixed routes need
/// re-probing. Returns the UNSETTLED set (tasks in routes that match neither
/// parent), so education costs O(changed region), not O(N). OX+Split children
/// rebuild every route and keep full education.
fn srex_unsettled(
    child: &Solution,
    pa: &Solution,
    pb: &Solution,
) -> std::collections::HashSet<TaskRef> {
    let mut parent_routes: HashSet<&[TaskRef]> = HashSet::new();
    for r in pa.routes.iter().chain(pb.routes.iter()) {
        if !r.steps.is_empty() {
            parent_routes.insert(r.steps.as_slice());
        }
    }
    let mut unsettled = std::collections::HashSet::new();
    for r in &child.routes {
        if !r.steps.is_empty() && !parent_routes.contains(r.steps.as_slice()) {
            unsettled.extend(r.steps.iter().copied());
        }
    }
    unsettled
}

/// Cull `pop` down to `mu` survivors by Vidal biased fitness. The best-cost
/// member is always retained.
fn cull(pop: &mut Vec<Indiv>, mu: usize) {
    if pop.len() <= mu {
        return;
    }
    let best_cost_idx = recompute_fitness(pop);
    let n = pop.len();
    let mut scored: Vec<(f64, usize)> = (0..n).map(|i| (pop[i].fitness, i)).collect();
    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut keep: Vec<usize> = scored.iter().take(mu).map(|&(_, i)| i).collect();
    if !keep.contains(&best_cost_idx) {
        keep.pop();
        keep.push(best_cost_idx);
    }
    keep.sort_unstable();
    // Rebuild pop keeping only `keep` (in place, preserving order).
    let mut kept: Vec<Indiv> = Vec::with_capacity(keep.len());
    let mut ki = 0usize;
    for (i, ind) in pop.drain(..).enumerate() {
        if ki < keep.len() && keep[ki] == i {
            kept.push(ind);
            ki += 1;
        }
    }
    *pop = kept;
}

/// Binary-tournament parent index by biased fitness (lower wins). Falls back
/// to raw cost when fitness is stale-equal (e.g. right after init).
fn tournament(pop: &[Indiv], rng: &mut ChaCha8Rng) -> usize {
    let a = rng.gen_range(0..pop.len());
    let b = rng.gen_range(0..pop.len());
    let (fa, fb) = (pop[a].fitness, pop[b].fitness);
    if fa != fb {
        return if fa < fb { a } else { b };
    }
    if pop[a].cost <= pop[b].cost {
        a
    } else {
        b
    }
}

/// Shared elite pool for light island migration: islands publish every new
/// best and occasionally adopt someone else's. Kept tiny and pull-rare so it
/// cross-pollinates basins without homogenising the islands (seeding every
/// island with the same solution measurably hurt: +1–3% on R2/RC2).
pub struct MigrationPool {
    entries: std::sync::Mutex<Vec<(f64, Solution)>>,
}

impl MigrationPool {
    pub fn new() -> Self {
        Self { entries: std::sync::Mutex::new(Vec::new()) }
    }
    fn publish(&self, sol: &Solution) {
        let mut e = self.entries.lock().unwrap();
        let cost = sol.summary.cost;
        if e.iter().any(|(c, _)| (c - cost).abs() < 1e-6) {
            return; // already have this basin's representative
        }
        e.push((cost, sol.clone()));
        e.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        e.truncate(8);
    }
    fn pull(&self, worse_than: f64, rng: &mut ChaCha8Rng) -> Option<Solution> {
        let e = self.entries.lock().unwrap();
        let better: Vec<&(f64, Solution)> =
            e.iter().filter(|(c, _)| *c < worse_than - 1e-6).collect();
        if better.is_empty() {
            return None;
        }
        Some(better[rng.gen_range(0..better.len())].1.clone())
    }
}

impl Default for MigrationPool {
    fn default() -> Self {
        Self::new()
    }
}

/// Population Hybrid Genetic Search with giant-tour OX crossover + Split.
///
/// Returns the best hard-feasible solution found, or `None` if the problem is
/// outside the v1 envelope / Split never produced a feasible partition. Runs
/// until `deadline` (or a generation cap when no deadline is set), or until
/// `patience` generations in a row bring nothing better. `seeds` may
/// supply warm individuals (e.g. the multi-start best) to fold into the initial
/// population — they only help (best-of by cost).
pub fn solve_genetic(
    problem: &Problem,
    matrix: &Matrix,
    granular: Option<&Granular>,
    max_passes: usize,
    seed: u64,
    deadline: Option<Instant>,
    patience: usize,
    seeds: &[Solution],
    migration: Option<&MigrationPool>,
) -> Option<Solution> {
    if !hgs_applicable(problem) {
        return None;
    }
    let kinds = mixed(problem);
    let kinds = kinds.as_deref();
    // Force HARD mode for this island: education and Split must stay
    // hard-feasible. rayon reuses worker threads, so a prior ILS phase may have
    // left soft penalties armed on this thread — clear them or `evaluate_route`
    // would accept penalised-infeasible routes into the population.
    crate::solution::set_soft_penalties(None);
    // Arm the LS wall-clock: one education at n≥400 costs whole seconds, so an
    // education that starts just before the phase deadline would otherwise run
    // seconds past the user's time limit. Cleared at every return below.
    crate::local_search::set_ls_deadline(deadline);
    // An island is ONE rayon task among n_islands: its constructions must
    // probe serially, or the nested par_iter makes this thread steal other
    // islands' work while blocked in join (measured: islands stuck 5+ s
    // inside a single greedy construction). Cleared at every return below.
    crate::insertion::set_serial_probe(true);
    // Population sizing: Vidal's 25/40 now that incremental Split + the full
    // fast-LS operator set made education cheap (was 12/25 when cold education
    // was the budget). Overridable for A/B via BROOOM_HGS_MU / BROOOM_HGS_LAMBDA.
    let env_usize = |k: &str, d: usize| {
        std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
    };
    let mu = env_usize("BROOOM_HGS_MU", 25).max(2);
    let lambda = env_usize("BROOOM_HGS_LAMBDA", 40).max(1);
    let max_pop = mu + lambda;
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x6857_4753);

    // ── Initial population: diverse greedy seeds + any provided warm solutions,
    // each Split-normalised then educated. Init uses a CHEAP education (2 passes)
    // so it doesn't eat the whole budget — offspring get the full `max_passes`.
    // Deadline-aware so islands honour the shared wall-clock. ──────────────────
    let mut init_passes = max_passes.min(2);
    let past_deadline = |d: &Option<Instant>| d.map_or(false, |dd| Instant::now() >= dd);
    // Init must never eat the evolution budget: at larger n a full µ of
    // educated constructions can consume the whole phase (measured: n=200 @
    // 10s ran ZERO generations — all of SREX/OX never executed). Cap the fill
    // at 25 % of the phase budget; offspring grow the population back.
    let phase_start = Instant::now();
    let init_deadline = deadline
        .map(|d| phase_start + d.saturating_duration_since(phase_start).mul_f64(0.15));
    let mut pop: Vec<Indiv> = Vec::with_capacity(max_pop);
    let mut push_educated = |pop: &mut Vec<Indiv>, mut sol: Solution, passes: usize| {
        // Normalise through Split (optimal partition of this ordering) then educate.
        let tour = solution_to_giant_tour(&sol, problem);
        if let Some(s) = split_for(&tour, problem, matrix, kinds) {
            sol = s;
        }
        local_search(problem, matrix, &mut sol, passes, granular);
        if sol.unassigned.is_empty() {
            pop.push(make_indiv(sol, problem));
        }
    };
    // Scale-continuous init depth: measure what each push (Split + educate)
    // actually costs HERE instead of assuming the n≈100–200 economics the
    // constants were tuned on, and drop to Split-only construction (0 LS
    // passes) the moment the init window measurably cannot fit µ at the
    // current depth. A populated island with shallow members evolves; a deep
    // pair does not (measured n=400 @ 10 s: gens=0 pop=2, the exact
    // starvation signature the n=200 fix removed one scale down).
    let mut adapt_depth = |pop_len: usize, t0: Instant, init_passes: &mut usize| {
        if *init_passes == 0 {
            return;
        }
        if let Some(idl) = init_deadline {
            let per = t0.elapsed().as_secs_f64().max(1e-9);
            let room = idl.saturating_duration_since(Instant::now()).as_secs_f64();
            if pop_len + ((room / per) as usize) < mu {
                *init_passes = 0;
            }
        }
    };
    // The init window is also enforced as a HARD wall-clock on the education
    // itself: one Split + LS at n≥400 costs seconds, so a single seed push
    // could otherwise swallow the whole window before any measurement bites
    // (observed as a bimodal run distribution — islands at pop=1 after the
    // seed education alone). The phase deadline is re-armed for evolution.
    crate::local_search::set_ls_deadline(init_deadline.min(deadline));
    for s in seeds {
        // Keep the ILS seed VERBATIM as the island's anchor first: it is
        // already LS-converged, so the island's best can never fall below the
        // ILS result even when the Split+educate variant below gets
        // deadline-cut mid-education (a cut Split re-partition is damage
        // without repair, measurably worse than the seed it came from).
        if s.unassigned.is_empty() {
            pop.push(make_indiv(s.clone(), problem));
        }
        let t0 = Instant::now();
        push_educated(&mut pop, s.clone(), init_passes);
        adapt_depth(pop.len(), t0, &mut init_passes);
    }
    let mut si = 0u64;
    // Floor of 4: an island below it cannot evolve meaningfully and silently
    // contributes nothing (measured as the bad tail of the run distribution —
    // the worst runs land exactly on the no-HGS baseline). The floor may
    // breach the init window but never the phase deadline.
    //
    // Greedy construction is the only *diverse* fill source but costs whole
    // seconds at n≥400 (one measured seed: 11 s) — an island can burn its
    // entire phase in this loop and still sit at pop=1. The moment one greedy
    // fill costs more than its fair share of the remaining init window,
    // switch permanently to perturbation fills: clone a random member, shake
    // it (perturb_small), educate only the touched tasks. Orders of magnitude
    // cheaper, and offspring evolution restores the diversity a perturbed
    // clone lacks — an island that evolves shallow members beats one that
    // never leaves init (the n=400 starvation signature).
    let mut perturb_fill = false;
    while pop.len() < mu
        && !past_deadline(&deadline)
        && (pop.len() < 4 || !past_deadline(&init_deadline))
    {
        let t0 = Instant::now();
        // Bootstrap a seedless island from the migration pool: islands ≥1
        // start with NO anchor, and when no greedy construction fits the init
        // window they would otherwise spin at pop=0 until the phase deadline
        // (measured: 7.8s of one core per starved island at n=400). Any
        // published elite is a valid anchor; perturbation fills the rest.
        if pop.is_empty() && past_deadline(&init_deadline) {
            if let Some(pool) = migration {
                if let Some(s) = pool.pull(f64::MAX, &mut rng) {
                    if std::env::var("BROOOM_HGS_DEBUG").is_ok() {
                        eprintln!(
                            "HGS: island bootstrap from pool at {:.2}s",
                            phase_start.elapsed().as_secs_f64()
                        );
                    }
                    pop.push(make_indiv(s, problem));
                    perturb_fill = true;
                    continue;
                }
            }
            // Pool still empty — nap briefly instead of burning the core on
            // greedy constructions that the armed LS deadline cuts instantly.
            std::thread::sleep(std::time::Duration::from_millis(20));
            continue;
        }
        if perturb_fill && !pop.is_empty() {
            // Perturbation only rescues the island up to the evolvability
            // floor — clones of one greedy seed carry no new genetic
            // material, and filling µ with them homogenises the island
            // (measured on c2 n=400: every island converged to the same
            // basin, +1–2% vs the diverse-greedy init). Beyond the floor,
            // crossover + education generate real diversity cheaper.
            if pop.len() >= 4 {
                break;
            }
            let mut s = pop[rng.gen_range(0..pop.len())].sol.clone();
            let touched = crate::solver::perturb_small(
                &mut s,
                (problem.jobs.len() / 25).max(3),
                0.3,
                &mut rng,
                problem,
                matrix,
            );
            crate::local_search::local_search_seeded(
                problem, matrix, &mut s, init_passes.max(1), granular, &touched,
            );
            if s.unassigned.is_empty() {
                pop.push(make_indiv(s, problem));
            }
        } else {
            let s =
                greedy_insertion_seeded(problem, matrix, seed.wrapping_add(si).wrapping_add(1));
            push_educated(&mut pop, s, init_passes);
            adapt_depth(pop.len(), t0, &mut init_passes);
            if let Some(idl) = init_deadline {
                let room = idl.saturating_duration_since(Instant::now()).as_secs_f64();
                let need = mu.saturating_sub(pop.len()).max(1) as f64;
                if t0.elapsed().as_secs_f64() > (room / need).max(0.05) {
                    perturb_fill = true;
                }
            }
        }
        si += 1;
        if si > mu as u64 * 4 {
            break; // safety: construction can't fill the population
        }
    }
    crate::local_search::set_ls_deadline(deadline);
    if pop.len() < 2 {
        if std::env::var("BROOOM_HGS_DEBUG").is_ok() {
            eprintln!(
                "HGS: island starved at init — pop={} after {:.2}s (init_passes={})",
                pop.len(),
                phase_start.elapsed().as_secs_f64(),
                init_passes
            );
        }
        crate::local_search::set_ls_deadline(None);
        crate::insertion::set_serial_probe(false);
        return pop.into_iter().min_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap()).map(|i| i.sol);
    }
    if pop.is_empty() {
        crate::local_search::set_ls_deadline(None);
        crate::insertion::set_serial_probe(false);
        return None;
    }

    let mut best: Solution = pop
        .iter()
        .min_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap())
        .map(|i| i.sol.clone())
        .unwrap();
    let mut best_cost = best.summary.cost;
    // Publish the init best right away so seedless islands that could not
    // afford a single greedy construction can bootstrap from the pool
    // instead of idling to the phase deadline.
    if let Some(pool) = migration {
        pool.publish(&best);
    }

    let max_gens = if deadline.is_some() { usize::MAX } else { 2000 };
    let mut gens_since_improve = 0usize;
    let mut in_vain = 0usize; // the same, but restarts don't reset it
    let mut gen_count = 0usize;
    // Share of offspring produced by SREX (whole-route exchange) instead of
    // OX+Split (ordering recombination). Both operators feed the same
    // education + culling. Override via BROOOM_SREX (0.0 disables).
    let srex_p: f64 = std::env::var("BROOOM_SREX")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|p: &f64| (0.0..=1.0).contains(p))
        .unwrap_or(0.5);
    recompute_fitness(&mut pop);
    // How often (in generations) an island refreshes fitness ranks and checks
    // the migration pool. Fitness staleness between culls is acceptable; full
    // recomputes every generation measured ~equal and cost time.
    const MIGRATE_EVERY: usize = 150;

    // ── Infeasible subpopulation (Vidal) ────────────────────────────────────
    // A share of offspring is produced and educated under MODERATE soft
    // penalties: SREX may inherit a time-warped route, education optimises the
    // penalised objective and can cross infeasible territory between partition
    // basins. The result is re-judged in hard mode: feasible → normal
    // population (and may become best); infeasible → a small penalised
    // subpopulation that keeps breeding as parent B. λ adapts toward a target
    // feasibility share of the soft track. BROOOM_HGS_INFEAS sets the share.
    //
    // DEFAULT 0 (off): measured at q=0.2 this REGRESSED every R2/RC2 laggard
    // by +0.3–1.5% — soft education runs the slow LS path (penalties are not
    // arc-linear), so each soft offspring costs ~10–20 educations' worth of
    // wall-clock and the generation count collapses. Third penalty-bridge
    // technique to lose on this codebase; it cannot pay until there is an
    // O(1) soft-delta evaluation (PyVRP-style time-warp segment concatenation).
    // Kept behind the env knob for future re-testing.
    let infeas_q: f64 = std::env::var("BROOOM_HGS_INFEAS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|p: &f64| (0.0..=1.0).contains(p))
        .unwrap_or(0.0);
    let mu_inf = (mu / 2).max(2);
    let mut pop_inf: Vec<Indiv> = Vec::new();
    // λ scale: cost per second of travel+service of the current best — the
    // same normalisation the solver's fixed-λ soft mode uses, but starting
    // moderate (×5) so violations are genuinely traversable.
    let lam_scale = {
        let s = &best.summary;
        (s.cost / ((s.travel_time + s.service_time).max(1) as f64)).max(1e-6)
    };
    let mut lam = lam_scale * 5.0;
    let (lam_min, lam_max) = (lam_scale * 0.5, lam_scale * 1000.0);
    let mut soft_seen = 0u32;
    let mut soft_feasible = 0u32;
    // Education depth, adapted in flight: when generations are starved
    // relative to the elapsed budget, halve the depth — throughput beats
    // depth on a short clock (measured n=200 @ 10s: 8 passes → 0 generations;
    // 1–2 passes → 120+ generations and ~5 % lower cost). Untouched whenever
    // generations flow normally (n≈100, or long budgets). If init could not
    // even fill µ inside its budget window, education is demonstrably
    // expensive here — start shallow instead of wasting the first
    // generations discovering it.
    let starved = pop.len() < mu;
    let mut edu_passes = if starved { 1 } else { max_passes };
    // Starved regime: smaller offspring batches between culls keep selection
    // pressure up when each education is expensive.
    let lambda = if starved { lambda.min(20) } else { lambda };
    let max_pop = mu + lambda;
    // Wall-clock breakdown per component, reported under BROOOM_HGS_DEBUG.
    let (mut t_xover, mut t_edu, mut t_full) = (0f64, 0f64, 0f64);
    let esc_schedule = edu_esc_schedule();
    for gen in 0..max_gens {
        gen_count = gen;
        if in_vain >= patience {
            break;
        }
        in_vain += 1;
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
            let total = d.saturating_duration_since(phase_start).as_secs_f64();
            let frac = phase_start.elapsed().as_secs_f64() / total.max(1e-9);
            if edu_passes > 1 && ((frac > 0.35 && gen < 10) || (frac > 0.55 && gen < 30)) {
                edu_passes = (edu_passes / 2).max(1);
            }
            // Symmetric escalation: when generations flow far ahead of
            // schedule, convert the surplus throughput into search depth.
            // The starved=1 regime was calibrated before the O(1)-slack LS
            // made education ~7x cheaper; islands now reach 500-1600
            // generations at depth 1. Checkpointed (one doubling per gen
            // milestone) so each step is re-judged against the clock.
            // Kill-switch: BROOOM_NO_EDU_ESCALATE=1.
            if edu_passes < max_passes
                && edu_escalate_on()
                && esc_schedule.iter().any(|&(g, f)| gen == g && frac < f)
            {
                edu_passes = (edu_passes * 2).min(max_passes);
            }
        }
        // Light island migration: occasionally adopt a foreign elite that is
        // strictly better than our current best. Split-normalise + educate
        // cheaply like any other entrant; culling's diversity term keeps it
        // from flooding the population.
        if let Some(pool) = migration {
            if gen > 0 && gen % MIGRATE_EVERY == 0 {
                if let Some(s) = pool.pull(best_cost, &mut rng) {
                    push_educated(&mut pop, s, init_passes);
                    recompute_fitness(&mut pop);
                }
            }
        }
        // ── Infeasible track: SREX + soft education, hard re-judgement. ──
        if infeas_q > 0.0 && rng.gen_bool(infeas_q) {
            let pa = tournament(&pop, &mut rng);
            // Parent B: the infeasible subpopulation when it has members
            // (that's the whole point — its genes re-enter circulation),
            // otherwise a second feasible parent.
            let pb_sol = if !pop_inf.is_empty() && rng.gen_bool(0.5) {
                let pb = tournament(&pop_inf, &mut rng);
                pop_inf[pb].sol.clone()
            } else {
                let mut pb = tournament(&pop, &mut rng);
                if pb == pa {
                    pb = (pb + 1) % pop.len();
                }
                pop[pb].sol.clone()
            };
            // WARP semantics (not the public carry-forward): the penalised
            // objective here is internal — pop_inf costs only rank soft
            // offspring at a frozen λ and every member is re-judged hard —
            // and warp is what the O(1) soft-delta fast LS (crate::warp) is
            // exact against, so education runs at fast-path speed.
            crate::solution::set_soft_penalties_mode(
                Some(crate::solution::SoftWeights { tw: lam, load: lam, dur: lam }),
                crate::solution::SoftMode::Warp,
            );
            let child_opt = srex_crossover(&pop[pa].sol, &pb_sol, problem, matrix, kinds, &mut rng);
            let soft_child = child_opt.map(|mut c| {
                let uns = srex_unsettled(&c, &pop[pa].sol, &pb_sol);
                crate::local_search::local_search_seeded(
                    problem, matrix, &mut c, edu_passes, granular, &uns,
                );
                c
            });
            crate::solution::set_soft_penalties(None);
            let Some(soft_child) = soft_child else {
                continue;
            };
            if !soft_child.unassigned.is_empty() {
                continue;
            }
            soft_seen += 1;
            match reevaluate_hard(problem, matrix, &soft_child) {
                Some(hard_child) => {
                    soft_feasible += 1;
                    let cost = hard_child.summary.cost;
                    if cost < best_cost - 1e-9 {
                        let mut polished = hard_child.clone();
                        local_search_full(problem, matrix, &mut polished, max_passes, granular);
                        let winner = if polished.unassigned.is_empty()
                            && polished.summary.cost < cost - 1e-9
                        {
                            polished
                        } else {
                            hard_child.clone()
                        };
                        best_cost = winner.summary.cost;
                        best = winner;
                        gens_since_improve = 0;
                        in_vain = 0;
                        if let Some(pool) = migration {
                            pool.publish(&best);
                        }
                    }
                    let mut ind = make_indiv(hard_child, problem);
                    ind.fitness = pop.iter().filter(|p| p.cost < ind.cost).count() as f64;
                    pop.push(ind);
                    if pop.len() >= max_pop {
                        cull(&mut pop, mu);
                    }
                }
                None => {
                    // Penalised member: cost is the soft objective at the
                    // CURRENT λ (frozen at insertion — good enough for ranking).
                    pop_inf.push(make_indiv(soft_child, problem));
                    if pop_inf.len() >= mu_inf * 2 {
                        cull(&mut pop_inf, mu_inf);
                    }
                }
            }
            // Adapt λ toward ~40% of the soft track landing feasible.
            if soft_seen >= 20 {
                let f = soft_feasible as f64 / soft_seen as f64;
                if f < 0.35 {
                    lam = (lam * 1.3).min(lam_max);
                } else if f > 0.45 {
                    lam = (lam / 1.3).max(lam_min);
                }
                soft_seen = 0;
                soft_feasible = 0;
            }
            continue;
        }

        // Produce one offspring: crossover(parent_a, parent_b) → educate.
        let pa = tournament(&pop, &mut rng);
        let mut pb = tournament(&pop, &mut rng);
        if pb == pa {
            pb = (pb + 1) % pop.len();
        }
        let used_srex = rng.gen_bool(srex_p);
        let t_x = Instant::now();
        let child_opt = if used_srex {
            // SREX keeps whole routes from both parents (no Split — the
            // partition IS the inherited structure).
            srex_crossover(&pop[pa].sol, &pop[pb].sol, problem, matrix, kinds, &mut rng)
        } else {
            let child_tour = order_crossover(&pop[pa].tour, &pop[pb].tour, &mut rng);
            split_for(&child_tour, problem, matrix, kinds)
        };
        t_xover += t_x.elapsed().as_secs_f64();
        let Some(mut child) = child_opt else {
            continue;
        };
        {
            let t_e = Instant::now();
            // Route-identity seeding for both crossovers: any child route that
            // matches a parent route verbatim was LS-converged there. SREX
            // children inherit most routes; OX+Split children occasionally
            // preserve whole parent routes too — when none match, the
            // unsettled set is everything and this is a plain full education.
            let uns = srex_unsettled(&child, &pop[pa].sol, &pop[pb].sol);
            crate::local_search::local_search_seeded(
                problem, matrix, &mut child, edu_passes, granular, &uns,
            );
            if let Some(kinds) = kinds {
                let moved = rehost(problem, matrix, kinds, &mut child);
                if !moved.is_empty() {
                    crate::local_search::local_search_seeded(
                        problem, matrix, &mut child, edu_passes, granular, &moved,
                    );
                }
            }
            t_edu += t_e.elapsed().as_secs_f64();
        }
        let _ = used_srex;
        if !child.unassigned.is_empty() {
            continue;
        }
        let child_cost = child.summary.cost;
        if child_cost < best_cost - 1e-9 {
            // exhaustive-on-best polish
            let t_f = Instant::now();
            let mut polished = child.clone();
            local_search_full(problem, matrix, &mut polished, max_passes, granular);
            t_full += t_f.elapsed().as_secs_f64();
            if polished.unassigned.is_empty() && polished.summary.cost < child_cost - 1e-9 {
                child = polished;
            }
            best_cost = child.summary.cost;
            best = child.clone();
            gens_since_improve = 0;
            in_vain = 0;
            if let Some(pool) = migration {
                pool.publish(&best);
            }
        } else {
            gens_since_improve += 1;
        }
        // Provisional fitness = cost rank among the current population (full
        // diversity-aware ranks are refreshed at cull; recomputing the O(n²)
        // broken-pairs matrix per offspring would rival the education cost).
        let mut child_indiv = make_indiv(child, problem);
        child_indiv.fitness = pop.iter().filter(|p| p.cost < child_indiv.cost).count() as f64;
        pop.push(child_indiv);

        if pop.len() >= max_pop {
            cull(&mut pop, mu);
        }

        // Diversification restart: if stuck, refresh the worse half with fresh
        // greedy seeds (keeps the elite, injects new genetic material).
        if gens_since_improve >= 400 {
            cull(&mut pop, mu / 2);
            for _ in 0..(mu / 2) {
                let s = greedy_insertion_seeded(
                    problem,
                    matrix,
                    seed.wrapping_add(gen as u64).wrapping_add(0x1234),
                );
                push_educated(&mut pop, s, init_passes);
            }
            recompute_fitness(&mut pop);
            gens_since_improve = 0;
        }
    }

    if std::env::var("BROOOM_HGS_DEBUG").is_ok() {
        eprintln!(
            "HGS: gens={} pop={} best={:.0} routes={} init_passes={} edu_passes={} txo={:.2}s tedu={:.2}s tfull={:.2}s",
            gen_count,
            pop.len(),
            best_cost,
            best.routes.iter().filter(|r| !r.steps.is_empty()).count(),
            init_passes,
            edu_passes,
            t_xover,
            t_edu,
            t_full
        );
    }
    crate::local_search::set_ls_deadline(None);
    crate::insertion::set_serial_probe(false);
    Some(best)
}

/// Run `n_islands` independent GA populations in parallel (island model) and
/// return the cheapest hard-feasible result. Each island is single-threaded;
/// rayon spreads them across cores. This is how HGS uses the machine the way the
/// multi-start ILS does. `seeds` are shared as warm individuals for every island.
#[cfg(feature = "parallel")]
pub fn solve_genetic_parallel(
    problem: &Problem,
    matrix: &Matrix,
    granular: Option<&Granular>,
    max_passes: usize,
    base_seed: u64,
    deadline: Option<Instant>,
    patience: usize,
    n_islands: usize,
    seeds: &[Solution],
) -> Option<Solution> {
    use rayon::prelude::*;
    if !hgs_applicable(problem) {
        return None;
    }
    let pool = MigrationPool::new();
    let migrate = std::env::var("BROOOM_NO_MIGRATION").is_err();
    // Stats window: drop whatever the multi-start phase accumulated so the
    // line printed below covers the HGS islands only.
    let _ = crate::local_search::ls_stats_snapshot_and_reset();
    let result = (0..n_islands.max(1) as u64)
        .into_par_iter()
        .filter_map(|i| {
            // Only island 0 is anchored on the provided seed (e.g. the ILS best):
            // it can never return worse than that seed, giving a safety floor.
            // Islands 1.. explore from diverse greedy starts — seeding them all
            // with the same solution homogenises the population and hurts
            // exploration (measured: +1–3% on R2/RC2).
            let isl_seeds: &[Solution] = if i == 0 { seeds } else { &[] };
            solve_genetic(
                problem,
                matrix,
                granular,
                max_passes,
                base_seed.wrapping_add(i.wrapping_mul(0x9E37)),
                deadline,
                patience,
                isl_seeds,
                if migrate { Some(&pool) } else { None },
            )
        })
        .min_by(|a, b| a.summary.cost.partial_cmp(&b.summary.cost).unwrap());
    let stats = crate::local_search::ls_stats_snapshot_and_reset();
    if !stats.is_empty() {
        eprintln!("{}", stats);
    }
    result
}

#[cfg(test)]
mod esc_tests {
    use super::edu_esc_schedule;

    #[test]
    fn edu_esc_schedule_parses() {
        // Env is process-global: all cases in one test fn.
        std::env::remove_var("BROOOM_EDU_ESC");
        assert_eq!(edu_esc_schedule(), vec![(30, 0.30), (120, 0.45), (400, 0.60)]);
        std::env::set_var("BROOOM_EDU_ESC", "10:0.2,50:0.5");
        assert_eq!(edu_esc_schedule(), vec![(10, 0.2), (50, 0.5)]);
        std::env::set_var("BROOOM_EDU_ESC", "");
        assert_eq!(edu_esc_schedule(), Vec::<(usize, f64)>::new());
        std::env::set_var("BROOOM_EDU_ESC", "garbage");
        assert_eq!(edu_esc_schedule(), vec![(30, 0.30), (120, 0.45), (400, 0.60)]);
        std::env::set_var("BROOOM_EDU_ESC", "10:nan");
        assert_eq!(edu_esc_schedule(), vec![(30, 0.30), (120, 0.45), (400, 0.60)]);
        std::env::remove_var("BROOOM_EDU_ESC");
    }
}

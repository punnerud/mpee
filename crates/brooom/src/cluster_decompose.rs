//! Cluster-first, route-second VRP decomposition.
//!
//! Splits the customers into K geometric/temporal clusters via K-medoids
//! on the distance matrix, allocates a fair share of vehicles per cluster,
//! solves each sub-problem in parallel via the existing pipeline, then
//! concatenates the routes. For large N, expected speedup is O(K) on the
//! N²-bound LS phase plus O(K) parallel multi-start.
//!
//! Trade-off: cross-cluster moves are forbidden, so a customer that
//! "should" have been in another cluster's vehicle stays misallocated.
//! Followed by an optional polish pass on the assembled solution to
//! rescue cross-cluster improvements.
//!
//! ## Why K-medoids and not K-means
//!
//! K-medoids works on a distance matrix directly — no coordinates needed.
//! For Solomon/Gehring-Homberger instances we have the matrix in hand;
//! coordinates are a derived view. Medoids are also more robust to TW
//! outliers than means.

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::HashMap;

use crate::matrix::Matrix;
use crate::problem::{Problem, Vehicle};
use crate::solution::{Route, Solution, TaskRef};
use crate::solver::{solve_with_matrix, ObjectiveMode, SolverConfig};

/// Result of a clustering pass: each job is assigned to a cluster index.
pub struct ClusterAssignment {
    /// `cluster_of[job_idx]` is the cluster index ∈ [0, k).
    pub cluster_of: Vec<usize>,
    pub k: usize,
    /// Medoid location index per cluster.
    pub medoids: Vec<usize>,
}

/// K-medoids over the distance matrix. Customers are the rows we cluster
/// (depot at index 0 is excluded). Initial medoids are furthest-point
/// samples to spread coverage. Lloyd-style assignment + medoid update.
pub fn kmedoids(matrix: &Matrix, customer_locs: &[usize], k: usize, max_iter: usize) -> ClusterAssignment {
    assert!(k >= 1);
    let n = customer_locs.len();
    if n == 0 {
        return ClusterAssignment { cluster_of: Vec::new(), k, medoids: Vec::new() };
    }
    let k = k.min(n);

    // Initial medoid selection: farthest-point sampling.
    let mut medoids: Vec<usize> = Vec::with_capacity(k);
    medoids.push(customer_locs[0]);
    while medoids.len() < k {
        // Pick point with maximum min-dist to current medoids.
        let mut best = 0usize;
        let mut best_d = i64::MIN;
        for &li in customer_locs {
            if medoids.contains(&li) { continue; }
            let mut min_d = i64::MAX;
            for &m in &medoids {
                let d = matrix.duration(li, m);
                if d < min_d { min_d = d; }
            }
            if min_d > best_d {
                best_d = min_d;
                best = li;
            }
        }
        medoids.push(best);
    }

    let mut cluster_of: Vec<usize> = vec![0; n];
    for _ in 0..max_iter {
        // Assignment step: each customer joins nearest medoid's cluster.
        let mut changed = false;
        for (i, &li) in customer_locs.iter().enumerate() {
            let mut best = 0usize;
            let mut best_d = i64::MAX;
            for (c, &m) in medoids.iter().enumerate() {
                let d = matrix.duration(li, m);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            if cluster_of[i] != best {
                cluster_of[i] = best;
                changed = true;
            }
        }

        // Update step: new medoid = member with min total distance to others
        // in same cluster. O(|C|²) per cluster — fine for K=N/50 buckets.
        let mut new_medoids = vec![0usize; k];
        for c in 0..k {
            let members: Vec<usize> = customer_locs
                .iter()
                .enumerate()
                .filter(|(i, _)| cluster_of[*i] == c)
                .map(|(_, &li)| li)
                .collect();
            if members.is_empty() {
                new_medoids[c] = medoids[c]; // empty cluster — keep old medoid
                continue;
            }
            // For each candidate, sum dist to all other members.
            let mut best = members[0];
            let mut best_total = i64::MAX;
            for &cand in &members {
                let total: i64 = members.iter().map(|&o| matrix.duration(cand, o) as i64).sum();
                if total < best_total {
                    best_total = total;
                    best = cand;
                }
            }
            new_medoids[c] = best;
        }
        if new_medoids == medoids && !changed {
            break;
        }
        medoids = new_medoids;
    }

    ClusterAssignment { cluster_of, k, medoids }
}

/// Build a sub-`Problem` containing only the given jobs and a fair share of
/// vehicles. The shared `Matrix` is unchanged — sub-problems index it via
/// the original location indices.
fn subproblem(parent: &Problem, jobs: &[usize], vehicles: &[usize]) -> Problem {
    Problem {
        jobs: jobs.iter().map(|&j| parent.jobs[j].clone()).collect(),
        vehicles: vehicles.iter().map(|&v| parent.vehicles[v].clone()).collect(),
        shipments: Vec::new(),
        matrices: HashMap::new(),
        precedence: Vec::new(),
        description: parent.description.clone(),
    }
}

/// Whether splitting the problem leaves every rule intact. A cluster knows
/// only its own stops and vehicles, so nothing may reach across: no shipments,
/// client groups or precedence, no rule about the plan as a whole, and any
/// vehicle must do for any stop. Only capacity may differ between vehicles.
pub fn can_split(problem: &Problem, config: &SolverConfig) -> bool {
    let plain = |v: &Vehicle| Vehicle { id: 0, description: None, capacity: Vec::new(), ..v.clone() };
    let Some(first) = problem.vehicles.first().map(plain) else { return false };
    problem.shipments.is_empty()
        && problem.precedence.is_empty()
        && problem.jobs.iter().all(|j| j.group.is_none() && j.allowed_vehicles.is_none() && j.location.index.is_some())
        && problem.vehicles.iter().all(|v| plain(v) == first)
        && config.warm_start.is_none()
        && config.max_vehicles.is_none()
        && config.fairness_weight == 0.0
        && config.balance_spread.is_none()
        && config.group_cardinality.is_none()
        && config.objective_weights.is_none()
        && config.objective_mode == ObjectiveMode::Scalar
        && !crate::global_constraint::has_global()
        && !crate::constraint::has_constraints()
        && !crate::dimension::has_dimensions()
}

/// How many clusters to use: `config.clusters`, or by size when that is 0.
/// 1 when the problem can't be split.
pub(crate) fn cluster_count(problem: &Problem, config: &SolverConfig) -> usize {
    let k = match config.clusters {
        0 if config.use_gpu || problem.jobs.len() < 500 => 1,
        0 => problem.jobs.len() / 100,
        k => k,
    };
    if k > 1 && k <= problem.vehicles.len() && can_split(problem, config) { k } else { 1 }
}

/// Deal the vehicles out by each cluster's share of the stops or of the load,
/// whichever is larger. Every size is spread over all clusters. Returns the
/// vehicles' indices per cluster; at least one where there are stops.
fn deal_vehicles(problem: &Problem, jobs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let load = |j: usize, d: usize| {
        let job = &problem.jobs[j];
        let of = |c: &[i64]| c.get(d).copied().unwrap_or(0);
        of(&job.delivery).max(of(&job.pickup)) as f64
    };
    let dims = problem.vehicles.iter().map(|v| v.capacity.len()).max().unwrap_or(0);
    let mut need: Vec<f64> = jobs.iter().map(|js| js.len() as f64 / problem.jobs.len() as f64).collect();
    for d in 0..dims {
        let total: f64 = (0..problem.jobs.len()).map(|j| load(j, d)).sum();
        if total > 0.0 {
            for (n, js) in need.iter_mut().zip(jobs) {
                *n = n.max(js.iter().map(|&j| load(j, d)).sum::<f64>() / total);
            }
        }
    }
    let mut order: Vec<usize> = (0..problem.vehicles.len()).collect();
    order.sort_by(|&a, &b| problem.vehicles[b].capacity.cmp(&problem.vehicles[a].capacity));
    let mut dealt = vec![Vec::new(); jobs.len()];
    for v in order {
        // The one with the fewest vehicles for its need, so first those with none.
        let short = |c: &usize| dealt[*c].len() as f64 / need[*c];
        let to = (0..jobs.len())
            .filter(|&c| !jobs[c].is_empty())
            .min_by(|a, b| short(a).total_cmp(&short(b)).then(need[*b].total_cmp(&need[*a])));
        if let Some(c) = to {
            dealt[c].push(v);
        }
    }
    dealt
}

/// Solve via cluster-first decomposition into `k` clusters (commonly
/// `ceil(N / 50)`). Solved in one piece if `k` is 1 or it can't be split.
pub fn solve_decomposed(
    problem: &Problem,
    matrix: &Matrix,
    config: &SolverConfig,
    k: usize,
) -> Solution {
    solve_with_matrix(problem, matrix, &SolverConfig { clusters: k.max(1), ..config.clone() })
}

pub(crate) fn solve_clusters(problem: &Problem, matrix: &Matrix, config: &SolverConfig, k: usize) -> Solution {
    // web_time = std::time on native, browser-safe on wasm32 (set_ls_deadline
    // takes web_time::Instant).
    let t0 = web_time::Instant::now();

    let customer_locs: Vec<usize> = problem.jobs.iter().filter_map(|j| j.location.index).collect();
    let assn = kmedoids(matrix, &customer_locs, k, 20);
    let mut jobs_of: Vec<Vec<usize>> = vec![Vec::new(); assn.k];
    for (j, &c) in assn.cluster_of.iter().enumerate() {
        jobs_of[c].push(j);
    }
    let vehicles_of = deal_vehicles(problem, &jobs_of);

    // Solve clusters in parallel (native) or serially (wasm, no rayon).
    // Disable the small-N LAHC boost for cluster sub-solves: a decomposed large-N
    // instance must keep the proven large-N trajectory (the headline N≥1000 win),
    // so clusters use the greedy path exactly as before.
    let mut sub_cfg = config.clone();
    sub_cfg.allow_lahc = false;
    sub_cfg.clusters = 1;
    // Budget split: the sub-solves and the merged cross-cluster polish (which
    // recovers 1-20% on assembled large-N solutions) share ONE wall clock
    // anchored at entry. Reserve a polish slice up front. A sub-solve measures
    // its limit from its own start, and with fewer threads than clusters they
    // start in waves: each gets what is left, divided by the waves left.
    let polish_deadline = config.time_limit_ms.map(|ms| t0 + std::time::Duration::from_millis(ms));
    let clusters_ms = config.time_limit_ms.map(|ms| ms.saturating_sub((ms / 8).clamp(500, 3000)));
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    let waiting = std::sync::atomic::AtomicUsize::new(assn.k);
    // Keep the decomposed large-N path byte-identical to the pre-fast-LS engine:
    // turn the fast O(1) LS off for the duration of the cluster sub-solves (it
    // gives no benefit here and would only perturb tie-breaks). Restored after.
    let prev_fast_ls = crate::local_search::set_fast_ls_global(false);
    let solve_cluster = |c: usize| -> Solution {
        let sub = subproblem(problem, &jobs_of[c], &vehicles_of[c]);
        let left = waiting.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        let mut cfg = sub_cfg.clone();
        cfg.time_limit_ms = clusters_ms.map(|ms| {
            let left_ms = ms.saturating_sub(t0.elapsed().as_millis() as u64);
            // All at once: at least half a second, as there is only one wave.
            let least = if assn.k <= threads { 500 } else { 20 };
            (left_ms / left.div_ceil(threads) as u64).max(least)
        });
        solve_with_matrix(&sub, matrix, &cfg)
    };
    #[cfg(feature = "parallel")]
    let sub_solutions: Vec<Solution> = (0..assn.k).into_par_iter().map(solve_cluster).collect();
    #[cfg(not(feature = "parallel"))]
    let sub_solutions: Vec<Solution> = (0..assn.k).map(solve_cluster).collect();
    crate::local_search::set_fast_ls_global(prev_fast_ls);

    // Reassemble: indices in a sub-problem back to those of the whole.
    let mut routes: Vec<Route> = Vec::new();
    let mut unassigned: Vec<TaskRef> = Vec::new();
    for (c, sol) in sub_solutions.iter().enumerate() {
        let whole = |t: &TaskRef| match t {
            TaskRef::Job(j) => TaskRef::Job(jobs_of[c][*j]),
            other => *other, // a reload; there are no shipments here
        };
        for r in &sol.routes {
            let steps: Vec<TaskRef> = r.steps.iter().map(whole).collect();
            let vehicle_idx = vehicles_of[c][r.vehicle_idx];
            match crate::solution::evaluate_route(problem, matrix, &problem.vehicles[vehicle_idx], &steps) {
                Ok(metrics) => routes.push(Route { vehicle_idx, steps, metrics }),
                Err(_) => unassigned.extend(steps.into_iter().filter(|s| matches!(s, TaskRef::Job(_)))),
            }
        }
        unassigned.extend(sol.unassigned.iter().map(whole));
    }

    let mut combined = Solution {
        routes,
        unassigned,
        summary: Default::default(),
    };
    combined.recompute_summary(problem);
    // A cluster may be short of vehicles while others have some to spare.
    if !combined.unassigned.is_empty() {
        crate::solver::repair_unassigned(&mut combined, problem, matrix);
        combined.recompute_summary(problem);
    }

    // Polish pass: cross-cluster moves were forbidden during the parallel
    // sub-solves; recover them now with a full-LS pass on the assembled
    // solution. Without this we typically lose 0.5-2% vs flat-solve, but
    // post-polish the gap closes to <0.5% on most instances.
    //
    // When --gpu is enabled, this CPU polish is followed by a top-level
    // GPU batch polish in main.rs. We alternate: CPU polish (finds large
    // cross-cluster moves) → GPU batch polish (diversification kicks +
    // GPU LS). The alternation can be repeated by callers via the
    // top-level loop until the time budget exhausts.
    let pre_polish_cost = combined.summary.cost;
    if config.verbose {
        eprintln!(
            "brooom: cluster phase done at {:.2}s; polish until {:.2}s",
            t0.elapsed().as_secs_f64(),
            polish_deadline.map_or(f64::NAN, |d| d.duration_since(t0).as_secs_f64()),
        );
    }
    let granular = config.granular_k.map(|k| crate::granular::Granular::build(matrix, k));
    // Hard-cut the polish at the user's limit: LS only applies atomic
    // improving moves, so a mid-pass cut is always a valid solution.
    crate::local_search::set_ls_deadline(polish_deadline);
    crate::local_search::local_search_full(
        problem, matrix, &mut combined,
        config.max_local_search_passes, granular.as_ref(),
    );
    crate::local_search::set_ls_deadline(None);
    if !combined.unassigned.is_empty() {
        // Tight on vehicles: what time is left goes to the plan as a whole.
        let left = polish_deadline.map(|d| d.saturating_duration_since(web_time::Instant::now()).as_millis() as u64);
        if left != Some(0) {
            let whole = SolverConfig {
                warm_start: Some(combined.clone()),
                time_limit_ms: left,
                clusters: 1,
                ..config.clone()
            };
            let again = solve_with_matrix(problem, matrix, &whole);
            if again.summary.cost < combined.summary.cost {
                combined = again;
            }
        }
    }
    if config.verbose && combined.summary.cost + 1e-9 < pre_polish_cost {
        eprintln!(
            "brooom: cluster-decompose polish: {:.2} → {:.2} (Δ={:.2})",
            pre_polish_cost, combined.summary.cost, pre_polish_cost - combined.summary.cost
        );
    }

    combined
}

/// Run a single CPU local-search polish pass on a Solution. Useful for
/// alternating GPU and CPU polish in the top-level loop.
pub fn polish_cpu_full(
    problem: &crate::problem::Problem,
    matrix: &crate::matrix::Matrix,
    solution: &mut Solution,
    config: &SolverConfig,
) {
    let granular = config.granular_k.map(|k| crate::granular::Granular::build(matrix, k));
    crate::local_search::local_search_full(
        problem, matrix, solution,
        config.max_local_search_passes, granular.as_ref(),
    );
}

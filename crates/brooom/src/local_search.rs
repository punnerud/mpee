//! Local search with don't-look bits.
//!
//! Each pass walks every "alive" task once. For a given task we look at all
//! moves involving it (relocate from its current slot, 2-opt across an edge
//! it touches, exchange against tasks in other routes) and apply the best
//! improving move we find. If no improving move exists the task is marked
//! `settled` and skipped on subsequent passes — until another move puts it
//! back into play. Convergence happens when every task is settled.
//!
//! This is dramatically cheaper than a full O(N²V) best-improvement sweep
//! because most tasks settle quickly and stop generating candidates.

use std::collections::HashSet;

use crate::granular::Granular;
use crate::matrix::Matrix;
use crate::problem::{Cost, Problem};
use crate::solution::{evaluate_route, Route, RouteMetrics, Solution, TaskRef};

const SEGMENT_LENS: [usize; 3] = [1, 2, 3];


// ── Fast O(1) cost-delta path ────────────────────────────────────────────────
//
// For the common objective (`span_cost == 0`, no custom dimensions, no soft
// penalties) a route's cost is
//   fixed + travel_time·(per_hour/3600·time_weight) + distance·distance_weight
//         + service_time·1e-6
// which depends ONLY on the arcs traversed — never on the time-window timing or
// waiting. So a move's COST delta is an O(1) edge calculation, and only its
// FEASIBILITY needs the full `evaluate_route` walk. We therefore enumerate
// candidates by exact O(1) cost-delta, then confirm feasibility lazily on the
// best-first — the first feasible candidate IS the best feasible move. This cuts
// `evaluate_route` calls from hundreds per task to a handful (validated for
// equivalence against the full evaluator in tests/incremental_ls.rs).

/// Per-vehicle cost coefficients for the arc-sum cost model.
#[derive(Clone, Copy)]
struct CostCoef {
    ct: f64, // cost per second of travel
    cd: f64, // cost per metre of distance
    speed: f64,
    fixed: Cost,
}

#[inline]
fn cost_coef(v: &crate::problem::Vehicle) -> CostCoef {
    CostCoef {
        ct: (v.per_hour / 3600.0).max(0.0) * v.time_weight,
        cd: v.distance_weight,
        speed: v.speed_factor.max(0.01),
        fixed: v.fixed,
    }
}

/// Cost of one arc a→b under a vehicle's coefficients (matches `evaluate_route`).
#[inline]
fn arc_cost(matrix: &Matrix, c: CostCoef, a: usize, b: usize) -> f64 {
    let dur = ((matrix.duration(a, b) as f64) * c.speed).round();
    dur * c.ct + (matrix.distance(a, b) as f64) * c.cd
}

/// Is the fast cost-delta model exact for this solve right now? It is whenever
/// the objective is the plain arc-based one: no span cost, no custom dimensions,
/// no soft-penalty mode, and the route isn't multi-trip (reloads insert depot
/// legs the simple arc walk doesn't model).
/// Runtime switch for the fast LS path. `cluster_decompose` flips this OFF around
/// its sub-solves so large-N (decomposed) results stay byte-identical to the
/// pre-fast-LS engine — the fast path gives no end-to-end benefit there (the cold
/// LS is a tiny fraction of the per-cluster budget) but would perturb tie-breaks.
/// Small-N flat solves (incl. HGS education) keep it on. Production runs one
/// top-level solve at a time, so the global flag is race-free there; in parallel
/// tests a race only toggles the (cost-identical) path, never correctness.
pub static FAST_LS_GLOBAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// Set the global fast-LS switch, returning the previous value (so callers can
/// restore it). Used by cluster_decompose to wrap its sub-solves.
pub fn set_fast_ls_global(v: bool) -> bool {
    FAST_LS_GLOBAL.swap(v, std::sync::atomic::Ordering::Relaxed)
}

/// Master switch for the fast LS path (off via BROOOM_NO_FAST_LS, for A/B).
fn fast_ls_enabled() -> bool {
    FAST_LS_GLOBAL.load(std::sync::atomic::Ordering::Relaxed)
        && std::env::var("BROOOM_NO_FAST_LS").is_err()
}

fn fast_cost_eligible(problem: &Problem) -> bool {
    if crate::dimension::has_dimensions() {
        return false;
    }
    // Soft penalties fold violation terms into the cost, which the arc-sum
    // model doesn't see — EXCEPT in warp mode, where crate::warp supplies the
    // penalty deltas exactly and the confirm evaluator agrees (SoftMode::Warp).
    if crate::solution::soft_is_active() && !crate::solution::warp_soft_active() {
        return false;
    }
    if problem.any_multi_trip() {
        return false;
    }
    if problem.vehicles.iter().any(|v| v.span_cost.max(0.0) != 0.0) {
        return false;
    }
    // Each side of a move is counted with its own vehicle's costs and table, so
    // the fleet may be mixed — but for warp mode, which knows of one table only.
    !crate::solution::soft_is_active() || homogeneous_cost(problem)
}

/// Whether a stretch of road costs these two the same.
fn same_costs(matrix: &Matrix, a: &crate::problem::Vehicle, b: &crate::problem::Vehicle) -> bool {
    let (ca, cb) = (cost_coef(a), cost_coef(b));
    ca.ct == cb.ct && ca.cd == cb.cd && ca.speed == cb.speed && std::ptr::eq(matrix.of(a), matrix.of(b))
}

/// All vehicles share the cost coefficients that drive the arc-sum model.
fn homogeneous_cost(problem: &Problem) -> bool {
    let mut it = problem.vehicles.iter();
    let Some(v0) = it.next() else { return true };
    let c0 = cost_coef(v0);
    it.all(|v| {
        let c = cost_coef(v);
        c.ct == c0.ct && c.cd == c0.cd && c.speed == c0.speed && c.fixed == c0.fixed && v.profile == v0.profile
    })
}

/// In debug builds: what a move was thought to save is what it saves.
#[inline]
fn check_delta(thought: f64, real: f64, comparable: bool) {
    debug_assert!(
        !comparable || crate::solution::soft_is_active() || (thought - real).abs() < 1e-3 * real.abs().max(1.0),
        "a move worth {real} was taken for {thought}"
    );
}

/// Matrix index of a step's location.
#[inline]
fn step_loc(problem: &Problem, t: TaskRef) -> Option<usize> {
    t.description(problem).location.index
}

/// Per-route candidate judge for the fast operators.
///
/// `Slack` (hard mode): O(1) FEASIBILITY verdicts — candidates the arrays
/// reject are provably infeasible and skipped; rank == exact arc delta.
///
/// `Warp` (SoftMode::Warp only): O(seg) PENALTY deltas — there is nothing to
/// reject (soft accepts any TW/load violation), instead the move's penalty
/// change is folded into the candidate delta at enumeration time so the rank
/// equals the true penalised delta and repair moves (penalty down, arc cost
/// up) become visible. The winner is still confirmed by `evaluate_route`,
/// whose warp-mode accumulators agree exactly with these deltas.
///
/// Operators not yet warp-converted treat `Warp` as "no judge": they rank by
/// arc delta only (blind to penalties) — sound, because every confirm
/// computes the real delta from penalised metrics and `consider` filters,
/// but they can miss repair moves and may break early on a false first
/// winner. Convert them when measurements say they matter.
pub(crate) enum Judge {
    Slack(crate::slack::SlackCache),
    Warp(crate::warp::WarpCache, crate::solution::SoftWeights),
}

impl Judge {
    /// Arm the right judge for this problem/mode, or `None` when neither
    /// math is exact. Mirrors the old slack_cache arming.
    fn arm(problem: &Problem, n_routes: usize, granular_on: bool) -> Option<Judge> {
        if !(granular_on && fast_ls_enabled() && fast_cost_eligible(problem)) {
            return None;
        }
        if crate::solution::warp_soft_active() {
            crate::warp::warp_eligible(problem).then(|| {
                Judge::Warp(crate::warp::WarpCache::new(n_routes), crate::solution::soft_weights())
            })
        } else {
            crate::slack::slack_eligible(problem)
                .then(|| Judge::Slack(crate::slack::SlackCache::new(n_routes)))
        }
    }

    /// Mirror an applied move into whichever cache is armed.
    fn on_apply(&mut self, route_updates: &[(usize, Option<(Vec<TaskRef>, RouteMetrics)>)]) {
        match self {
            Judge::Slack(c) => c.on_apply(route_updates),
            Judge::Warp(c, _) => c.on_apply(route_updates),
        }
    }
}

// ── env-gated per-operator statistics (BROOOM_LS_STATS=1) ────────────────────
// One slot per operator in the probe order of the core loop. `probes` counts
// invocations, `nanos` wall time inside the operator (including its confirm
// evaluations), `confirm_evals` the evaluate_route calls made by the fast
// confirm loops. All increments are guarded by `ls_stats_on()` so the default
// path pays nothing beyond a cached-bool read.
const OP_NAMES: [&str; 6] = ["reloc", "2opt", "exch", "2opt*", "xchg2", "swap*"];
const OP_RELOC: usize = 0;
const OP_TWO_OPT: usize = 1;
const OP_EXCH: usize = 2;
const OP_TWO_OPT_STAR: usize = 3;
const OP_CROSS: usize = 4;
const OP_SWAP_STAR: usize = 5;
struct OpStats {
    probes: std::sync::atomic::AtomicU64,
    nanos: std::sync::atomic::AtomicU64,
    confirm_evals: std::sync::atomic::AtomicU64,
    slack_skips: std::sync::atomic::AtomicU64,
}
#[allow(clippy::declare_interior_mutable_const)]
const OP_STATS_INIT: OpStats = OpStats {
    probes: std::sync::atomic::AtomicU64::new(0),
    nanos: std::sync::atomic::AtomicU64::new(0),
    confirm_evals: std::sync::atomic::AtomicU64::new(0),
    slack_skips: std::sync::atomic::AtomicU64::new(0),
};
static OP_STATS: [OpStats; 6] = [OP_STATS_INIT; 6];

#[inline]
fn op_confirm_eval(op: usize) {
    if crate::solution::ls_stats_on() {
        OP_STATS[op].confirm_evals.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn op_slack_skip(op: usize) {
    if crate::solution::ls_stats_on() {
        OP_STATS[op].slack_skips.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Run one operator probe, timing it when stats are on.
#[inline]
fn op_timed(op: usize, stats: bool, f: impl FnOnce()) {
    if stats {
        // web_time = std::time on native, a browser-safe clock on wasm32.
        let t0 = web_time::Instant::now();
        f();
        OP_STATS[op].probes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        OP_STATS[op]
            .nanos
            .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    } else {
        f();
    }
}

/// Render and reset the global LS statistics (operators + evaluate_route).
/// Returns an empty string when BROOOM_LS_STATS is off.
pub fn ls_stats_snapshot_and_reset() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::solution::ls_stats_on() {
        return String::new();
    }
    let calls = crate::solution::EVAL_CALLS.swap(0, Relaxed);
    let hits = crate::solution::EVAL_CACHE_HITS.swap(0, Relaxed);
    let mut out = format!("LS-STATS: eval_calls={} cache_hits={}", calls, hits);
    for (k, name) in OP_NAMES.iter().enumerate() {
        let p = OP_STATS[k].probes.swap(0, Relaxed);
        let ns = OP_STATS[k].nanos.swap(0, Relaxed);
        let ce = OP_STATS[k].confirm_evals.swap(0, Relaxed);
        let sk = OP_STATS[k].slack_skips.swap(0, Relaxed);
        out.push_str(&format!(
            " | {} probes={} t={:.2}s evals={} skips={}",
            name,
            p,
            ns as f64 / 1e9,
            ce,
            sk
        ));
    }
    out
}

// Thread-local epoch-stamped membership buffer for granular neighbours. Replaces
// a per-call `HashSet` (alloc + K hashes) in the hot LS operators with O(1)
// array writes and zero allocation after warmup. Each operator stamps the
// neighbours of its anchor once, then tests membership in its candidate loop.
thread_local! {
    static NMARK: std::cell::RefCell<(u32, Vec<u32>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}
/// Stamp the granular neighbours of `loc` into the thread-local buffer.
fn nmark_set(g: &Granular, loc: usize, n_locs: usize) {
    NMARK.with(|cell| {
        let mut b = cell.borrow_mut();
        if b.1.len() < n_locs {
            b.1.resize(n_locs, 0);
        }
        b.0 = b.0.wrapping_add(1);
        if b.0 == 0 {
            for m in b.1.iter_mut() { *m = 0; }
            b.0 = 1;
        }
        let epoch = b.0;
        for nb in g.neighbors(loc) {
            if nb < b.1.len() { b.1[nb] = epoch; }
        }
    });
}
/// Test membership against the most recent `nmark_set`.
#[inline]
fn nmark_has(l: usize) -> bool {
    NMARK.with(|cell| {
        let b = cell.borrow();
        b.1.get(l).copied() == Some(b.0)
    })
}

// Thread-local wall-clock deadline for local search. Construction-time LS runs
// to convergence, which at n≥400 takes whole seconds per variant — unchecked,
// the multi-start construction alone blows past the user's time limit (measured
// 1.1–2× overshoot at G&H 400 @ -l 10) and starves the HGS phase that follows.
// A deadline here caps every pass loop; an interrupted solution is merely
// unconverged, never invalid (moves apply atomically). `None` (the default, and
// always the case without a time limit) changes nothing.
// web_time::Instant == std::time::Instant on native; on wasm32 it's a
// browser-safe clock (std's panics there), matching solver.rs/genetic.rs.
thread_local! {
    static LS_DEADLINE: std::cell::Cell<Option<web_time::Instant>> =
        const { std::cell::Cell::new(None) };
}
/// Arm (or clear) the wall-clock deadline LS honours on this thread. Callers
/// that run on pooled threads (rayon) must set it on entry — workers are reused
/// and may carry a previous phase's value.
pub fn set_ls_deadline(d: Option<web_time::Instant>) {
    LS_DEADLINE.with(|c| c.set(d));
}
/// True once the armed deadline (if any) has passed. Public so other
/// construction-time loops (greedy insertion) can honour the same wall-clock.
#[inline]
pub fn ls_deadline_hit() -> bool {
    LS_DEADLINE.with(|c| c.get().is_some_and(|d| web_time::Instant::now() >= d))
}

/// The depot index a vehicle starts/ends at (for arc endpoints).
#[inline]
fn depot_start(v: &crate::problem::Vehicle) -> Option<usize> {
    v.start.as_ref().and_then(|l| l.index).or_else(|| v.end.as_ref().and_then(|l| l.index))
}
#[inline]
fn depot_end(v: &crate::problem::Vehicle) -> Option<usize> {
    v.end.as_ref().and_then(|l| l.index).or_else(|| v.start.as_ref().and_then(|l| l.index))
}

/// One concrete move ready to apply. `route_updates` carries the new step
/// list and metrics for each route that changes; `None` payload means the
/// route ended up empty and should be removed.
#[derive(Clone)]
struct Move {
    delta: Cost,
    route_updates: Vec<(usize, Option<(Vec<TaskRef>, RouteMetrics)>)>,
    /// Tasks whose involvement should clear their `settled` flag.
    touched: Vec<TaskRef>,
}

/// Run local search until every task is settled or `max_passes` is hit.
///
/// `granular_k` caps how many nearest-neighbor target positions we consider
/// per move. Pass `None` to disable granularity (vanilla LS — slower).
pub fn local_search(
    problem: &Problem,
    matrix: &Matrix,
    sol: &mut Solution,
    max_passes: usize,
    granular: Option<&Granular>,
) {
    local_search_with_settled(problem, matrix, sol, max_passes, granular, HashSet::new());
}

/// Local search that starts with the don't-look bits pre-populated. Used by the
/// ILS loop to re-converge after a small perturbation: the working solution was
/// already LS-converged, so every task in an UNTOUCHED route still carries a
/// valid "no improving move" verdict under the don't-look-bit semantics
/// (verdicts are only invalidated when the task's own route changes — exactly
/// the rule the move-application below uses). Seeding those verdicts skips
/// re-probing the whole solution and makes one ILS iteration cost
/// O(perturbed region), not O(N) — the trick PyVRP's ILS uses to run orders of
/// magnitude more iterations in the same budget.
pub fn local_search_seeded(
    problem: &Problem,
    matrix: &Matrix,
    sol: &mut Solution,
    max_passes: usize,
    granular: Option<&Granular>,
    unsettled: &HashSet<TaskRef>,
) {
    let settled: HashSet<TaskRef> = sol
        .routes
        .iter()
        .flat_map(|r| r.steps.iter().copied())
        .filter(|t| !unsettled.contains(t))
        .collect();
    local_search_with_settled(problem, matrix, sol, max_passes, granular, settled);
}

fn local_search_with_settled(
    problem: &Problem,
    matrix: &Matrix,
    sol: &mut Solution,
    max_passes: usize,
    granular: Option<&Granular>,
    mut settled: HashSet<TaskRef>,
) {
    // O(1) candidate judge for the fast operators (see slack.rs / warp.rs).
    // Only armed when both the fast cost model and the per-mode math are
    // exact; the cache stays index-aligned with sol.routes via on_apply below.
    let mut judge = Judge::arm(problem, sol.routes.len(), granular.is_some());
    // O(1) task→(route, pos) index (see posidx.rs); kept aligned with
    // sol.routes via on_apply below, independently of the judge.
    let mut posidx = crate::posidx::PosIndex::arm(problem, matrix.n, sol);
    if let Some(px) = posidx.as_ref() {
        if px.swap_top3 || px.swap_r1gap {
            swap_top3_arm(px.n_keys(), px.n_slots());
        }
    }

    // Shared inverted-enumeration buffer: every fast operator anchors its
    // granular neighbourhood on route1.steps[i]'s location, so the
    // neighbour→(route, pos) marks are built ONCE per probe and passed down.
    let mut marks_buf: Vec<(u32, u32)> = Vec::new();

    'outer: for _ in 0..max_passes {
        if ls_deadline_hit() { break 'outer; }
        let task_seq: Vec<TaskRef> = sol.routes.iter().flat_map(|r| r.steps.iter().copied()).collect();

        let mut any_change = false;

        for (ti, task) in task_seq.into_iter().enumerate() {
            // A single pass at n≥400 costs hundreds of ms — too coarse for a
            // 10 s budget — so also poll the deadline inside the pass.
            if ti % 64 == 0 && ls_deadline_hit() { break 'outer; }
            if settled.contains(&task) { continue; }

            let Some((r1, i)) = locate_via(posidx.as_ref(), sol, task) else { continue; };

            let mut best: Option<Move> = None;

            let stats = crate::solution::ls_stats_on();
            let warp_mode = matches!(&judge, Some(Judge::Warp(..)));
            let sc = &mut judge;
            let px = posidx.as_ref();
            let marks: Option<&[(u32, u32)]> = match (px, granular, step_loc(problem, task)) {
                (Some(pxr), Some(g), Some(loc))
                    if (pxr.reloc_inv || pxr.pair_inv)
                        && fast_ls_enabled()
                        && fast_cost_eligible(problem) =>
                {
                    inv_pair_marks_into(pxr, g, loc, &mut marks_buf);
                    Some(&marks_buf[..])
                }
                _ => None,
            };
            op_timed(OP_RELOC, stats, || try_relocate_task(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_TWO_OPT, stats, || try_two_opt_through(problem, matrix, sol, r1, i, sc.as_mut(), &mut best));
            op_timed(OP_EXCH, stats, || try_exchange_with(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_TWO_OPT_STAR, stats, || try_two_opt_star(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_CROSS, stats, || try_cross_exchange_with(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            // swap* has no warp conversion yet: its slack arrays are
            // meaningless on violating routes and its eval fallback is the
            // per-pair full-evaluation bomb — skip it under warp mode.
            if !warp_mode {
                op_timed(OP_SWAP_STAR, stats, || try_swap_star(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            }

            match best {
                Some(mv) if mv.delta < -1e-9 => {
                    // Clear settled for every task in the affected routes —
                    // their context just changed, so previous "no improvement"
                    // verdicts may be stale. The cost is a few extra probes
                    // per move, well worth the better convergence.
                    for (route_idx, payload) in &mv.route_updates {
                        if let Some((steps, _)) = payload {
                            for t in steps { settled.remove(t); }
                        } else if let Some(r) = sol.routes.get(*route_idx) {
                            for t in &r.steps { settled.remove(t); }
                        }
                    }
                    for t in &mv.touched { settled.remove(t); }
                    if let Some(j) = judge.as_mut() {
                        j.on_apply(&mv.route_updates);
                    }
                    if let Some(px) = posidx.as_mut() {
                        px.on_apply(&mv.route_updates);
                    }
                    apply_move(sol, mv);
                    any_change = true;
                }
                _ => {
                    settled.insert(task);
                }
            }
        }

        if !any_change { break 'outer; }
    }

    sol.routes.retain(|r| !r.steps.is_empty());
    sol.recompute_summary(problem);
}

/// Full LS pass without don't-look bits. Every task is reconsidered every
/// pass — slower (O(N) probes per pass) but rediscovers moves that
/// don't-look has prematurely settled. Run as a finishing pass after
/// `local_search` has converged. Vroom equivalent: their main loop is
/// effectively this (best-improvement, no don't-look bits).
pub fn local_search_full(
    problem: &Problem,
    matrix: &Matrix,
    sol: &mut Solution,
    max_passes: usize,
    granular: Option<&Granular>,
) {
    let mut judge = Judge::arm(problem, sol.routes.len(), granular.is_some());
    let mut posidx = crate::posidx::PosIndex::arm(problem, matrix.n, sol);
    if let Some(px) = posidx.as_ref() {
        if px.swap_top3 || px.swap_r1gap {
            swap_top3_arm(px.n_keys(), px.n_slots());
        }
    }

    let mut marks_buf: Vec<(u32, u32)> = Vec::new();

    'outer: for _ in 0..max_passes {
        if ls_deadline_hit() { break 'outer; }
        let task_seq: Vec<TaskRef> = sol.routes.iter().flat_map(|r| r.steps.iter().copied()).collect();
        let mut any_change = false;

        for (ti, task) in task_seq.into_iter().enumerate() {
            if ti % 64 == 0 && ls_deadline_hit() { break 'outer; }
            let Some((r1, i)) = locate_via(posidx.as_ref(), sol, task) else { continue; };

            let mut best: Option<Move> = None;
            let stats = crate::solution::ls_stats_on();
            let warp_mode = matches!(&judge, Some(Judge::Warp(..)));
            let sc = &mut judge;
            let px = posidx.as_ref();
            let marks: Option<&[(u32, u32)]> = match (px, granular, step_loc(problem, task)) {
                (Some(pxr), Some(g), Some(loc))
                    if (pxr.reloc_inv || pxr.pair_inv)
                        && fast_ls_enabled()
                        && fast_cost_eligible(problem) =>
                {
                    inv_pair_marks_into(pxr, g, loc, &mut marks_buf);
                    Some(&marks_buf[..])
                }
                _ => None,
            };
            op_timed(OP_RELOC, stats, || try_relocate_task(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_TWO_OPT, stats, || try_two_opt_through(problem, matrix, sol, r1, i, sc.as_mut(), &mut best));
            op_timed(OP_EXCH, stats, || try_exchange_with(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_TWO_OPT_STAR, stats, || try_two_opt_star(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            op_timed(OP_CROSS, stats, || try_cross_exchange_with(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            // See local_search_with_settled: swap* is skipped in warp mode.
            if !warp_mode {
                op_timed(OP_SWAP_STAR, stats, || try_swap_star(problem, matrix, sol, r1, i, granular, sc.as_mut(), px, marks, &mut best));
            }

            if let Some(mv) = best {
                if mv.delta < -1e-9 {
                    if let Some(j) = judge.as_mut() {
                        j.on_apply(&mv.route_updates);
                    }
                    if let Some(px) = posidx.as_mut() {
                        px.on_apply(&mv.route_updates);
                    }
                    apply_move(sol, mv);
                    any_change = true;
                }
            }
        }

        if !any_change { break 'outer; }
    }

    sol.routes.retain(|r| !r.steps.is_empty());
    sol.recompute_summary(problem);
}

fn locate(sol: &Solution, task: TaskRef) -> Option<(usize, usize)> {
    for (r, route) in sol.routes.iter().enumerate() {
        if let Some(i) = route.steps.iter().position(|t| *t == task) {
            return Some((r, i));
        }
    }
    None
}

/// O(1) locate via the maintained index when armed, linear scan otherwise.
#[inline]
fn locate_via(
    posidx: Option<&crate::posidx::PosIndex>,
    sol: &Solution,
    task: TaskRef,
) -> Option<(usize, usize)> {
    match posidx {
        Some(px) => {
            let r = px.locate(task);
            debug_assert_eq!(r, locate(sol, task), "PosIndex drifted from sol.routes");
            r
        }
        None => locate(sol, task),
    }
}

fn apply_move(sol: &mut Solution, mv: Move) {
    let mut updates = mv.route_updates;
    updates.sort_by(|a, b| b.0.cmp(&a.0));
    for (idx, payload) in updates {
        match payload {
            Some((steps, metrics)) => {
                sol.routes[idx].steps = steps;
                sol.routes[idx].metrics = metrics;
            }
            None => {
                sol.routes.remove(idx);
            }
        }
    }
}

fn consider(best: &mut Option<Move>, candidate: Move) {
    if candidate.delta >= -1e-9 { return; }
    if best.as_ref().map_or(true, |b| candidate.delta < b.delta) {
        *best = Some(candidate);
    }
}

/// Relocate around (r1, i). With granularity, only the K nearest matrix
/// neighbors of the moved segment's first stop are valid insertion targets;
/// the bordering position before/after each such neighbor is what we try.
fn try_relocate_task(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    // Fast O(1) cost-delta path: enumerate candidates by exact edge-delta cost,
    // then confirm feasibility lazily best-first (the first feasible candidate is
    // the best feasible move). Only when the arc-cost model is exact.
    if granular.is_some() && fast_ls_enabled() && fast_cost_eligible(problem) {
        try_relocate_task_fast(problem, matrix, sol, r1, i, granular.unwrap(), judge, posidx, marks, best);
        return;
    }
    try_relocate_task_slow(problem, matrix, sol, r1, i, granular, best);
}

fn try_relocate_task_slow(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    best: &mut Option<Move>,
) {
    let route1 = &sol.routes[r1];
    let n1 = route1.steps.len();
    for &seg_len in &SEGMENT_LENS {
        if i + seg_len > n1 { continue; }
        let segment: Vec<TaskRef> = route1.steps[i..i + seg_len].to_vec();
        let mut route1_after: Vec<TaskRef> = route1.steps.clone();
        route1_after.drain(i..i + seg_len);

        let veh1 = &problem.vehicles[route1.vehicle_idx];
        let metrics1_after = if route1_after.is_empty() {
            RouteMetrics::default()
        } else {
            match evaluate_route(problem, matrix, veh1, &route1_after) {
                Ok(m) => m, Err(_) => continue,
            }
        };
        let cost1_delta = metrics1_after.cost - route1.metrics.cost;

        // Where in matrix-space does this segment live? Use the first stop
        // as the anchor for granularity lookups.
        let seg_loc = segment[0].description(problem).location.index;

        // Collect the set of route-positions (r2, j) we want to probe. With
        // granularity we limit j to slots that are adjacent to a top-K
        // matrix neighbor of `seg_loc`; without, we probe every slot.
        for r2 in 0..sol.routes.len() {
            let route2 = &sol.routes[r2];
            let veh2 = &problem.vehicles[route2.vehicle_idx];
            if !segment.iter().all(|t| veh2.has_skills(t.skills(problem))) { continue; }

            let base = if r1 == r2 { &route1_after } else { &route2.steps };
            let nb = base.len();

            // Build the set of insertion positions to try.
            let positions: Vec<usize> = match (granular, seg_loc) {
                (Some(g), Some(loc)) => {
                    let neighbor_locs: HashSet<usize> = g.neighbors(loc).collect();
                    let mut out: Vec<usize> = Vec::new();
                    for j in 0..=nb {
                        // A slot is "near" if it's adjacent to a step whose
                        // location is one of our K nearest neighbors.
                        let prev_loc = if j == 0 { None } else {
                            base[j - 1].description(problem).location.index
                        };
                        let next_loc = if j == nb { None } else {
                            base[j].description(problem).location.index
                        };
                        if prev_loc.map_or(false, |l| neighbor_locs.contains(&l))
                            || next_loc.map_or(false, |l| neighbor_locs.contains(&l))
                        {
                            out.push(j);
                        }
                    }
                    // Always try the very-end and very-start slots so a
                    // segment can leave a saturated neighborhood entirely.
                    if !out.contains(&0) { out.push(0); }
                    if !out.contains(&nb) { out.push(nb); }
                    out
                }
                _ => (0..=nb).collect(),
            };

            // Or-opt with reversal: also try inserting the segment reversed
            // (only meaningful for length ≥ 2). Often unlocks an
            // improvement when the natural orientation breaks downstream
            // TWs but the reversed one fits.
            let segment_rev: Option<Vec<TaskRef>> = if seg_len > 1 {
                let mut r = segment.clone();
                r.reverse();
                Some(r)
            } else { None };

            for j in positions {
                if r1 == r2 && j == i { continue; }
                for variant in [Some(segment.as_slice()), segment_rev.as_deref()] {
                    let Some(seg) = variant else { continue; };
                    let mut cand = Vec::with_capacity(base.len() + seg_len);
                    cand.extend_from_slice(&base[..j]);
                    cand.extend_from_slice(seg);
                    cand.extend_from_slice(&base[j..]);

                    let metrics2_after = match evaluate_route(problem, matrix, veh2, &cand) {
                        Ok(m) => m, Err(_) => continue,
                    };

                    if r1 == r2 {
                        let total_delta = metrics2_after.cost - route1.metrics.cost;
                        consider(best, Move {
                            delta: total_delta,
                            route_updates: vec![(r1, Some((cand, metrics2_after)))],
                            touched: segment.clone(),
                        });
                    } else {
                        let cost2_delta = metrics2_after.cost - route2.metrics.cost;
                        let total_delta = cost1_delta + cost2_delta;
                        let upd1 = if route1_after.is_empty() {
                            (r1, None)
                        } else {
                            (r1, Some((route1_after.clone(), metrics1_after)))
                        };
                        let upd2 = (r2, Some((cand, metrics2_after)));
                        consider(best, Move {
                            delta: total_delta,
                            route_updates: vec![upd1, upd2],
                            touched: segment.clone(),
                        });
                    }
                }
            }
        }
    }
}

/// Full arc-sum cost of a route under the simple objective: fixed + Σ arc costs
/// (incl. both depot legs) + Σ service·1e-6. Exact iff `fast_cost_eligible`.
fn route_arc_cost(problem: &Problem, matrix: &Matrix, veh: &crate::problem::Vehicle, steps: &[TaskRef]) -> f64 {
    if steps.is_empty() {
        return 0.0;
    }
    let matrix = matrix.of(veh);
    let c = cost_coef(veh);
    let mut sum = c.fixed;
    let mut prev = depot_start(veh);
    for &s in steps {
        let here = match step_loc(problem, s) {
            Some(h) => h,
            None => continue,
        };
        if let Some(p) = prev {
            sum += arc_cost(matrix, c, p, here);
        }
        prev = Some(here);
        sum += (s.description(problem).service as f64) * 1e-6;
    }
    if let (Some(p), Some(e)) = (prev, depot_end(veh)) {
        sum += arc_cost(matrix, c, p, e);
    }
    sum
}

/// Cheapest insertion cost-delta of `task` into `base`, IGNORING feasibility
/// (edge math only, O(len)). A lower bound on the true cheapest *feasible*
/// insertion, used to prune hopeless swap* pairs before any full evaluation.
fn pred_cheapest_insert(
    problem: &Problem, matrix: &Matrix, veh: &crate::problem::Vehicle,
    base: &[TaskRef], task: TaskRef,
) -> f64 {
    let Some(tloc) = step_loc(problem, task) else { return f64::INFINITY };
    let matrix = matrix.of(veh);
    let c = cost_coef(veh);
    let tserv = task.description(problem).service as f64 * 1e-6;
    let nb = base.len();
    let ds = depot_start(veh);
    let de = depot_end(veh);
    let mut best = f64::INFINITY;
    for pos in 0..=nb {
        let prev = if pos == 0 { ds } else { step_loc(problem, base[pos - 1]) };
        let next = if pos == nb { de } else { step_loc(problem, base[pos]) };
        let added = prev.map_or(0.0, |p| arc_cost(matrix, c, p, tloc))
            + next.map_or(0.0, |n| arc_cost(matrix, c, tloc, n));
        let removed = match (prev, next) {
            (Some(p), Some(n)) => arc_cost(matrix, c, p, n),
            _ => 0.0,
        };
        best = best.min(added - removed + tserv);
    }
    best
}

/// Cost-delta of REMOVING the task at `pos` from `steps` (edge math, O(1)):
/// cost(route_without) − cost(route). Exact in the simple envelope.
fn pred_remove_delta(
    problem: &Problem, matrix: &Matrix, veh: &crate::problem::Vehicle,
    steps: &[TaskRef], pos: usize,
) -> f64 {
    let matrix = matrix.of(veh);
    let c = cost_coef(veh);
    let n = steps.len();
    let tloc = match step_loc(problem, steps[pos]) { Some(l) => l, None => return 0.0 };
    let prev = if pos == 0 { depot_start(veh) } else { step_loc(problem, steps[pos - 1]) };
    let next = if pos + 1 >= n { depot_end(veh) } else { step_loc(problem, steps[pos + 1]) };
    let removed = prev.map_or(0.0, |p| arc_cost(matrix, c, p, tloc))
        + next.map_or(0.0, |nx| arc_cost(matrix, c, tloc, nx));
    let added = match (prev, next) {
        (Some(p), Some(nx)) => arc_cost(matrix, c, p, nx),
        _ => 0.0,
    };
    let tserv = steps[pos].description(problem).service as f64 * 1e-6;
    added - removed - tserv
}

/// Ascending (route, pos) of every task whose location is a granular
/// neighbour of `anchor_loc` — the inverted form of nmark_set + an
/// all-positions nmark scan, O(K · tasks-per-location) per probe instead of
/// O(total tasks). The per-route slices (see `inv_slice`) come out sorted
/// ascending in position, which is the scan order the operators rely on.
fn inv_pair_marks_into(
    px: &crate::posidx::PosIndex,
    g: &Granular,
    anchor_loc: usize,
    buf: &mut Vec<(u32, u32)>,
) {
    buf.clear();
    for nb in g.neighbors(anchor_loc) {
        for &t in px.tasks_at(nb) {
            if let Some((r, p)) = px.locate(t) {
                buf.push((r as u32, p as u32));
            }
        }
    }
    buf.sort_unstable();
}

/// The slice of `marks` belonging to route `r2` (ascending positions).
#[inline]
fn inv_slice(marks: &[(u32, u32)], r2: usize) -> &[(u32, u32)] {
    let lo = marks.partition_point(|&(r, _)| (r as usize) < r2);
    let hi = marks.partition_point(|&(r, _)| (r as usize) <= r2);
    &marks[lo..hi]
}

/// The original all-positions granular scan: position j qualifies when the
/// step before or after it sits at an nmark-marked location; the two extremes
/// are then appended if absent — IN THIS EXACT ORDER. The candidate sort
/// downstream is stable, so the emission order is part of the trajectory
/// contract the inverted generator must reproduce.
///
/// `extremes` gates the appended extremes (`Marked` keeps them only when the
/// granular pass emitted something — judged AFTER the loop, the only
/// definition both this scan and `inv_emit` agree on, since the inverted
/// intra-route path skips marks inside the removed segment).
fn scan_positions(
    problem: &Problem,
    base: &[TaskRef],
    nb: usize,
    extremes: crate::posidx::RelocExtremes,
    positions: &mut Vec<usize>,
) {
    for j in 0..=nb {
        let prev_loc = if j == 0 { None } else { step_loc(problem, base[j - 1]) };
        let next_loc = if j == nb { None } else { step_loc(problem, base[j]) };
        if prev_loc.map_or(false, nmark_has) || next_loc.map_or(false, nmark_has) {
            positions.push(j);
        }
    }
    match extremes {
        crate::posidx::RelocExtremes::Full => {}
        crate::posidx::RelocExtremes::Marked if !positions.is_empty() => {}
        _ => return,
    }
    if !positions.contains(&0) {
        positions.push(0);
    }
    if !positions.contains(&nb) {
        positions.push(nb);
    }
}

/// Inverted equivalent of `scan_positions`: a marked (neighbour) task at
/// position p contributes candidate positions {p, p+1}. `marks` is ascending
/// in p, so an emit-if-greater merge reproduces the scan's ascending dedup
/// exactly. For the intra-route case (`base` = route1 minus
/// [i, i+seg_len)) the mark positions — which live in route1 coordinates —
/// are translated, and marks inside the removed segment are skipped (those
/// tasks are not in `base`, so the scan never sees them).
fn inv_emit(
    marks: &[(u32, u32)],
    intra: bool,
    i: usize,
    seg_len: usize,
    nb: usize,
    extremes: crate::posidx::RelocExtremes,
    positions: &mut Vec<usize>,
) {
    #[inline]
    fn push_asc(v: &mut Vec<usize>, x: usize) {
        if v.last().map_or(true, |&l| x > l) {
            v.push(x);
        }
    }
    for &(_, p) in marks {
        let p = p as usize;
        let pt = if intra {
            if p < i {
                p
            } else if p >= i + seg_len {
                p - seg_len
            } else {
                continue;
            }
        } else {
            p
        };
        push_asc(positions, pt);
        push_asc(positions, pt + 1);
    }
    match extremes {
        crate::posidx::RelocExtremes::Full => {}
        crate::posidx::RelocExtremes::Marked if !positions.is_empty() => {}
        _ => return,
    }
    if !positions.contains(&0) {
        positions.push(0);
    }
    if !positions.contains(&nb) {
        positions.push(nb);
    }
}

/// Fast relocate: O(1) edge-delta cost enumeration + lazy feasibility confirm.
/// Equivalent to `try_relocate_task_slow` on `fast_cost_eligible` problems
/// (verified in tests/incremental_ls.rs), but evaluates the full route only on
/// the best-by-cost candidates instead of every one.
fn try_relocate_task_fast(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: &Granular,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    let route1 = &sol.routes[r1];
    let n1 = route1.steps.len();
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));

    // Inverted granular enumeration (see posidx.rs): the probe-shared marks
    // hold the (route, position) of every task whose location is a granular
    // neighbour of this probe's anchor (seg0 = route1.steps[i], the same for
    // every seg_len), ascending by (route, pos) — the per-(seg_len, r2)
    // candidate positions fall out of a slice lookup instead of an
    // all-positions nmark scan. Position values are in route coordinates
    // (route.steps); the r1==r2 case translates them to route1_after
    // coordinates below.
    let inv_marks: Option<&[(u32, u32)]> = match (posidx, marks) {
        (Some(px), Some(m)) if px.reloc_inv => Some(m),
        _ => None,
    };
    let check_inv = inv_marks.is_some() && posidx.is_some_and(|px| px.check_inv);
    let extremes = posidx.map_or(crate::posidx::RelocExtremes::Full, |px| px.reloc_extremes);

    // Judge for route1: slack gives an O(1) removal feasibility check (the
    // route1-after-removal evaluation is deferred to the confirm loop); warp
    // gives the removal's exact penalty term folded into delta_r1.
    let mut judge = judge;
    let mut have_s1 = false;
    let mut warp_sw: Option<crate::solution::SoftWeights> = None;
    match judge.as_deref_mut() {
        Some(Judge::Slack(cache)) => {
            cache.ensure(r1, problem, matrix, sol);
            have_s1 = cache.get(r1).is_some();
        }
        Some(Judge::Warp(cache, sw)) => {
            cache.ensure(r1, problem, matrix, sol);
            warp_sw = Some(*sw);
        }
        None => {}
    }

    struct Cand {
        delta: f64,
        seg_len: usize,
        r2: usize,
        j: usize,
        rev: bool,
    }
    let mut cands: Vec<Cand> = Vec::new();
    // Per seg_len: the route1-after-removal step list and its cost delta.
    let mut r1_after_cache: Vec<Option<(Vec<TaskRef>, f64)>> = vec![None; 4];
    // Arc-sum cost of route1, walked at most ONCE per probe (was: a full
    // route1_after walk per seg_len); each seg_len derives its removal delta
    // with O(1) arc math on top.
    let mut arc_base1: Option<f64> = None;
    // Insertion-position scratch, reused across the (seg_len, r2) loops.
    let mut positions: Vec<usize> = Vec::new();
    // Per seg_len, the metrics of route1-after-removal: None = not evaluated
    // yet (deferred until a candidate of this seg_len survives the slack
    // check), Some(None) = removal infeasible, Some(Some(m)) = metrics.
    let mut m1_eval: [Option<Option<RouteMetrics>>; 4] = [None, None, None, None];
    // Warp mode: transient warp arrays for the intra-route base (route1 minus
    // the segment), built lazily per seg_len AT ENUMERATION time — intra
    // candidates need the combined route's ABSOLUTE penalty in their rank.
    let mut intra_warp: [Option<Option<Box<crate::warp::RouteWarp>>>; 4] =
        [None, None, None, None];
    // Warp mode: reversed segment per seg_len (the enumeration otherwise
    // never materialises it).
    let mut seg_rev_v: Vec<TaskRef> = Vec::new();

    for &seg_len in &SEGMENT_LENS {
        if i + seg_len > n1 {
            continue;
        }
        let segment: &[TaskRef] = &route1.steps[i..i + seg_len];
        if segment.iter().any(|t| step_loc(problem, *t).is_none()) {
            continue;
        }
        let seg0 = step_loc(problem, segment[0]).unwrap();
        let seg_last = step_loc(problem, segment[seg_len - 1]).unwrap();
        let seg_service: f64 =
            segment.iter().map(|t| t.description(problem).service as f64 * 1e-6).sum();
        // Internal arc cost of the segment, forward and reversed.
        let mut internal_fwd = 0.0;
        let mut internal_rev = 0.0;
        for w in 0..seg_len.saturating_sub(1) {
            let a = step_loc(problem, segment[w]).unwrap();
            let b = step_loc(problem, segment[w + 1]).unwrap();
            internal_fwd += arc_cost(m1t, c1, a, b);
            internal_rev += arc_cost(m1t, c1, b, a);
        }

        // route1 after removing the segment (used for r1==r2 base + the Move).
        let mut route1_after: Vec<TaskRef> = Vec::with_capacity(n1 - seg_len);
        route1_after.extend_from_slice(&route1.steps[..i]);
        route1_after.extend_from_slice(&route1.steps[i + seg_len..]);
        if have_s1 {
            // O(1) removal check; route1-after metrics are evaluated lazily in
            // the confirm loop, only when a candidate of this seg_len survives.
            let Some(Judge::Slack(cache)) = judge.as_deref() else { unreachable!() };
            let s1 = cache.get(r1).unwrap();
            if !s1.replace_seg_ok(problem, matrix, veh1, i, i + seg_len, &[]) {
                op_slack_skip(OP_RELOC);
                continue; // removal provably infeasible — skip seg_len
            }
        } else if warp_sw.is_none() {
            let m1_after = if route1_after.is_empty() {
                Some(RouteMetrics::default())
            } else {
                op_confirm_eval(OP_RELOC);
                evaluate_route(problem, matrix, veh1, &route1_after).ok()
            };
            if m1_after.is_none() {
                m1_eval[seg_len] = Some(None);
                continue; // removal infeasible (e.g. split a shipment) — skip seg_len
            }
            m1_eval[seg_len] = Some(m1_after);
        }
        // Warp mode: removal never fails — instead its penalty term enters the
        // rank. ABSOLUTE penalty of route1-after (route1.metrics.cost below
        // already carries the CURRENT penalty, so subtracting it and adding
        // the candidate's absolute penalty yields the true penalised delta).
        let pen_r1_after: f64 = match (warp_sw, judge.as_deref()) {
            (Some(sw), Some(Judge::Warp(cache, _))) if !route1_after.is_empty() => cache
                .get(r1)
                .and_then(|w1| w1.replace_seg_viol(problem, matrix, i, i + seg_len, &[]))
                .map_or(0.0, |v| v.penalty(sw)),
            _ => 0.0,
        };
        let delta_r1 = if route1_after.is_empty() {
            0.0 - route1.metrics.cost
        } else {
            let base = *arc_base1
                .get_or_insert_with(|| route_arc_cost(problem, matrix, veh1, &route1.steps));
            let prev = if i == 0 { depot_start(veh1) } else { step_loc(problem, route1.steps[i - 1]) };
            let next = if i + seg_len == n1 {
                depot_end(veh1)
            } else {
                step_loc(problem, route1.steps[i + seg_len])
            };
            let removed = prev.map_or(0.0, |p| arc_cost(m1t, c1, p, seg0))
                + internal_fwd
                + next.map_or(0.0, |nx| arc_cost(m1t, c1, seg_last, nx));
            let added = match (prev, next) {
                (Some(p), Some(nx)) => arc_cost(m1t, c1, p, nx),
                _ => 0.0,
            };
            base + added - removed - seg_service - route1.metrics.cost
        };
        r1_after_cache[seg_len] = Some((route1_after, delta_r1));
        let route1_after: &[TaskRef] = &r1_after_cache[seg_len].as_ref().unwrap().0;
        if warp_sw.is_some() {
            seg_rev_v.clear();
            seg_rev_v.extend(segment.iter().rev().copied());
        }

        // The inverted enumeration never consults nmark — only the legacy
        // scan (fallback or BROOOM_CHECK_INV cross-check) needs the marks.
        if inv_marks.is_none() || check_inv {
            nmark_set(granular, seg0, matrix.n);
        }

        for r2 in 0..sol.routes.len() {
            // Under Marked/Off an empty mark slice means zero candidate
            // positions in this route — skip the per-route setup entirely.
            // (Trajectory-neutral given the gating; kept off under the
            // cross-check so the scan comparison still runs.)
            if extremes != crate::posidx::RelocExtremes::Full && !check_inv {
                if let Some(m) = inv_marks {
                    if inv_slice(m, r2).is_empty() {
                        continue;
                    }
                }
            }
            let route2 = &sol.routes[r2];
            let veh2 = &problem.vehicles[route2.vehicle_idx];
            if !segment.iter().all(|t| veh2.has_skills(t.skills(problem))) {
                continue;
            }
            let (m2t, c2) = (matrix.of(veh2), cost_coef(veh2));
            let base: &[TaskRef] = if r1 == r2 { &route1_after } else { &route2.steps };
            let nb = base.len();
            // The segment's own arcs, as this vehicle drives them.
            let (internal_fwd, internal_rev) = if r1 == r2 || seg_len < 2 || same_costs(matrix, veh1, veh2) {
                (internal_fwd, internal_rev)
            } else {
                segment.windows(2).fold((0.0, 0.0), |(fwd, rev), w| {
                    let [a, b] = [w[0], w[1]].map(|t| step_loc(problem, t).unwrap());
                    (fwd + arc_cost(m2t, c2, a, b), rev + arc_cost(m2t, c2, b, a))
                })
            };
            let ds2 = depot_start(veh2);
            let de2 = depot_end(veh2);

            // Warp mode: penalty source for this destination — the combined
            // intra base (absolute penalty) or route2 (relative delta).
            let intra_w: Option<&crate::warp::RouteWarp> = if warp_sw.is_some() && r1 == r2 {
                intra_warp[seg_len]
                    .get_or_insert_with(|| {
                        crate::warp::RouteWarp::build(problem, matrix, veh1, route1_after)
                            .map(Box::new)
                    })
                    .as_deref()
            } else {
                None
            };
            if r1 != r2 {
                if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
                    cache.ensure(r2, problem, matrix, sol);
                }
            }
            let warp2: Option<&crate::warp::RouteWarp> = match judge.as_deref() {
                Some(Judge::Warp(cache, _)) if r1 != r2 => cache.get(r2),
                _ => None,
            };

            // Candidate positions: granular (adjacent to a top-K neighbour of
            // seg0) plus the two extremes — mirrors the slow path. Inverted
            // O(K) generation when the index is armed; the legacy O(nb) scan
            // otherwise (and as a cross-check under BROOOM_CHECK_INV).
            positions.clear();
            if let Some(m) = inv_marks {
                inv_emit(inv_slice(m, r2), r1 == r2, i, seg_len, nb, extremes, &mut positions);
                if check_inv {
                    let mut scanned: Vec<usize> = Vec::new();
                    scan_positions(problem, base, nb, extremes, &mut scanned);
                    assert_eq!(
                        positions, scanned,
                        "inverted enumeration diverged (r1={r1} r2={r2} i={i} seg_len={seg_len})"
                    );
                }
            } else {
                scan_positions(problem, base, nb, extremes, &mut positions);
            }

            for &j in &positions {
                if r1 == r2 && j == i {
                    // (no-op slot in the ORIGINAL route; harmless here since base
                    // is route1_after, but keep parity with the slow guard)
                }
                let pjprev = if j == 0 { ds2 } else { step_loc(problem, base[j - 1]) };
                let pjnext = if j == nb { de2 } else { step_loc(problem, base[j]) };
                // Removed arc at the insertion gap.
                let removed_gap = match (pjprev, pjnext) {
                    (Some(p), Some(n)) => arc_cost(m2t, c2, p, n),
                    _ => 0.0,
                };
                for rev in [false, true] {
                    if rev && seg_len < 2 {
                        continue;
                    }
                    let (ins0, ins_last, internal) = if rev {
                        (seg_last, seg0, internal_rev)
                    } else {
                        (seg0, seg_last, internal_fwd)
                    };
                    let added = match pjprev {
                        Some(p) => arc_cost(m2t, c2, p, ins0),
                        None => 0.0,
                    } + internal
                        + match pjnext {
                            Some(n) => arc_cost(m2t, c2, ins_last, n),
                            None => 0.0,
                        };
                    let delta_r2 = added - removed_gap + seg_service;
                    let mut delta = delta_r1 + delta_r2;
                    if let Some(sw) = warp_sw {
                        let seg_or: &[TaskRef] = if rev { &seg_rev_v } else { segment };
                        if r1 == r2 {
                            // Absolute penalty of the combined candidate route
                            // (delta_r1 already subtracted the penalised cost).
                            if let Some(v) = intra_w
                                .and_then(|w| w.replace_seg_viol(problem, matrix, j, j, seg_or))
                            {
                                delta += v.penalty(sw);
                            }
                        } else {
                            delta += pen_r1_after;
                            if let Some(d) = warp2.and_then(|w| {
                                w.penalty_delta(problem, matrix, sw, j, j, seg_or)
                            }) {
                                delta += d;
                            }
                        }
                    }
                    if delta < -1e-9 {
                        cands.push(Cand { delta, seg_len, r2, j, rev });
                    }
                }
            }
        }
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.delta.partial_cmp(&b.delta).unwrap());

    // Confirm feasibility best-first; first feasible candidate is the best move.
    // Transient slack arrays for the intra-route base (route1 minus the
    // segment), built lazily per seg_len.
    let mut intra_slack: [Option<Option<Box<crate::slack::RouteSlack>>>; 4] =
        [None, None, None, None];
    for cand in &cands {
        if best.as_ref().map_or(false, |b| cand.delta >= b.delta - 1e-12) {
            break; // can't beat the incumbent from here on (sorted)
        }
        // seg_len found removal-infeasible by a deferred evaluation?
        if matches!(&m1_eval[cand.seg_len], Some(None)) {
            continue;
        }
        let (route1_after, _) = r1_after_cache[cand.seg_len].as_ref().unwrap();
        let segment: Vec<TaskRef> = route1.steps[i..i + cand.seg_len].to_vec();
        let mut seg_oriented = segment.clone();
        if cand.rev {
            seg_oriented.reverse();
        }
        let route2 = &sol.routes[cand.r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        // O(seg) slack prefilter on the destination route (hard mode only —
        // warp mode has no infeasibility to prefilter; its penalty already
        // entered the rank and the confirm below is exact).
        if r1 == cand.r2 {
            if have_s1 {
                let s = intra_slack[cand.seg_len].get_or_insert_with(|| {
                    crate::slack::RouteSlack::build(problem, matrix, veh1, route1_after)
                        .map(Box::new)
                });
                if let Some(s) = s {
                    if !s.replace_seg_ok(problem, matrix, veh1, cand.j, cand.j, &seg_oriented) {
                        op_slack_skip(OP_RELOC);
                        continue;
                    }
                }
            }
        } else if let Some(Judge::Slack(cache)) = judge.as_deref_mut() {
            cache.ensure(cand.r2, problem, matrix, sol);
            if let Some(s2) = cache.get(cand.r2) {
                if !s2.replace_seg_ok(problem, matrix, veh2, cand.j, cand.j, &seg_oriented) {
                    op_slack_skip(OP_RELOC);
                    continue;
                }
            }
        }
        // Deferred route1-after evaluation (its metrics go into the Move).
        if r1 != cand.r2 && m1_eval[cand.seg_len].is_none() {
            let m = if route1_after.is_empty() {
                Some(RouteMetrics::default())
            } else {
                op_confirm_eval(OP_RELOC);
                evaluate_route(problem, matrix, veh1, route1_after).ok()
            };
            let dead = m.is_none();
            m1_eval[cand.seg_len] = Some(m);
            if dead {
                continue;
            }
        }
        let base: &[TaskRef] = if r1 == cand.r2 { route1_after } else { &route2.steps };
        let mut cand2 = Vec::with_capacity(base.len() + cand.seg_len);
        cand2.extend_from_slice(&base[..cand.j]);
        cand2.extend_from_slice(&seg_oriented);
        cand2.extend_from_slice(&base[cand.j..]);
        op_confirm_eval(OP_RELOC);
        let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
            Ok(m) => m,
            Err(_) => continue,
        };
        // Build the move with authoritative metrics.
        let touched = segment;
        if r1 == cand.r2 {
            let real_delta = m2.cost - route1.metrics.cost;
            consider(best, Move {
                delta: real_delta,
                route_updates: vec![(r1, Some((cand2, m2)))],
                touched,
            });
        } else {
            let m1 = m1_eval[cand.seg_len].as_ref().unwrap().clone().unwrap();
            let real_delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
            check_delta(cand.delta, real_delta, true);
            let upd1 = if route1_after.is_empty() {
                (r1, None)
            } else {
                (r1, Some((route1_after.clone(), m1)))
            };
            consider(best, Move {
                delta: real_delta,
                route_updates: vec![upd1, (cand.r2, Some((cand2, m2)))],
                touched,
            });
        }
        break; // first feasible (best-by-cost) accepted
    }
}

/// 2-opt restricted to reversals that include position `i` in route `r1`.
fn try_two_opt_through(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    judge: Option<&mut Judge>,
    best: &mut Option<Move>,
) {
    let mut judge = judge;
    let route = &sol.routes[r1];
    let n = route.steps.len();
    if n < 3 { return; }
    let veh = &problem.vehicles[route.vehicle_idx];

    // Fast path: O(1) edge-delta cost per (a,b) reversal (internal arc sums
    // maintained incrementally), then confirm feasibility lazily best-first.
    if fast_ls_enabled() && fast_cost_eligible(problem) {
        let locs: Vec<Option<usize>> = route.steps.iter().map(|&s| step_loc(problem, s)).collect();
        if locs.iter().all(|l| l.is_some()) {
            let matrix = matrix.of(veh);
    let c = cost_coef(veh);
            let loc = |k: usize| locs[k].unwrap();
            let ds = depot_start(veh);
            let de = depot_end(veh);
            struct C2 { delta: f64, a: usize, b: usize }
            let mut cands: Vec<C2> = Vec::new();
            // Warp mode: judge reversals by their exact penalty delta too —
            // reversals are THE repair move for time-window order violations.
            if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
                cache.ensure(r1, problem, matrix, sol);
            }
            let (warp1, warp_sw) = match judge.as_deref() {
                Some(Judge::Warp(cache, sw)) => (cache.get(r1), Some(*sw)),
                _ => (None, None),
            };
            let base_pen = match (warp1, warp_sw) {
                (Some(w), Some(sw)) => w.viol().penalty(sw),
                _ => 0.0,
            };
            for a in 0..n - 1 {
                if a > i { break; } // need a ≤ i
                let prev = if a == 0 { ds } else { Some(loc(a - 1)) };
                let mut fwd = 0.0; // forward internal arc sum of [a..b]
                let mut rev = 0.0; // reversed internal arc sum
                // Reversed-segment stats for warp: Tws of locs[b..=a] reversed
                // and the max prefix sum of per-stop pickup−delivery, both
                // extended O(1) per b (front extension).
                let mut rev_stats = warp1.map(|w| w.stop_stats(problem, route.steps[a]));
                for b in a + 1..n {
                    // extend the window to include edge (b-1,b)
                    fwd += arc_cost(matrix, c, loc(b - 1), loc(b));
                    rev += arc_cost(matrix, c, loc(b), loc(b - 1));
                    if let (Some(w), Some((rtws, rmax))) = (warp1, rev_stats.as_mut()) {
                        let (node_b, c_b) = w.stop_stats(problem, route.steps[b]);
                        let edge = w.edge_dur(matrix, loc(b), loc(b - 1));
                        *rtws = crate::warp::Tws::merge(node_b, edge, *rtws);
                        *rmax = c_b + (*rmax).max(0);
                    }
                    if b < i { continue; } // need b ≥ i
                    let next = if b + 1 >= n { de } else { Some(loc(b + 1)) };
                    let old_e = prev.map_or(0.0, |p| arc_cost(matrix, c, p, loc(a)))
                        + next.map_or(0.0, |nx| arc_cost(matrix, c, loc(b), nx));
                    let new_e = prev.map_or(0.0, |p| arc_cost(matrix, c, p, loc(b)))
                        + next.map_or(0.0, |nx| arc_cost(matrix, c, loc(a), nx));
                    let mut delta = (new_e + rev) - (old_e + fwd);
                    if let (Some(w), Some(sw), Some((rtws, rmax))) = (warp1, warp_sw, rev_stats.as_ref()) {
                        delta += w.reversal_viol(matrix, a, b, *rtws, *rmax).penalty(sw) - base_pen;
                    }
                    if delta < -1e-9 {
                        cands.push(C2 { delta, a, b });
                    }
                }
            }
            if cands.is_empty() {
                return;
            }
            cands.sort_by(|x, y| x.delta.partial_cmp(&y.delta).unwrap());
            let mut rev_seg: Vec<TaskRef> = Vec::new();
            for cd in &cands {
                if best.as_ref().map_or(false, |bm| cd.delta >= bm.delta - 1e-12) {
                    break;
                }
                // O(segment) slack prefilter: the reversal replaces [a, b]
                // with its mirror — chain the reversed stops, land on lat[b+1].
                if let Some(Judge::Slack(cache)) = judge.as_deref_mut() {
                    cache.ensure(r1, problem, matrix, sol);
                    if let Some(s) = cache.get(r1) {
                        rev_seg.clear();
                        rev_seg.extend(route.steps[cd.a..=cd.b].iter().rev().copied());
                        if !s.replace_seg_ok(problem, matrix, veh, cd.a, cd.b + 1, &rev_seg) {
                            op_slack_skip(OP_TWO_OPT);
                            continue;
                        }
                    }
                }
                let mut cand = route.steps.clone();
                cand[cd.a..=cd.b].reverse();
                op_confirm_eval(OP_TWO_OPT);
                let m = match evaluate_route(problem, matrix, veh, &cand) {
                    Ok(m) => m, Err(_) => continue,
                };
                let delta = m.cost - route.metrics.cost;
                let touched = cand[cd.a..=cd.b].to_vec();
                consider(best, Move { delta, route_updates: vec![(r1, Some((cand, m)))], touched });
                break;
            }
            return;
        }
    }

    for a in 0..n - 1 {
        for b in a + 1..n {
            if i < a || i > b { continue; }
            let mut cand = route.steps.clone();
            cand[a..=b].reverse();
            let m = match evaluate_route(problem, matrix, veh, &cand) {
                Ok(m) => m, Err(_) => continue,
            };
            let delta = m.cost - route.metrics.cost;
            consider(best, Move {
                delta,
                route_updates: vec![(r1, Some((cand.clone(), m)))],
                touched: cand[a..=b].to_vec(),
            });
        }
    }
}

/// Exchange operator: swap the task at (r1, i) with each task in another
/// route. With granularity, only swap with tasks whose location is among
/// the K nearest neighbors of (r1, i)'s location.
fn try_exchange_with(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    let mut judge = judge;
    let n_routes = sol.routes.len();
    let a = sol.routes[r1].steps[i];
    let a_loc = a.description(problem).location.index;

    // Fast path: O(1) edge-delta per swap, lazy feasibility confirm best-first.
    let fast = granular.is_some() && fast_ls_enabled() && fast_cost_eligible(problem);
    if fast {
        let Some(aloc) = a_loc else { return };
        // Inverted pair source (see try_swap_star — same contract: ascending
        // j per r2, identical pair set as the nmark scan).
        let inv_pairs: Option<&[(u32, u32)]> = match (posidx, marks) {
            (Some(px), Some(m)) if px.pair_inv => Some(m),
            _ => None,
        };
        let check_inv = inv_pairs.is_some() && posidx.is_some_and(|px| px.check_inv);
        if inv_pairs.is_none() || check_inv {
            nmark_set(granular.unwrap(), aloc, matrix.n);
        }
        let route1 = &sol.routes[r1];
        let veh1 = &problem.vehicles[route1.vehicle_idx];
        let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));
        let n1 = route1.steps.len();
        let a_serv = a.description(problem).service as f64 * 1e-6;
        let pi = if i == 0 { depot_start(veh1) } else { step_loc(problem, route1.steps[i - 1]) };
        let ni = if i + 1 >= n1 { depot_end(veh1) } else { step_loc(problem, route1.steps[i + 1]) };
        let old_a = pi.map_or(0.0, |p| arc_cost(m1t, c1, p, aloc))
            + ni.map_or(0.0, |n| arc_cost(m1t, c1, aloc, n));
        struct EC { delta: f64, r2: usize, j: usize }
        let mut cands: Vec<EC> = Vec::new();
        let mut js: Vec<u32> = Vec::new();
        if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
            cache.ensure(r1, problem, matrix, sol);
        }
        for r2 in 0..n_routes {
            if r2 == r1 { continue; }
            let inv_js: Option<&[(u32, u32)]> = inv_pairs.map(|m| inv_slice(m, r2));
            if let Some(s) = inv_js {
                if s.is_empty() && !check_inv { continue; }
            }
            let route2 = &sol.routes[r2];
            let veh2 = &problem.vehicles[route2.vehicle_idx];
            if !veh2.has_skills(a.skills(problem)) { continue; }
            let (m2t, c2) = (matrix.of(veh2), cost_coef(veh2));
            let n2 = route2.steps.len();
            // Warp mode: both sides' penalty deltas are RELATIVE (the confirm
            // subtracts both routes' penalised metrics).
            if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
                cache.ensure(r2, problem, matrix, sol);
            }
            let (warp1, warp2, wsw) = match judge.as_deref() {
                Some(Judge::Warp(cache, sw)) => (cache.get(r1), cache.get(r2), Some(*sw)),
                _ => (None, None, None),
            };
            js.clear();
            match inv_js {
                Some(s) => js.extend(s.iter().map(|&(_, j)| j)),
                None => {
                    for j in 0..n2 {
                        let Some(bloc) = step_loc(problem, route2.steps[j]) else { continue };
                        if !nmark_has(bloc) { continue; }
                        js.push(j as u32);
                    }
                }
            }
            if check_inv {
                let mut scanned: Vec<u32> = Vec::new();
                for j in 0..n2 {
                    let Some(bloc) = step_loc(problem, route2.steps[j]) else { continue };
                    if !nmark_has(bloc) { continue; }
                    scanned.push(j as u32);
                }
                assert_eq!(js, scanned, "inverted exchange pair scan diverged (r1={r1} r2={r2} i={i})");
            }
            for &j in &js {
                let j = j as usize;
                let b = route2.steps[j];
                let Some(bloc) = step_loc(problem, b) else { continue };
                if !veh1.has_skills(b.skills(problem)) { continue; }
                let b_serv = b.description(problem).service as f64 * 1e-6;
                // r1: a→b at i.
                let new_a = pi.map_or(0.0, |p| arc_cost(m1t, c1, p, bloc))
                    + ni.map_or(0.0, |n| arc_cost(m1t, c1, bloc, n));
                let d1 = (new_a - old_a) + (b_serv - a_serv);
                // r2: b→a at j.
                let pj = if j == 0 { depot_start(veh2) } else { step_loc(problem, route2.steps[j - 1]) };
                let nj = if j + 1 >= n2 { depot_end(veh2) } else { step_loc(problem, route2.steps[j + 1]) };
                let old_b = pj.map_or(0.0, |p| arc_cost(m2t, c2, p, bloc))
                    + nj.map_or(0.0, |n| arc_cost(m2t, c2, bloc, n));
                let new_b = pj.map_or(0.0, |p| arc_cost(m2t, c2, p, aloc))
                    + nj.map_or(0.0, |n| arc_cost(m2t, c2, aloc, n));
                let d2 = (new_b - old_b) + (a_serv - b_serv);
                let mut delta = d1 + d2;
                if let (Some(w1), Some(w2), Some(sw)) = (warp1, warp2, wsw) {
                    if let (Some(p1), Some(p2)) = (
                        w1.penalty_delta(problem, matrix, sw, i, i + 1, &[b]),
                        w2.penalty_delta(problem, matrix, sw, j, j + 1, &[a]),
                    ) {
                        delta += p1 + p2;
                    }
                }
                if delta < -1e-9 {
                    cands.push(EC { delta, r2, j });
                }
            }
        }
        if cands.is_empty() { return; }
        cands.sort_by(|x, y| x.delta.partial_cmp(&y.delta).unwrap());
        for cd in &cands {
            if best.as_ref().map_or(false, |bm| cd.delta >= bm.delta - 1e-12) { break; }
            let route2 = &sol.routes[cd.r2];
            let veh2 = &problem.vehicles[route2.vehicle_idx];
            let b = route2.steps[cd.j];
            // O(1) slack prefilter: replace a with b at i in r1, b with a at j in r2.
            if let Some(Judge::Slack(cache)) = judge.as_deref_mut() {
                cache.ensure(r1, problem, matrix, sol);
                cache.ensure(cd.r2, problem, matrix, sol);
                let ok = match (cache.get(r1), cache.get(cd.r2)) {
                    (Some(s1), Some(s2)) => {
                        s1.replace_seg_ok(problem, matrix, veh1, i, i + 1, &[b])
                            && s2.replace_seg_ok(problem, matrix, veh2, cd.j, cd.j + 1, &[a])
                    }
                    _ => true,
                };
                if !ok {
                    op_slack_skip(OP_EXCH);
                    continue;
                }
            }
            let mut cand1 = route1.steps.clone();
            let mut cand2 = route2.steps.clone();
            cand1[i] = b;
            cand2[cd.j] = a;
            op_confirm_eval(OP_EXCH);
            let m1 = match evaluate_route(problem, matrix, veh1, &cand1) { Ok(m) => m, Err(_) => continue };
            op_confirm_eval(OP_EXCH);
            let m2 = match evaluate_route(problem, matrix, veh2, &cand2) { Ok(m) => m, Err(_) => continue };
            let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
            check_delta(cd.delta, delta, true);
            consider(best, Move {
                delta,
                route_updates: vec![(r1, Some((cand1, m1))), (cd.r2, Some((cand2, m2)))],
                touched: vec![a, b],
            });
            break;
        }
        return;
    }

    // Slow path (non-eligible / no granular): build the membership set once.
    let neighbor_set: Option<HashSet<usize>> = match (granular, a_loc) {
        (Some(g), Some(loc)) => Some(g.neighbors(loc).collect()),
        _ => None,
    };
    for r2 in 0..n_routes {
        if r2 == r1 { continue; }
        let route1 = &sol.routes[r1];
        let route2 = &sol.routes[r2];
        let veh1 = &problem.vehicles[route1.vehicle_idx];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        if !veh2.has_skills(a.skills(problem)) { continue; }

        let n2 = route2.steps.len();
        for j in 0..n2 {
            let b = route2.steps[j];
            if let Some(set) = &neighbor_set {
                let b_loc = b.description(problem).location.index;
                if b_loc.map_or(true, |l| !set.contains(&l)) { continue; }
            }
            if !veh1.has_skills(b.skills(problem)) { continue; }
            let mut cand1 = route1.steps.clone();
            let mut cand2 = route2.steps.clone();
            cand1[i] = b;
            cand2[j] = a;
            let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
                Ok(m) => m, Err(_) => continue,
            };
            let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
                Ok(m) => m, Err(_) => continue,
            };
            let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
            consider(best, Move {
                delta,
                route_updates: vec![
                    (r1, Some((cand1, m1))),
                    (r2, Some((cand2, m2))),
                ],
                touched: vec![a, b],
            });
        }
    }
}

/// 2-opt*: cut both routes at one point each, swap their tails. Specifically
/// new_r1 = r1[..=i] + r2[j..], new_r2 = r2[..j] + r1[i+1..]. Granularity
/// limits the j range to cut-points adjacent to a top-K matrix neighbor of
/// the (r1, i) location.
fn try_two_opt_star(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    // Large-N guard (matrix.n ≥ 500): keep the slow path so the top-level
    // polish on big instances stays byte-identical to the shipped engine —
    // the fast variant is cost-identical but tie-breaks differently, which
    // measured +0.13% on one of three N=1000 seeds. Small-N (where the HGS
    // education lives) takes the fast path.
    // NOTE: not warp-converted — under warp mode it runs BLIND (arc-only
    // rank, exact penalised confirm): sound, but misses penalty-repair tail
    // swaps. Convert if education measurements say it matters.
    if granular.is_some() && fast_ls_enabled() && fast_cost_eligible(problem) && matrix.n < 500 {
        try_two_opt_star_fast(problem, matrix, sol, r1, i, granular.unwrap(), judge, posidx, marks, best);
        return;
    }
    try_two_opt_star_slow(problem, matrix, sol, r1, i, granular, best);
}

/// For every position, what the arcs from there to the end depot cost more on
/// `other` than on `own`.
fn tail_extra(
    problem: &Problem, matrix: &Matrix, own: &crate::problem::Vehicle, other: &crate::problem::Vehicle, steps: &[TaskRef],
) -> Vec<f64> {
    let (m, c, mo, co) = (matrix.of(own), cost_coef(own), matrix.of(other), cost_coef(other));
    let mut extra = vec![0.0; steps.len() + 1];
    let mut next = depot_end(own);
    for k in (0..steps.len()).rev() {
        let here = step_loc(problem, steps[k]);
        extra[k] = extra[k + 1]
            + match (here, next) {
                (Some(a), Some(b)) => arc_cost(mo, co, a, b) - arc_cost(m, c, a, b),
                _ => 0.0,
            };
        next = here.or(next);
    }
    extra
}

/// Fast 2-opt*: the tail swap changes exactly four boundary arcs — everything
/// else (tail internals, the tails' return-to-depot legs, service totals,
/// fixed costs) moves between the two routes unchanged. Exact only when both
/// vehicles share start AND end depots (otherwise the tail's depot leg does
/// not cancel); pairs with differing depots fall back to full evaluation
/// inline. Candidates are ranked by the O(1) delta, then confirmed lazily
/// best-first by the authoritative evaluator (TW/capacity feasibility of a
/// tail swap is what usually kills it).
fn try_two_opt_star_fast(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: &Granular,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    let mut judge = judge;
    let n_routes = sol.routes.len();
    let route1 = &sol.routes[r1];
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let n1 = route1.steps.len();
    let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));
    let Some(a_i) = step_loc(problem, route1.steps[i]) else {
        return;
    };
    // Inverted pair source (see try_swap_star).
    let inv_pairs: Option<&[(u32, u32)]> = match (posidx, marks) {
        (Some(px), Some(m)) if px.pair_inv => Some(m),
        _ => None,
    };
    let check_inv = inv_pairs.is_some() && posidx.is_some_and(|px| px.check_inv);
    if inv_pairs.is_none() || check_inv {
        nmark_set(granular, a_i, matrix.n);
    }
    let next1 = if i + 1 < n1 {
        step_loc(problem, route1.steps[i + 1])
    } else {
        depot_end(veh1)
    };

    struct Cand {
        delta: f64,
        r2: usize,
        j: usize,
    }
    let mut cands: Vec<Cand> = Vec::new();
    let mut js: Vec<u32> = Vec::new();

    for r2 in 0..n_routes {
        if r2 == r1 {
            continue;
        }
        let route2 = &sol.routes[r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        // Same-depot gate: tails carry their depot legs with them, which only
        // cancels when both vehicles use the same depots. Otherwise evaluate
        // this pair the slow way (rare: multi-depot heterogeneous fleets).
        // NOTE: this fallback must run regardless of the inverted source —
        // the empty-slice skip below sits AFTER it on purpose.
        if depot_start(veh1) != depot_start(veh2) || depot_end(veh1) != depot_end(veh2) {
            two_opt_star_pair_slow(problem, matrix, sol, r1, i, r2, true, best);
            continue;
        }
        let inv_js: Option<&[(u32, u32)]> = inv_pairs.map(|m| inv_slice(m, r2));
        if let Some(s) = inv_js {
            if s.is_empty() && !check_inv {
                continue;
            }
        }
        let n2 = route2.steps.len();
        let (m2t, c2) = (matrix.of(veh2), cost_coef(veh2));
        // What each tail costs more on the other vehicle than on its own.
        let same = same_costs(matrix, veh1, veh2);
        let more1 = if same { Vec::new() } else { tail_extra(problem, matrix, veh1, veh2, &route1.steps) };
        let more2 = if same { Vec::new() } else { tail_extra(problem, matrix, veh2, veh1, &route2.steps) };

        js.clear();
        match inv_js {
            Some(s) => js.extend(s.iter().map(|&(_, j)| j)),
            None => {
                for j in 0..n2 {
                    // Granular parity with the slow path: only cut points
                    // whose r2[j] is a top-K neighbour of the anchor (j == n2
                    // has no r2[j] and is skipped there too).
                    let Some(b_j) = step_loc(problem, route2.steps[j]) else { continue };
                    if !nmark_has(b_j) {
                        continue;
                    }
                    js.push(j as u32);
                }
            }
        }
        if check_inv {
            let mut scanned: Vec<u32> = Vec::new();
            for j in 0..n2 {
                let Some(b_j) = step_loc(problem, route2.steps[j]) else { continue };
                if !nmark_has(b_j) {
                    continue;
                }
                scanned.push(j as u32);
            }
            assert_eq!(js, scanned, "inverted 2opt* pair scan diverged (r1={r1} r2={r2} i={i})");
        }
        for &j in &js {
            let j = j as usize;
            let Some(b_j) = step_loc(problem, route2.steps[j]) else {
                continue;
            };
            let prev2 = if j > 0 {
                step_loc(problem, route2.steps[j - 1])
            } else {
                depot_start(veh2)
            };
            // Δ = new boundary arcs − old boundary arcs.
            let old = match next1 {
                Some(n) => arc_cost(m1t, c1, a_i, n),
                None => 0.0,
            } + match prev2 {
                Some(p) => arc_cost(m2t, c2, p, b_j),
                None => 0.0,
            };
            let new = arc_cost(m1t, c1, a_i, b_j)
                + match (prev2, next1) {
                    (Some(p), Some(n)) => arc_cost(m2t, c2, p, n),
                    _ => 0.0,
                };
            let mut delta = new - old;
            if !same {
                delta += more1[i + 1] + more2[j];
            }
            if delta < -1e-9 {
                cands.push(Cand { delta, r2, j });
            }
        }
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.delta.partial_cmp(&b.delta).unwrap());

    for cand in &cands {
        if best.as_ref().map_or(false, |b| cand.delta >= b.delta - 1e-12) {
            break;
        }
        let route2 = &sol.routes[cand.r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();
        let j = cand.j;
        let r1_tail: &[TaskRef] = &route1.steps[i + 1..];
        let r2_tail: &[TaskRef] = &route2.steps[j..];
        if !r1_tail.iter().all(|t| veh2.has_skills(t.skills(problem))) {
            continue;
        }
        if !r2_tail.iter().all(|t| veh1.has_skills(t.skills(problem))) {
            continue;
        }
        // O(1) slack prefilter for the tail swap. Each route's `lat`/load
        // arrays remain valid for the new host only when both vehicles share
        // the same day window (depots/speed already equal on this path).
        if let Some(Judge::Slack(cache)) = judge.as_deref_mut() {
            if veh1.time_window() == veh2.time_window() {
                let m1t = matrix.of(veh1);
                let m2t = matrix.of(veh2);
                // The latest times to arrive hold for one who drives alike.
                let same = veh1.speed_factor == veh2.speed_factor && std::ptr::eq(m1t, m2t);
                cache.ensure(r1, problem, matrix, sol);
                cache.ensure(cand.r2, problem, matrix, sol);
                if let (Some(s1), Some(s2)) = (cache.get(r1), cache.get(cand.r2)) {
                    let dim = s1.dim();
                    if dim == s2.dim() && dim <= 8 {
                        let mut ok = true;
                        // new r1 = r1[..=i] + r2[j..]  (r2 tail is non-empty)
                        ok &= !same || s2.admits_arrival(m1t, j, s1.ect(i), Some(s1.loc(i)));
                        // new r2 = r2[..j] + r1[i+1..]
                        if i + 1 < n1 {
                            let (t2, from2) = s2.depart_before(j);
                            ok &= !same || s1.admits_arrival(m2t, i + 1, t2, from2);
                        } else if j > 0 {
                            // truncated r2 must still reach its end depot
                            let (t2, from2) = s2.depart_before(j);
                            ok &= s2.admits_arrival(m2t, n2, t2, from2);
                        }
                        if ok {
                            // Load checkpoints: prefixes shift by the change in
                            // downstream deliveries, tails by the change in
                            // carried pickups.
                            let mut shift1 = [0i64; 8];
                            let mut shift2 = [0i64; 8];
                            let mut nshift1 = [0i64; 8];
                            let mut nshift2 = [0i64; 8];
                            for d in 0..dim {
                                let del_tail1 = s1.del_pre(n1, d) - s1.del_pre(i + 1, d);
                                let del_tail2 = s2.del_pre(n2, d) - s2.del_pre(j, d);
                                shift1[d] = del_tail2 - del_tail1;
                                nshift1[d] = -shift1[d];
                                shift2[d] = s1.pick_pre(i + 1, d) - s2.pick_pre(j, d);
                                nshift2[d] = -shift2[d];
                            }
                            ok &= s1.pre_shift_ok(veh1, i + 1, &shift1[..dim]);
                            ok &= s2.suf_shift_ok(veh1, j, &shift2[..dim]);
                            if i + 1 < n1 || j > 0 {
                                ok &= s2.pre_shift_ok(veh2, j, &nshift1[..dim]);
                                ok &= s1.suf_shift_ok(veh2, i + 1, &nshift2[..dim]);
                            }
                        }
                        if !ok {
                            op_slack_skip(OP_TWO_OPT_STAR);
                            continue;
                        }
                    }
                }
            }
        }
        let mut cand1: Vec<TaskRef> = Vec::with_capacity(i + 1 + (n2 - j));
        cand1.extend_from_slice(&route1.steps[..=i]);
        cand1.extend_from_slice(r2_tail);
        let mut cand2: Vec<TaskRef> = Vec::with_capacity(j + (n1 - i - 1));
        cand2.extend_from_slice(&route2.steps[..j]);
        cand2.extend_from_slice(r1_tail);
        op_confirm_eval(OP_TWO_OPT_STAR);
        let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
            Ok(m) => m,
            Err(_) => continue,
        };
        op_confirm_eval(OP_TWO_OPT_STAR);
        let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
        check_delta(cand.delta, delta, m1.cost > 0.0 && m2.cost > 0.0);
        let mut touched: Vec<TaskRef> = Vec::new();
        touched.push(route1.steps[i]);
        if j < n2 {
            touched.push(route2.steps[j]);
        }
        consider(best, Move {
            delta,
            route_updates: vec![(r1, Some((cand1, m1))), (cand.r2, Some((cand2, m2)))],
            touched,
        });
        break; // first feasible = best feasible (sorted by exact cost)
    }
}

/// Slow-path 2-opt* for a single (r1, r2) pair — used by the fast path as a
/// fallback when the pair's depots differ. `use_nmark` says the caller already
/// stamped the anchor's neighbours into the thread-local buffer.
fn two_opt_star_pair_slow(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    r2: usize,
    use_nmark: bool,
    best: &mut Option<Move>,
) {
    let route1 = &sol.routes[r1];
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let n1 = route1.steps.len();
    let route2 = &sol.routes[r2];
    let veh2 = &problem.vehicles[route2.vehicle_idx];
    let n2 = route2.steps.len();
    for j in 0..=n2 {
        if use_nmark {
            let r2_j_loc = if j < n2 { step_loc(problem, route2.steps[j]) } else { None };
            if !r2_j_loc.map_or(false, nmark_has) {
                continue;
            }
        }
        let r1_tail: &[TaskRef] = &route1.steps[i + 1..];
        let r2_tail: &[TaskRef] = &route2.steps[j..];
        if !r1_tail.iter().all(|t| veh2.has_skills(t.skills(problem))) {
            continue;
        }
        if !r2_tail.iter().all(|t| veh1.has_skills(t.skills(problem))) {
            continue;
        }
        let mut cand1: Vec<TaskRef> = Vec::with_capacity(i + 1 + (n2 - j));
        cand1.extend_from_slice(&route1.steps[..=i]);
        cand1.extend_from_slice(r2_tail);
        let mut cand2: Vec<TaskRef> = Vec::with_capacity(j + (n1 - i - 1));
        cand2.extend_from_slice(&route2.steps[..j]);
        cand2.extend_from_slice(r1_tail);
        let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
        let mut touched: Vec<TaskRef> = Vec::new();
        touched.push(route1.steps[i]);
        if j < n2 {
            touched.push(route2.steps[j]);
        }
        consider(best, Move {
            delta,
            route_updates: vec![(r1, Some((cand1, m1))), (r2, Some((cand2, m2)))],
            touched,
        });
    }
}

fn try_two_opt_star_slow(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    best: &mut Option<Move>,
) {
    let n_routes = sol.routes.len();
    let route1 = &sol.routes[r1];
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let n1 = route1.steps.len();
    let anchor = route1.steps[i].description(problem).location.index;
    let has_gran = match (granular, anchor) {
        (Some(g), Some(loc)) => { nmark_set(g, loc, matrix.n); true }
        _ => false,
    };

    for r2 in 0..n_routes {
        if r2 == r1 { continue; }
        let route2 = &sol.routes[r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();

        // r1[..=i] gets r2[j..] tail; r2[..j] gets r1[i+1..] tail.
        // Iterate j over every cut point in r2 where the resulting swap
        // brings something near i's location into the swap zone.
        for j in 0..=n2 {
            // Granular: skip if neither (r1[i], r2[j]) edge nor the new
            // (r2[j-1], r1[i+1]) edge involves a near neighbor.
            if has_gran {
                let r2_j_loc = if j < n2 {
                    route2.steps[j].description(problem).location.index
                } else { None };
                let near = r2_j_loc.map_or(false, nmark_has);
                if !near { continue; }
            }

            let r1_tail: &[TaskRef] = &route1.steps[i + 1..];
            let r2_tail: &[TaskRef] = &route2.steps[j..];

            // Skill checks: r2's tail must fit r1's vehicle and vice versa.
            if !r1_tail.iter().all(|t| veh2.has_skills(t.skills(problem))) { continue; }
            if !r2_tail.iter().all(|t| veh1.has_skills(t.skills(problem))) { continue; }

            // Build candidates.
            let mut cand1: Vec<TaskRef> = Vec::with_capacity(i + 1 + (n2 - j));
            cand1.extend_from_slice(&route1.steps[..=i]);
            cand1.extend_from_slice(r2_tail);

            let mut cand2: Vec<TaskRef> = Vec::with_capacity(j + (n1 - i - 1));
            cand2.extend_from_slice(&route2.steps[..j]);
            cand2.extend_from_slice(r1_tail);

            let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
                Ok(m) => m, Err(_) => continue,
            };
            let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
                Ok(m) => m, Err(_) => continue,
            };
            let delta = (m1.cost - route1.metrics.cost)
                      + (m2.cost - route2.metrics.cost);

            // Touched: the boundary tasks that just got new neighbors.
            let mut touched: Vec<TaskRef> = Vec::new();
            touched.push(route1.steps[i]);
            if j < n2 { touched.push(route2.steps[j]); }
            consider(best, Move {
                delta,
                route_updates: vec![
                    (r1, Some((cand1, m1))),
                    (r2, Some((cand2, m2))),
                ],
                touched,
            });
        }
    }
}

thread_local! {
    /// swap*'s per-pair transient slack arrays (r2 \ {t2}): one scratch per
    /// thread, rebuilt in place — the millions of per-pair builds reuse the
    /// same Vec capacities instead of allocating 7 fresh Vecs each.
    static SWAP_S2_SCRATCH: std::cell::RefCell<crate::slack::RouteSlack> =
        std::cell::RefCell::new(crate::slack::RouteSlack::scratch());
    /// Insertion-position ranking buffer for `best_feasible_insertion_delta`.
    static INS_ORDER: std::cell::RefCell<Vec<(f64, usize)>> =
        std::cell::RefCell::new(Vec::new());
    /// swap*'s persistent top-3 insertion cache (see Top3Cache).
    static SWAP_TOP3: std::cell::RefCell<Top3Cache> =
        std::cell::RefCell::new(Top3Cache { epoch: 0, n_slots: 0, entries: Vec::new() });
}

/// swap*'s top-3 insertion cache: for (task, route slot), the 3 cheapest
/// feasibility-ignoring insertion deltas of the task into the FULL route,
/// with positions. The same numbers swap* used to recompute lazily per
/// (probe, r2) — now validated in O(1) against the PosIndex per-slot
/// generation and reused across probes and passes until the route changes.
/// The per-call epoch isolates LS calls (and solutions) from each other
/// while the flat allocation is reused for the thread's lifetime.
struct Top3Cache {
    epoch: u32,
    n_slots: usize,
    /// Indexed task_key * n_slots + slot.
    entries: Vec<Top3Entry>,
}

#[derive(Clone, Copy)]
struct Top3Entry {
    epoch: u32,
    gen: u32,
    top3: [(f64, u32); 3],
}

const TOP3_EMPTY: [(f64, u32); 3] = [(f64::INFINITY, u32::MAX); 3];

/// Arm the thread's top-3 cache for one local-search call: bump the epoch
/// (invalidating every prior entry in O(1)) and size the flat buffer.
fn swap_top3_arm(n_keys: usize, n_slots: usize) {
    SWAP_TOP3.with(|c| {
        let mut c = c.borrow_mut();
        c.epoch = c.epoch.wrapping_add(1);
        if c.epoch == 0 {
            // Epoch wrapped: stale entries from epoch 0 four billion calls
            // ago would validate — flush and restart at 1.
            c.entries.clear();
            c.epoch = 1;
        }
        c.n_slots = n_slots;
        let need = n_keys * n_slots;
        if c.entries.len() < need {
            c.entries.resize(need, Top3Entry { epoch: 0, gen: 0, top3: TOP3_EMPTY });
        }
    });
}

/// Top-3 cheapest feasibility-ignoring insertion deltas of `task` into the
/// full `steps`, with positions. The float expression matches
/// `pred_cheapest_insert` term for term (same `added - removed + tserv`);
/// unfilled slots are (INFINITY, u32::MAX) — the sentinel position never
/// collides with a real adjacency exclusion.
fn top3_compute(
    problem: &Problem,
    matrix: &Matrix,
    veh: &crate::problem::Vehicle,
    steps: &[TaskRef],
    task: TaskRef,
) -> [(f64, u32); 3] {
    let mut t = TOP3_EMPTY;
    let Some(tloc) = step_loc(problem, task) else { return t };
    let matrix = matrix.of(veh);
    let c = cost_coef(veh);
    let nb = steps.len();
    let tserv = task.description(problem).service as f64 * 1e-6;
    let ds = depot_start(veh);
    let de = depot_end(veh);
    for pos in 0..=nb {
        let prev = if pos == 0 { ds } else { step_loc(problem, steps[pos - 1]) };
        let next = if pos == nb { de } else { step_loc(problem, steps[pos]) };
        let added = prev.map_or(0.0, |p| arc_cost(matrix, c, p, tloc))
            + next.map_or(0.0, |n| arc_cost(matrix, c, tloc, n));
        let removed = match (prev, next) {
            (Some(p), Some(n)) => arc_cost(matrix, c, p, n),
            _ => 0.0,
        };
        let d = added - removed + tserv;
        if d < t[2].0 {
            t[2] = (d, pos as u32);
            if t[2].0 < t[1].0 {
                t.swap(1, 2);
            }
            if t[1].0 < t[0].0 {
                t.swap(0, 1);
            }
        }
    }
    t
}

/// Get-or-compute the cached top-3 of `task` into the route currently at
/// index `r` (steps given). Requires `swap_top3_arm` for this LS call.
fn top3_cached(
    problem: &Problem,
    matrix: &Matrix,
    veh: &crate::problem::Vehicle,
    steps: &[TaskRef],
    task: TaskRef,
    px: &crate::posidx::PosIndex,
    r: usize,
) -> [(f64, u32); 3] {
    let Some(key) = px.key_of(task) else {
        return top3_compute(problem, matrix, veh, steps, task);
    };
    let slot = px.slot_of(r);
    let gen = px.gen_of_slot(slot);
    SWAP_TOP3.with(|c| {
        let mut c = c.borrow_mut();
        let epoch = c.epoch;
        let idx = key * c.n_slots + slot;
        debug_assert!(idx < c.entries.len(), "Top3Cache not armed for this call");
        let e = &mut c.entries[idx];
        if e.epoch == epoch && e.gen == gen {
            return e.top3;
        }
        let t3 = top3_compute(problem, matrix, veh, steps, task);
        *e = Top3Entry { epoch, gen, top3: t3 };
        t3
    })
}

/// SwapStar (Vidal 2022, HGS-CVRP): swap two tasks t1 in r1, t2 in r2 but
/// place each task at its BEST position in the other route — not at the
/// old position of the swapped-out task. Unlike try_exchange_with, which
/// locks the swap to the same position. More expensive but finds moves
/// the other operators systematically miss.
///
/// Granular: only pairs (t1, t2) where t2 is among the K nearest to t1.
fn try_swap_star(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    mut judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    let n_routes = sol.routes.len();
    let route1 = &sol.routes[r1];
    let n1 = route1.steps.len();
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let t1 = route1.steps[i];
    let t1_loc = t1.description(problem).location.index;

    // Inverted pair enumeration (see posidx.rs): the (route, position) of
    // every task whose location is a granular neighbour of t1's — the same
    // pair set the nmark scan below admits, generated in O(K) instead of
    // O(total tasks) per probe. Ascending (r2, j): the per-r2 slices keep
    // the scan's ascending-j order, so the prune trajectory (best_sc/thresh
    // evolve during the scan) is identical.
    let inv_pairs: Option<&[(u32, u32)]> = match (posidx, marks) {
        (Some(px), Some(m)) if px.pair_inv => Some(m),
        _ => None,
    };
    let check_inv = inv_pairs.is_some() && posidx.is_some_and(|px| px.check_inv);
    let has_gran = match (granular, t1_loc) {
        (Some(g), Some(loc)) => {
            // The inverted source never consults nmark — only the legacy
            // scan (fallback or BROOOM_CHECK_INV cross-check) needs it.
            if inv_pairs.is_none() || check_inv {
                nmark_set(g, loc, matrix.n);
            }
            true
        }
        _ => false,
    };

    let mut r1_minus: Vec<TaskRef> = Vec::with_capacity(n1.saturating_sub(1));
    r1_minus.extend_from_slice(&route1.steps[..i]);
    r1_minus.extend_from_slice(&route1.steps[i + 1..]);

    // Fast pre-filter (simple envelope): a valid lower bound on each pair's
    // cost-delta lets us skip hopeless pairs before any full route evaluation.
    let prefilter = fast_ls_enabled() && fast_cost_eligible(problem);
    let rem1 = if prefilter {
        pred_remove_delta(problem, matrix, veh1, &route1.steps, i)
    } else { 0.0 };

    // Transient slack arrays for the hypothetical bases: r1\{t1} is shared
    // across all pairs (built lazily on the first surviving pair), r2\{t2}
    // is built per pair. One O(route) build replaces up to O(route) full
    // evaluations inside best_insertion.
    let use_slack =
        matches!(judge.as_deref(), Some(Judge::Slack(_))) && prefilter;
    let mut s1m: Option<Option<Box<crate::slack::RouteSlack>>> = None;

    // Vidal-style level B (see posidx.rs::swap_b): the pruning lower bound is
    // the EXACT arc delta of the argmin gaps, so surviving pairs are pushed
    // as candidates directly — no per-pair r2_minus/s1m/s2m builds, no exact
    // best-insertion scan. v2: each side's candidate gaps (bridge + non-
    // adjacent top-3) are pre-checked with the live full-route slack arrays
    // (O(window) replace_seg_ok per gap, first feasible wins — Vidal's walk),
    // so the confirm phase stops burning O(n) evaluations on infeasible
    // argmins, and a pair survives when a non-argmin gap is feasible. A pair
    // is still lost when none of its candidate gaps is feasible (the top-3
    // bound is Vidal's trade). Gated on use_slack so the eval path and all
    // kill-switch combinations stay bitwise untouched.
    let level_b = use_slack && posidx.is_some_and(|px| px.swap_b);
    let swap_b_cap = posidx.map_or(usize::MAX, |px| px.swap_b_cap);
    // Level-B side-walk scratch: the replacement-window segment.
    let mut seg_buf: Vec<TaskRef> = Vec::new();

    // Slack-judged pair candidates: exact O(1) cost deltas + O(1) feasibility,
    // confirmed best-first after the scan (same shape as the other fast ops).
    struct SCand {
        delta: f64,
        r2: usize,
        j: usize,
        pos1: usize,
        pos2: usize,
    }
    let mut scands: Vec<SCand> = Vec::new();
    // Running best among the slack-judged pairs — keeps the lower-bound prune
    // as tight as the old inline-evaluation flow kept it via `best`.
    let mut best_sc = f64::INFINITY;

    // r2\{t2} scratch, reused across the whole pair scan (clear + extend).
    let mut r2_minus: Vec<TaskRef> = Vec::new();

    let t1serv = t1.description(problem).service as f64 * 1e-6;

    // Largest arc removable by inserting INTO r1_minus: the t2-insertion
    // delta is ≥ −max_removed_r1 (added arcs and service are ≥ 0), giving an
    // O(1) stage-1 prune before the O(n1) exact insertion scan. Stage 1 only
    // prunes pairs the exact lower bound would also prune ⇒ pair set (and
    // trajectory) unchanged.
    let max_removed_r1 = if prefilter {
        let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));
        let ds1 = depot_start(veh1);
        let de1 = depot_end(veh1);
        let nb = r1_minus.len();
        let mut mx = 0.0f64;
        for pos in 0..=nb {
            let prev = if pos == 0 { ds1 } else { step_loc(problem, r1_minus[pos - 1]) };
            let next = if pos == nb { de1 } else { step_loc(problem, r1_minus[pos]) };
            if let (Some(p), Some(n)) = (prev, next) {
                mx = mx.max(arc_cost(m1t, c1, p, n));
            }
        }
        mx
    } else { 0.0 };

    // Pair-position scratch, reused across the r2 loop.
    let mut js: Vec<u32> = Vec::new();

    for r2 in 0..n_routes {
        if r2 == r1 { continue; }
        // Inverted pair source for this r2 (ascending j). An empty slice
        // means no granular pair lands in r2 — skip its setup entirely
        // (nothing below has side effects until a pair runs; ins2_top3 is
        // lazy). None = legacy nmark scan.
        let inv_js: Option<&[(u32, u32)]> = inv_pairs.map(|m| inv_slice(m, r2));
        if let Some(s) = inv_js {
            if s.is_empty() && !check_inv { continue; }
        }
        let route2 = &sol.routes[r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();
        if n2 == 0 { continue; }
        if !veh2.has_skills(t1.skills(problem)) { continue; }
        let (m2t, c2) = (matrix.of(veh2), cost_coef(veh2));
        let ds2 = depot_start(veh2);
        let de2 = depot_end(veh2);
        // Lazy top-3 cheapest feasibility-ignoring insertion deltas of t1 in
        // the FULL route2 (position kept to exclude pair-adjacent slots).
        // r2_minus positions are exactly the full-route positions ∉ {j, j+1}
        // plus the gap at j, so min(first non-adjacent top-3 entry, gap delta)
        // is BIT-IDENTICAL to pred_cheapest_insert on r2_minus — computed
        // O(1) per pair instead of O(n2). With the index armed the numbers
        // come from the persistent Top3Cache (same compute, memoized across
        // probes and passes until route2 changes).
        let mut ins2_top3: Option<[(f64, u32); 3]> = None;

        js.clear();
        match inv_js {
            Some(s) => js.extend(s.iter().map(|&(_, j)| j)),
            None => {
                for j in 0..n2 {
                    // Granular filter: skip pairs where t2 is not near t1.
                    if has_gran {
                        let l = route2.steps[j].description(problem).location.index;
                        if l.map_or(true, |l| !nmark_has(l)) { continue; }
                    }
                    js.push(j as u32);
                }
            }
        }
        if check_inv {
            let mut scanned: Vec<u32> = Vec::new();
            for j in 0..n2 {
                let l = route2.steps[j].description(problem).location.index;
                if l.map_or(true, |l| !nmark_has(l)) { continue; }
                scanned.push(j as u32);
            }
            assert_eq!(
                js, scanned,
                "inverted swap* pair scan diverged (r1={r1} r2={r2} i={i})"
            );
        }
        for &j in &js {
            let j = j as usize;
            let t2 = route2.steps[j];
            if !veh1.has_skills(t2.skills(problem)) { continue; }

            let rem2 = if prefilter {
                pred_remove_delta(problem, matrix, veh2, &route2.steps, j)
            } else { 0.0 };

            // Lower-bound prune: (cheapest feasibility-ignoring inserts) +
            // (exact removals) ≤ true pair delta. Skip if it can't beat the
            // incumbent. Never prunes an improving move ⇒ equivalence preserved.
            if prefilter {
                let top3 = ins2_top3.get_or_insert_with(|| match posidx {
                    Some(px) if px.swap_top3 => {
                        top3_cached(problem, matrix, veh2, &route2.steps, t1, px, r2)
                    }
                    _ => top3_compute(problem, matrix, veh2, &route2.steps, t1),
                });
                let (ins2_lb, ins2_pos, bridge2) = {
                    // Gap delta: inserting t1 where t2 used to sit.
                    let prev = if j == 0 { ds2 } else { step_loc(problem, route2.steps[j - 1]) };
                    let next = if j + 1 == n2 { de2 } else { step_loc(problem, route2.steps[j + 1]) };
                    let mut lb = match t1_loc {
                        Some(tloc) => {
                            let added = prev.map_or(0.0, |p| arc_cost(m2t, c2, p, tloc))
                                + next.map_or(0.0, |n| arc_cost(m2t, c2, tloc, n));
                            let removed = match (prev, next) {
                                (Some(p), Some(n)) => arc_cost(m2t, c2, p, n),
                                _ => 0.0,
                            };
                            added - removed + t1serv
                        }
                        None => f64::INFINITY,
                    };
                    // The bridge value alone, kept for the level-B side walk.
                    let bridge = lb;
                    // Argmin position in r2_minus coordinates (the bridge gap
                    // at j maps to j; full-route gaps p<j → p, p>j+1 → p−1).
                    // Only consumed under level B; strict `<` below means the
                    // bridge wins value ties.
                    let mut pos = j;
                    // First non-adjacent entry = exact min over all
                    // non-adjacent positions (at most 2 are excluded; the
                    // u32::MAX sentinel never matches a real position).
                    for &(d, p) in top3.iter() {
                        if p as usize != j && p as usize != j + 1 {
                            if d < lb {
                                lb = d;
                                pos = if (p as usize) < j { p as usize } else { p as usize - 1 };
                            }
                            break;
                        }
                    }
                    (lb, pos, bridge)
                };
                let thresh = best.as_ref().map(|b| b.delta).unwrap_or(-1e-9).min(best_sc);
                // Stage 1: O(1) optimistic bound on the r1-side insert.
                if rem1 + rem2 + ins2_lb - max_removed_r1 >= thresh - 1e-12 {
                    continue;
                }
                // Exact r1-side insertion lower bound. With the index armed:
                // cached top-3 of t2 into FULL route1, excluding the t1-
                // adjacent gaps {i, i+1}, plus the bridge gap at i — the
                // same gap bijection as ins2_lb above, BIT-IDENTICAL to
                // pred_cheapest_insert on r1_minus but O(1) per pair.
                let (ins1_lb, ins1_pos, bridge1) = match posidx {
                    Some(px) if px.swap_r1gap => {
                        let top3 =
                            top3_cached(problem, matrix, veh1, &route1.steps, t2, px, r1);
                        let mut lb = match step_loc(problem, t2) {
                            Some(tloc) => {
                                let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));
                                let t2serv =
                                    t2.description(problem).service as f64 * 1e-6;
                                let prev = if i == 0 {
                                    depot_start(veh1)
                                } else {
                                    step_loc(problem, route1.steps[i - 1])
                                };
                                let next = if i + 1 == n1 {
                                    depot_end(veh1)
                                } else {
                                    step_loc(problem, route1.steps[i + 1])
                                };
                                let added = prev
                                    .map_or(0.0, |p| arc_cost(m1t, c1, p, tloc))
                                    + next.map_or(0.0, |n| arc_cost(m1t, c1, tloc, n));
                                let removed = match (prev, next) {
                                    (Some(p), Some(n)) => arc_cost(m1t, c1, p, n),
                                    _ => 0.0,
                                };
                                added - removed + t2serv
                            }
                            None => f64::INFINITY,
                        };
                        // The bridge value alone, kept for the level-B walk.
                        let bridge = lb;
                        // Argmin in r1_minus coordinates (bridge → i; same
                        // bijection as the r2 side).
                        let mut pos = i;
                        for &(d, p) in top3.iter() {
                            if p as usize != i && p as usize != i + 1 {
                                if d < lb {
                                    lb = d;
                                    pos = if (p as usize) < i {
                                        p as usize
                                    } else {
                                        p as usize - 1
                                    };
                                }
                                break;
                            }
                        }
                        if px.check_inv {
                            let exact =
                                pred_cheapest_insert(problem, matrix, veh1, &r1_minus, t2);
                            assert!(
                                lb.to_bits() == exact.to_bits()
                                    || (lb == 0.0 && exact == 0.0),
                                "r1 gap-trick diverged from pred_cheapest_insert: {lb} vs {exact}"
                            );
                        }
                        (lb, pos, bridge)
                    }
                    // Never taken under level B (swap_b requires swap_r1gap);
                    // the sentinel position and bridge are never read.
                    _ => (
                        pred_cheapest_insert(problem, matrix, veh1, &r1_minus, t2),
                        usize::MAX,
                        f64::INFINITY,
                    ),
                };
                let lb = rem1 + ins1_lb + rem2 + ins2_lb;
                if lb >= thresh - 1e-12 {
                    continue;
                }
                // Level B v2: walk each side's candidate gaps with the live
                // full-route slack arrays (see level_b_side); the chosen
                // deltas are exact, so the pushed candidate confirms cleanly
                // under the gate. Slack arrays unavailable for a route ⇒
                // that side degrades to the unchecked argmin (v1 behavior).
                if level_b {
                    let (s1f, s2f) = match judge.as_deref_mut() {
                        Some(Judge::Slack(cache)) => {
                            cache.ensure(r1, problem, matrix, sol);
                            cache.ensure(r2, problem, matrix, sol);
                            (cache.get(r1), cache.get(r2))
                        }
                        _ => (None, None),
                    };
                    let check_inv_b = posidx.is_some_and(|px| px.check_inv);
                    // r2 side first: its top-3 is already at hand.
                    let Some((pos2, d2)) = level_b_side(
                        problem, matrix, veh2, &route2.steps, j, t1, bridge2,
                        top3, (ins2_lb, ins2_pos), s2f, check_inv_b,
                        &mut seg_buf,
                    ) else { continue };
                    // level_b ⇒ swap_r1gap, so this cache entry is hot (the
                    // ins1 block above just computed it) — O(1) re-fetch.
                    let top3_1 = match posidx {
                        Some(px) if px.swap_r1gap => top3_cached(
                            problem, matrix, veh1, &route1.steps, t2, px, r1,
                        ),
                        _ => unreachable!("level_b requires swap_r1gap"),
                    };
                    let Some((pos1, d1)) = level_b_side(
                        problem, matrix, veh1, &route1.steps, i, t2, bridge1,
                        &top3_1, (ins1_lb, ins1_pos), s1f, check_inv_b,
                        &mut seg_buf,
                    ) else { continue };
                    // A fallback gap costs more than the argmin: recompute
                    // the pair delta from the CHOSEN gaps and re-judge it.
                    let delta = rem1 + d1 + rem2 + d2;
                    if delta < -1e-9 {
                        best_sc = best_sc.min(delta);
                        scands.push(SCand { delta, r2, j, pos1, pos2 });
                    }
                    continue;
                }
            }

            // r2\{t2} — only built for pairs that survive the prune.
            r2_minus.clear();
            r2_minus.extend_from_slice(&route2.steps[..j]);
            r2_minus.extend_from_slice(&route2.steps[j + 1..]);

            // Slack branch: judge both insertions with O(1) checks and exact
            // arc deltas — zero evaluations until the confirm phase below.
            // Outcomes: None ⇒ arrays unavailable, fall to the eval path;
            // Some(None) ⇒ no feasible insertion, the pair is dead;
            // Some(Some(..)) ⇒ judged.
            if use_slack {
                let s1m_ref = s1m
                    .get_or_insert_with(|| {
                        crate::slack::RouteSlack::build(problem, matrix, veh1, &r1_minus)
                            .map(Box::new)
                    })
                    .as_deref();
                if let Some(s1ref) = s1m_ref {
                    let judged: Option<Option<(usize, f64, usize, f64)>> =
                        SWAP_S2_SCRATCH.with(|cell| {
                            // r1-side first: its arrays are already built, and
                            // a dead r1-side saves the per-pair s2m rebuild.
                            let Some((pos1, d1)) = best_feasible_insertion_delta(
                                problem, matrix, veh1, &r1_minus, t2, s1ref,
                            ) else { return Some(None) };
                            let mut s2m = cell.borrow_mut();
                            if !s2m.rebuild(problem, matrix, veh2, &r2_minus) {
                                return None;
                            }
                            let Some((pos2, d2)) = best_feasible_insertion_delta(
                                problem, matrix, veh2, &r2_minus, t1, &s2m,
                            ) else { return Some(None) };
                            Some(Some((pos1, d1, pos2, d2)))
                        });
                    match judged {
                        Some(Some((pos1, d1, pos2, d2))) => {
                            let delta = rem1 + d1 + rem2 + d2;
                            if delta < -1e-9 {
                                best_sc = best_sc.min(delta);
                                scands.push(SCand { delta, r2, j, pos1, pos2 });
                            }
                            continue;
                        }
                        Some(None) => continue,
                        None => {} // arrays unavailable — eval path below
                    }
                }
            }

            // Eval path (no slack, or arrays unavailable for this pair).
            let best1 = best_insertion(problem, matrix, veh1, &r1_minus, t2, None);
            let Some((cand1, m1)) = best1 else { continue };

            // Best position for t1 in r2\{t2}
            let best2 = best_insertion(problem, matrix, veh2, &r2_minus, t1, None);
            let Some((cand2, m2)) = best2 else { continue };

            let delta = (m1.cost - route1.metrics.cost)
                      + (m2.cost - route2.metrics.cost);
            consider(best, Move {
                delta,
                route_updates: vec![
                    (r1, Some((cand1, m1))),
                    (r2, Some((cand2, m2))),
                ],
                touched: vec![t1, t2],
            });
        }
    }

    // Confirm the slack-judged pairs best-first; the first pair whose two
    // routes evaluate cleanly is the best feasible swap.
    if scands.is_empty() {
        return;
    }
    scands.sort_by(|a, b| a.delta.partial_cmp(&b.delta).unwrap());
    // Level B pushes feasibility-unchecked argmins, so confirmation failures
    // are expected — cap the failed attempts per probe. Break-on-first-success
    // stays correct in both modes (sorted ascending, delta exact-if-feasible).
    let mut fails = 0usize;
    for sc in &scands {
        if level_b && fails >= swap_b_cap {
            break;
        }
        if best.as_ref().map_or(false, |b| sc.delta >= b.delta - 1e-12) {
            break;
        }
        let route2 = &sol.routes[sc.r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();
        let t2 = route2.steps[sc.j];
        let mut cand1: Vec<TaskRef> = Vec::with_capacity(n1);
        cand1.extend_from_slice(&r1_minus[..sc.pos1]);
        cand1.push(t2);
        cand1.extend_from_slice(&r1_minus[sc.pos1..]);
        let mut cand2: Vec<TaskRef> = Vec::with_capacity(n2);
        cand2.extend_from_slice(&route2.steps[..sc.j]);
        cand2.extend_from_slice(&route2.steps[sc.j + 1..]);
        cand2.insert(sc.pos2, t1);
        op_confirm_eval(OP_SWAP_STAR);
        let Ok(m1) = evaluate_route(problem, matrix, veh1, &cand1) else {
            fails += 1;
            continue;
        };
        op_confirm_eval(OP_SWAP_STAR);
        let Ok(m2) = evaluate_route(problem, matrix, veh2, &cand2) else {
            fails += 1;
            continue;
        };
        let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
        check_delta(sc.delta, delta, true);
        consider(best, Move {
            delta,
            route_updates: vec![(r1, Some((cand1, m1))), (sc.r2, Some((cand2, m2)))],
            touched: vec![t1, t2],
        });
        break;
    }
}

/// Level-B side walk: among the candidate gaps for inserting `task` into
/// `steps` minus position `rm` — the bridge plus the non-adjacent cached
/// top-3, ascending by exact arc delta with the bridge winning value ties
/// (matching the argmin's strict `<`) — return the first gap the O(window)
/// slack pre-check admits, as (minus-route position, delta). `slack` absent
/// ⇒ no pre-check: the argmin is returned unchecked. `None` means every
/// candidate gap is proven infeasible: the pair is dead.
///
/// The candidate route "remove `rm`, insert `task` at minus-pos `pos`" is a
/// single contiguous window replacement on the FULL route, judged by
/// `RouteSlack::replace_seg_ok` without rebuilding any arrays:
///   pos == rm (bridge):  [rm, rm+1)  ← [task]
///   pos <  rm:           [pos, rm+1) ← [task] ++ steps[pos..rm]
///   pos >  rm:           [rm, pos+1) ← steps[rm+1..pos+1] ++ [task]
/// (minus-pos `rm` can only be the bridge: the full gap rm+1 is adjacency-
/// excluded, so the three cases partition cleanly.)
#[allow(clippy::too_many_arguments)]
fn level_b_side(
    problem: &Problem,
    matrix: &Matrix,
    veh: &crate::problem::Vehicle,
    steps: &[TaskRef],
    rm: usize,
    task: TaskRef,
    bridge: f64,
    top3: &[(f64, u32); 3],
    argmin: (f64, usize),
    slack: Option<&crate::slack::RouteSlack>,
    check_inv: bool,
    seg: &mut Vec<TaskRef>,
) -> Option<(usize, f64)> {
    let Some(s) = slack else {
        return Some((argmin.1, argmin.0));
    };
    // ≤ 4 candidates: the filtered top-3 (already ascending) with the bridge
    // merged in before the first entry it doesn't strictly lose to.
    let mut cands = [(f64::INFINITY, usize::MAX); 4];
    let mut n = 0;
    for &(d, p) in top3 {
        // Sentinels are (INFINITY, u32::MAX): the position would slice out
        // of bounds below, so the finiteness filter is load-bearing.
        if !d.is_finite() {
            break;
        }
        let p = p as usize;
        if p == rm || p == rm + 1 {
            continue;
        }
        cands[n] = (d, if p < rm { p } else { p - 1 });
        n += 1;
    }
    let mut bi = n;
    for (k, c) in cands[..n].iter().enumerate() {
        if c.0 >= bridge {
            bi = k;
            break;
        }
    }
    let mut k = n;
    while k > bi {
        cands[k] = cands[k - 1];
        k -= 1;
    }
    cands[bi] = (bridge, rm);
    n += 1;

    for &(d, pos) in &cands[..n] {
        if !d.is_finite() {
            break;
        }
        seg.clear();
        let (iw, kw) = if pos == rm {
            seg.push(task);
            (rm, rm + 1)
        } else if pos < rm {
            seg.push(task);
            seg.extend_from_slice(&steps[pos..rm]);
            (pos, rm + 1)
        } else {
            seg.extend_from_slice(&steps[rm + 1..pos + 1]);
            seg.push(task);
            (rm, pos + 1)
        };
        if s.replace_seg_ok(problem, matrix, veh, iw, kw, seg) {
            return Some((pos, d));
        }
        op_slack_skip(OP_SWAP_STAR);
        if check_inv {
            // One-sided contract only (no false negatives): a rejected gap
            // must evaluate infeasible. The converse does NOT hold —
            // allowed_vehicles, unreachable legs, backhaul ordering and
            // dim>8 are all pass-side under the slack gate.
            let mut cand: Vec<TaskRef> = Vec::with_capacity(steps.len());
            cand.extend_from_slice(&steps[..rm]);
            cand.extend_from_slice(&steps[rm + 1..]);
            cand.insert(pos, task);
            assert!(
                evaluate_route(problem, matrix, veh, &cand).is_err(),
                "level B pre-check rejected a feasible side candidate (rm={rm} pos={pos})"
            );
        }
    }
    None
}

/// SwapStar helper: the best insertion position of `task` into `base` judged
/// purely by O(1) slack checks — positions ranked by exact arc-cost delta,
/// first slack-feasible wins. Mirrors `best_insertion`'s choice (which the
/// confirm evaluation still validates) without any route evaluation.
fn best_feasible_insertion_delta(
    problem: &Problem,
    matrix: &Matrix,
    veh: &crate::problem::Vehicle,
    base: &[TaskRef],
    task: TaskRef,
    slack_base: &crate::slack::RouteSlack,
) -> Option<(usize, f64)> {
    let tloc = step_loc(problem, task)?;
    // O(dim) whole-route load filter: if the task provably fits at NO
    // position, skip the full position scan.
    if !slack_base.task_load_fits(veh, problem, task) {
        op_slack_skip(OP_SWAP_STAR);
        return None;
    }
    let matrix = matrix.of(veh);
    let c = cost_coef(veh);
    let nb = base.len();
    let tserv = task.description(problem).service as f64 * 1e-6;
    let ds = depot_start(veh);
    let de = depot_end(veh);
    INS_ORDER.with(|cell| {
        let mut order = cell.borrow_mut();
        order.clear();
        order.extend((0..=nb).map(|pos| {
            let prev = if pos == 0 { ds } else { step_loc(problem, base[pos - 1]) };
            let next = if pos == nb { de } else { step_loc(problem, base[pos]) };
            let added = prev.map_or(0.0, |p| arc_cost(matrix, c, p, tloc))
                + next.map_or(0.0, |n| arc_cost(matrix, c, tloc, n));
            let removed = match (prev, next) {
                (Some(p), Some(n)) => arc_cost(matrix, c, p, n),
                _ => 0.0,
            };
            (added - removed + tserv, pos)
        }));
        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let seg = [task];
        for &(d, pos) in order.iter() {
            if slack_base.replace_seg_ok(problem, matrix, veh, pos, pos, &seg) {
                return Some((pos, d));
            }
            op_slack_skip(OP_SWAP_STAR);
        }
        None
    })
}

/// Helper for SwapStar: try each insertion position for `task` in `base`,
/// return the one with the lowest evaluated cost (or None if none feasible).
fn best_insertion(
    problem: &Problem,
    matrix: &Matrix,
    veh: &crate::problem::Vehicle,
    base: &[TaskRef],
    task: TaskRef,
    slack_base: Option<&crate::slack::RouteSlack>,
) -> Option<(Vec<TaskRef>, RouteMetrics)> {
    // Fast path: rank positions by exact O(1) insertion cost-delta, then confirm
    // feasibility best-first — the first feasible position is the cheapest one.
    if fast_ls_enabled() && fast_cost_eligible(problem) {
        if let Some(tloc) = step_loc(problem, task) {
            let matrix = matrix.of(veh);
    let c = cost_coef(veh);
            let nb = base.len();
            let tserv = task.description(problem).service as f64 * 1e-6;
            let ds = depot_start(veh);
            let de = depot_end(veh);
            let mut order: Vec<(f64, usize)> = (0..=nb)
                .map(|pos| {
                    let prev = if pos == 0 { ds } else { step_loc(problem, base[pos - 1]) };
                    let next = if pos == nb { de } else { step_loc(problem, base[pos]) };
                    let added = prev.map_or(0.0, |p| arc_cost(matrix, c, p, tloc))
                        + next.map_or(0.0, |n| arc_cost(matrix, c, tloc, n));
                    let removed = match (prev, next) {
                        (Some(p), Some(n)) => arc_cost(matrix, c, p, n),
                        _ => 0.0,
                    };
                    (added - removed + tserv, pos)
                })
                .collect();
            order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let seg = [task];
            for (_, pos) in order {
                // O(1) slack prefilter: positions that provably miss a time
                // window or a load checkpoint are skipped without evaluation.
                if let Some(s) = slack_base {
                    if !s.replace_seg_ok(problem, matrix, veh, pos, pos, &seg) {
                        op_slack_skip(OP_SWAP_STAR);
                        continue;
                    }
                }
                let mut cand: Vec<TaskRef> = Vec::with_capacity(nb + 1);
                cand.extend_from_slice(&base[..pos]);
                cand.push(task);
                cand.extend_from_slice(&base[pos..]);
                op_confirm_eval(OP_SWAP_STAR);
                if let Ok(m) = evaluate_route(problem, matrix, veh, &cand) {
                    return Some((cand, m));
                }
            }
            return None;
        }
    }
    let mut best: Option<(Vec<TaskRef>, RouteMetrics)> = None;
    for pos in 0..=base.len() {
        let mut cand: Vec<TaskRef> = Vec::with_capacity(base.len() + 1);
        cand.extend_from_slice(&base[..pos]);
        cand.push(task);
        cand.extend_from_slice(&base[pos..]);
        if let Ok(m) = evaluate_route(problem, matrix, veh, &cand) {
            if best.as_ref().map_or(true, |(_, bm)| m.cost < bm.cost) {
                best = Some((cand, m));
            }
        }
    }
    best
}

/// Cross-exchange: swap a length-2 segment from r1 (containing i) with a
/// length-2 segment from r2. (Segments of length 1 are covered by single
/// exchange; longer segments locked us into worse local optima in earlier
/// experiments. Length 2 untangles two-edge crossings between routes.)
fn try_cross_exchange_with(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    // Large-N guard: see try_two_opt_star — slow path above matrix.n ≥ 500
    // keeps the N=1000 headline byte-identical.
    if granular.is_some() && fast_ls_enabled() && fast_cost_eligible(problem) && matrix.n < 500 {
        try_cross_exchange_fast(problem, matrix, sol, r1, i, granular.unwrap(), judge, posidx, marks, best);
        return;
    }
    try_cross_exchange_slow(problem, matrix, sol, r1, i, granular, best);
}

/// Fast cross-exchange: swapping the two length-2 segments changes exactly six
/// arcs (the boundary arcs around each gap plus each segment's internal arc,
/// now charged on the other route) and trades the segments' service tie-break
/// terms. Both routes keep their prefix/suffix and depot legs, so unlike
/// 2-opt* no same-depot gate is needed. Rank by exact delta, confirm lazily.
fn try_cross_exchange_fast(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: &Granular,
    judge: Option<&mut Judge>,
    posidx: Option<&crate::posidx::PosIndex>,
    marks: Option<&[(u32, u32)]>,
    best: &mut Option<Move>,
) {
    let mut judge = judge;
    let n_routes = sol.routes.len();
    let route1 = &sol.routes[r1];
    let n1 = route1.steps.len();
    if i + 2 > n1 {
        return;
    }
    let veh1 = &problem.vehicles[route1.vehicle_idx];
    let (m1t, c1) = (matrix.of(veh1), cost_coef(veh1));
    let (Some(s1a), Some(s1b)) = (
        step_loc(problem, route1.steps[i]),
        step_loc(problem, route1.steps[i + 1]),
    ) else {
        return;
    };
    // Inverted pair source (see try_swap_star). A neighbour task at position
    // p admits segment starts j ∈ {p−1, p} (the scan accepts j when steps[j]
    // OR steps[j+1] is marked).
    let inv_pairs: Option<&[(u32, u32)]> = match (posidx, marks) {
        (Some(px), Some(m)) if px.pair_inv => Some(m),
        _ => None,
    };
    let check_inv = inv_pairs.is_some() && posidx.is_some_and(|px| px.check_inv);
    if inv_pairs.is_none() || check_inv {
        nmark_set(granular, s1a, matrix.n);
    }
    let prev1 = if i > 0 { step_loc(problem, route1.steps[i - 1]) } else { depot_start(veh1) };
    let nxt1 = if i + 2 < n1 { step_loc(problem, route1.steps[i + 2]) } else { depot_end(veh1) };
    let seg1_service: f64 = route1.steps[i..i + 2]
        .iter()
        .map(|t| t.description(problem).service as f64 * 1e-6)
        .sum();
    // Arcs r1 loses around its gap (boundary + internal).
    let r1_old = match prev1 {
        Some(p) => arc_cost(m1t, c1, p, s1a),
        None => 0.0,
    } + arc_cost(m1t, c1, s1a, s1b)
        + match nxt1 {
            Some(n) => arc_cost(m1t, c1, s1b, n),
            None => 0.0,
        };

    struct Cand {
        delta: f64,
        r2: usize,
        j: usize,
    }
    let mut cands: Vec<Cand> = Vec::new();
    let mut js: Vec<u32> = Vec::new();
    if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
        cache.ensure(r1, problem, matrix, sol);
    }

    for r2 in 0..n_routes {
        if r2 == r1 {
            continue;
        }
        let inv_js: Option<&[(u32, u32)]> = inv_pairs.map(|m| inv_slice(m, r2));
        if let Some(s) = inv_js {
            if s.is_empty() && !check_inv {
                continue;
            }
        }
        let route2 = &sol.routes[r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let (m2t, c2) = (matrix.of(veh2), cost_coef(veh2));
        let n2 = route2.steps.len();
        if 2 > n2 {
            continue;
        }
        // Warp mode: both penalty deltas are RELATIVE (confirm subtracts both
        // routes' penalised metrics).
        if let Some(Judge::Warp(cache, _)) = judge.as_deref_mut() {
            cache.ensure(r2, problem, matrix, sol);
        }
        let (warp1, warp2, wsw) = match judge.as_deref() {
            Some(Judge::Warp(cache, sw)) => (cache.get(r1), cache.get(r2), Some(*sw)),
            _ => (None, None, None),
        };
        // Segment starts j where steps[j] or steps[j+1] sits at a marked
        // location, both ends located — in ascending order (scan parity).
        js.clear();
        match inv_js {
            Some(s) => {
                for &(_, p) in s {
                    let p = p as usize;
                    let lo_j = p.saturating_sub(1);
                    for j in lo_j..=p {
                        if j > n2 - 2 {
                            continue;
                        }
                        if js.last().is_some_and(|&l| l as usize >= j) {
                            continue; // ascending dedup
                        }
                        if step_loc(problem, route2.steps[j]).is_none()
                            || step_loc(problem, route2.steps[j + 1]).is_none()
                        {
                            continue;
                        }
                        js.push(j as u32);
                    }
                }
            }
            None => {
                for j in 0..=n2 - 2 {
                    let (Some(s2a), Some(s2b)) = (
                        step_loc(problem, route2.steps[j]),
                        step_loc(problem, route2.steps[j + 1]),
                    ) else {
                        continue;
                    };
                    if !nmark_has(s2a) && !nmark_has(s2b) {
                        continue;
                    }
                    js.push(j as u32);
                }
            }
        }
        if check_inv {
            let mut scanned: Vec<u32> = Vec::new();
            for j in 0..=n2 - 2 {
                let (Some(s2a), Some(s2b)) = (
                    step_loc(problem, route2.steps[j]),
                    step_loc(problem, route2.steps[j + 1]),
                ) else {
                    continue;
                };
                if !nmark_has(s2a) && !nmark_has(s2b) {
                    continue;
                }
                scanned.push(j as u32);
            }
            assert_eq!(js, scanned, "inverted cross pair scan diverged (r1={r1} r2={r2} i={i})");
        }
        for &j in &js {
            let j = j as usize;
            let (Some(s2a), Some(s2b)) = (
                step_loc(problem, route2.steps[j]),
                step_loc(problem, route2.steps[j + 1]),
            ) else {
                continue;
            };
            let prev2 = if j > 0 { step_loc(problem, route2.steps[j - 1]) } else { depot_start(veh2) };
            let nxt2 = if j + 2 < n2 { step_loc(problem, route2.steps[j + 2]) } else { depot_end(veh2) };
            let seg2_service: f64 = route2.steps[j..j + 2]
                .iter()
                .map(|t| t.description(problem).service as f64 * 1e-6)
                .sum();
            let r2_old = match prev2 {
                Some(p) => arc_cost(m2t, c2, p, s2a),
                None => 0.0,
            } + arc_cost(m2t, c2, s2a, s2b)
                + match nxt2 {
                    Some(n) => arc_cost(m2t, c2, s2b, n),
                    None => 0.0,
                };
            // seg2 spliced into r1's gap, seg1 into r2's gap.
            let r1_new = match prev1 {
                Some(p) => arc_cost(m1t, c1, p, s2a),
                None => 0.0,
            } + arc_cost(m1t, c1, s2a, s2b)
                + match nxt1 {
                    Some(n) => arc_cost(m1t, c1, s2b, n),
                    None => 0.0,
                };
            let r2_new = match prev2 {
                Some(p) => arc_cost(m2t, c2, p, s1a),
                None => 0.0,
            } + arc_cost(m2t, c2, s1a, s1b)
                + match nxt2 {
                    Some(n) => arc_cost(m2t, c2, s1b, n),
                    None => 0.0,
                };
            // Service tie-break swaps with the segments; everything else cancels.
            let mut delta = (r1_new - r1_old + seg2_service - seg1_service)
                + (r2_new - r2_old + seg1_service - seg2_service);
            if let (Some(w1), Some(w2), Some(sw)) = (warp1, warp2, wsw) {
                if let (Some(p1), Some(p2)) = (
                    w1.penalty_delta(problem, matrix, sw, i, i + 2, &route2.steps[j..j + 2]),
                    w2.penalty_delta(problem, matrix, sw, j, j + 2, &route1.steps[i..i + 2]),
                ) {
                    delta += p1 + p2;
                }
            }
            if delta < -1e-9 {
                cands.push(Cand { delta, r2, j });
            }
        }
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| a.delta.partial_cmp(&b.delta).unwrap());

    let seg1: Vec<TaskRef> = route1.steps[i..i + 2].to_vec();
    for cand in &cands {
        if best.as_ref().map_or(false, |b| cand.delta >= b.delta - 1e-12) {
            break;
        }
        let route2 = &sol.routes[cand.r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();
        let j = cand.j;
        let seg2: &[TaskRef] = &route2.steps[j..j + 2];
        if !seg1.iter().all(|t| veh2.has_skills(t.skills(problem))) {
            continue;
        }
        if !seg2.iter().all(|t| veh1.has_skills(t.skills(problem))) {
            continue;
        }
        // O(1) slack prefilter: seg2 replaces [i, i+2) in r1, seg1 replaces
        // [j, j+2) in r2.
        if let Some(Judge::Slack(cache)) = judge.as_deref_mut() {
            cache.ensure(r1, problem, matrix, sol);
            cache.ensure(cand.r2, problem, matrix, sol);
            let ok = match (cache.get(r1), cache.get(cand.r2)) {
                (Some(s1), Some(s2)) => {
                    s1.replace_seg_ok(problem, matrix, veh1, i, i + 2, seg2)
                        && s2.replace_seg_ok(problem, matrix, veh2, j, j + 2, &seg1)
                }
                _ => true,
            };
            if !ok {
                op_slack_skip(OP_CROSS);
                continue;
            }
        }
        let mut cand1: Vec<TaskRef> = Vec::with_capacity(n1);
        cand1.extend_from_slice(&route1.steps[..i]);
        cand1.extend_from_slice(seg2);
        cand1.extend_from_slice(&route1.steps[i + 2..]);
        let mut cand2: Vec<TaskRef> = Vec::with_capacity(n2);
        cand2.extend_from_slice(&route2.steps[..j]);
        cand2.extend_from_slice(&seg1);
        cand2.extend_from_slice(&route2.steps[j + 2..]);
        op_confirm_eval(OP_CROSS);
        let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
            Ok(m) => m,
            Err(_) => continue,
        };
        op_confirm_eval(OP_CROSS);
        let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let delta = (m1.cost - route1.metrics.cost) + (m2.cost - route2.metrics.cost);
        check_delta(cand.delta, delta, true);
        let mut touched = seg1.clone();
        touched.extend_from_slice(seg2);
        consider(best, Move {
            delta,
            route_updates: vec![(r1, Some((cand1, m1))), (cand.r2, Some((cand2, m2)))],
            touched,
        });
        break;
    }
}

fn try_cross_exchange_slow(
    problem: &Problem,
    matrix: &Matrix,
    sol: &Solution,
    r1: usize,
    i: usize,
    granular: Option<&Granular>,
    best: &mut Option<Move>,
) {
    let n_routes = sol.routes.len();
    let route1 = &sol.routes[r1];
    let n1 = route1.steps.len();
    if i + 2 > n1 { return; }
    let veh1 = &problem.vehicles[route1.vehicle_idx];

    let anchor = route1.steps[i].description(problem).location.index;
    let has_gran = match (granular, anchor) {
        (Some(g), Some(loc)) => { nmark_set(g, loc, matrix.n); true }
        _ => false,
    };

    let seg1: Vec<TaskRef> = route1.steps[i..i + 2].to_vec();

    for r2 in 0..n_routes {
        if r2 == r1 { continue; }
        let route2 = &sol.routes[r2];
        let veh2 = &problem.vehicles[route2.vehicle_idx];
        let n2 = route2.steps.len();
        if 2 > n2 { continue; }

        if !seg1.iter().all(|t| veh2.has_skills(t.skills(problem))) { continue; }

        for j in 0..=n2 - 2 {
            let seg2: &[TaskRef] = &route2.steps[j..j + 2];

            // Granularity: at least one of seg2's locations should be near the anchor.
            if has_gran {
                let any_near = seg2.iter().any(|t| {
                    t.description(problem).location.index.map_or(false, nmark_has)
                });
                if !any_near { continue; }
            }

            if !seg2.iter().all(|t| veh1.has_skills(t.skills(problem))) { continue; }

            let mut cand1: Vec<TaskRef> = Vec::with_capacity(n1);
            cand1.extend_from_slice(&route1.steps[..i]);
            cand1.extend_from_slice(seg2);
            cand1.extend_from_slice(&route1.steps[i + 2..]);

            let mut cand2: Vec<TaskRef> = Vec::with_capacity(n2);
            cand2.extend_from_slice(&route2.steps[..j]);
            cand2.extend_from_slice(&seg1);
            cand2.extend_from_slice(&route2.steps[j + 2..]);

            let m1 = match evaluate_route(problem, matrix, veh1, &cand1) {
                Ok(m) => m, Err(_) => continue,
            };
            let m2 = match evaluate_route(problem, matrix, veh2, &cand2) {
                Ok(m) => m, Err(_) => continue,
            };
            let delta = (m1.cost - route1.metrics.cost)
                      + (m2.cost - route2.metrics.cost);

            let mut touched = seg1.clone();
            touched.extend_from_slice(seg2);
            consider(best, Move {
                delta,
                route_updates: vec![
                    (r1, Some((cand1, m1))),
                    (r2, Some((cand2, m2))),
                ],
                touched,
            });
        }
    }
}

/// Tour-split pass: try to split long routes in two by assigning the second
/// half to an unused vehicle. Repeats until no improving split exists.
///
/// **Status: tested but unused.** When wired into the multi-start loop, this
/// produced a -0.7% gain on N=500 but +0.6% regression on N=1000 (post-LS,
/// post-split route structures landed re-LS on worse local optima than the
/// no-split path). A "revert if regressed" wrapper helped but didn't fully
/// eliminate the loss. Kept as dead code (`#[allow(dead_code)]`) for future
/// integration with a smarter accept/reject (eg. compare best-of-K with vs.
/// without and keep the winner).
///
/// Cost gain comes from: shorter individual routes finish their TWs with
/// less waiting / less violation. Cost penalty: extra fixed-vehicle cost
/// (Solomon instances have 0 fixed cost; real problems may not).
///
/// Cost: O(R · L · V_unused · L) per pass — bounded by pre-screening to
/// only consider routes ≥ `min_route_len`.
pub fn route_split_pass(
    problem: &Problem,
    matrix: &Matrix,
    sol: &mut Solution,
    min_route_len: usize,
) {
    loop {
        let used: HashSet<usize> = sol.routes.iter().map(|r| r.vehicle_idx).collect();
        let unused: Vec<usize> = (0..problem.vehicles.len())
            .filter(|v| !used.contains(v))
            .collect();
        if unused.is_empty() { return; }

        // (r1_idx, part1_steps, m1, v2_idx, part2_steps, m2, delta)
        let mut best: Option<(usize, Vec<TaskRef>, RouteMetrics, usize, Vec<TaskRef>, RouteMetrics, f64)> = None;

        for r1_idx in 0..sol.routes.len() {
            let route = &sol.routes[r1_idx];
            if route.steps.len() < min_route_len { continue; }
            let veh1 = &problem.vehicles[route.vehicle_idx];
            let cur_cost = route.metrics.cost;

            // split_at = number of stops kept in part1; both halves must be non-empty.
            for split_at in 1..route.steps.len() {
                let part1: Vec<TaskRef> = route.steps[..split_at].to_vec();
                let part2: Vec<TaskRef> = route.steps[split_at..].to_vec();

                let m1 = match evaluate_route(problem, matrix, veh1, &part1) {
                    Ok(m) => m, Err(_) => continue,
                };

                for &v2_idx in &unused {
                    let veh2 = &problem.vehicles[v2_idx];
                    if !part2.iter().all(|t| veh2.has_skills(t.skills(problem))) { continue; }
                    let m2 = match evaluate_route(problem, matrix, veh2, &part2) {
                        Ok(m) => m, Err(_) => continue,
                    };
                    let delta = (m1.cost + m2.cost) - cur_cost;
                    if delta < -1e-9 && best.as_ref().map_or(true, |b| delta < b.6) {
                        best = Some((r1_idx, part1.clone(), m1, v2_idx, part2.clone(), m2, delta));
                    }
                }
            }
        }

        if let Some((r1_idx, p1, m1, v2_idx, p2, m2, _)) = best {
            sol.routes[r1_idx].steps = p1;
            sol.routes[r1_idx].metrics = m1;
            sol.routes.push(Route {
                vehicle_idx: v2_idx,
                steps: p2,
                metrics: m2,
            });
        } else {
            break;
        }
    }
    sol.recompute_summary(problem);
}

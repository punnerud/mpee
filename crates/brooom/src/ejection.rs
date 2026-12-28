//! A plan that serves everyone, where that is the hard part.
//!
//! With tight windows and full vehicles nearly every small change breaks some
//! rule, and local search gets nowhere. This is the ejection search of Nagata
//! and Bräysy (2009): a stop that fits nowhere is put in anyway, and one or two
//! others are thrown out to make room. Stops that keep being hard to place
//! count for more, so it is the easy ones that have to move. Between two such
//! steps the plan is shaken by moves that keep every rule.
//!
//! The same search gets out of dead ends once everyone is served: take out part
//! of the plan, serve them all again, and keep what became cheaper.
//!
//! All rules are those of `evaluate_route`; none is bent on the way.

use crate::granular::Granular;
use crate::matrix::Matrix;
use crate::problem::Problem;
use crate::solution::{evaluate_route, Route, RouteMetrics, Solution, TaskRef};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use web_time::Instant;

/// Longest distance taken for a road; matrices have a huge number for "no way".
const UNREACHABLE_M: i64 = 100_000_000;
/// Pairs are only thrown out of routes up to this long: there are so many.
const PAIRS_UP_TO: usize = 30;
const SHAKES: usize = 60;
/// Rebuilt plans in a row that bring nothing before a thread gives up.
const IN_VAIN: usize = 300;

/// Whether `place_all` can work on this problem: stops that may not be left
/// out, and no rule across routes.
pub fn applies(problem: &Problem) -> bool {
    problem.shipments.is_empty()
        && !problem.any_multi_trip()
        && !crate::global_constraint::has_global()
        && problem.jobs.iter().all(|j| {
            j.group.is_none() && j.disjunction_penalty.is_none() && j.prize >= crate::problem::DEFAULT_PRIZE
        })
}

struct Search<'a> {
    problem: &'a Problem,
    matrix: &'a Matrix,
    /// One per vehicle, by its index.
    routes: Vec<Vec<TaskRef>>,
    out: Vec<TaskRef>,
    /// How often each job was hard to place.
    weight: Vec<u32>,
    rng: rand_chacha::ChaCha8Rng,
}

fn job(t: TaskRef) -> usize {
    match t {
        TaskRef::Job(i) => i,
        _ => unreachable!("only problems without shipments and reloads"),
    }
}

impl Search<'_> {
    fn check(&self, vehicle: usize, steps: &[TaskRef]) -> Option<RouteMetrics> {
        evaluate_route(self.problem, self.matrix, &self.problem.vehicles[vehicle], steps)
            .ok()
            .filter(|m| m.distance < UNREACHABLE_M)
    }

    fn may_drive(&self, vehicle: usize, t: TaskRef) -> bool {
        let v = &self.problem.vehicles[vehicle];
        v.has_skills(t.skills(self.problem)) && t.description(self.problem).allows_vehicle(v.id)
    }

    /// Anywhere it fits, at random.
    fn insert(&mut self, t: TaskRef) -> bool {
        let mut fits = Vec::new();
        let mut cand = Vec::new();
        for v in 0..self.routes.len() {
            if !self.may_drive(v, t) {
                continue;
            }
            for at in 0..=self.routes[v].len() {
                cand.clear();
                cand.extend_from_slice(&self.routes[v]);
                cand.insert(at, t);
                if self.check(v, &cand).is_some() {
                    fits.push((v, at));
                }
            }
        }
        let Some(&(v, at)) = fits.choose(&mut self.rng) else { return false };
        self.routes[v].insert(at, t);
        true
    }

    /// Put `t` in and throw out those that weigh least, if less than `t`.
    fn squeeze_in(&mut self, t: TaskRef, stop: &dyn Fn() -> bool) -> bool {
        let mut least = self.weight[job(t)];
        let mut ties = 0;
        let mut best: Option<(usize, Vec<TaskRef>, Vec<TaskRef>)> = None;
        let mut cand: Vec<TaskRef> = Vec::new();
        for v in 0..self.routes.len() {
            if !self.may_drive(v, t) || stop() {
                continue;
            }
            let n = self.routes[v].len();
            for i in 0..n {
                let wi = self.weight[job(self.routes[v][i])];
                // `j == i`: only the one.
                let last = if n <= PAIRS_UP_TO { n } else { i + 1 };
                for j in i..last {
                    let sum = if j == i { wi } else { wi + self.weight[job(self.routes[v][j])] };
                    if sum > least || (sum == least && best.is_none()) {
                        continue;
                    }
                    let kept = n - 1 - (j != i) as usize;
                    for at in 0..=kept {
                        cand.clear();
                        cand.extend((0..n).filter(|&k| k != i && k != j).map(|k| self.routes[v][k]));
                        cand.insert(at, t);
                        if self.check(v, &cand).is_none() {
                            continue;
                        }
                        ties = if sum < least { 1 } else { ties + 1 };
                        if ties == 1 || self.rng.gen_range(0..ties) == 0 {
                            let mut gone = vec![self.routes[v][i]];
                            gone.extend((j != i).then(|| self.routes[v][j]));
                            best = Some((v, cand.clone(), gone));
                        }
                        least = sum;
                    }
                }
            }
        }
        let Some((v, steps, gone)) = best else { return false };
        self.routes[v] = steps;
        self.out.extend(gone);
        true
    }

    /// Move or swap stops at random, as long as every rule is kept.
    fn shake(&mut self) {
        for _ in 0..SHAKES {
            let (a, b) = (self.rng.gen_range(0..self.routes.len()), self.rng.gen_range(0..self.routes.len()));
            if self.routes[a].is_empty() {
                continue;
            }
            let i = self.rng.gen_range(0..self.routes[a].len());
            let swap = self.rng.gen_bool(0.5) && !self.routes[b].is_empty();
            let mut from = self.routes[a].clone();
            if a == b {
                let t = from.remove(i);
                let at = self.rng.gen_range(0..=from.len());
                from.insert(at, t);
                if self.check(a, &from).is_some() {
                    self.routes[a] = from;
                }
                continue;
            }
            let mut to = self.routes[b].clone();
            if swap {
                let j = self.rng.gen_range(0..to.len());
                std::mem::swap(&mut from[i], &mut to[j]);
            } else {
                let at = self.rng.gen_range(0..=to.len());
                to.insert(at, from.remove(i));
            }
            if self.check(b, &to).is_some() && (from.is_empty() || self.check(a, &from).is_some()) {
                self.routes[a] = from;
                self.routes[b] = to;
            }
        }
    }

    fn run(&mut self, stop: &dyn Fn() -> bool) -> (Vec<Vec<TaskRef>>, Vec<TaskRef>) {
        let mut best = (self.routes.clone(), self.out.clone());
        while !self.out.is_empty() && !stop() {
            // The one that has waited longest goes first.
            let t = self.out.remove(0);
            if !self.insert(t) {
                self.weight[job(t)] += 1;
                if !self.squeeze_in(t, stop) {
                    self.out.push(t);
                }
                self.shake();
            }
            if self.out.len() < best.1.len() {
                best = (self.routes.clone(), self.out.clone());
            }
        }
        best
    }

    /// Start from `sol` with some of its stops taken out: scattered ones, or
    /// all those of two vehicles.
    fn tear(&mut self, sol: &Solution) {
        self.routes.iter_mut().for_each(Vec::clear);
        self.out.clear();
        self.weight.fill(1);
        for r in &sol.routes {
            self.routes[r.vehicle_idx] = r.steps.clone();
        }
        if sol.routes.len() > 2 && self.rng.gen_bool(0.5) {
            for r in sol.routes.choose_multiple(&mut self.rng, 2) {
                self.out.append(&mut self.routes[r.vehicle_idx]);
            }
        } else {
            let share = self.rng.gen_range(0.1..0.5);
            for steps in &mut self.routes {
                let (gone, kept) = std::mem::take(steps).into_iter().partition(|_| self.rng.gen_bool(share));
                *steps = kept;
                self.out.extend::<Vec<_>>(gone);
            }
            // Leaving a stop out may break a rule of the user's own.
            for v in 0..self.routes.len() {
                if !self.routes[v].is_empty() && self.check(v, &self.routes[v]).is_none() {
                    let mut all = std::mem::take(&mut self.routes[v]);
                    self.out.append(&mut all);
                }
            }
        }
        self.out.shuffle(&mut self.rng);
    }

    fn solution(&self, (routes, mut out): (Vec<Vec<TaskRef>>, Vec<TaskRef>), never: &[TaskRef]) -> Option<Solution> {
        out.extend(never);
        let mut sol = Solution { unassigned: out, ..Default::default() };
        for (v, steps) in routes.into_iter().enumerate().filter(|r| !r.1.is_empty()) {
            let metrics = self.check(v, &steps)?;
            sol.routes.push(Route { vehicle_idx: v, steps, metrics });
        }
        sol.recompute_summary(self.problem);
        Some(sol)
    }
}

/// Go on from `start`, which keeps every rule but leaves stops out, until all
/// are served, and then to cheaper plans until `deadline`. `None` if no more
/// could be served than before.
pub fn place_all(
    problem: &Problem,
    matrix: &Matrix,
    granular: Option<&Granular>,
    start: &Solution,
    deadline: Instant,
) -> Option<Solution> {
    if start.unassigned.is_empty() || !applies(problem) {
        return None;
    }
    let attempt = |seed: u64| {
        crate::solution::set_soft_penalties(None);
        let mut s = Search {
            problem,
            matrix,
            routes: vec![Vec::new(); problem.vehicles.len()],
            out: Vec::new(),
            weight: vec![1; problem.jobs.len()],
            rng: rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        };
        for r in &start.routes {
            s.routes[r.vehicle_idx] = r.steps.clone();
        }
        // What no vehicle can serve even alone has to stay out.
        let (possible, never): (Vec<_>, Vec<_>) = start.unassigned.iter().partition(|&&t| {
            (0..problem.vehicles.len()).any(|v| s.may_drive(v, t) && s.check(v, &[t]).is_some())
        });
        s.out = possible;
        let late = || Instant::now() >= deadline;
        let found = s.run(&late);
        let whole = found.1.is_empty();
        let mut best = s.solution(found, &never)?;
        if whole {
            crate::local_search::set_ls_deadline(Some(deadline));
            let improve = |sol: &mut Solution| crate::local_search::local_search(problem, matrix, sol, 50, granular);
            improve(&mut best);
            let mut in_vain = 0;
            while in_vain < IN_VAIN && !late() {
                in_vain += 1;
                s.tear(&best);
                let began = Instant::now();
                // Some gaps can't be closed again: don't wait for them.
                let found = s.run(&|| late() || began.elapsed().as_millis() > 200);
                if !found.1.is_empty() {
                    continue;
                }
                let Some(mut sol) = s.solution(found, &never) else { continue };
                improve(&mut sol);
                if sol.unassigned.len() == never.len() && sol.summary.cost < best.summary.cost - 1e-6 {
                    best = sol;
                    in_vain = 0;
                }
            }
            crate::local_search::set_ls_deadline(None);
        }
        Some(best)
    };
    #[cfg(feature = "parallel")]
    let found: Vec<Solution> = {
        use rayon::prelude::*;
        (0..rayon::current_num_threads() as u64).into_par_iter().filter_map(attempt).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let found: Vec<Solution> = attempt(0).into_iter().collect();
    found
        .into_iter()
        .filter(|s| s.unassigned.len() < start.unassigned.len())
        .min_by(|a, b| a.summary.cost.total_cmp(&b.summary.cost))
}

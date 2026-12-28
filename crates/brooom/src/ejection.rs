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
//! A shipment is one thing: pickup and delivery go in, out and elsewhere
//! together, and stand in `out` as the pickup alone.
//!
//! All rules are those of `evaluate_route`; none is bent on the way.

use crate::eval::{precompute, try_insert_pair};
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
/// Plans with shipments that leave nobody out are improved up to this many stops.
const WHOLE_UP_TO: usize = 100;
/// Rebuilt plans in a row that bring nothing before a thread gives up.
const IN_VAIN: usize = 300;

/// Whether `place_all` can work on this problem: stops that may not be left
/// out, and no rule across routes.
pub fn applies(problem: &Problem) -> bool {
    let ends = problem.shipments.iter().flat_map(|s| [&s.pickup, &s.delivery]);
    !problem.any_multi_trip()
        && !crate::global_constraint::has_global()
        && problem.jobs.iter().chain(ends).all(|j| {
            j.group.is_none() && j.disjunction_penalty.is_none() && j.prize >= crate::problem::DEFAULT_PRIZE
        })
}

struct Search<'a> {
    problem: &'a Problem,
    matrix: &'a Matrix,
    /// One per vehicle, by its index.
    routes: Vec<Vec<TaskRef>>,
    out: Vec<TaskRef>,
    /// How often each job, and after them each shipment, was hard to place.
    weight: Vec<u32>,
    rng: rand_chacha::ChaCha8Rng,
}

/// The delivery that goes with a pickup.
fn partner(t: TaskRef) -> Option<TaskRef> {
    match t {
        TaskRef::Pickup(i) => Some(TaskRef::Delivery(i)),
        _ => None,
    }
}

fn is_delivery(t: &TaskRef) -> bool {
    matches!(t, TaskRef::Delivery(_))
}

/// `steps` without `t`, and what goes with it.
fn without(steps: &[TaskRef], t: TaskRef) -> Vec<TaskRef> {
    steps.iter().copied().filter(|&s| s != t && Some(s) != partner(t)).collect()
}

impl Search<'_> {
    fn check(&self, vehicle: usize, steps: &[TaskRef]) -> Option<RouteMetrics> {
        evaluate_route(self.problem, self.matrix, &self.problem.vehicles[vehicle], steps)
            .ok()
            .filter(|m| m.distance < UNREACHABLE_M)
    }

    fn number(&self, t: TaskRef) -> usize {
        match t {
            TaskRef::Job(i) => i,
            TaskRef::Pickup(i) | TaskRef::Delivery(i) => self.problem.jobs.len() + i,
            TaskRef::Reload => unreachable!("only problems without reloads"),
        }
    }

    /// Every way to put a shipment into a route.
    fn ways(&self, vehicle: usize, steps: &[TaskRef], from: TaskRef, to: TaskRef) -> Vec<Vec<TaskRef>> {
        let v = &self.problem.vehicles[vehicle];
        let before = precompute(self.problem, self.matrix, v, vehicle, steps);
        let mut found = Vec::new();
        for p in 0..=steps.len() {
            for d in p..=steps.len() {
                // Quick, and right about what doesn't fit.
                let hopeless = before.as_ref().is_some_and(|b| {
                    try_insert_pair(b, self.problem, self.matrix, v, steps, p + 1, d + 1, from, to).is_none()
                });
                if hopeless {
                    continue;
                }
                let mut cand = Vec::with_capacity(steps.len() + 2);
                cand.extend_from_slice(&steps[..p]);
                cand.push(from);
                cand.extend_from_slice(&steps[p..d]);
                cand.push(to);
                cand.extend_from_slice(&steps[d..]);
                if self.check(vehicle, &cand).is_some() {
                    found.push(cand);
                }
            }
        }
        found
    }

    /// Somewhere in a route, whether it fits or not.
    fn anywhere(&mut self, steps: &mut Vec<TaskRef>, t: TaskRef) {
        let at = self.rng.gen_range(0..=steps.len());
        steps.insert(at, t);
        if let Some(to) = partner(t) {
            let at = self.rng.gen_range(at + 1..=steps.len());
            steps.insert(at, to);
        }
    }

    fn may_drive(&self, vehicle: usize, t: TaskRef) -> bool {
        let v = &self.problem.vehicles[vehicle];
        v.has_skills(t.skills(self.problem)) && t.description(self.problem).allows_vehicle(v.id)
    }

    /// Anywhere it fits, at random.
    fn insert(&mut self, t: TaskRef) -> bool {
        if let Some(to) = partner(t) {
            let all: Vec<(usize, Vec<TaskRef>)> = (0..self.routes.len())
                .filter(|&v| self.may_drive(v, t))
                .flat_map(|v| self.ways(v, &self.routes[v], t, to).into_iter().map(move |w| (v, w)))
                .collect();
            let Some((v, steps)) = all.choose(&mut self.rng) else { return false };
            self.routes[*v] = steps.clone();
            return true;
        }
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
        let mut least = self.weight[self.number(t)];
        let mut ties = 0;
        let mut best: Option<(usize, Vec<TaskRef>, Vec<TaskRef>)> = None;
        let mut cand: Vec<TaskRef> = Vec::new();
        for v in 0..self.routes.len() {
            if !self.may_drive(v, t) || stop() {
                continue;
            }
            if partner(t).is_some() || self.routes[v].iter().any(is_delivery) {
                self.squeeze_whole(v, t, &mut least, &mut ties, &mut best);
                continue;
            }
            let n = self.routes[v].len();
            for i in 0..n {
                let wi = self.weight[self.number(self.routes[v][i])];
                // `j == i`: only the one.
                let last = if n <= PAIRS_UP_TO { n } else { i + 1 };
                for j in i..last {
                    let sum = if j == i { wi } else { wi + self.weight[self.number(self.routes[v][j])] };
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

    /// The same for one vehicle where there are shipments.
    fn squeeze_whole(
        &mut self,
        v: usize,
        t: TaskRef,
        least: &mut u32,
        ties: &mut u32,
        best: &mut Option<(usize, Vec<TaskRef>, Vec<TaskRef>)>,
    ) {
        let there: Vec<TaskRef> = self.routes[v].iter().copied().filter(|s| !is_delivery(s)).collect();
        for (i, &a) in there.iter().enumerate() {
            let one = without(&self.routes[v], a);
            let last = if self.routes[v].len() <= PAIRS_UP_TO { there.len() } else { i + 1 };
            for j in i..last {
                let b = there[j];
                let sum = self.weight[self.number(a)] + if j == i { 0 } else { self.weight[self.number(b)] };
                if sum > *least || (sum == *least && best.is_none()) {
                    continue;
                }
                let kept = if j == i { one.clone() } else { without(&one, b) };
                let ways = match partner(t) {
                    Some(to) => self.ways(v, &kept, t, to),
                    None => (0..=kept.len())
                        .map(|at| [&kept[..at], &[t], &kept[at..]].concat())
                        .filter(|w| self.check(v, w).is_some())
                        .collect(),
                };
                for way in ways {
                    *ties = if sum < *least { 1 } else { *ties + 1 };
                    if *ties == 1 || self.rng.gen_range(0..*ties) == 0 {
                        *best = Some((v, way, if j == i { vec![a] } else { vec![a, b] }));
                    }
                    *least = sum;
                }
            }
        }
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
            let (x, y) = (self.routes[a][i], swap.then(|| *self.routes[b].choose(&mut self.rng).expect("not empty")));
            if is_delivery(&x) || y.is_some_and(|y| is_delivery(&y)) {
                continue;
            }
            if partner(x).is_some() || y.is_some_and(|y| partner(y).is_some()) {
                let mut from = without(&self.routes[a], x);
                if a == b {
                    self.anywhere(&mut from, x);
                    if self.check(a, &from).is_some() {
                        self.routes[a] = from;
                    }
                    continue;
                }
                let mut to = self.routes[b].clone();
                if let Some(y) = y {
                    to = without(&to, y);
                    self.anywhere(&mut from, y);
                }
                self.anywhere(&mut to, x);
                if self.check(b, &to).is_some() && (from.is_empty() || self.check(a, &from).is_some()) {
                    self.routes[a] = from;
                    self.routes[b] = to;
                }
                continue;
            }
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
                let n = self.number(t);
                self.weight[n] += 1;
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
                let gone: Vec<TaskRef> =
                    steps.iter().copied().filter(|s| !is_delivery(s)).filter(|_| self.rng.gen_bool(share)).collect();
                steps.retain(|s| !gone.iter().any(|&g| g == *s || partner(g) == Some(*s)));
                self.out.extend(gone);
            }
            // Leaving a stop out may break a rule of the user's own.
            for v in 0..self.routes.len() {
                if !self.routes[v].is_empty() && self.check(v, &self.routes[v]).is_none() {
                    let mut all = std::mem::take(&mut self.routes[v]);
                    self.out.append(&mut all);
                }
            }
        }
        self.out.retain(|t| !is_delivery(t));
        self.out.shuffle(&mut self.rng);
    }

    fn solution(&self, (routes, mut out): (Vec<Vec<TaskRef>>, Vec<TaskRef>), never: &[TaskRef]) -> Option<Solution> {
        out.extend(never);
        out = out.into_iter().flat_map(|t| std::iter::once(t).chain(partner(t))).collect();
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
/// could be served than before, nor a cheaper plan made. Local search moves
/// shipments poorly, so small plans with them come here also when they are
/// whole; on larger ones the time is better spent elsewhere.
pub fn place_all(
    problem: &Problem,
    matrix: &Matrix,
    granular: Option<&Granular>,
    start: &Solution,
    deadline: Instant,
) -> Option<Solution> {
    let stops = problem.jobs.len() + 2 * problem.shipments.len();
    let shipments = !problem.shipments.is_empty() && stops <= WHOLE_UP_TO;
    if start.unassigned.is_empty() && !shipments || !applies(problem) {
        return None;
    }
    let attempt = |seed: u64| {
        crate::solution::set_soft_penalties(None);
        let mut s = Search {
            problem,
            matrix,
            routes: vec![Vec::new(); problem.vehicles.len()],
            out: Vec::new(),
            weight: vec![1; problem.jobs.len() + problem.shipments.len()],
            rng: rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        };
        for r in &start.routes {
            s.routes[r.vehicle_idx] = r.steps.clone();
        }
        // What no vehicle can serve even alone has to stay out.
        let (possible, never): (Vec<_>, Vec<_>) = start.unassigned.iter().filter(|t| !is_delivery(t)).partition(|&&t| {
            let alone: Vec<TaskRef> = std::iter::once(t).chain(partner(t)).collect();
            (0..problem.vehicles.len()).any(|v| s.may_drive(v, t) && s.check(v, &alone).is_some())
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
                if sol.unassigned.len() == best.unassigned.len() && sol.summary.cost < best.summary.cost - 1e-6 {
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
        .filter(|s| {
            s.unassigned.len() < start.unassigned.len()
                || shipments && s.unassigned.len() == start.unassigned.len() && s.summary.cost < start.summary.cost
        })
        .min_by(|a, b| a.summary.cost.total_cmp(&b.summary.cost))
}

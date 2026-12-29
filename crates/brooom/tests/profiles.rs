//! Vehicles that don't travel alike in one plan: each by the table of its own
//! `profile`. Costs and times are counted again here, without the solver.

use brooom::matrix::{Matrix, MatrixSource, NO_ROUTE};
use brooom::problem::Problem;
use brooom::solver::{solve_full, SolverConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

type Table = Vec<Vec<i64>>;

/// Side by side they take the processor from each other, and the time limit
/// with it.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Seconds between places on a plane, a van's and a lorry's: slower, by other
/// roads, and to some places not at all.
fn tables(rng: &mut ChaCha8Rng, n: usize, closed: f64) -> (Table, Table) {
    let at: Vec<(f64, f64)> = (0..n).map(|_| (rng.gen_range(0.0..1000.0), rng.gen_range(0.0..1000.0))).collect();
    let shut: Vec<bool> = (0..n).map(|i| i > 0 && rng.gen_bool(closed)).collect();
    let mut van = vec![vec![0; n]; n];
    let mut lorry = van.clone();
    for i in 0..n {
        for j in (0..n).filter(|&j| j != i) {
            let d = ((at[i].0 - at[j].0).powi(2) + (at[i].1 - at[j].1).powi(2)).sqrt();
            van[i][j] = d.round() as i64 + 1;
            lorry[i][j] = if shut[i] || shut[j] { NO_ROUTE.0 as i64 } else { (d * rng.gen_range(1.1..2.0)) as i64 + 1 };
        }
    }
    (van, lorry)
}

fn problem(rng: &mut ChaCha8Rng, n: usize, vehicles: usize, windows: bool, t: &(Table, Table)) -> Value {
    let jobs: Vec<Value> = (1..n)
        .map(|i| {
            let mut job = json!({"id": i, "location_index": i, "service": 30, "delivery": [rng.gen_range(1..4)]});
            if windows {
                let from = rng.gen_range(0..4000);
                job["time_windows"] = json!([[from, from + 4000]]);
            }
            job
        })
        .collect();
    let fleet: Vec<Value> = (0..vehicles)
        .map(|v| {
            let profile = if v % 2 == 0 { "lorry" } else { "van" };
            json!({"id": v + 1, "profile": profile, "start_index": 0, "end_index": 0,
                   "capacity": [if v % 2 == 0 { 2 * n } else { n / (vehicles / 2) }], "time_window": [0, 20000]})
        })
        .collect();
    json!({"jobs": jobs, "vehicles": fleet,
           "matrices": {"van": {"durations": t.0}, "lorry": {"durations": t.1}}})
}

fn plan(problem: &Value, seconds: f64) -> Value {
    let (mut p, _) = brooom::io::parse_input_with_options(&problem.to_string()).unwrap();
    let config = SolverConfig {
        time_limit_ms: Some((seconds * 1e3) as u64),
        soft_search: Some(false),
        ..Default::default()
    };
    let done = solve_full(&mut p, None, config).unwrap();
    serde_json::to_value(brooom::io::to_output(&p, &done.solution, Some(&done.matrix))).unwrap()
}

/// Seconds driven, having checked that every leg, arrival, load and window is
/// as the vehicle's own table says.
fn driven(problem: &Value, plan: &Value) -> i64 {
    let mut total = 0;
    for route in plan["routes"].as_array().unwrap() {
        let v = &problem["vehicles"][route["vehicle"].as_u64().unwrap() as usize - 1];
        let table = &problem["matrices"][v["profile"].as_str().unwrap()]["durations"];
        let (mut at, mut t, mut load, mut own) = (0, 0, 0, 0);
        for step in route["steps"].as_array().unwrap() {
            let id = step["location_index"].as_u64().unwrap() as usize;
            let leg = table[at][id].as_i64().unwrap();
            assert!(leg < NO_ROUTE.0 as i64, "a {} sent where it can't go", v["profile"]);
            (own, t, at) = (own + leg, t + leg, id);
            let waited = step["waiting_time"].as_i64().unwrap_or(0);
            assert_eq!(step["arrival"].as_i64().unwrap() - waited, t, "arrival at {id}");
            if id > 0 {
                let job = &problem["jobs"][id - 1];
                if let Some(w) = job["time_windows"].get(0) {
                    assert!(t <= w[1].as_i64().unwrap(), "late at {id}");
                    t = t.max(w[0].as_i64().unwrap());
                }
                t += 30;
                load += job["delivery"][0].as_i64().unwrap();
            }
        }
        assert!(load <= v["capacity"][0].as_i64().unwrap());
        assert!(t <= 20000);
        total += own;
    }
    total
}

/// The least that can be driven with one lorry and one van, by trying all.
fn best(problem: &Value, t: &(Table, Table)) -> i64 {
    let n = t.0.len();
    let tour = |table: &Table, set: usize| -> i64 {
        let stops: Vec<usize> = (1..n).filter(|i| set >> (i - 1) & 1 == 1).collect();
        if stops.is_empty() {
            return 0;
        }
        // Held and Karp.
        let k = stops.len();
        let far = i64::MAX / 4;
        let mut d = vec![vec![far; k]; 1 << k];
        for i in 0..k {
            d[1 << i][i] = table[0][stops[i]];
        }
        for s in 1..1usize << k {
            for i in (0..k).filter(|&i| s >> i & 1 == 1) {
                for j in (0..k).filter(|&j| s >> j & 1 == 0) {
                    let to = d[s][i] + table[stops[i]][stops[j]];
                    let next = &mut d[s | 1 << j][j];
                    *next = (*next).min(to);
                }
            }
        }
        (0..k).map(|i| d[(1 << k) - 1][i] + table[stops[i]][0]).min().unwrap()
    };
    let load = |set: usize| -> i64 {
        (1..n).filter(|i| set >> (i - 1) & 1 == 1).map(|i| problem["jobs"][i - 1]["delivery"][0].as_i64().unwrap()).sum()
    };
    let all = (1 << (n - 1)) - 1;
    (0..=all)
        .filter(|&s| load(s) <= 2 * n as i64 && load(all & !s) <= n as i64)
        .map(|s| tour(&t.1, s) + tour(&t.0, all & !s))
        .min()
        .unwrap()
}

#[test]
fn small_plans_are_the_best_there_are() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut met = 0;
    for seed in 0..12 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let t = tables(&mut rng, 8, 0.25);
        let p = problem(&mut rng, 8, 2, false, &t);
        let best = best(&p, &t);
        if best >= NO_ROUTE.0 as i64 {
            continue;
        }
        let plan = plan(&p, 0.3);
        assert_eq!(plan["unassigned"].as_array().unwrap().len(), 0, "seed {seed}");
        assert_eq!(driven(&p, &plan), best, "seed {seed}");
        met += 1;
    }
    assert!(met >= 6, "only {met} could be solved at all");
}

#[test]
fn larger_plans_hold_by_each_vehicles_own_table() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for (seed, n, vehicles, windows) in [(1, 40, 6, false), (2, 40, 8, true), (3, 120, 16, true)] {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let t = tables(&mut rng, n, 0.2);
        let p = problem(&mut rng, n, vehicles, windows, &t);
        let plan = plan(&p, 1.0);
        driven(&p, &plan);
        assert_eq!(plan["unassigned"].as_array().unwrap().len(), 0, "seed {seed}");
        let used = |profile: &str| {
            let of = |r: &Value| p["vehicles"][r["vehicle"].as_u64().unwrap() as usize - 1]["profile"].clone();
            plan["routes"].as_array().unwrap().iter().any(|r| of(r) == profile)
        };
        assert!(used("van") && used("lorry"), "seed {seed}: both are needed");
    }
}

#[test]
fn a_profile_without_a_matrix_is_told_of() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let t = tables(&mut rng, 5, 0.0);
    let mut p = problem(&mut rng, 5, 2, false, &t);
    p["matrices"].as_object_mut().unwrap().remove("van");
    let mut p: Problem = brooom::io::parse_input(&p.to_string()).unwrap();
    let wrong = solve_full(&mut p, None, SolverConfig::default()).err().unwrap().to_string();
    assert!(wrong.contains("\"van\""), "{wrong}");
}

/// Knows of lorries, and that others are alike.
struct Roads;
impl MatrixSource for Roads {
    fn build(&self, coords: &[[f64; 2]]) -> brooom::Result<Matrix> {
        let n = coords.len();
        Ok(Matrix::new(n, (0..n * n).map(|i| if i % (n + 1) == 0 { 0 } else { 100 }).collect(), None))
    }
    fn build_for(&self, profile: &str, coords: &[[f64; 2]]) -> brooom::Result<Option<Matrix>> {
        if profile != "lorry" {
            return Ok(None);
        }
        let mut m = self.build(coords)?;
        m.durations.iter_mut().for_each(|d| *d *= 3);
        Ok(Some(m))
    }
}

#[test]
fn a_source_is_asked_for_each_profile() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for (first, second) in [("lorry", "van"), ("van", "lorry")] {
        let p = json!({
            "vehicles": [{"id": 1, "start": [10.0, 59.0], "profile": first, "max_tasks": 1},
                         {"id": 2, "start": [10.0, 59.0], "profile": second, "max_tasks": 1},
                         {"id": 3, "start": [10.0, 59.0], "profile": "bus", "max_tasks": 0}],
            "jobs": [{"id": 1, "location": [10.1, 59.0]}, {"id": 2, "location": [10.2, 59.0]}]});
        let mut p = brooom::io::parse_input(&p.to_string()).unwrap();
        let done = solve_full(&mut p, Some(&Roads), SolverConfig::default()).unwrap();
        assert_eq!(done.solution.summary.travel_time, 800, "{first} first");
    }
}

/// Local search counts what a move saves without evaluating the routes. In a
/// debug build it checks that against the evaluator for every move it makes;
/// here for vehicles that differ in table, speed, cost and room.
#[test]
fn moves_between_unlike_vehicles_save_what_was_thought() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    for round in 0..8 {
        let t = tables(&mut rng, 31, 0.1);
        let mut p = problem(&mut rng, 31, 6, round % 2 == 0, &t);
        if round >= 4 {
            for v in p["vehicles"].as_array_mut().unwrap().iter_mut().step_by(2) {
                v["speed_factor"] = json!(1.3);
                v["per_hour"] = json!(5000);
                v["fixed"] = json!(200);
            }
        }
        let (mut p, _) = brooom::io::parse_input_with_options(&p.to_string()).unwrap();
        let matrix = brooom::solver::build_matrix(&mut p, None).unwrap();
        let near = brooom::granular::Granular::build(&matrix, 20);
        for seed in 0..5 {
            let mut plan = brooom::insertion::greedy_insertion_seeded(&p, &matrix, seed);
            let before = plan.summary.cost;
            brooom::local_search::local_search(&p, &matrix, &mut plan, 50, Some(&near));
            assert!(plan.summary.cost <= before);
            for r in &plan.routes {
                let again = brooom::solution::evaluate_route(&p, &matrix, &p.vehicles[r.vehicle_idx], &r.steps).unwrap();
                assert!((again.cost - r.metrics.cost).abs() < 1e-6);
            }
        }
        // Split gives the kinds no more vehicles than there are.
        let tour: Vec<usize> = (0..p.jobs.len()).collect();
        if let Some(plan) = brooom::genetic::split(&tour, &p, &matrix) {
            let mut used: Vec<usize> = plan.routes.iter().map(|r| r.vehicle_idx).collect();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), plan.routes.len());
            assert_eq!(plan.routes.iter().map(|r| r.steps.len()).sum::<usize>(), tour.len());
        }
    }
}

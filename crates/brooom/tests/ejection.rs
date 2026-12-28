//! Tight windows, full vehicles and skills, cut round a plan that is known to
//! exist: everyone has to be served, and no rule broken.

use brooom::solver::{solve_full, SolverConfig};
use serde_json::json;

#[test]
fn finds_a_plan_that_serves_everyone() {
    let (vehicles, stops) = (4usize, 6usize);
    let mut x = 88172645463325252u64;
    let mut draw = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n) as i64
    };
    let places: Vec<(i64, i64)> =
        std::iter::once((500, 500)).chain((0..vehicles * stops).map(|_| (draw(1000), draw(1000)))).collect();
    let way = |a: usize, b: usize| {
        let (p, q) = (places[a], places[b]);
        (((p.0 - q.0).pow(2) + (p.1 - q.1).pow(2)) as f64).sqrt().ceil() as i64
    };
    let n = places.len();
    let durations: Vec<Vec<i64>> = (0..n).map(|a| (0..n).map(|b| way(a, b)).collect()).collect();
    let (mut jobs, mut cars) = (Vec::new(), Vec::new());
    for v in 0..vehicles {
        let (mut t, mut at, mut load) = (0, 0, 0);
        for s in 0..stops {
            let to = 1 + v * stops + s;
            t += way(at, to);
            let amount = 1 + draw(9);
            jobs.push(json!({
                "id": to, "location_index": to, "service": 10, "delivery": [amount],
                "skills": if draw(2) == 0 { vec![v % 2 + 1] } else { vec![] },
                "time_windows": [[(t - draw(60)).max(0), t + draw(60)]],
            }));
            (t, at, load) = (t + 10, to, load + amount);
        }
        cars.push(json!({"id": v + 1, "start_index": 0, "end_index": 0, "capacity": [load], "skills": [v % 2 + 1]}));
    }
    let input = json!({"vehicles": cars, "jobs": jobs, "matrices": {"car": {"durations": durations, "distances": durations}}});
    let mut problem = brooom::io::parse_input(&input.to_string()).unwrap();
    let greedy = {
        let matrix = brooom::solver::build_matrix(&mut problem, None).unwrap();
        brooom::insertion::greedy_insertion(&problem, &matrix)
    };
    assert!(!greedy.unassigned.is_empty(), "too easy to say anything");

    let config = SolverConfig { time_limit_ms: Some(4000), ..Default::default() };
    let solved = solve_full(&mut problem, None, config).unwrap();
    assert_eq!(solved.solution.unassigned.len(), 0);
    brooom::io::verify_solution(&problem, &solved.matrix, &solved.solution).expect("every rule kept");
}

/// More than the vehicle takes is left behind, not loaded, unless asked for;
/// and then it is said.
#[test]
fn windows_do_not_soften_capacity() {
    let input = json!({
        "vehicles": [{"id": 1, "start_index": 0, "end_index": 0, "capacity": [3]}],
        "jobs": (1..=4).map(|i| json!({"id": i, "location_index": i, "delivery": [1], "time_windows": [[0, 5000]]})).collect::<Vec<_>>(),
        "matrices": {"car": {"durations": vec![vec![10; 5]; 5], "distances": vec![vec![10; 5]; 5]}},
    });
    let run = |soft| {
        let mut problem = brooom::io::parse_input(&input.to_string()).unwrap();
        let config = SolverConfig { time_limit_ms: Some(500), soft_search: soft, ..Default::default() };
        let s = solve_full(&mut problem, None, config).unwrap();
        let out = brooom::io::to_output(&problem, &s.solution, Some(&s.matrix));
        (out.summary.unassigned, out.summary.overload)
    };
    assert_eq!(run(None), (1, 0));
    assert_eq!(run(Some(true)), (0, 1));
}

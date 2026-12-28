//! Large problems are split into clusters: nobody is left out, and rules that
//! reach across clusters keep a problem in one piece.

use brooom::eval::{precompute, try_insert_pair};
use brooom::io::parse_input;
use brooom::matrix::HaversineMatrix;
use brooom::solution::{evaluate_route, TaskRef};
use brooom::solver::{build_matrix, solve, SolverConfig};
use serde_json::{json, Value};

const STOPS: i64 = 600;

/// Travel time between places spread by a fixed rule; 0 and 1 are depots.
fn durations(n: i64) -> Vec<Vec<i64>> {
    let at: Vec<(i64, i64)> = (0..n).map(|i| (i * 7919 % 2003, i * 104729 % 1999)).collect();
    at.iter()
        .map(|a| at.iter().map(|b| (((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as f64).sqrt() as i64).collect())
        .collect()
}

fn vehicle(id: i64, depot: i64, capacity: i64) -> Value {
    json!({"id": id, "start_index": depot, "end_index": depot, "capacity": [capacity]})
}

/// Solves with a stop at every place from 2, plus `shipments` between them, and
/// checks that everything is served once. Returns the travel time.
fn solve_all(vehicles: Vec<Value>, shipments: i64, clusters: usize) -> f64 {
    let jobs: Vec<Value> = (2..STOPS + 2).map(|i| json!({"id": i, "location_index": i, "delivery": [1]})).collect();
    let shipments: Vec<Value> = (0..shipments)
        .map(|i| {
            json!({"amount": [1], "pickup": {"id": i, "location_index": 2 + i * 13},
                   "delivery": {"id": i, "location_index": 300 + i * 11}})
        })
        .collect();
    let n = shipments.len();
    let input = json!({"vehicles": vehicles, "jobs": jobs, "shipments": shipments,
                       "matrices": {"car": {"durations": durations(STOPS + 2)}}});
    let mut problem = parse_input(&input.to_string()).unwrap();
    let config = SolverConfig { time_limit_ms: Some(2000), multi_start: 2, clusters, ..Default::default() };
    let plan = solve(&mut problem, Some(&HaversineMatrix::default()), config).unwrap();
    assert!(plan.unassigned.is_empty(), "left out: {:?}", plan.unassigned);
    let mut served = vec![0; STOPS as usize];
    let mut carried = 0;
    let mut used: Vec<usize> = plan.routes.iter().map(|r| r.vehicle_idx).collect();
    for r in &plan.routes {
        for s in &r.steps {
            match s {
                TaskRef::Job(j) => served[*j] += 1,
                TaskRef::Pickup(_) => carried += 1,
                _ => {}
            }
        }
    }
    assert!(served.iter().all(|&n| n == 1), "every stop once");
    assert_eq!(carried, n, "every shipment");
    used.sort_unstable();
    used.dedup();
    assert_eq!(used.len(), plan.routes.len(), "a vehicle has two routes");
    plan.summary.cost
}

#[test]
fn shipments_are_not_dropped() {
    let fleet = || (0..60).map(|i| vehicle(i, 0, 20)).collect();
    solve_all(fleet(), 20, 0);
    solve_all(fleet(), 20, 6);
}

#[test]
fn every_stop_can_have_the_nearest_depot() {
    let fleet = || (0..80).map(|i| vehicle(i, i / 40, 20)).collect();
    let (auto, whole) = (solve_all(fleet(), 0, 0), solve_all(fleet(), 0, 1));
    assert!(auto < 1.1 * whole, "{auto} against {whole} in one piece");
}

#[test]
fn sizes_in_order_are_spread_over_the_clusters() {
    // Barely enough: 15 of 30 and 16 of 10 for 600.
    solve_all((0..31).map(|i| vehicle(i, 0, if i < 15 { 30 } else { 10 })).collect(), 0, 0);
}

#[test]
fn a_shipment_fits_only_where_there_is_room_for_it() {
    // Three stops to deliver to, for a vehicle that takes 3: the first has to
    // be served before there is room.
    let input = json!({
        "vehicles": [vehicle(0, 0, 3)],
        "jobs": (2..5).map(|i| json!({"id": i, "location_index": i, "delivery": [1]})).collect::<Vec<_>>(),
        "shipments": [{"amount": [1], "pickup": {"id": 1, "location_index": 5}, "delivery": {"id": 1, "location_index": 6}}],
        "matrices": {"car": {"durations": durations(7)}}});
    let mut problem = parse_input(&input.to_string()).unwrap();
    let matrix = build_matrix(&mut problem, None).unwrap();
    let steps: Vec<TaskRef> = (0..3).map(TaskRef::Job).collect();
    let (from, to) = (TaskRef::Pickup(0), TaskRef::Delivery(0));
    let vehicle = &problem.vehicles[0];
    let before = precompute(&problem, &matrix, vehicle, 0, &steps).unwrap();
    for p in 1..5 {
        for d in p..5 {
            let mut route = steps.clone();
            route.insert(p - 1, from);
            route.insert(d, to);
            let fits = try_insert_pair(&before, &problem, &matrix, vehicle, &steps, p, d, from, to).is_some();
            assert_eq!(fits, p > 1, "picked up at {p}, delivered at {d}");
            assert_eq!(fits, evaluate_route(&problem, &matrix, vehicle, &route).is_ok(), "{route:?}");
        }
    }
}

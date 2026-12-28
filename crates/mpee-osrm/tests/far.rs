//! Plans on a map with a road of more than 1,000 km, and an island.

use mpee_osrm::{Engine, Limits};

/// Smaller islands are taken for loose ends, and places there for the nearest
/// larger network, as in OSRM.
const SIDE: i64 = 40;

#[test]
fn long_roads_count_in_full_and_islands_are_left_out() {
    let dir = std::env::temp_dir().join(format!("mpee-far-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let map = dir.join("map").to_string_lossy().into_owned();
    // Two towns of streets and the road north between them, half a degree at a
    // time; and a third town with no road to it.
    let mut roads = Vec::new();
    for town in [0i64, 10_000, 20_000] {
        for v in 0..SIDE * SIDE {
            if v % SIDE < SIDE - 1 {
                roads.push((town + v, town + v + 1));
            }
            if v < SIDE * (SIDE - 1) {
                roads.push((town + v, town + v + SIDE));
            }
        }
    }
    roads.push((0, 50_000));
    roads.extend((50_000..50_020).map(|v| (v, v + 1)));
    roads.push((50_020, 10_000));
    let at = |id: i64| match id {
        50_000.. => (50.5 + (id - 50_000) as f64 * 0.5, 9.99),
        _ => {
            let (lat, lon) = [(50.0, 10.0), (61.0, 10.0), (50.0, 20.0)][id as usize / 10_000];
            (lat + (id % 10_000 / SIDE) as f64 * 0.002, lon + (id % 10_000 % SIDE) as f64 * 0.003)
        }
    };
    dijeng::testing::write_map(&map, &roads, at, |_, _| (25.0, true), &[], None);

    let engine = Engine::open(&map, Limits::default()).unwrap();
    let problem = r#"{"vehicles": [{"id": 1, "start": [10.0, 50.0], "end": [10.0, 50.0]}],
        "jobs": [{"id": 1, "location": [10.0, 61.0]}, {"id": 2, "location": [20.0, 50.0]}, {"id": 3, "location": [10.006, 50.004]}]}"#;
    let answer = engine.optimize(problem, Some(0.5));
    let plan: serde_json::Value = serde_json::from_slice(&answer.body).unwrap();
    std::fs::remove_dir_all(&dir).ok();

    let out: Vec<_> = plan["unassigned"].as_array().unwrap().iter().map(|u| u["id"].as_u64().unwrap()).collect();
    assert_eq!(out, [2], "{plan}");
    // 11 degrees north and back, 111.2 km each, at 25 m/s.
    let (metres, seconds) = (plan["summary"]["distance"].as_f64().unwrap(), plan["summary"]["duration"].as_f64().unwrap());
    assert!((metres / 2.0 - 1_223_000.0).abs() < 10_000.0, "{metres}");
    assert!((metres / seconds - 25.0).abs() < 0.1, "{metres} m in {seconds} s");
}

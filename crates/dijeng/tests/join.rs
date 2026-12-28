//! A map cut in two overlapping halves and joined again answers as the whole.

use dijeng::routing::RoutingService;
use std::path::Path;

const SIDE: usize = 24;

/// A town of blocks with roads through it, as OSM XML turned to PBF would be —
/// built directly as map files from an edge list.
fn main_roads() -> Vec<(i64, i64)> {
    let mut roads = Vec::new();
    for v in 0..SIDE * SIDE {
        if v % SIDE + 1 < SIDE && v % 7 != 3 {
            roads.push((v as i64, v as i64 + 1));
        }
        if v + SIDE < SIDE * SIDE && v % 5 != 2 {
            roads.push((v as i64, (v + SIDE) as i64));
        }
    }
    roads
}

#[test]
fn halves_joined_answer_as_the_whole() {
    check(None);
}

#[test]
fn also_when_turns_take_time() {
    check(Some(7.5));
}

fn check(turn_delay: Option<f32>) {
    let dir = std::env::temp_dir().join(format!("mpee-join-{}-{}", std::process::id(), turn_delay.is_some()));
    std::fs::create_dir_all(&dir).unwrap();
    let roads = main_roads();
    let column = |v: i64| v as usize % SIDE;
    // No left turn at every sixth crossing, those at the seam included.
    let banned: Vec<[i64; 3]> =
        (0..(SIDE * SIDE) as i64).filter(|v| v % 6 == 0 || column(*v) == SIDE / 2).map(|v| [v - 1, v, v + SIDE as i64]).collect();
    // As country extracts are cut: every road that touches the country.
    let build = |name: &str, inside: &dyn Fn(i64) -> bool| -> String {
        let map = dir.join(name).to_string_lossy().into_owned();
        let some: Vec<_> = roads.iter().copied().filter(|r| inside(r.0) || inside(r.1)).collect();
        dijeng::testing::write_map(&map, &some, |id| (60.0 + (id as usize / SIDE) as f64 * 0.003, 10.0 + column(id) as f64 * 0.005), |a, b| {
            // Metres per second, uneven, and one-way here and there.
            let v = 8.0 + ((a * 31 + b * 17) % 13) as f32;
            (v, (a * 7 + b) % 9 != 0)
        }, &banned, turn_delay);
        map
    };
    let whole = build("whole", &|_| true);
    let west = build("west", &|v| column(v) < SIDE / 2);
    let east = build("east", &|v| column(v) >= SIDE / 2);
    let both = dir.join("both").to_string_lossy().into_owned();
    dijeng::build::join(&[west, east], &both, false).unwrap();
    let regions = std::fs::read_to_string(format!("{both}.regions")).unwrap();
    assert_eq!(regions.lines().count(), 2, "{regions}");
    assert!(Path::new(&format!("{both}.ch")).is_file());

    let [a, b] = [&whole, &both].map(|m| RoutingService::open_map(m).unwrap());
    let places: Vec<(f32, f32)> = (0..150)
        .map(|i| (60.0 + (i * 37 % 100) as f32 * 0.00069, 10.0 + (i * 61 % 100) as f32 * 0.00114))
        .collect();
    let (p, q) = (a.matrix_with_distance(&places, &places), b.matrix_with_distance(&places, &places));
    assert!(p.0.iter().filter(|s| s.is_finite()).count() > places.len() * places.len() / 2);
    let wrong: Vec<_> = (0..p.0.len())
        .filter(|&i| !(p.0[i] == q.0[i] || (p.0[i] - q.0[i]).abs() < 0.01 + p.0[i] * 1e-5))
        .map(|i| (p.2[i / places.len()], p.3[i % places.len()], p.0[i], q.0[i]))
        .collect();
    assert!(wrong.is_empty(), "{} of {} cells, such as {:?}", wrong.len(), p.0.len(), &wrong[..wrong.len().min(6)]);
    for i in 0..places.len() - 1 {
        let ((s, t), (u, v)) = (places[i], places[i + 1]);
        let (x, y) = (a.route(s, t, u, v), b.route(s, t, u, v));
        assert_eq!(x.is_some(), y.is_some());
        if let (Some(x), Some(y)) = (x, y) {
            assert!((x.duration_s - y.duration_s).abs() < 0.01 + x.duration_s * 1e-5);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

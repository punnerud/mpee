//! The time limit holds also with fewer threads than clusters.

use std::process::Command;
use std::time::Instant;

#[test]
fn clusters_on_one_thread_share_the_time() {
    let problem = concat!(env!("CARGO_MANIFEST_DIR"), "/benchmarks/instances_solomon/r101.json");
    let start = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_brooom"))
        .args(["-i", problem, "-l", "3", "--ils-iters", "100000", "--decompose", "6"])
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .unwrap();
    let took = start.elapsed().as_secs_f64();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Two and a half seconds for every cluster would be 15.
    assert!(took < 9.0, "{took:.1} s with a limit of 3");
}

#[test]
fn many_starts_at_once_keep_the_time() {
    // 800 stops spread by a fixed rule, one large problem without clusters.
    let at: Vec<(i64, i64)> = (0..801).map(|i: i64| (i * 7919 % 2003, i * 104729 % 1999)).collect();
    let durations: Vec<Vec<i64>> = at
        .iter()
        .map(|a| at.iter().map(|b| (((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as f64).sqrt() as i64).collect())
        .collect();
    let vehicles: Vec<_> = (0..160)
        .map(|i| serde_json::json!({"id": i, "start_index": 0, "end_index": 0, "capacity": [20]}))
        .collect();
    let jobs: Vec<_> = (1..801).map(|i| serde_json::json!({"id": i, "location_index": i, "delivery": [1]})).collect();
    let problem = serde_json::json!({"vehicles": vehicles, "jobs": jobs, "matrices": {"car": {"durations": durations}}});
    let file = std::env::temp_dir().join(format!("brooom-time-{}.json", std::process::id()));
    std::fs::write(&file, problem.to_string()).unwrap();
    let start = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_brooom"))
        .arg("-i")
        .arg(&file)
        .args(["-l", "3", "-m", "8", "--decompose", "1"])
        .env("RAYON_NUM_THREADS", "4")
        .output()
        .unwrap();
    let took = start.elapsed().as_secs_f64();
    std::fs::remove_file(&file).unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let plan: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(plan["unassigned"].as_array().map_or(0, Vec::len), 0);
    assert!(took < 7.0, "{took:.1} s with a limit of 3");
}

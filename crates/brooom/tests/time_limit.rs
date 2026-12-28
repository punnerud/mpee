//! The time limit holds also with fewer threads than clusters.

use std::process::Command;
use std::time::Instant;

#[test]
fn clusters_on_one_thread_share_the_time() {
    let problem = concat!(env!("CARGO_MANIFEST_DIR"), "/benchmarks/instances_solomon/r101.json");
    let start = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_brooom"))
        .args(["-i", problem, "-l", "4", "--decompose", "8"])
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .unwrap();
    let took = start.elapsed().as_secs_f64();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Three and a half seconds for every cluster would be 28.
    assert!(took < 12.0, "{took:.1} s with a limit of 4");
}

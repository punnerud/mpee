//! Does every table cell equal the route it stands for, whole and streamed?
//!
//!     cargo run --release --example table_check -- <map> <n>

use dijeng::{ch::PathScratch, routing::RoutingService};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let svc = RoutingService::open_map(&a[1]).unwrap();
    let n: usize = a[2].parse().unwrap();
    let mut rng = dijeng::graph::Rng(11);
    let len = svc.coords.len() as u32;
    // Halfway between random nodes and a neighbour of theirs, and every tenth
    // place near the previous one, so that some share a segment.
    let mut places: Vec<dijeng::streets::Snap> = Vec::new();
    while places.len() < n {
        let c = svc.coords[rng.range(len) as usize];
        let (lat, lon) = match places.last() {
            Some(p) if places.len() % 10 == 0 => (p.lat as f64 / 1e6 + 5e-5, p.lon as f64 / 1e6),
            _ => (c.0 as f64 + (rng.range(200) as f64 - 100.0) * 1e-5, c.1 as f64),
        };
        places.extend(svc.snap(lat, lon));
    }
    let table = svc.table(&places, &places).unwrap();
    let (dur, dist) = table.compute(true);
    let mut same = true;
    table.stream(64 << 20, |from, to, d, m| {
        same &= d == &dur[from * n..to * n] && m == &dist[from * n..to * n];
    });
    let mut scratch = PathScratch::default();
    let (mut worst, mut worst_m, mut unreachable, mut wrong, mut sums) = (0f32, 0f32, 0, 0, 0f64);
    for i in 0..n {
        for j in 0..n {
            let (d, m) = (dur[i * n + j], dist[i * n + j]);
            match svc.leg(&places[i], &places[j], &mut scratch) {
                Some(l) => {
                    if (l.secs - d).abs() > 0.05 {
                        wrong += 1;
                        if wrong < 5 {
                            println!("{i}->{j}: table {d} route {} {:?} {:?}", l.secs, places[i], places[j]);
                        }
                    }
                    worst = worst.max((l.secs - d).abs());
                    worst_m = worst_m.max((l.metres - m).abs());
                    let p = svc.pieces(&l);
                    let len: f64 = p.iter().map(|p| p.metres as f64).sum();
                    sums = sums.max((len - l.metres as f64).abs());
                }
                None => {
                    unreachable += 1;
                    wrong += d.is_finite() as u32;
                }
            }
        }
    }
    for i in 0..n {
        if (0..n).all(|j| j == i || !dur[i * n + j].is_finite()) {
            println!("cut off: {:?}", places[i]);
        }
    }
    println!("{n}x{n}: wrong {wrong}, worst {worst:.4} s / {worst_m:.2} m, pieces off by {sums:.2} m, no route {unreachable}, streamed identical: {same}");
}

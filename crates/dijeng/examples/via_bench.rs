//! Time multi-stop routes: `via_bench <map> <points> <routes> [far]`,
//! where each line of `points` starts with `lat lon`. Six stops near each other,
//! or, with `far`, ten anywhere.

use dijeng::{ch::PathScratch, routing::RoutingService};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let svc = RoutingService::open_map(&a[1]).unwrap();
    let text = std::fs::read_to_string(&a[2]).unwrap();
    let all: Vec<_> = text
        .lines()
        .filter_map(|l| {
            let mut v = l.split_whitespace().filter_map(|x| x.parse::<f64>().ok());
            svc.snap(v.next()?, v.next()?)
        })
        .collect();
    let mut rng = dijeng::graph::Rng(5);
    let (mut ms, mut plain, mut via) = (Vec::new(), 0.0, 0.0);
    for _ in 0..a[3].parse().unwrap() {
        // Five stops among the 25 closest to a random one.
        let c = all[rng.range(all.len() as u32) as usize];
        let mut near = all.clone();
        near.sort_by_key(|p| (p.lat - c.lat).abs() as i64 * 2 + (p.lon - c.lon).abs() as i64);
        let mut stops = vec![c];
        stops.extend((0..5).map(|_| near[1 + rng.range(24) as usize]));
        if a.get(4).is_some_and(|x| x == "far") {
            stops = (0..10).map(|_| all[rng.range(all.len() as u32) as usize]).collect();
        }
        let t = std::time::Instant::now();
        let legs = svc.legs(&stops, true).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        via += legs.iter().map(|l| l.secs as f64).sum::<f64>();
        let mut scratch = PathScratch::default();
        plain += stops.windows(2).map(|w| svc.leg(&w[0], &w[1], &mut scratch).unwrap().secs as f64).sum::<f64>();
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "median {:.2} ms, p90 {:.2}, p99 {:.2}, worst {:.2}; time x{:.4} of turning at stops",
        ms[ms.len() / 2],
        ms[ms.len() * 9 / 10],
        ms[ms.len() * 99 / 100],
        ms[ms.len() - 1],
        via / plain
    );
}

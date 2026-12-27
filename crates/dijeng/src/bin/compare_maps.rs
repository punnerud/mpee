//! Ask two builds of one map the same things: routes, routes with stops,
//! alternatives and matrices. Reports where the answers differ, and the
//! processor time. The maps may number their nodes differently.
//!
//!   compare_maps <map> <map> [places]

use dijeng::{places::Leg, routing::RoutingService, search::NONE, streets::{Snap, SnapRules}};

/// Processor seconds used so far: what else the machine is doing matters less
/// to it than to a clock.
fn used() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 / 1e9
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let count: usize = args.get(2).map_or(3000, |v| v.parse().unwrap());
    let maps = [&args[0], &args[1]].map(|m| RoutingService::open_map(m).unwrap());
    let mut x = 88172645463325252u64;
    let mut draw = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    // Half anywhere, half in clusters, as stops are; some a few metres apart.
    let st = &maps[0].streets;
    let rules = SnapRules::default();
    let mut places: Vec<Snap> = Vec::new();
    let mut asked = Vec::new();
    while places.len() < count {
        let near = places.len() % 2 == 1;
        let (lat, lon) = if near {
            let p = places[places.len() - 1];
            let off = [20, 300, 5000][draw(3)];
            (p.lat + draw(2 * off) as i32 - off as i32, p.lon + draw(2 * off) as i32 - off as i32)
        } else {
            st.pos[draw(st.pos.len())]
        };
        let at = (lat as f64 / 1e6, lon as f64 / 1e6);
        if let Some(p) = st.nearest(at.0, at.1, 1, &rules).pop() {
            places.push(p);
            asked.push(at);
        }
    }
    let again: Vec<Snap> = asked.iter().map(|&(lat, lon)| maps[1].streets.nearest(lat, lon, 1, &rules)[0]).collect();
    let moved = places.iter().zip(&again).filter(|(a, b)| (a.lat, a.lon) != (b.lat, b.lon)).count();
    println!("{moved} of {count} places are found elsewhere in the second map");
    let places = [places, again];
    let which = |m: &RoutingService| &places[std::ptr::eq(m, &maps[1]) as usize];
    let shape = places[1].iter().filter(|p| p.node.is_some_and(|v| maps[1].hierarchy().unwrap().perm[v as usize] == NONE)).count();
    println!("{count} places, {shape} at nodes the second hierarchy leaves out");
    let osm = |m: &RoutingService, l: &Leg| -> Vec<i64> {
        l.nodes.iter().map(|&v| m.streets.osm_id[m.streets.base[v as usize] as usize]).collect()
    };
    let time = |what: &str, run: &dyn Fn(&RoutingService) -> Vec<Vec<Leg>>| {
        let mut best = [f64::INFINITY; 2];
        let mut got = [Vec::new(), Vec::new()];
        for _ in 0..3 {
            for i in 0..2 {
                let t = used();
                got[i] = run(&maps[i]);
                best[i] = best[i].min(used() - t);
            }
        }
        let (mut secs, mut found, mut nodes, mut worst, mut broken) = (0, 0, 0, 0f32, 0);
        for (a, b) in got[0].iter().zip(&got[1]) {
            if a.is_empty() != b.is_empty() {
                found += 1;
                continue;
            }
            let sum = |l: &[Leg]| l.iter().map(|l| l.secs as f64).sum::<f64>();
            let off = (sum(a) - sum(b)).abs() as f32;
            worst = worst.max(off);
            secs += (off > 0.5 + sum(a) as f32 * 1e-5) as usize;
            nodes += a.iter().zip(b).any(|(a, b)| osm(&maps[0], a) != osm(&maps[1], b)) as usize;
            for l in b {
                // The pieces of a leg add up to it.
                let along: f32 = maps[1].pieces(l).iter().map(|p| p.secs + p.wait).sum();
                broken += ((along - l.secs).abs() > 0.5 + l.secs * 1e-4) as usize;
            }
        }
        println!(
            "{what}: {} asked, {found} found by one only, {secs} with other times (at most {worst} s), {nodes} by other roads, {broken} not adding up; {:.3} ms against {:.3} ms each",
            got[0].len(), best[0] * 1e3 / got[0].len() as f64, best[1] * 1e3 / got[0].len() as f64
        );
    };
    let few = count.min(1500);
    time("routes", &|m| {
        let places = which(m);
        let mut s = Default::default();
        (0..few).map(|i| m.leg(&places[i], &places[(i * 7 + 1) % count], &mut s).into_iter().collect()).collect()
    });
    time("short routes", &|m| {
        let places = which(m);
        let mut s = Default::default();
        (0..few / 2).map(|i| m.leg(&places[2 * i], &places[2 * i + 1], &mut s).into_iter().collect()).collect()
    });
    time("with stops", &|m| (0..few / 6).map(|i| m.legs(&which(m)[6 * i..6 * i + 6], true).unwrap_or_default()).collect());
    time("near stops", &|m| {
        let places = which(m);
        (0..few / 2).map(|i| m.legs(&[places[2 * i], places[2 * i + 1], places[2 * i]], true).unwrap_or_default()).collect()
    });
    time("alternatives (best)", &|m| {
        let places = which(m);
        (0..few / 6).map(|i| m.leg_alternatives(&places[i], &places[i + 1], 2, 0.25, 0.75).into_iter().take(1).collect()).collect()
    });
    let others = |m: &RoutingService| (0..few / 6).map(|i| m.leg_alternatives(&which(m)[i], &which(m)[i + 1], 2, 0.25, 0.75).len()).sum::<usize>();
    println!("alternatives: {} routes against {}", others(&maps[0]), others(&maps[1]));

    let mut best = [f64::INFINITY; 2];
    let mut got = [Default::default(), Default::default()];
    for _ in 0..3 {
        for i in 0..2 {
            let t = used();
            got[i] = maps[i].table(&places[i], &places[i]).unwrap().compute(true);
            best[i] = best[i].min(used() - t);
        }
    }
    let [a, b]: [(Vec<f32>, Vec<f32>); 2] = got;
    let (mut one, mut off, mut worst) = (0, 0, 0f32);
    for (p, q) in a.0.iter().zip(&b.0) {
        one += (p.is_finite() != q.is_finite()) as usize;
        if p.is_finite() && q.is_finite() {
            worst = worst.max((p - q).abs());
            off += ((p - q).abs() > 0.5 + p * 1e-5) as usize;
        }
    }
    println!("{count}x{count}: {one} cells found by one only, {off} with other times (at most {worst} s); {:.3} s against {:.3} s", best[0], best[1]);
}

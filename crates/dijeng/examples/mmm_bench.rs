//! N×N engine vs the older bucket method: `mmm_bench <base> <points> <n>…`
use dijeng::{cache_ch, cache_pp, ch, mmm, routing::RoutingService};
fn cpu() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_utime.tv_sec as f64 + u.ru_utime.tv_usec as f64 / 1e6
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let pp = cache_pp::load_mmap(format!("{}.pp", a[0])).unwrap();
    let h = cache_ch::load_mmap(format!("{}.ch", a[0])).unwrap();
    let svc = RoutingService::new(cache_ch::load_mmap(format!("{}.ch", a[0])).unwrap(), pp.coords);
    let n: usize = a[1].parse().unwrap();
    let mut rng = dijeng::graph::Rng(7);
    let mut ends = mmm::Ends::new();
    let nodes: Vec<u32> = (0..n)
        .map(|_| {
            let c = svc.coords[rng.range(svc.coords.len() as u32) as usize];
            let v = h.perm[svc.nearest_node(c.0, c.1) as usize];
            ends.push_at(c.0 as f64, c.1 as f64, [dijeng::search::Seed::at(v)]);
            v
        })
        .collect();
    let reps = (200_000 / (n * n)).clamp(1, 200);
    let time = |name: &str, f: &dyn Fn() -> (Vec<f32>, Vec<f32>)| {
        let (t, c) = (std::time::Instant::now(), cpu());
        let mut r = f();
        for _ in 1..reps {
            r = f();
        }
        println!("{name:8} n={n}: {:.3} ms wall, {:.3} ms cpu", t.elapsed().as_secs_f64() * 1e3 / reps as f64, (cpu() - c) * 1e3 / reps as f64);
        r
    };
    let new = time("rphast", &|| mmm::matrix(&h, &ends, &ends, true));
    let t = mmm::Plan::new(&h, &ends, &ends).memory();
    println!("subgraph {:.1} MB, {:.1} MB/thread", t.0 as f64 / 1e6, t.1 as f64 / 1e6);
}

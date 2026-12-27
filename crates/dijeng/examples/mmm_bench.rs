//! Time the N×N engine on random places: `mmm_bench <map> <n>`
use dijeng::routing::RoutingService;
fn cpu() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_utime.tv_sec as f64 + u.ru_utime.tv_usec as f64 / 1e6
}
fn main() {
    let t0 = std::time::Instant::now();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let svc = RoutingService::open_map(&a[0]).unwrap();
    println!("open: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let n: usize = a[1].parse().unwrap();
    let mut rng = dijeng::graph::Rng(7);
    let places: Vec<_> = (0..n)
        .map(|_| {
            let c = svc.coords[rng.range(svc.coords.len() as u32) as usize];
            svc.snap(c.0 as f64, c.1 as f64).unwrap()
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
        std::hint::black_box(r);
    };
    time("rphast", &|| svc.table(&places, &places).unwrap().compute(true));
}

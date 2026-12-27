//! Batch router for auditing: reads `lat lon lat lon` lines from stdin and
//! prints `duration_s<TAB>distance_m<TAB>lat,lon;lat,lon;…` per line (`-` when
//! there is no route). Pipe the geometry into whatever you trust — OSRM, the
//! raw OSM tags — and compare.
//!
//!     cargo run --release --example route_batch -- data/x.osm.pbf < pairs.txt

use std::io::BufRead;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = std::env::args().nth(1).ok_or("usage: route_batch <cache prefix>")?;
    let pp = dijeng::cache_pp::load_mmap(format!("{base}.pp"))?;
    let ch = dijeng::cache_ch::load_mmap(format!("{base}.ch"))?;
    let svc = dijeng::routing::RoutingService::new(ch, pp.coords);
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let v: Vec<f32> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if v.len() != 4 {
            continue;
        }
        match svc.route(v[0], v[1], v[2], v[3]) {
            Some(r) => {
                let g: Vec<String> =
                    r.geometry.iter().map(|p| format!("{:.7},{:.7}", p.0, p.1)).collect();
                println!("{:.2}\t{:.1}\t{}", r.duration_s, r.distance_m, g.join(";"));
            }
            None => println!("-"),
        }
    }
    Ok(())
}

//! Give a built map another name and make its hierarchy again.
//!
//!   contract_map <map> <new name>
//!   contract_map <file.osm.pbf>          (build it from scratch)
//!   contract_map <new name> = <map>...   (join maps)
//!   contract_map <map> slow <lat,lon>     (half speed for a kilometre around, timed)
//!   contract_map <map> again             (only the hierarchy)

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.get(1).is_some_and(|a| a == "again") {
        println!("{}", dijeng::build::contract(&args[0], 0).unwrap().display());
        return;
    }
    if args.get(1).is_some_and(|a| a == "slow") {
        let (lat, lon) = args[2].split_once(',').unwrap();
        let at: (f64, f64) = (lat.parse().unwrap(), lon.parse().unwrap());
        let svc = dijeng::routing::RoutingService::open_map(&args[0]).unwrap();
        let st = &svc.streets;
        let here = ((at.0 * 1e6) as i32, (at.1 * 1e6) as i32);
        let mut speeds = std::collections::HashMap::new();
        for (s, &(a, b)) in st.ends.iter().enumerate() {
            if dijeng::streets::metres(st.pos[a as usize], here) < 1000.0 {
                for (u, v, t) in [(a, b, st.secs[s].0), (b, a, st.secs[s].1)] {
                    if t.is_finite() {
                        speeds.insert((st.osm_id[u as usize], st.osm_id[v as usize]), st.metres[s] / t * 1.8);
                    }
                }
            }
        }
        let t = std::time::Instant::now();
        let found = dijeng::build::set_speeds(&args[0], &speeds).unwrap();
        println!("{found} stretches slowed: {:.2} s", t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        dijeng::build::contract(&args[0], 0).unwrap();
        println!("contracted: {:.2} s", t.elapsed().as_secs_f64());
        return;
    }
    if args.get(1).is_some_and(|a| a == "=") {
        println!("{:?}", dijeng::build::join(&args[2..], &args[0], true).unwrap());
        return;
    }
    if args.len() == 1 {
        let profile = dijeng::osm_profile::Profile::Car;
        dijeng::build::build_cache(args[0].as_ref(), profile, true, true, false).unwrap();
        return;
    }
    dijeng::build::copy_map(&args[0], &args[1]).unwrap();
    println!("{}", dijeng::build::contract(&args[1], 0).unwrap().display());
}

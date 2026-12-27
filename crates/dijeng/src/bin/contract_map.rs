//! Give a built map another name and make its hierarchy again.
//!
//!   contract_map <map> <new name>
//!   contract_map <file.osm.pbf>          (build it from scratch)

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 {
        let profile = dijeng::osm_profile::Profile::Car;
        dijeng::build::build_cache(args[0].as_ref(), profile, true, true, false).unwrap();
        return;
    }
    dijeng::build::copy_map(&args[0], &args[1]).unwrap();
    println!("{}", dijeng::build::contract(&args[1], 0).unwrap().display());
}

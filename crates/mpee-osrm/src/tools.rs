//! `osrm-extract`, `osrm-contract`, `osrm-routed` and the rest, with the same
//! command lines, so scripts written for OSRM keep working.
//!
//! `osrm-extract map.osm.pbf` writes `map.osrm.*`. Partitioning and
//! customizing are how OSRM's other algorithm (MLD) prepares a map; here one
//! hierarchy serves both, so `osrm-partition` has nothing to do and
//! `osrm-customize` does what `osrm-contract` does.

use crate::live::Live;
use crate::{packed, Engine, Limits, http};
use dijeng::build;
use dijeng::osm_profile::ProfileSpec;
use dijeng::streets::CLASSES;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

type Outcome = Result<(), String>;

pub const NAMES: [&str; 7] =
    ["osrm-extract", "osrm-partition", "osrm-customize", "osrm-contract", "osrm-datastore", "osrm-routed", "osrm-matrix"];

/// `main` for the tool called `name`; returns the exit code.
pub fn main(name: &str) -> i32 {
    run(name, std::env::args().skip(1).collect())
}

pub fn run(name: &str, args: Vec<String>) -> i32 {
    let done = match name {
        "osrm-extract" => extract(args),
        "osrm-partition" => partition(args),
        "osrm-customize" | "osrm-contract" => contract(name, args),
        "osrm-datastore" => datastore(args),
        "osrm-routed" => routed(args),
        "osrm-matrix" => matrix(args),
        _ => Err(format!("unknown tool {name}")),
    };
    match done {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[error] {e}");
            1
        }
    }
}

/// An option: long name, short name (or space), whether it takes a value
/// (`Some(None)`-style optional values don't occur; flags may be given one),
/// and what it is for.
type Opt = (&'static str, char, bool, &'static str);

struct Args {
    given: HashMap<&'static str, Vec<String>>,
    files: Vec<String>,
}

impl Args {
    /// `None` when all there was to do was to print help or the version.
    fn parse(tool: &str, usage: &str, opts: &[Opt], args: Vec<String>) -> Result<Option<Args>, String> {
        let common: [Opt; 3] = [
            ("version", 'v', false, "Show version"),
            ("help", 'h', false, "Show this help message"),
            ("verbosity", 'l', true, "Log verbosity level: NONE, ERROR, WARNING, INFO, DEBUG"),
        ];
        let all: Vec<Opt> = common.iter().chain(opts).copied().collect();
        let mut out = Args { given: HashMap::new(), files: Vec::new() };
        let mut it = args.into_iter().peekable();
        while let Some(a) = it.next() {
            let (opt, inline) = if let Some(long) = a.strip_prefix("--") {
                let (name, value) = match long.split_once('=') {
                    Some((n, v)) => (n, Some(v.to_owned())),
                    None => (long, None),
                };
                (all.iter().find(|o| o.0 == name), value)
            } else if a.len() > 1 && a.starts_with('-') {
                let c = a.chars().nth(1).unwrap();
                let rest = &a[1 + c.len_utf8()..];
                (all.iter().find(|o| o.1 == c), (!rest.is_empty()).then(|| rest.trim_start_matches('=').to_owned()))
            } else {
                out.files.push(a);
                continue;
            };
            let opt = opt.ok_or_else(|| format!("unrecognised option '{a}'"))?;
            let value = match (inline, opt.2) {
                (Some(v), _) => v,
                (None, true) => it.next().ok_or_else(|| format!("option '--{}' needs a value", opt.0))?,
                // `--mmap true` is allowed too.
                (None, false) => {
                    it.next_if(|v| matches!(v.as_str(), "true" | "false" | "on" | "off")).unwrap_or("true".into())
                }
            };
            out.given.entry(opt.0).or_default().push(value);
        }
        if out.has("version") {
            println!("mpee {} ({tool})", env!("CARGO_PKG_VERSION"));
            return Ok(None);
        }
        if out.has("help") {
            println!("{tool} {usage}\n\nOptions:");
            for (long, short, value, text) in all {
                let short = if short == ' ' { "    ".into() } else { format!("-{short}, ") };
                println!("  {short}--{:<28}{text}", format!("{long}{}", if value { " arg" } else { "" }));
            }
            return Ok(None);
        }
        Ok(Some(out))
    }

    fn has(&self, name: &str) -> bool {
        self.last(name).is_some_and(|v| v != "false" && v != "off")
    }
    fn last(&self, name: &str) -> Option<&str> {
        self.given.get(name)?.last().map(String::as_str)
    }
    fn all(&self, name: &str) -> &[String] {
        self.given.get(name).map_or(&[], Vec::as_slice)
    }
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.last(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("the argument ('{v}') for option '--{name}' is invalid")),
        }
    }
    fn quiet(&self) -> bool {
        matches!(self.last("verbosity"), Some("NONE" | "ERROR" | "WARNING"))
    }

    /// The map given, without the endings its files have.
    fn map(&self) -> Result<String, String> {
        let f = self.files.first().ok_or("no input file given")?;
        if Path::new(&format!("{f}.pp")).is_file() {
            return Ok(f.clone());
        }
        for end in [".pp", ".ch", ".streets"] {
            if let Some(f) = f.strip_suffix(end).filter(|f| Path::new(&format!("{f}.pp")).is_file()) {
                return Ok(f.to_owned());
            }
        }
        // `osrm-routed map` for `map.osrm` works in OSRM, too.
        let f = output_name(f);
        if Path::new(&format!("{f}.pp")).is_file() {
            return Ok(f);
        }
        Err(format!("Input file \"{f}\" not found! Run osrm-extract first."))
    }
}

/// `dir/map.osm.pbf` → `dir/map.osrm`.
fn output_name(input: &str) -> String {
    let ends = [".osm.pbf", ".osm.bz2", ".osm.xml", ".osm", ".pbf", ".osrm"];
    let stem = ends.iter().find_map(|e| input.strip_suffix(e)).unwrap_or(input);
    format!("{stem}.osrm")
}

fn threads(a: &Args) -> Result<usize, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let n = a.number("threads", cores)?;
    if n == 0 {
        return Err("Number of threads must be 1 or larger".into());
    }
    // Fails when it has been set before, which is fine.
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    Ok(n)
}

/// OSRM's stock profiles by file name, or one of ours.
fn profile(arg: &str) -> Result<ProfileSpec, String> {
    let name = Path::new(arg).file_name().and_then(|n| n.to_str()).unwrap_or(arg);
    match name.strip_suffix(".lua") {
        Some(stock @ ("car" | "bicycle" | "foot")) => ProfileSpec::from_arg(stock),
        Some(_) => Err(format!(
            "{arg}: Lua profiles aren't run here. car.lua, bicycle.lua and foot.lua stand for the built-in \
             profiles; describe others in a .profile file (see the README)"
        )),
        None => ProfileSpec::from_arg(arg),
    }
}

fn extract(args: Vec<String>) -> Outcome {
    let opts: [Opt; 9] = [
        ("profile", 'p', true, "Routing profile: car.lua, bicycle.lua, foot.lua or a .profile file [profiles/car.lua]"),
        ("output", 'o', true, "Name of the map to write [<input>.osrm]"),
        ("data_version", 'd', true, "Data version; the timestamp of the map is recorded in any case"),
        ("threads", 't', true, "Number of threads to use"),
        ("small-component-size", ' ', true, "Accepted, has no effect"),
        ("with-osm-metadata", ' ', false, "Accepted, has no effect"),
        ("parse-conditional-restrictions", ' ', false, "Accepted, has no effect: put `at = Tu 08:00` in a .profile file"),
        ("location-dependent-data", ' ', true, "Accepted, has no effect: the side of the road is found in the map"),
        ("disable-location-cache", ' ', false, "Accepted, has no effect"),
    ];
    let Some(a) = Args::parse("osrm-extract", "<input.osm.pbf> [options]", &opts, args)? else { return Ok(()) };
    let input = a.files.first().ok_or("no input file given")?;
    if !Path::new(input).is_file() {
        return Err(format!("Input file {input} not found!"));
    }
    threads(&a)?;
    let out = a.last("output").map_or_else(|| output_name(input), output_name);
    let (nodes, edges) =
        build::extract(input.as_ref(), profile(a.last("profile").unwrap_or("car"))?, &out, !a.quiet(), false, None)?;
    if !a.quiet() {
        println!("[info] {out}: {nodes} nodes, {edges} edges");
        println!("[info] To prepare the data for routing, run: ./osrm-contract \"{out}\"");
    }
    Ok(())
}

fn partition(args: Vec<String>) -> Outcome {
    let opts: [Opt; 7] = [
        ("threads", 't', true, "Accepted, has no effect"),
        ("balance", ' ', true, "Accepted, has no effect"),
        ("boundary", ' ', true, "Accepted, has no effect"),
        ("optimizing-cuts", ' ', true, "Accepted, has no effect"),
        ("small-component-size", ' ', true, "Accepted, has no effect"),
        ("max-cell-sizes", ' ', true, "Accepted, has no effect"),
        ("dump-nbg-graph", ' ', false, "Accepted, has no effect"),
    ];
    let Some(a) = Args::parse("osrm-partition", "<input.osrm> [options]", &opts, args)? else { return Ok(()) };
    let map = a.map()?;
    if !a.quiet() {
        println!("[info] {map}: nothing to partition, continue with osrm-customize");
    }
    Ok(())
}

fn contract(tool: &str, args: Vec<String>) -> Outcome {
    let opts: [Opt; 10] = [
        ("threads", 't', true, "Number of threads to use"),
        ("segment-speed-file", ' ', true, "CSV files with from,to,speed: OSM node ids and km/h, 0 = closed"),
        ("turn-penalty-file", ' ', true, "Not supported"),
        ("time-zone-file", ' ', true, "Accepted, has no effect"),
        ("parse-conditionals-from-now", ' ', true, "Accepted, has no effect"),
        ("edge-weight-updates-over-factor", ' ', true, "Accepted, has no effect"),
        ("core", 'k', true, "Accepted, has no effect"),
        ("level-cache", 'o', true, "Accepted, has no effect"),
        ("incremental", ' ', true, "Accepted, has no effect"),
        ("exclude", ' ', true, "Classes requests may leave out, e.g. toll,motorway+toll [toll,motorway,ferry]; none: \"\""),
    ];
    let Some(a) = Args::parse(tool, "<input.osrm> [options]", &opts, args)? else { return Ok(()) };
    if a.last("turn-penalty-file").is_some() {
        return Err("--turn-penalty-file is not supported: turns can be banned (by the map), not priced".into());
    }
    let map = a.map()?;
    threads(&a)?;
    let mut speeds = HashMap::new();
    for f in a.all("segment-speed-file") {
        read_speeds(f, &mut speeds)?;
    }
    let found = build::set_speeds(&map, &speeds)?;
    if !speeds.is_empty() {
        println!("[info] {} speeds given, {found} used", speeds.len());
    }
    // As in OSRM's car profile, unless told otherwise. Each set costs a file
    // about the size of the hierarchy, so only those the map has roads for.
    let sets = exclude_sets(a.last("exclude").unwrap_or("toll,motorway,ferry"))?;
    build::contract(&map, 0)?;
    for flags in sets {
        build::contract(&map, flags)?;
    }
    println!("[info] {map} is ready: osrm-routed \"{map}\"");
    Ok(())
}

/// Not one of OSRM's: a whole table to a file, packed as it is computed.
fn matrix(args: Vec<String>) -> Outcome {
    let opts: [Opt; 2] = [
        ("distance", 'd', false, "Metres instead of seconds"),
        ("threads", 't', true, "Number of threads to use"),
    ];
    let usage = "<input.osrm> <places> <output.mtz> [options]\n\n\
                 All places against all, for `brooom --matrix-mtz` or `matcodec decompress`.\n\
                 <places>: a text file with longitude,latitude on every line";
    let Some(a) = Args::parse("osrm-matrix", usage, &opts, args)? else { return Ok(()) };
    let [_, places, output] = a.files.as_slice() else { return Err(format!("usage: osrm-matrix {usage}")) };
    threads(&a)?;
    let engine = crate::Engine::open(&a.map()?, Limits::none()).map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(places).map_err(|e| format!("{places}: {e}"))?;
    let snaps = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let at = l.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)));
            let (lon, lat) = at.ok_or_else(|| format!("{places}, line {}: expected longitude,latitude", i + 1))?;
            engine.svc.snap(lat, lon).ok_or_else(|| format!("{places}, line {}: no road near", i + 1))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let what = if a.has("distance") { packed::Measure::Distance } else { packed::Measure::Duration };
    let start = std::time::Instant::now();
    let wrong = |e: std::io::Error| format!("{output}: {e}");
    let file = std::io::BufWriter::new(std::fs::File::create(output).map_err(wrong)?);
    let mut file = packed::write(&engine.svc, &snaps, what, file).map_err(wrong)?;
    std::io::Write::flush(&mut file).map_err(wrong)?;
    if !a.quiet() {
        let size = std::fs::metadata(output).map_err(wrong)?.len();
        let n = snaps.len();
        let ratio = (n * n * 4) as f64 / size as f64;
        println!("[info] {n} x {n} in {:.1} s: {size} bytes, {ratio:.1} times smaller", start.elapsed().as_secs_f64());
    }
    Ok(())
}

fn exclude_sets(text: &str) -> Result<Vec<u16>, String> {
    let class = |c: &str| CLASSES.iter().find(|x| x.0 == c).map(|x| x.1).ok_or(format!("unknown class '{c}'"));
    text.split(',').filter(|s| !s.is_empty()).map(|s| s.split('+').map(class).sum()).collect()
}

pub(crate) fn read_speeds(file: &str, out: &mut HashMap<(i64, i64), f32>) -> Outcome {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    for (i, line) in text.lines().enumerate().filter(|l| !l.1.trim().is_empty()) {
        let mut f = line.split(',').map(str::trim);
        let row = (|| Some(((f.next()?.parse().ok()?, f.next()?.parse().ok()?), f.next()?.parse().ok()?)))();
        let ((from, to), kmh): ((i64, i64), f32) =
            row.ok_or_else(|| format!("{file}, line {}: expected from,to,speed", i + 1))?;
        if !(kmh >= 0.0) {
            return Err(format!("{file}, line {}: bad speed", i + 1));
        }
        out.insert((from, to), kmh);
    }
    Ok(())
}

/// Where `osrm-datastore` notes which map is current. The operating system
/// already shares mapped files between processes, so the name is all it takes.
fn dataset(name: &str) -> PathBuf {
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
    std::env::temp_dir().join(format!("mpee-osrm-dataset-{safe}"))
}

/// The map `osrm-datastore` last loaded under a name.
pub fn current_dataset(name: &str) -> Result<String, String> {
    std::fs::read_to_string(dataset(name)).map_err(|_| "no dataset loaded: run osrm-datastore first".into())
}

fn datastore(args: Vec<String>) -> Outcome {
    let opts: [Opt; 7] = [
        ("dataset-name", ' ', true, "Name to load it under"),
        ("list", ' ', false, "Show what is loaded"),
        ("remove-locks", 'r', false, "Accepted, has no effect"),
        ("spring-clean", 's', false, "Forget the dataset"),
        ("max-wait", ' ', true, "Accepted, has no effect"),
        ("only-metric", ' ', false, "Accepted, has no effect"),
        ("disable-feature-dataset", ' ', true, "Accepted, has no effect"),
    ];
    let Some(a) = Args::parse("osrm-datastore", "<input.osrm> [options]", &opts, args)? else { return Ok(()) };
    let note = dataset(a.last("dataset-name").unwrap_or(""));
    if a.has("list") {
        println!("{}", std::fs::read_to_string(&note).unwrap_or("nothing loaded".into()));
        return Ok(());
    }
    if a.has("spring-clean") {
        let _ = std::fs::remove_file(note);
        return Ok(());
    }
    let map = a.map()?;
    // Don't point anyone to a map that doesn't open.
    Engine::open(&map, Limits::default()).map_err(|e| e.to_string())?;
    let full = std::fs::canonicalize(format!("{map}.pp")).map_err(|e| e.to_string())?;
    let new = note.with_extension("new");
    std::fs::write(&new, full.with_extension("").to_string_lossy().as_bytes())
        .and_then(|_| std::fs::rename(&new, &note))
        .map_err(|e| format!("{}: {e}", note.display()))?;
    println!("[info] {map} is now current; running servers switch to it");
    Ok(())
}

fn routed(args: Vec<String>) -> Outcome {
    let opts: [Opt; 27] = [
        ("trial", ' ', false, "Quit after initialization"),
        ("ip", 'i', true, "IP address [0.0.0.0]"),
        ("port", 'p', true, "TCP/IP port [5000]"),
        ("threads", 't', true, "Number of threads to use"),
        ("keepalive-timeout", 'k', true, "Seconds to keep idle connections [5]"),
        ("shared-memory", 's', false, "Serve what osrm-datastore has loaded, and follow it"),
        ("memory_file", ' ', true, "Accepted, has no effect: files are always memory-mapped"),
        ("mmap", 'm', false, "Accepted, has no effect: files are always memory-mapped"),
        ("dataset-name", ' ', true, "Name of the dataset to serve"),
        ("algorithm", 'a', true, "CH or MLD; both are answered by the same hierarchy"),
        ("disable-feature-dataset", ' ', true, "Accepted, has no effect"),
        ("max-viaroute-size", ' ', true, "Max. locations supported in viaroute query [500]"),
        ("max-trip-size", ' ', true, "Max. locations supported in trip query [100]"),
        ("max-table-size", ' ', true, "Max. locations supported in distance table query [100]"),
        ("max-matching-size", ' ', true, "Max. locations supported in map matching query [100]"),
        ("max-nearest-size", ' ', true, "Max. results supported in nearest query [100]"),
        ("max-alternatives", ' ', true, "Max. number of alternatives supported [3]"),
        ("max-matching-radius", ' ', true, "Max. radius size supported in map matching query [-1: unlimited]"),
        ("default-radius", ' ', true, "Default radius size for queries [-1: unlimited]"),
        ("base", 'b', true, "Base path to .osrm file"),
        ("live", ' ', true, "Learn travel times from /live/v1/report, and use them after this many seconds"),
        ("live-speeds", ' ', true, "With --live: a CSV file from,to,speed (OSM node ids, km/h) of speeds now, read again when it changes"),
        ("live-from", ' ', true, "With --live: address or file of a road authority's DATEX II feed, with travel times or closed roads; may be repeated"),
        ("live-login", ' ', true, "File with 'host user password' on every line, for feeds that need it"),
        ("vehicles", ' ', true, "The .osm.pbf the map was made from: lets requests say vehicle=height:4,weight:18,hgv:true, and makes a map for each kind"),
        ("vehicle", ' ', true, "With --vehicles: a kind with a name, lorry=lorry.profile; may be repeated"),
        ("max-vehicles", ' ', true, "With --vehicles: how many kinds to have maps for [8]"),
    ];
    let Some(mut a) = Args::parse("osrm-routed", "<base.osrm> [options]", &opts, args)? else { return Ok(()) };
    if let Some(b) = a.last("base").map(str::to_owned) {
        a.files.push(b);
    }
    if let Some(x) = a.last("algorithm").filter(|x| !matches!(*x, "CH" | "MLD" | "ch" | "mld")) {
        return Err(format!("the argument ('{x}') for option '--algorithm' is invalid"));
    }
    let n = threads(&a)?;
    let d = Limits::default();
    let limits = Limits {
        viaroute: a.number("max-viaroute-size", d.viaroute)?,
        trip: a.number("max-trip-size", d.trip)?,
        table: a.number("max-table-size", d.table)?,
        matching: a.number("max-matching-size", d.matching)?,
        nearest: a.number("max-nearest-size", d.nearest)?,
        alternatives: a.number("max-alternatives", d.alternatives)?,
        matching_radius: a.number("max-matching-radius", d.matching_radius)?,
        default_radius: a.last("default-radius").map_or(Ok(-1.0), |v| {
            if v == "unlimited" { Ok(-1.0) } else { v.parse().map_err(|_| format!("bad --default-radius '{v}'")) }
        })?,
    };
    let note = (a.has("shared-memory") || a.last("dataset-name").is_some())
        .then(|| dataset(a.last("dataset-name").unwrap_or("")));
    let map = match &note {
        Some(_) => current_dataset(a.last("dataset-name").unwrap_or(""))?,
        None => a.map()?,
    };
    let mut engine = Engine::open(&map, limits.clone()).map_err(|e| {
        let hint = if Path::new(&format!("{map}.ch")).is_file() { "" } else { " (run osrm-contract first)" };
        format!("{e}{hint}")
    })?;
    if a.has("trial") {
        println!("[info] trial run, quitting after successful initialization");
        return Ok(());
    }
    if let Some(osm) = a.last("vehicles") {
        if note.is_some() {
            return Err("--vehicles and --shared-memory don't go together".into());
        }
        let most = a.number("max-vehicles", 8)?;
        engine.with_vehicles(&map, osm, a.all("vehicle"), most)?;
    } else if a.last("vehicle").is_some() {
        return Err("--vehicle needs --vehicles, the .osm.pbf to make maps from".into());
    }
    let live: u64 = a.number("live", 0)?;
    if live == 0 && a.last("live-speeds").is_some() {
        return Err("--live-speeds needs --live, how often to look for news".into());
    }
    if live == 0 && a.last("live-from").is_some() {
        return Err("--live-from needs --live, how often to ask".into());
    }
    if live > 0 && note.is_some() {
        return Err("--live and --shared-memory don't go together".into());
    }
    if live > 0 {
        engine.live = Some(Arc::new(Live::with_feeds(&map, a.last("live-speeds"), a.all("live-from").to_vec(), a.last("live-login"))?));
    }
    let address = (a.last("ip").unwrap_or("0.0.0.0"), a.number("port", 5000u16)?);
    let listener = std::net::TcpListener::bind(address).map_err(|e| format!("{}:{}: {e}", address.0, address.1))?;
    println!("[info] Threads: {n}\n[info] IP address: {}\n[info] IP port: {}", address.0, address.1);
    let shared: http::Shared = Arc::new(RwLock::new(Arc::new(engine)));
    if live > 0 {
        let shared = shared.clone();
        std::thread::spawn(move || learn(&shared, Duration::from_secs(live)));
    }
    if let Some(note) = note {
        let shared = shared.clone();
        std::thread::spawn(move || follow(&note, &shared, &limits));
    }
    println!("[info] running and waiting for requests");
    http::serve(listener, shared, n, Duration::from_secs(a.number("keepalive-timeout", 5)?)).map_err(|e| e.to_string())
}

/// Take what vehicles report into use, every so often.
fn learn(shared: &http::Shared, every: Duration) {
    loop {
        std::thread::sleep(every);
        let engine = shared.read().unwrap().clone();
        let Some(live) = engine.live.clone() else { return };
        match live.rebuild(&engine) {
            Ok(None) => {}
            Ok(Some(new)) => *shared.write().unwrap() = Arc::new(Engine { live: Some(live), vehicles: engine.vehicles.clone(), ..new }),
            Err(e) => eprintln!("[error] keeping the travel times in use: {e}"),
        }
    }
}

/// Switch to another map when `osrm-datastore` says so; requests under way
/// finish on the old one.
fn follow(note: &Path, shared: &http::Shared, limits: &Limits) {
    let changed = || std::fs::metadata(note).and_then(|m| m.modified()).ok();
    let mut seen = changed();
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let now = changed();
        if now.is_none() || now == seen {
            continue;
        }
        seen = now;
        let Ok(map) = std::fs::read_to_string(note) else { continue };
        match Engine::open(&map, limits.clone()) {
            Ok(e) => {
                *shared.write().unwrap() = Arc::new(e);
                println!("[info] now serving {map}");
            }
            Err(e) => eprintln!("[error] keeping the old map, {map} does not open: {e}"),
        }
    }
}

//! One-call cache build: an OSM `.pbf` → routable `.pp` + `.ch` caches, run
//! entirely **in-process** (no subprocess, no `cargo run`, no recompilation).
//!
//! Shared by the `mpee` CLI (`mpee build`) and the Python `Router.build`, so
//! neither shells out nor duplicates the pipeline. Cache names APPEND to the
//! full PBF path (matching bench_pp/bench_ch and the `--cache <pbf>`
//! convention): `data/x.osm.pbf` → `data/x.osm.pbf.{csr,pp,ch}`.
//!
//! Two knobs make it friendly to call from a library / an agent:
//!   * `progress` — when false, the engine's stdout progress chatter is
//!     suppressed (default on for an interactive terminal).
//!   * `force`    — when false, an existing `.pp` + `.ch` pair is reused
//!     instead of rebuilt, so repeated calls return instantly.

use crate::buffer::Buffer;
use std::path::{Path, PathBuf};

use crate::osm_profile::{Profile, ProfileSpec};
use crate::streets::{Net, Streets};

/// Bump when the same `.pbf` + profile yields different routes or sidecars, so
/// caches from older versions are rebuilt instead of silently reused.
/// 2: turn restrictions, access rules, realistic car speeds, `.addr`.
/// 3: `.streets` (snap along roads, guidance), ferries.
/// 4: same routes, but roads kept together in memory and a smaller hierarchy.
pub const BUILD_VERSION: &str = "4";

/// Paths written (or reused) and graph size, returned by [`build_cache`].
pub struct BuildResult {
    pub csr_path: PathBuf,
    pub pp_path: PathBuf,
    pub ch_path: PathBuf,
    /// Street-name sidecar for offline geocoding (written on a full build).
    pub names_path: PathBuf,
    /// House-number address sidecar for offline address geocoding.
    pub addr_path: PathBuf,
    pub nodes: usize,
    pub edges: usize,
    /// Wall time of the CH-contraction step, in seconds (0.0 when reused).
    pub build_secs: f64,
    /// True if an existing cache was reused instead of rebuilt.
    pub cached: bool,
}

/// RAII guard that redirects this process's stdout to /dev/null while alive,
/// used to silence the engine's progress `println!`s when `progress=false`.
/// A no-op when `active` is false. Stdout is the whole process's, so of several
/// at once the first turns it off and the last one back on.
struct StdoutSilencer {
    active: bool,
}

/// How many are silent now, and the real stdout meanwhile.
static SILENT: std::sync::Mutex<(usize, Option<i32>)> = std::sync::Mutex::new((0, None));

impl StdoutSilencer {
    fn new(active: bool) -> Self {
        if active {
            let mut silent = SILENT.lock().unwrap_or_else(|e| e.into_inner());
            if silent.0 == 0 {
                silent.1 = Self::redirect();
            }
            silent.0 += 1;
        }
        Self { active }
    }

    fn redirect() -> Option<i32> {
        // Flush Rust's stdout buffer first so nothing already queued leaks.
        use std::io::Write;
        let _ = std::io::stdout().flush();
        unsafe {
            let saved = libc::dup(1);
            let null: &[u8] = if cfg!(windows) { b"NUL\0" } else { b"/dev/null\0" };
            let devnull = libc::open(null.as_ptr() as *const libc::c_char, libc::O_WRONLY);
            let done = saved >= 0 && devnull >= 0;
            if done {
                libc::dup2(devnull, 1);
            }
            if devnull >= 0 {
                libc::close(devnull);
            }
            if !done && saved >= 0 {
                libc::close(saved);
            }
            done.then_some(saved)
        }
    }
}

impl Drop for StdoutSilencer {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut silent = SILENT.lock().unwrap_or_else(|e| e.into_inner());
        silent.0 -= 1;
        if silent.0 > 0 {
            return;
        }
        if let Some(saved) = silent.1.take() {
            use std::io::Write;
            let _ = std::io::stdout().flush();
            unsafe {
                libc::dup2(saved, 1);
                libc::close(saved);
            }
        }
    }
}

/// Build (or reuse) `.csr` + `.pp` + `.ch` next to `pbf` for the given routing
/// profile. Runs entirely in-process.
///
/// * `progress` — print the engine's parse/CH progress to stdout.
/// * `force`    — rebuild even if a cache already exists.
/// * `keep_csr` — keep the intermediate `.csr` (a PBF-parse cache that speeds
///   up future rebuilds). Routing/solve never need it, so it is deleted by
///   default to save disk (e.g. ~540 MB for Norway).
pub fn build_cache(
    pbf: &Path,
    profile: impl Into<ProfileSpec>,
    progress: bool,
    force: bool,
    keep_csr: bool,
) -> Result<BuildResult, String> {
    build_cache_dem(pbf, profile, progress, force, keep_csr, None)
}

/// Make the hierarchy of an already built map again, leaving out some kinds
/// of road (`streets::flag`): what requests that exclude them are answered
/// from. With `exclude = 0`, the ordinary one.
pub fn contract(map: &str, exclude: u16) -> Result<PathBuf, String> {
    let pp = crate::cache_pp::load_mmap(format!("{map}.pp")).map_err(|e| format!("{map}.pp: {e}"))?;
    let streets = crate::streets::Streets::load_mmap(format!("{map}.streets").as_ref(), pp.graph.n)
        .map_err(|e| format!("{map}.streets: {e}"))?;
    let (g, dist) = (&pp.graph, &pp.edge_dist);
    let j = if exclude == 0 && g.edge_w.iter().all(|w| w.is_finite()) {
        crate::junctions::Junctions::new(g, &pp.reverse, dist)
    } else {
        let (mut head, mut to, mut w, mut d) = (vec![0u32], Vec::new(), Vec::new(), Vec::new());
        for u in 0..g.n {
            for k in g.head[u] as usize..g.head[u + 1] as usize {
                let v = g.edge_to[k];
                let off = !g.edge_w[k].is_finite()
                    || exclude != 0
                        && dist[k] != 0.0
                        && streets.between(u as u32, v).is_some_and(|(s, _)| streets.flags(s) & exclude != 0);
                if !off {
                    to.push(v);
                    w.push(g.edge_w[k]);
                    d.push(dist[k]);
                }
            }
            head.push(to.len() as u32);
        }
        let graph = crate::graph::CsrGraph { n: g.n, head: head.into(), edge_to: to.into(), edge_w: w.into() };
        let (rev, _) = crate::bidir::transpose_with_dist(&graph, &d);
        crate::junctions::Junctions::new(&graph, &rev, &d)
    };
    let region = split(&j.kept, &regions(map));
    let mut h = if region.last().is_some_and(|&r| r > 0) {
        // Speeds that have been set once will be set again.
        let kept = PathBuf::from(format!("{map}.kept"));
        let again = exclude == 0 && Path::new(&format!("{map}.pp.orig")).is_file();
        crate::ch::build_in_regions_kept(&j.graph, &j.dist, &region, again.then_some(kept.as_path())).0
    } else {
        crate::ch::build_with_dist(&j.graph, &j.dist)
    };
    h.perm = j.id.iter().map(|&i| if i == u32::MAX { i } else { h.perm[i as usize] }).collect::<Vec<_>>().into();
    let path: PathBuf =
        if exclude == 0 { format!("{map}.ch") } else { crate::streets::excluding_path(map, exclude) }.into();
    let new = path.with_extension("ch.new");
    crate::cache_ch::save(&new, &h)
        .and_then(|_| std::fs::rename(&new, &path))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Another name for a built map, for [`set_speeds`] and [`contract`] to change
/// without touching the first; hierarchies aren't taken along. Files are
/// shared where the file system can.
pub fn copy_map(map: &str, to: &str) -> Result<(), String> {
    for (from, ext) in
        [("pp", "pp.orig"), ("streets", "streets.orig"), ("pp", "pp"), ("streets", "streets"), ("names", "names"), ("addr", "addr"), ("elev", "elev"), ("regions", "regions")]
    {
        let (from, to) = (format!("{map}.{from}"), format!("{to}.{ext}"));
        let _ = std::fs::remove_file(&to);
        if Path::new(&from).is_file() {
            std::fs::hard_link(&from, &to)
                .or_else(|_| std::fs::copy(&from, &to).map(|_| ()))
                .map_err(|e| format!("{to}: {e}"))?;
        }
    }
    Ok(())
}

/// Put measured speeds (km/h, by the OSM ids of two neighbouring nodes; 0 =
/// closed) into an already built map, in place of the profile's. Always
/// relative to the map as extracted, so an empty list restores that. Follow
/// up with [`contract`]. Returns how many stretches of road were found.
pub fn set_speeds(map: &str, speeds: &std::collections::HashMap<(i64, i64), f32>) -> Result<usize, String> {
    let file = |ext: &str| PathBuf::from(format!("{map}.{ext}"));
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    for ext in ["pp", "streets"] {
        let (now, orig) = (file(ext), file(&format!("{ext}.orig")));
        if !orig.is_file() {
            if speeds.is_empty() {
                return Ok(0);
            }
            std::fs::copy(&now, &orig).map_err(|e| err(&now, e))?;
        }
    }
    let pp = crate::cache_pp::load_mmap(file("pp.orig")).map_err(|e| err(&file("pp.orig"), e))?;
    let st = crate::streets::Streets::load_mmap(&file("streets.orig"), pp.graph.n)
        .map_err(|e| err(&file("streets.orig"), e))?;
    let id = |v: u32| st.osm_id[st.base[v as usize] as usize];
    let measured = |u: u32, v: u32, metres: f32| {
        let kmh = *speeds.get(&(id(u), id(v)))?;
        Some(if kmh > 0.0 { metres / (kmh / 3.6) } else { f32::INFINITY })
    };
    let g = &pp.graph;
    let starts: crate::search::IdMap<u64, ()> = speeds.keys().map(|k| (k.0 as u64, ())).collect();
    // Copies of the files, with only the numbers that change written; where
    // the file system can, they share the rest.
    let (new_pp, new_st) = (file("pp.new"), file("streets.new"));
    let patch = |orig: &str, new: &Path, at: Vec<(usize, f32)>| -> std::io::Result<()> {
        let _ = std::fs::remove_file(new);
        std::fs::copy(file(orig), new)?;
        let f = std::fs::OpenOptions::new().read(true).write(true).open(new)?;
        let mut bytes = unsafe { memmap2::MmapMut::map_mut(&f)? };
        for (at, x) in at {
            bytes[at..at + 4].copy_from_slice(&x.to_le_bytes());
        }
        bytes.flush()
    };
    let (forth, back) = crate::cache_pp::weights_at(g.n, g.m());
    let secs_at = crate::streets::secs_at(&file("streets.orig")).map_err(|e| err(&file("streets.orig"), e))?;
    let (mut w, mut secs) = (Vec::new(), Vec::new());
    for u in (0..g.n as u32).filter(|&u| starts.contains_key(&(id(u) as u64))) {
        for k in g.head[u as usize] as usize..g.head[u as usize + 1] as usize {
            let (v, metres, old) = (g.edge_to[k], pp.edge_dist[k], g.edge_w[k]);
            if metres == 0.0 {
                continue;
            }
            if let Some(new) = measured(u, v, metres) {
                // Whatever is spent waiting at the end stays the same.
                let before = st.between(u, v).map_or(old, |(s, f)| st.travel(s, f));
                let new = new + (old - before).max(0.0);
                w.push((forth + 4 * k, new));
                let r = &pp.reverse;
                for i in r.head[v as usize] as usize..r.head[v as usize + 1] as usize {
                    if r.edge_to[i] == u && r.edge_w[i] == old && pp.rev_edge_dist[i] == metres {
                        w.push((back + 4 * i, new));
                    }
                }
            }
        }
        if st.base[u as usize] != u {
            continue;
        }
        for (s, v, forward) in st.at(u) {
            if let Some(new) = measured(u, v, st.metres[s as usize]).filter(|_| st.travel(s, forward).is_finite()) {
                secs.push((secs_at + 8 * s as usize + if forward { 0 } else { 4 }, new));
            }
        }
    }
    let found = secs.len();
    patch("pp.orig", &new_pp, w)
        .and_then(|_| patch("streets.orig", &new_st, secs))
        .and_then(|_| std::fs::rename(&new_pp, file("pp")))
        .and_then(|_| std::fs::rename(&new_st, file("streets")))
        .map_err(|e| err(&file("pp"), e))?;
    Ok(found)
}

/// `build_cache` with an optional DEM directory of SRTM `.hgt` tiles. When
/// given: every node's elevation is sampled into a `.elev` sidecar, and for
/// gravity-sensitive profiles (anything except builtin car/motorcycle) edge
/// travel times get the grade factor from `elevation::grade_time_factor` —
/// hill-aware bicycle/foot routing. NOTE: cache reuse does not know whether
/// an existing cache was DEM-built; pass `force = true` when switching.
pub fn build_cache_dem(
    pbf: &Path,
    profile: impl Into<ProfileSpec>,
    progress: bool,
    force: bool,
    keep_csr: bool,
    dem: Option<&Path>,
) -> Result<BuildResult, String> {
    let profile: ProfileSpec = profile.into();
    let suffix = if matches!(profile, ProfileSpec::Builtin(Profile::Car)) {
        String::new()
    } else {
        format!(".{}", profile.name())
    };
    let base = format!("{}{}", pbf.to_string_lossy(), suffix);
    let csr_path = PathBuf::from(format!("{base}.csr"));
    let pp_path = PathBuf::from(format!("{base}.pp"));
    let ch_path = PathBuf::from(format!("{base}.ch"));
    let names_path = PathBuf::from(format!("{base}.names"));
    let addr_path = PathBuf::from(format!("{base}.addr"));
    let version_path = PathBuf::from(format!("{base}.version"));

    // Reuse an existing cache unless asked to rebuild — repeated library calls
    // (e.g. from an agent) then return instantly instead of re-contracting.
    // A cache from an older version is rebuilt, unless its source is gone.
    let current = std::fs::read_to_string(&version_path)
        .map_or(false, |v| v.trim() == BUILD_VERSION);
    if !force && pp_path.is_file() && ch_path.is_file() && (current || !pbf.is_file()) {
        let nodes = crate::cache_pp::load_mmap(&pp_path)
            .map(|p| p.coords.as_slice().len())
            .unwrap_or(0);
        return Ok(BuildResult {
            csr_path,
            pp_path,
            ch_path,
            names_path,
            addr_path,
            nodes,
            edges: 0,
            build_secs: 0.0,
            cached: true,
        });
    }

    let (nodes, edges) = extract(pbf, profile, &base, progress, keep_csr, dem)?;
    let build_secs = {
        let _silencer = StdoutSilencer::new(!progress);
        let t = std::time::Instant::now();
        contract(&base, 0)?;
        t.elapsed().as_secs_f64()
    };
    if let Err(e) = std::fs::write(&version_path, BUILD_VERSION) {
        eprintln!("[build] failed to write {}: {e}", version_path.display());
    }
    Ok(BuildResult { csr_path, pp_path, ch_path, names_path, addr_path, nodes, edges, build_secs, cached: false })
}

/// Everything but the hierarchy: read the map, work out what may be driven and
/// how fast, and write `<base>.pp`, `.streets` and the other sidecars. Follow
/// up with [`contract`]. Returns the number of nodes and edges.
pub fn extract(
    pbf: &Path,
    profile: impl Into<ProfileSpec>,
    base: &str,
    progress: bool,
    keep_csr: bool,
    dem: Option<&Path>,
) -> Result<(usize, usize), String> {
    use crate::{cache, osm};
    let profile: ProfileSpec = profile.into();
    let file = |ext: &str| PathBuf::from(format!("{base}.{ext}"));
    let csr_path = file("csr");
    clear(base);

    // Suppress the engine's progress chatter when not wanted.
    let _silencer = StdoutSilencer::new(!progress);

    // Parse directly (not via load_with_cache) so we reconstruct street names
    // in the same pass. A fresh build therefore always re-parses rather than
    // reading an existing `.csr`; the `.csr` is only re-written when keep_csr
    // is set, as a parse accelerator for other tools.
    let mut parse = osm::load_osm_routing_par(pbf, profile.clone()).map_err(|e| format!("osm load: {e}"))?;
    if keep_csr {
        if let Err(e) = cache::save(&csr_path, &parse.graph, &parse.coords, &parse.edge_dist) {
            eprintln!("[build] failed to write .csr accelerator: {e}");
        }
    }

    // DEM: per-node elevations (for the .elev sidecar) and, for gravity-
    // sensitive profiles, grade-adjusted edge times. Uses the parser's
    // per-edge road distances, so no re-derivation of geometry.
    let mut elev_old: Option<Vec<f32>> = None;
    if let Some(dem_dir) = dem {
        let dem = crate::elevation::Dem::open(dem_dir);
        let osm::OsmParse { graph, coords, edge_dist, .. } = &mut parse;
        let elev: Vec<f32> = coords
            .iter()
            .map(|&(la, lo)| dem.sample(la as f64, lo as f64).unwrap_or(f32::NAN))
            .collect();
        let covered = elev.iter().filter(|v| v.is_finite()).count();
        if progress {
            println!(
                "[build] DEM: {covered}/{} nodes covered ({:.1}%)",
                elev.len(),
                100.0 * covered as f64 / elev.len().max(1) as f64
            );
        }
        let apply_grade = !matches!(
            profile,
            ProfileSpec::Builtin(Profile::Car) | ProfileSpec::Builtin(Profile::Motorcycle)
        );
        if apply_grade && !edge_dist.is_empty() {
            let mut w: Vec<f32> = graph.edge_w.to_vec();
            for u in 0..graph.n {
                let s = graph.head[u] as usize;
                let e = graph.head[u + 1] as usize;
                for k in s..e {
                    if edge_dist[k] == 0.0 {
                        continue; // sink edge (see `turns`), not a road
                    }
                    let v = graph.edge_to[k] as usize;
                    let delta = elev[v] - elev[u];
                    w[k] *= crate::elevation::grade_time_factor(delta, edge_dist[k]);
                }
            }
            graph.edge_w = w.into();
        }
        elev_old = Some(elev);
    }
    // The .csr is only a PBF-parse accelerator for rebuilds; routing/solve use
    // .pp + .ch. Drop any stale one by default to keep the footprint small.
    if !keep_csr {
        let _ = std::fs::remove_file(&csr_path);
    }
    write_map(parse, base, profile.mode().name(), elev_old, progress)
}

/// Without the progress it prints. What others print meanwhile is lost, too.
pub fn quietly<T>(work: impl FnOnce() -> T) -> T {
    let _silencer = StdoutSilencer::new(true);
    work()
}

/// Remove a built map altogether.
pub fn remove(map: &str) {
    clear(map);
    for ext in ["pp", "streets", "names", "addr", "elev"] {
        let _ = std::fs::remove_file(format!("{map}.{ext}"));
    }
}

/// Remove what was derived from an earlier build of the map.
fn clear(base: &str) {
    for old in ["ch", "version", "pp.orig", "streets.orig", "regions", "kept"] {
        let _ = std::fs::remove_file(format!("{base}.{old}"));
    }
    for set in 1..1u16 << crate::streets::CLASSES.len() {
        let on = |i: &usize| set >> i & 1 == 1;
        let flags = (0..crate::streets::CLASSES.len()).filter(on).map(|i| crate::streets::CLASSES[i].1).sum();
        let _ = std::fs::remove_file(crate::streets::excluding_path(base, flags));
    }
}

/// Make one map, `base`, of several built ones that overlap or meet (see
/// [`crate::join`]). It is used like any other. Returns the number of nodes
/// and edges.
pub fn join(maps: &[String], base: &str, progress: bool) -> Result<(usize, usize), String> {
    if maps.len() < 2 {
        return Err("joining takes at least two maps".into());
    }
    if maps.iter().any(|m| m == base) {
        return Err(format!("{base}: the joined map needs a name of its own"));
    }
    let _silencer = StdoutSilencer::new(!progress);
    for map in maps {
        // A joined map is as fast as its slowest part.
        if std::fs::read_to_string(format!("{map}.version")).is_ok_and(|v| v.trim() != BUILD_VERSION) {
            eprintln!("[join] {map} was built by another version; routes are faster if it is built anew");
        }
    }
    clear(base);
    let size = |ext| maps.iter().filter_map(|m| std::fs::metadata(format!("{m}.{ext}")).ok()).map(|f| f.len()).sum::<u64>();
    let on_disk = crate::big::beside(base, size("pp") + size("streets"));
    let crate::join::Joined { graph, coords, names, streets, first, shared, extra } =
        crate::join::join(maps)?;
    println!("[join] {} maps, {shared} shared places, {} nodes", maps.len(), graph.graph.n);
    if extra > 0 {
        println!("[join] {extra} roads at shared places known to one map only");
    }
    let profile = Streets::load_mmap(format!("{}.streets", maps[0]).as_ref(), nodes_in(&maps[0])?)
        .map_err(|e| format!("{}.streets: {e}", maps[0]))?
        .profile;
    let made = save_map(base, &profile, graph, coords, names, streets, None, progress)?;
    drop(on_disk);
    if let Err(e) = crate::join::addresses(maps, format!("{base}.addr").as_ref()) {
        eprintln!("[join] failed to write address sidecar: {e}");
    }
    let lines: String = first
        .iter()
        .zip(maps)
        .map(|(at, map)| {
            let name = Path::new(map).file_name().unwrap_or_default().to_string_lossy();
            format!("{at}\t{name}\n")
        })
        .collect();
    std::fs::write(format!("{base}.regions"), lines).map_err(|e| format!("{base}.regions: {e}"))?;
    contract(base, 0)?;
    std::fs::write(format!("{base}.version"), BUILD_VERSION).map_err(|e| format!("{base}.version: {e}"))?;
    Ok(made)
}

fn nodes_in(map: &str) -> Result<usize, String> {
    crate::cache_pp::load_mmap(format!("{map}.pp")).map(|p| p.graph.n).map_err(|e| format!("{map}.pp: {e}"))
}

/// Junctions in a region of the hierarchy, about. Smaller ones are quicker to
/// do again when speeds change, but leave more to the top.
const REGION: usize = 200_000;

/// The region of every junction: the parts of the map, cut into pieces that
/// lie together. `kept` are the junctions' nodes, in order.
fn split(kept: &[u32], first: &[u32]) -> Vec<u32> {
    let mut region = Vec::with_capacity(kept.len());
    let mut next = 0;
    for part in kept.chunk_by(|a, b| first.partition_point(|f| f <= a) == first.partition_point(|f| f <= b)) {
        let pieces = part.len().div_ceil(REGION);
        region.extend((0..part.len()).map(|i| next + (i * pieces / part.len()) as u32));
        next += pieces as u32;
    }
    region
}

/// The first node of every part of a joined map; empty for others.
fn regions(map: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(format!("{map}.regions")).unwrap_or_default();
    text.lines().filter_map(|l| l.split('\t').next()?.parse().ok()).collect()
}

pub(crate) fn write_map(
    parse: crate::osm::OsmParse,
    base: &str,
    profile: &str,
    elev_old: Option<Vec<f32>>,
    progress: bool,
) -> Result<(usize, usize), String> {
    use crate::{names, osm, preprocess::relabel};
    let osm::OsmParse { graph, coords, edge_dist, node_name, name_pool, street_nodes, addresses, streets } = parse;

    // delta = average edge weight / average degree (matches bench_pp / iOS).
    let avg_w = if graph.edge_w.is_empty() {
        1.0
    } else {
        let stride = (graph.edge_w.len() / 4096).max(1);
        let (mut s, mut c, mut i) = (0.0f64, 0u64, 0usize);
        while i < graph.edge_w.len() {
            s += graph.edge_w[i] as f64;
            c += 1;
            i += stride;
        }
        (s / c.max(1) as f64) as f32
    };
    let avg_deg = graph.m() as f32 / graph.n.max(1) as f32;
    let delta = (avg_w / avg_deg).max(1e-4);

    let new_id = {
        let (rev, _) = crate::bidir::transpose_with_dist(&graph, edge_dist.as_slice());
        crate::junctions::order(&graph, &rev, edge_dist.as_slice(), &coords)
    };
    let pre = relabel(&graph, Some(delta), edge_dist.as_slice(), new_id);
    drop((graph, edge_dist));
    let n = pre.graph.n;
    let mut new_coords = vec![(0.0f32, 0.0f32); n];
    // Street names follow the same node permutation as coords, so the sidecar
    // stays aligned with the `.pp` coords (and hence the snap grid).
    let mut new_name_id = vec![names::NO_NAME; n];
    for old in 0..n {
        new_coords[pre.new_id[old] as usize] = coords[old];
        new_name_id[pre.new_id[old] as usize] = node_name[old];
    }
    drop((coords, node_name));
    let elev = elev_old.map(|old| {
        let mut new = vec![f32::NAN; n];
        old.iter().zip(&pre.new_id[..]).for_each(|(&e, &v)| new[v as usize] = e);
        new
    });
    let names = Names { of_node: new_name_id.into(), pool: name_pool, nodes: street_nodes };
    let made = save_map(base, profile, pre, new_coords.into(), names, streets, elev, progress)?;
    // House numbers have coordinates and a grid of their own, so the order of
    // the nodes doesn't matter. Deletable like .names.
    let path = PathBuf::from(format!("{base}.addr"));
    match crate::addresses::save(&path, &addresses) {
        Ok(n) if progress => println!("[build] address sidecar: {n} points → {}", path.display()),
        Ok(_) => {}
        Err(e) => eprintln!("[build] failed to write address sidecar: {e}"),
    }
    Ok(made)
}

pub(crate) struct Names {
    /// By new node id.
    pub of_node: Buffer<u32>,
    pub pool: Vec<String>,
    /// The nodes of every street, by old id.
    pub nodes: Vec<Vec<u32>>,
}

/// Write all files of a map but the hierarchy and the addresses. What is by node is in the new
/// order already, except in `streets` and `names.nodes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_map(
    base: &str,
    profile: &str,
    pre: crate::preprocess::Preprocessed,
    coords: Buffer<(f32, f32)>,
    names: Names,
    streets: crate::streets::Parsed,
    elev: Option<Vec<f32>>,
    progress: bool,
) -> Result<(usize, usize), String> {
    use crate::{cache_pp, names};
    let file = |ext: &str| PathBuf::from(format!("{base}.{ext}"));
    let (pp_path, names_path) = (file("pp"), file("names"));
    let Names { of_node, pool: name_pool, nodes: street_nodes } = names;
    let (reverse, rev_edge_dist) =
        crate::bidir::transpose_with_dist(&pre.graph, pre.edge_dist.as_slice());

    // Per-street node lists for intersection search → a CSR keyed by street id.
    // Remap each node to the new order, sort + dedup so two streets' lists can
    // be merge-intersected at query time. Built in the same pass; no re-parse.
    let k = name_pool.len();
    let mut street_offsets = vec![0u32; k + 1];
    let mut street_node_flat: Vec<u32> = Vec::new();
    for (sid, nodes) in street_nodes.iter().enumerate() {
        street_offsets[sid] = street_node_flat.len() as u32;
        let mut remapped: Vec<u32> = nodes.iter().map(|&old| pre.new_id[old as usize]).collect();
        remapped.sort_unstable();
        remapped.dedup();
        street_node_flat.extend_from_slice(&remapped);
    }
    street_offsets[k] = street_node_flat.len() as u32;
    drop(street_nodes);

    cache_pp::save(
        pp_path.as_path(),
        &pre.graph,
        &reverse,
        &pre.light_count,
        &pre.new_id,
        &coords,
        pre.delta_used,
        &pre.edge_dist,
        &rev_edge_dist,
    )
    .map_err(|e| format!("pp save: {e}"))?;
    drop((rev_edge_dist, coords, pre.light_count, reverse, pre.graph, pre.edge_dist));
    // From here on it is read from the file, which can leave memory again.
    let cache_pp::PpFull { graph, reverse, edge_dist, .. } =
        cache_pp::load_mmap(&pp_path).map_err(|e| format!("{}: {e}", pp_path.display()))?;
    let net = Net { graph, reverse, dist: edge_dist };

    let mut streets = streets.finish(&pre.new_id, &net);
    streets.profile = profile.to_owned();
    streets.save(&file("streets")).map_err(|e| format!("streets save: {e}"))?;

    // Street-name + intersection sidecar for offline geocoding (deletable when
    // only routing is needed — it never affects route/solve).
    if let Err(e) = names::save(&names_path, &of_node, &name_pool, &street_offsets, &street_node_flat) {
        eprintln!("[build] failed to write names sidecar: {e}");
    }

    // Elevation sidecar, permuted to the same node order as coords/.pp.
    if let Some(elev) = &elev {
        let elev_path = file("elev");
        if let Err(e) = crate::elevation::save_elev(&elev_path, elev) {
            eprintln!("[build] failed to write elevation sidecar: {e}");
        } else if progress {
            println!("[build] elevation sidecar: {}", elev_path.display());
        }
    }

    Ok((net.graph.n, net.graph.m()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::StdoutSilencer;

    #[test]
    fn stdout_comes_back_after_overlapping_silences() {
        let same = || unsafe {
            let mut s: libc::stat = std::mem::zeroed();
            libc::fstat(1, &mut s);
            (s.st_dev, s.st_ino, s.st_rdev)
        };
        let before = same();
        let a = StdoutSilencer::new(true);
        let b = StdoutSilencer::new(true);
        drop(a);
        drop(b);
        assert_eq!(same(), before);
    }
}

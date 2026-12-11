//! Load an OSM .pbf file and build a routing graph (CSR) with haversine weights.
//!
//! Strategy: one-pass parsing. PBF stores nodes first, then ways. We collect
//! ALL node coordinates in a large HashMap, then materialize drivable ways
//! directly into edges. That saves a whole extra pass over the file compared
//! to the two-pass strategy (filter ways → figure out which nodes we need →
//! second pass to fetch coordinates).

use crate::addresses::AddrRec;
use crate::cache;
use crate::graph::CsrGraph;
use crate::edge_info::{EdgeInfo, FerryWay};
use crate::osm_profile::{kmh_to_mps, parse_maxspeed, Dir, ProfileSpec, WayClass, WayTags};
use osmpbf::{BlobDecode, BlobReader, Element, ElementReader};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// Address tags collected from one OSM element (`addr:*`).
#[derive(Clone, Default)]
struct NodeAddr {
    housenumber: Option<Box<str>>,
    street: Option<Box<str>>,
    city: Option<Box<str>>,
    postcode: Option<Box<str>>,
    /// `addr:interpolation` value when present (ways only).
    interpolation: Option<Box<str>>,
}

impl NodeAddr {
    fn read(k: &str, v: &str, a: &mut NodeAddr) {
        match k {
            "addr:housenumber" => a.housenumber = Some(v.into()),
            "addr:street" => a.street = Some(v.into()),
            "addr:city" => a.city = Some(v.into()),
            "addr:postcode" => a.postcode = Some(v.into()),
            "addr:interpolation" => a.interpolation = Some(v.into()),
            _ => {}
        }
    }
    fn has_any(&self) -> bool {
        self.housenumber.is_some()
            || self.street.is_some()
            || self.city.is_some()
            || self.postcode.is_some()
    }
}

/// Parse accumulator for one PBF block / the whole sequential pass.
#[derive(Default)]
struct ParseAcc {
    ways: Vec<WayRec>,
    ferries: Vec<FerryRec>,
    nodes: Vec<(i64, f32, f32)>,
    /// Nodes carrying `addr:*` (id + tags); coords resolved later from the map.
    addr_nodes: Vec<(i64, NodeAddr)>,
    /// Building/area ways with `addr:housenumber`+`addr:street` (centroid later).
    way_addrs: Vec<(Vec<i64>, NodeAddr)>,
    /// `addr:interpolation` ways (refs + rule); endpoints looked up in addr_nodes.
    interp_ways: Vec<(Vec<i64>, Box<str>)>,
}

impl ParseAcc {
    fn merge(&mut self, mut o: ParseAcc) {
        self.ways.append(&mut o.ways);
        self.ferries.append(&mut o.ferries);
        self.nodes.append(&mut o.nodes);
        self.addr_nodes.append(&mut o.addr_nodes);
        self.way_addrs.append(&mut o.way_addrs);
        self.interp_ways.append(&mut o.interp_ways);
    }
}

/// OSM packs several house numbers on one feature with `;` (e.g. "4081;4083"
/// for a building covering both). Render that as a clean range "4081–4083"
/// (first–last) instead of the raw semicolon list; a single number is returned
/// trimmed and unchanged.
fn clean_housenumber(s: &str) -> String {
    let t = s.trim();
    if !t.contains(';') {
        return t.to_string();
    }
    let parts: Vec<&str> = t.split(';').map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
    match (parts.first(), parts.last()) {
        (Some(&a), Some(&b)) if a != b => format!("{a}\u{2013}{b}"),
        (Some(&a), _) => a.to_string(),
        _ => t.to_string(),
    }
}

#[inline]
fn leading_int(s: &str) -> Option<i64> {
    let d: String = s.trim().chars().take_while(|c| c.is_ascii_digit()).collect();
    d.parse().ok()
}

/// Resolve collected `addr:*` data into address points. Standalone nodes use
/// their own coord; building ways use a centroid of their refs; interpolation
/// ways synthesize intermediate numbers between consecutive numbered endpoints.
fn resolve_addresses(
    addr_nodes: Vec<(i64, NodeAddr)>,
    way_addrs: Vec<(Vec<i64>, NodeAddr)>,
    interp_ways: Vec<(Vec<i64>, Box<str>)>,
    node_coords: &HashMap<i64, (f32, f32)>,
) -> Vec<AddrRec> {
    let mk = |lat: f32, lon: f32, hn: &str, st: &str, a: &NodeAddr| AddrRec {
        lat,
        lon,
        housenumber: clean_housenumber(hn),
        street: st.to_string(),
        city: a.city.as_deref().map(|s| s.to_string()),
        postcode: a.postcode.as_deref().map(|s| s.to_string()),
    };
    let node_addr: HashMap<i64, &NodeAddr> = addr_nodes.iter().map(|(id, a)| (*id, a)).collect();
    let mut out: Vec<AddrRec> = Vec::new();

    // Standalone address nodes.
    for (id, a) in &addr_nodes {
        if let (Some(hn), Some(st)) = (&a.housenumber, &a.street) {
            if let Some(&(lat, lon)) = node_coords.get(id) {
                out.push(mk(lat, lon, hn, st, a));
            }
        }
    }

    // Building/area ways → centroid of resolved refs.
    for (refs, a) in &way_addrs {
        if let (Some(hn), Some(st)) = (&a.housenumber, &a.street) {
            let (mut sx, mut sy, mut k) = (0f64, 0f64, 0u32);
            let mut last: Option<i64> = None;
            for r in refs {
                if last == Some(*r) {
                    continue; // skip the repeated closing ref
                }
                last = Some(*r);
                if let Some(&(lat, lon)) = node_coords.get(r) {
                    sx += lat as f64;
                    sy += lon as f64;
                    k += 1;
                }
            }
            if k > 0 {
                out.push(mk((sx / k as f64) as f32, (sy / k as f64) as f32, hn, st, a));
            }
        }
    }

    // Interpolation ways → synthesize numbers between numbered endpoints.
    for (refs, rule_s) in &interp_ways {
        let rule = rule_s.trim().to_lowercase();
        let step_num: Option<i64> = rule.parse().ok();
        // numbered endpoints in way order, with coord + addr
        let pts: Vec<(i64, (f32, f32), &NodeAddr)> = refs
            .iter()
            .filter_map(|r| {
                let a = *node_addr.get(r)?;
                let n = leading_int(a.housenumber.as_deref()?)?;
                let c = *node_coords.get(r)?;
                Some((n, c, a))
            })
            .collect();
        for w in pts.windows(2) {
            let (n0, c0, a0) = w[0];
            let (n1, c1, _a1) = w[1];
            if n1 <= n0 || n1 - n0 > 2000 {
                continue; // malformed / decreasing / absurd range
            }
            let st = match a0.street.as_deref() {
                Some(s) => s,
                None => continue,
            };
            let step = match (rule.as_str(), step_num) {
                ("all", _) => 1,
                ("even", _) | ("odd", _) => 2,
                (_, Some(s)) if s > 0 => s,
                _ => 1,
            };
            let mut k = n0;
            while k <= n1 {
                let parity_ok = match rule.as_str() {
                    "even" => k % 2 == 0,
                    "odd" => k % 2 != 0,
                    _ => true,
                };
                if parity_ok {
                    let t = (k - n0) as f32 / (n1 - n0) as f32;
                    let lat = c0.0 + (c1.0 - c0.0) * t;
                    let lon = c0.1 + (c1.1 - c0.1) * t;
                    out.push(mk(lat, lon, &k.to_string(), st, a0));
                }
                k += step;
            }
        }
    }

    out
}

/// Load (or parse and cache) an OSM-derived CSR graph for the given profile.
/// Returns `(graph, coords, edge_dist)` where `graph.edge_w` is duration in
/// seconds and `edge_dist[k]` is the geometric distance in metres of the same
/// edge (haversine between endpoints).
pub fn load_with_cache<P: AsRef<Path>>(
    pbf_path: P,
    cache_path: P,
    profile: impl Into<ProfileSpec>,
) -> std::io::Result<(
    CsrGraph,
    crate::buffer::Buffer<(f32, f32)>,
    crate::buffer::Buffer<f32>,
)> {
    let profile: ProfileSpec = profile.into();
    let pbf = pbf_path.as_ref();
    let cache_p = cache_path.as_ref();

    let pbf_meta = std::fs::metadata(pbf)?;
    let cache_meta = std::fs::metadata(cache_p);

    let cache_valid = match cache_meta {
        Ok(m) => match (m.modified(), pbf_meta.modified()) {
            (Ok(c), Ok(p)) => c >= p,
            _ => false,
        },
        Err(_) => false,
    };

    if cache_valid {
        let t = std::time::Instant::now();
        match cache::load_mmap(cache_p) {
            Ok((g, c, ed)) => {
                println!(
                    "[osm/{prof}] mmap cache: opened {} nodes + {} edges in {:.2} ms (instant start)",
                    g.n,
                    g.m(),
                    t.elapsed().as_secs_f64() * 1000.0,
                    prof = profile.name(),
                );
                return Ok((g, c, ed));
            }
            Err(e) => {
                println!("[osm/{}] cache corrupt ({e}) — reparsing", profile.name());
            }
        }
    }

    // The .csr cache stores routing data only; street names are reconstructed
    // by `build::build_cache`, which calls `load_osm_routing_par` directly.
    let parse = load_osm_routing_par(pbf, profile.clone())?;
    let (g, coords, edge_dist) = (parse.graph, parse.coords, parse.edge_dist);
    let t = std::time::Instant::now();
    if let Err(e) = cache::save(cache_p, &g, &coords, &edge_dist) {
        eprintln!("[osm/{}] failed to save cache: {e}", profile.name());
    } else {
        println!(
            "[osm/{}] cache written ({:.0} ms): {}",
            profile.name(),
            t.elapsed().as_secs_f64() * 1000.0,
            cache_p.display()
        );
    }
    Ok((
        g,
        crate::buffer::Buffer::from(coords),
        crate::buffer::Buffer::from(edge_dist),
    ))
}

/// Parallel parse via BlobReader + rayon: each blob (~8000 elements) is
/// decoded on its own thread and produces a local (ways, nodes) accumulator.
/// Reduce merges them. Afterwards CSR is built (sequentially — it doesn't dominate).
pub fn load_osm_routing_par<P: AsRef<Path>>(
    path: P,
    profile: impl Into<ProfileSpec>,
) -> std::io::Result<OsmParse> {
    let profile: ProfileSpec = profile.into();
    let profile = &profile;
    let path = path.as_ref();
    println!("[osm] opening {} (parallel)", path.display());

    let blob_reader = BlobReader::from_path(path).map_err(io_err)?;
    let t = std::time::Instant::now();

    let acc = blob_reader
        .par_bridge()
        .filter_map(|res| res.ok())
        .filter_map(|blob| match blob.decode() {
            Ok(BlobDecode::OsmData(block)) => Some(block),
            _ => None,
        })
        .map(|block| -> ParseAcc {
            // Reasonable pre-allocation — a typical PrimitiveBlock has 8000 elements.
            let mut acc = ParseAcc {
                ways: Vec::with_capacity(64),
                nodes: Vec::with_capacity(8000),
                ..Default::default()
            };
            for elem in block.elements() {
                match elem {
                    Element::Node(n) => {
                        acc.nodes.push((n.id(), n.lat() as f32, n.lon() as f32));
                        let mut a = NodeAddr::default();
                        for (k, v) in n.tags() {
                            NodeAddr::read(k, v, &mut a);
                        }
                        if a.has_any() {
                            acc.addr_nodes.push((n.id(), a));
                        }
                    }
                    Element::DenseNode(n) => {
                        acc.nodes.push((n.id(), n.lat() as f32, n.lon() as f32));
                        let mut a = NodeAddr::default();
                        for (k, v) in n.tags() {
                            NodeAddr::read(k, v, &mut a);
                        }
                        if a.has_any() {
                            acc.addr_nodes.push((n.id(), a));
                        }
                    }
                    Element::Way(w) => read_way(&w, profile, &mut acc),
                    Element::Relation(_) => {}
                }
            }
            acc
        })
        .reduce(ParseAcc::default, |mut a, b| {
            a.merge(b);
            a
        });

    let ParseAcc { mut ways, mut ferries, nodes, addr_nodes, way_addrs, interp_ways } = acc;
    // Blokkene flettes i vilkårlig rekkefølge; sorter på way-id så nodenummer
    // og dermed kartet blir likt fra bygg til bygg (og likt den sekvensielle parseren).
    ways.sort_by_key(|w| w.id);
    ferries.sort_by_key(|f| f.id);
    println!(
        "[osm] parallel parse: {:.2} s — {} nodes, {} drivable ways, {} ferries, {} addr-nodes",
        t.elapsed().as_secs_f64(),
        nodes.len(),
        ways.len(),
        ferries.len(),
        addr_nodes.len(),
    );

    // Build HashMap for coordinate lookup.
    let t2 = std::time::Instant::now();
    let mut node_coords: HashMap<i64, (f32, f32)> = HashMap::with_capacity(nodes.len());
    for (id, lat, lon) in nodes {
        node_coords.insert(id, (lat, lon));
    }
    println!(
        "[osm] node-hashmap: {:.2} s ({} nodes)",
        t2.elapsed().as_secs_f64(),
        node_coords.len()
    );

    let addresses = resolve_addresses(addr_nodes, way_addrs, interp_ways, &node_coords);
    println!("[osm] addresses: {} points (nodes + way centroids + interpolation)", addresses.len());
    finalize_csr(ways, ferries, node_coords, addresses, profile)
}

/// Single-pass parse: collect all node coordinates + drivable ways.
pub fn load_osm_routing<P: AsRef<Path>>(
    path: P,
    profile: impl Into<ProfileSpec>,
) -> std::io::Result<OsmParse> {
    let profile: ProfileSpec = profile.into();
    let profile = &profile;
    let path = path.as_ref();
    println!("[osm] opening {}", path.display());

    // We collect ALL nodes in one large HashMap. That's greedy memory use —
    // for London ~5-10M nodes × 16 bytes ≈ 80-160 MB — but it lets us
    // read the file in a single pass.
    let mut node_coords: HashMap<i64, (f32, f32)> = HashMap::with_capacity(8_000_000);
    let mut acc = ParseAcc { ways: Vec::with_capacity(300_000), ..Default::default() };
    let mut total_nodes = 0usize;
    let mut total_ways = 0usize;

    let reader = ElementReader::from_path(path).map_err(io_err)?;
    let t = std::time::Instant::now();
    reader
        .for_each(|elem| match elem {
            Element::Node(n) => {
                total_nodes += 1;
                node_coords.insert(n.id(), (n.lat() as f32, n.lon() as f32));
                let mut a = NodeAddr::default();
                for (k, v) in n.tags() {
                    NodeAddr::read(k, v, &mut a);
                }
                if a.has_any() {
                    acc.addr_nodes.push((n.id(), a));
                }
            }
            Element::DenseNode(n) => {
                total_nodes += 1;
                node_coords.insert(n.id(), (n.lat() as f32, n.lon() as f32));
                let mut a = NodeAddr::default();
                for (k, v) in n.tags() {
                    NodeAddr::read(k, v, &mut a);
                }
                if a.has_any() {
                    acc.addr_nodes.push((n.id(), a));
                }
            }
            Element::Way(w) => {
                total_ways += 1;
                read_way(&w, profile, &mut acc);
            }
            Element::Relation(_) => {}
        })
        .map_err(io_err)?;
    let ParseAcc { mut ways, mut ferries, addr_nodes, way_addrs, interp_ways, .. } = acc;
    ways.sort_by_key(|w| w.id);
    ferries.sort_by_key(|f| f.id);
    println!(
        "[osm] single-pass parse: {:.2} s — {} nodes stored, {} ways total, {} drivable, {} ferries, {} addr-nodes",
        t.elapsed().as_secs_f64(),
        total_nodes,
        total_ways,
        ways.len(),
        ferries.len(),
        addr_nodes.len(),
    );

    let addresses = resolve_addresses(addr_nodes, way_addrs, interp_ways, &node_coords);
    println!("[osm] addresses: {} points (nodes + way centroids + interpolation)", addresses.len());
    finalize_csr(ways, ferries, node_coords, addresses, profile)
}

/// Everything one OSM parse produces: the routing graph + per-edge distances,
/// the street-name data for the `.names` sidecar, and the resolved address
/// points for the `.addr` sidecar (independent of the graph).
pub struct OsmParse {
    pub graph: CsrGraph,
    pub coords: Vec<(f32, f32)>,
    pub edge_dist: Vec<f32>,
    pub node_name: Vec<u32>,
    pub name_pool: Vec<String>,
    pub street_nodes: Vec<Vec<u32>>,
    pub addresses: Vec<AddrRec>,
    /// Ferjer, kanter med adgangsfaktor og noder uten snapping, i samme
    /// nodenummerering som `coords`. Tom for profiler uten ferje/adgang.
    pub edge_info: EdgeInfo,
}

/// Største avstand fra en ferjeende uten vei til nærmeste bilnode.
const CONNECTOR_MAX_M: f32 = 300.0;
/// Fart på koblingskanten fra ferjeenden til veien (km/t).
const CONNECTOR_KMH: f32 = 10.0;

fn finalize_csr(
    ways: Vec<WayRec>,
    ferries: Vec<FerryRec>,
    node_coords: HashMap<i64, (f32, f32)>,
    addresses: Vec<AddrRec>,
    profile: &ProfileSpec,
) -> std::io::Result<OsmParse> {
    use crate::names::NO_NAME;
    let t = std::time::Instant::now();
    let mut id_map: HashMap<i64, u32> = HashMap::with_capacity(1_500_000);
    let mut coords: Vec<(f32, f32)> = Vec::with_capacity(1_500_000);
    // Per-node street name: `node_name[csr_id]` indexes into `name_pool`, or
    // `NO_NAME`. Grown in lockstep with `coords`. The pool dedups the distinct
    // street names (a city has only a few thousand). First named way to touch
    // a node wins (matters only at intersections).
    let mut node_name: Vec<u32> = Vec::with_capacity(1_500_000);
    let mut name_pool: Vec<String> = Vec::new();
    let mut name_map: HashMap<String, u32> = HashMap::new();
    // `street_nodes[street_id]` = the road nodes that street touches (CSR ids,
    // with duplicates — deduped at write time). Used for intersection search:
    // the node where two streets meet is in both their node sets.
    let mut street_nodes: Vec<Vec<u32>> = Vec::new();
    // (u, v, duration_s, distance_m). The graph's `edge_w` will be duration;
    // the parallel `edge_dist` array is the metres returned alongside.
    let mut edges: Vec<(u32, u32, f32, f32)> = Vec::with_capacity(2 * ways.len() * 4);
    let mut dropped = 0usize;
    let mut restrict: Vec<(u32, u32, f32)> = Vec::new();
    for WayRec { refs, oneway, speed_mps, name: wname, factor, .. } in &ways {
        let factor = *factor;
        // Intern this way's street name once.
        let wname_id: u32 = match wname {
            Some(s) => {
                let key: &str = s;
                match name_map.get(key) {
                    Some(&id) => id,
                    None => {
                        let id = name_pool.len() as u32;
                        name_pool.push(key.to_string());
                        name_map.insert(key.to_string(), id);
                        street_nodes.push(Vec::new());
                        id
                    }
                }
            }
            None => NO_NAME,
        };
        for win in refs.windows(2) {
            let a_idx = match id_map.get(&win[0]) {
                Some(&i) => i,
                None => match node_coords.get(&win[0]) {
                    Some(&xy) => {
                        let i = coords.len() as u32;
                        coords.push(xy);
                        node_name.push(NO_NAME);
                        id_map.insert(win[0], i);
                        i
                    }
                    None => {
                        dropped += 1;
                        continue;
                    }
                },
            };
            let b_idx = match id_map.get(&win[1]) {
                Some(&i) => i,
                None => match node_coords.get(&win[1]) {
                    Some(&xy) => {
                        let i = coords.len() as u32;
                        coords.push(xy);
                        node_name.push(NO_NAME);
                        id_map.insert(win[1], i);
                        i
                    }
                    None => {
                        dropped += 1;
                        continue;
                    }
                },
            };
            // Stamp the street name on both endpoints (first named way wins),
            // and record both as members of this street (for intersections).
            if wname_id != NO_NAME {
                if node_name[a_idx as usize] == NO_NAME {
                    node_name[a_idx as usize] = wname_id;
                }
                if node_name[b_idx as usize] == NO_NAME {
                    node_name[b_idx as usize] = wname_id;
                }
                let members = &mut street_nodes[wname_id as usize];
                members.push(a_idx);
                members.push(b_idx);
            }
            if a_idx == b_idx {
                continue;
            }
            let (a_lat, a_lon) = coords[a_idx as usize];
            let (b_lat, b_lon) = coords[b_idx as usize];
            let dist_m = haversine_m(a_lat, a_lon, b_lat, b_lon).max(1e-3);
            // Adgangsfaktoren (≥ 1) gjør veien dyrere i rutevalget; sann tid
            // finnes igjen som vekt / faktor via `.restrict`.
            let dur_s = (dist_m / *speed_mps).max(1e-4) * factor;
            let pairs: &[(u32, u32)] = match oneway {
                Dir::Both => &[(a_idx, b_idx), (b_idx, a_idx)],
                Dir::Forward => &[(a_idx, b_idx)],
                Dir::Backward => &[(b_idx, a_idx)],
            };
            for &(u, v) in pairs {
                edges.push((u, v, dur_s, dist_m));
                if factor != 1.0 {
                    restrict.push((u, v, factor));
                }
            }
        }
    }

    // Ferjer etter veiene: alle noder som finnes nå, er veinoder.
    let road_n = coords.len() as u32;
    let (ferry_kmh, ferry_wait) = profile.ferry_params();
    let mut ferry_out: Vec<FerryWay> = Vec::with_capacity(ferries.len());
    for f in &ferries {
        let mut nodes: Vec<u32> = Vec::with_capacity(f.refs.len());
        let mut complete = true;
        for r in &f.refs {
            let idx = match id_map.get(r) {
                Some(&i) => i,
                None => match node_coords.get(r) {
                    Some(&xy) => {
                        let i = coords.len() as u32;
                        coords.push(xy);
                        node_name.push(NO_NAME); // ferjenavn holdes utenfor gatenavnene
                        id_map.insert(*r, i);
                        i
                    }
                    None => {
                        complete = false;
                        break;
                    }
                },
            };
            if nodes.last() != Some(&idx) {
                nodes.push(idx);
            }
        }
        if !complete || nodes.len() < 2 {
            dropped += 1;
            continue;
        }
        if f.dir == Dir::Backward {
            nodes.reverse();
        }
        let seg_m: Vec<f32> = nodes
            .windows(2)
            .map(|w| {
                let (a, b) = (coords[w[0] as usize], coords[w[1] as usize]);
                haversine_m(a.0, a.1, b.0, b.1).max(1e-3)
            })
            .collect();
        let length_m: f32 = seg_m.iter().sum();
        // `duration` som gir under MIN_FERRY_KMH, er en bit av en delt ferje som har
        // fått hele overfartens tid (f.eks. Bognes–Lødingen, Småge–Ona). Da brukes farten.
        let by_speed = length_m / kmh_to_mps(ferry_kmh);
        let crossing_s = f
            .duration_s
            .filter(|&d| length_m / d >= kmh_to_mps(MIN_FERRY_KMH))
            .unwrap_or(by_speed)
            .max(1.0);
        // Overfartstiden fordeles etter lengde.
        let seg_s: Vec<f32> = seg_m.iter().map(|m| crossing_s * m / length_m).collect();
        ferry_out.push(FerryWay {
            way_id: f.id,
            name: f.name.as_deref().unwrap_or("").to_string(),
            rref: f.rref.as_deref().unwrap_or("").to_string(),
            nodes,
            seg_s,
            length_m,
            crossing_s,
            oneway: f.dir != Dir::Both,
        });
    }

    // En ferje er ofte delt i flere OSM-veier som møtes ute på fjorden. Et slikt
    // skjøtepunkt (ferjenode utenfor veinettet, brukt av minst to ferjer) er ingen
    // kai: der legges verken ventekostnad eller kobling til vei.
    let mut uses: HashMap<u32, u32> = HashMap::new();
    for f in &ferry_out {
        let mut own: Vec<u32> = f.nodes.iter().copied().filter(|&n| n >= road_n).collect();
        own.sort_unstable();
        own.dedup();
        for n in own {
            *uses.entry(n).or_default() += 1;
        }
    }
    let is_joint = |n: u32| uses.get(&n).is_some_and(|&c| c >= 2);

    // Ventekostnaden legges bare på kanten ut fra hver kai, så den telles én
    // gang per overfart (også når overfarten består av flere skjøtte ferjer).
    for f in &ferry_out {
        let last = f.seg_s.len() - 1;
        for (i, w) in f.nodes.windows(2).enumerate() {
            let (a, b) = (coords[w[0] as usize], coords[w[1] as usize]);
            let m = haversine_m(a.0, a.1, b.0, b.1).max(1e-3);
            let fwd = f.seg_s[i] + if i == 0 && !is_joint(w[0]) { ferry_wait } else { 0.0 };
            edges.push((w[0], w[1], fwd, m));
            if !f.oneway {
                let bwd = f.seg_s[i] + if i == last && !is_joint(w[1]) { ferry_wait } else { 0.0 };
                edges.push((w[1], w[0], bwd, m));
            }
        }
    }

    // Ferjeender som ikke ligger på en vei, kobles til nærmeste bilnode innen 300 m.
    let mut loose: Vec<u32> = ferry_out
        .iter()
        .flat_map(|f| [f.nodes[0], *f.nodes.last().unwrap()])
        .filter(|&n| n >= road_n && !is_joint(n))
        .collect();
    loose.sort_unstable();
    loose.dedup();
    let connectors = connect_loose_ends(&loose, &coords, road_n);
    for &(end, road, dist_m) in &connectors {
        let dur_s = (dist_m / kmh_to_mps(CONNECTOR_KMH)).max(1e-4);
        edges.push((end, road, dur_s, dist_m));
        edges.push((road, end, dur_s, dist_m));
    }
    let no_snap: Vec<u32> = (road_n..coords.len() as u32).collect();
    if !ferry_out.is_empty() || !restrict.is_empty() {
        println!(
            "[osm] {} ferries ({} ferry-only nodes, {} of {} loose ends connected), {} restricted edges",
            ferry_out.len(),
            no_snap.len(),
            connectors.len(),
            loose.len(),
            restrict.len(),
        );
    }
    println!(
        "[osm] edge construction: {:.2} s — {} edges ({} dropped) (weight = duration_s, parallel edge_dist_m)",
        t.elapsed().as_secs_f64(),
        edges.len(),
        dropped
    );

    drop(node_coords);

    let (g, edge_dist) = CsrGraph::from_edges_with_dist(coords.len(), &edges);
    debug_assert_eq!(node_name.len(), coords.len());
    let named = node_name.iter().filter(|&&id| id != crate::names::NO_NAME).count();
    println!(
        "[osm] CSR: n = {}, m = {}, avg_deg = {:.2} — {} distinct street names, {}/{} nodes named",
        g.n,
        g.m(),
        g.m() as f32 / g.n.max(1) as f32,
        name_pool.len(),
        named,
        g.n,
    );
    Ok(OsmParse {
        graph: g,
        coords,
        edge_dist,
        node_name,
        name_pool,
        street_nodes,
        addresses,
        edge_info: EdgeInfo { ferries: ferry_out, restrict, no_snap },
    })
}

/// Finn nærmeste veinode innen `CONNECTOR_MAX_M` for hver løs ferjeende.
/// Veinodene er `coords[..road_n]`. Et grovt rutenett (0,01°) bygges bare over
/// cellene rundt ferjeendene, så det koster én gjennomgang av veinodene selv
/// for hele landet. Gir `(ende, veinode, meter)`.
fn connect_loose_ends(loose: &[u32], coords: &[(f32, f32)], road_n: u32) -> Vec<(u32, u32, f32)> {
    use std::collections::HashSet;
    const CELL: f32 = 0.01;
    if loose.is_empty() || road_n == 0 {
        return Vec::new();
    }
    let cell = |(la, lo): (f32, f32)| ((la / CELL).floor() as i32, (lo / CELL).floor() as i32);
    // 0,01° er minst ~380 m i begge retninger sør for 70° N, så nabocellene dekker 300 m.
    let mut wanted: HashSet<(i32, i32)> = HashSet::new();
    for &e in loose {
        let (r, c) = cell(coords[e as usize]);
        for dr in -1..=1 {
            for dc in -1..=1 {
                wanted.insert((r + dr, c + dc));
            }
        }
    }
    let mut buckets: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for i in 0..road_n {
        let k = cell(coords[i as usize]);
        if wanted.contains(&k) {
            buckets.entry(k).or_default().push(i);
        }
    }
    let mut out = Vec::new();
    for &e in loose {
        let (la, lo) = coords[e as usize];
        let (r, c) = cell((la, lo));
        let mut best: Option<(u32, f32)> = None;
        for dr in -1..=1 {
            for dc in -1..=1 {
                for &i in buckets.get(&(r + dr, c + dc)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let (lb, lob) = coords[i as usize];
                    let d = haversine_m(la, lo, lb, lob);
                    // Lik avstand avgjøres av laveste nodenummer, så bygget er deterministisk.
                    if d <= CONNECTOR_MAX_M && best.map_or(true, |(bi, bd)| d < bd || (d == bd && i < bi)) {
                        best = Some((i, d));
                    }
                }
            }
        }
        if let Some((i, d)) = best {
            out.push((e, i, d.max(1e-3)));
        }
    }
    out
}

/// A drivable way as collected during parsing: way id, node refs, direction,
/// speed (m/s), the OSM `name=*` tag (the street name, used for geocoding)
/// and the access factor (≥ 1, 1 = no restriction).
struct WayRec {
    id: i64,
    refs: Vec<i64>,
    oneway: Dir,
    speed_mps: f32,
    name: Option<Box<str>>,
    factor: f32,
}

/// Laveste troverdige overfartsfart (km/t) ut fra `duration`. De tregeste ekte
/// bilferjene i Norge går ca. 2 km/t (lange ruter med mange anløp); delte ferjeveier
/// der hver bit har hele overfartens `duration`, gir under 0,5 km/t.
pub const MIN_FERRY_KMH: f32 = 1.0;

/// En ferje som samlet under parsing.
struct FerryRec {
    id: i64,
    refs: Vec<i64>,
    dir: Dir,
    duration_s: Option<f32>,
    name: Option<Box<str>>,
    rref: Option<Box<str>>,
}

/// Les én OSM-vei for begge parserne: samle merkene, la profilen klassifisere
/// veien, og legg den i `acc` som vei, ferje og/eller adresse.
fn read_way(w: &osmpbf::Way, profile: &ProfileSpec, acc: &mut ParseAcc) {
    let mut t = WayTags::default();
    let mut name: Option<&str> = None;
    let mut rref: Option<&str> = None;
    let mut addr = NodeAddr::default();
    for (k, v) in w.tags() {
        match k {
            "highway" => t.highway = Some(v),
            "route" => t.route_ferry |= v == "ferry",
            "maxspeed" => t.maxspeed = parse_maxspeed(v),
            "name" => name = Some(v),
            "ref" => rref = Some(v),
            "oneway" => match v {
                "yes" | "true" | "1" => t.oneway = Dir::Forward,
                "-1" | "reverse" => t.oneway = Dir::Backward,
                _ => {}
            },
            "junction" => t.roundabout |= v == "roundabout",
            "duration" => t.duration = Some(v),
            "access" => t.access = Some(v),
            "vehicle" => t.vehicle = Some(v),
            "motor_vehicle" => t.motor_vehicle = Some(v),
            "motorcar" => t.motorcar = Some(v),
            "psv" => t.psv = Some(v),
            "taxi" => t.taxi = Some(v),
            // Bilferjehint (ferry = explicit_or_classified).
            "ferry" => t.ferry_class = Some(v),
            "hgv" => t.hgv = Some(v),
            "motorcycle" => t.motorcycle = Some(v),
            "capacity:cars" | "capacity:motorcar" => t.capacity_cars = Some(v),
            // Bare gangprofilen leser disse (privat grunn, innkjørsler, områder, motortrafikkvei).
            "foot" => t.foot = Some(v),
            "service" => t.service = Some(v),
            "area" => t.area = v == "yes",
            "motorroad" => t.motorroad = v == "yes",
            _ if k.starts_with("charge:motor") || k.starts_with("charge:car") => t.car_charge = true,
            _ => NodeAddr::read(k, v, &mut addr),
        }
    }
    match profile.classify(&t) {
        Some(WayClass::Road { speed_kmh, dir, factor }) => {
            let refs: Vec<i64> = w.refs().collect();
            if refs.len() >= 2 {
                acc.ways.push(WayRec {
                    id: w.id(),
                    refs,
                    oneway: dir,
                    speed_mps: kmh_to_mps(speed_kmh).max(0.5),
                    name: name.map(|s| s.into()),
                    factor,
                });
            }
        }
        Some(WayClass::Ferry { dir, duration_s }) => {
            let refs: Vec<i64> = w.refs().collect();
            if refs.len() >= 2 {
                acc.ferries.push(FerryRec {
                    id: w.id(),
                    refs,
                    dir,
                    duration_s,
                    name: name.map(|s| s.into()),
                    rref: rref.map(|s| s.into()),
                });
            }
        }
        None => {}
    }
    // Address-bearing way (independent of being drivable).
    if let Some(rule) = addr.interpolation.clone() {
        acc.interp_ways.push((w.refs().collect(), rule));
    }
    if addr.housenumber.is_some() && addr.street.is_some() {
        acc.way_addrs.push((w.refs().collect(), addr));
    }
}

#[inline]
fn haversine_m(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let r = 6_371_000.0_f64;
    let l1 = (lat1 as f64).to_radians();
    let l2 = (lat2 as f64).to_radians();
    let dlat = (lat2 as f64 - lat1 as f64).to_radians();
    let dlon = (lon2 as f64 - lon1 as f64).to_radians();
    let a = (dlat / 2.0).sin().powi(2) + l1.cos() * l2.cos() * (dlon / 2.0).sin().powi(2);
    let c = 2.0 * a.sqrt().asin();
    (r * c) as f32
}

fn io_err(e: osmpbf::Error) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
}

#[cfg(test)]
mod tests {
    use super::clean_housenumber;

    #[test]
    fn semicolon_lists_become_ranges() {
        assert_eq!(clean_housenumber("4081;4083"), "4081\u{2013}4083");
        assert_eq!(clean_housenumber("2111;2113;2115"), "2111\u{2013}2115");
        assert_eq!(clean_housenumber("151"), "151");
        assert_eq!(clean_housenumber(" 42 "), "42");
        assert_eq!(clean_housenumber("5;5"), "5"); // dup collapses
        assert_eq!(clean_housenumber("42B"), "42B");
    }
}

//! Load an OSM .pbf file and build a routing graph (CSR) with haversine weights.
//!
//! The file is read twice: first the ways, then only the nodes they use. Most
//! nodes of OSM are corners of buildings and coastlines; without them a country
//! takes a fraction of the memory.

use crate::addresses::AddrRec;
use crate::ferries::LeftOut;
use crate::cache;
use crate::graph::CsrGraph;
use crate::osm_profile::{kmh_to_mps, parse_maxspeed, surface_cap_kmh, Profile, ProfileSpec};
use crate::search::NONE;
use crate::streets::{self, flag};
use osmpbf::{BlobDecode, BlobReader, Element, PrimitiveBlock};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Latitude and longitude as stored in OSM: 1e-7 degrees.
type Pos = (i32, i32);

fn degrees(p: Pos) -> (f32, f32) {
    ((p.0 as f64 / 1e7) as f32, (p.1 as f64 / 1e7) as f32)
}

/// The nodes that ways use, by OSM id.
struct Places {
    ids: Vec<i64>,
    pos: Vec<Pos>,
    /// Number in the graph, or `NONE` while it is on no road.
    road: Vec<u32>,
}

impl Places {
    fn new(mut nodes: Vec<(i64, Pos)>) -> Self {
        // Of a node given twice, the last counts.
        nodes.reverse();
        nodes.sort_by_key(|n| n.0);
        nodes.dedup_by_key(|n| n.0);
        let (ids, pos): (Vec<_>, Vec<_>) = nodes.into_iter().unzip();
        Places { road: vec![NONE; ids.len()], ids, pos }
    }

    fn find(&self, id: i64) -> Option<usize> {
        self.ids.binary_search(&id).ok()
    }

    fn get(&self, id: &i64) -> Option<&Pos> {
        self.find(*id).map(|i| &self.pos[i])
    }

    fn road(&self, id: i64) -> Option<u32> {
        self.find(id).map(|i| self.road[i]).filter(|&v| v != NONE)
    }
}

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
    nodes: Vec<(i64, Pos)>,
    /// Nodes carrying `addr:*` (id + tags); coords resolved later from the map.
    addr_nodes: Vec<(i64, NodeAddr)>,
    /// Building/area ways with `addr:housenumber`+`addr:street` (centroid later).
    way_addrs: Vec<(Vec<i64>, NodeAddr)>,
    /// `addr:interpolation` ways (refs + rule); endpoints looked up in addr_nodes.
    interp_ways: Vec<(Vec<i64>, Box<str>)>,
    obstacles: Vec<(i64, Obstacle)>,
    restrictions: Vec<Restriction>,
}

impl ParseAcc {
    fn merge(&mut self, mut o: ParseAcc) {
        self.ways.append(&mut o.ways);
        self.nodes.append(&mut o.nodes);
        self.addr_nodes.append(&mut o.addr_nodes);
        self.way_addrs.append(&mut o.way_addrs);
        self.interp_ways.append(&mut o.interp_ways);
        self.obstacles.append(&mut o.obstacles);
        self.restrictions.append(&mut o.restrictions);
    }

    /// Take a node in, if it is on one of the ways that `needed` lists the
    /// nodes of, or has an address.
    fn node<'a>(
        &mut self,
        id: i64,
        pos: Pos,
        tags: impl Iterator<Item = (&'a str, &'a str)> + Clone,
        needed: &[i64],
        profile: &ProfileSpec,
    ) {
        let on_way = needed.binary_search(&id).is_ok();
        let mut a = NodeAddr::default();
        if profile.addresses() {
            tags.clone().for_each(|(k, v)| NodeAddr::read(k, v, &mut a));
        }
        if on_way || a.has_any() {
            self.nodes.push((id, pos));
        }
        if on_way {
            self.obstacles.extend(read_obstacle(tags, profile).map(|o| (id, o)));
        }
        if a.has_any() {
            self.addr_nodes.push((id, a));
        }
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
    node_coords: &Places,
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
            if let Some(&p) = node_coords.get(id) {
                let (lat, lon) = degrees(p);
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
                if let Some(&p) = node_coords.get(r) {
                    let (lat, lon) = degrees(p);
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
                let c = degrees(*node_coords.get(r)?);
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

/// Run `read` over the blocks of a file that `wanted` picks by number, several
/// at a time; the results are in the order of the file.
fn blocks<T: Send>(
    path: &Path,
    wanted: impl Fn(usize) -> bool + Sync,
    read: impl Fn(&PrimitiveBlock) -> T + Sync,
) -> std::io::Result<Vec<(usize, T)>> {
    let mut done = BlobReader::from_path(path)
        .map_err(io_err)?
        .enumerate()
        .par_bridge()
        .filter(|(i, blob)| blob.is_err() || wanted(*i))
        .filter_map(|(i, blob)| {
            let blob = match blob {
                Ok(blob) => blob,
                Err(e) => return Some(Err(io_err(e))),
            };
            match blob.decode() {
                Ok(BlobDecode::OsmData(block)) => Some(Ok((i, read(&block)))),
                Ok(_) => None,
                Err(e) => Some(Err(io_err(e))),
            }
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    done.sort_unstable_by_key(|d| d.0);
    Ok(done)
}

/// Read the roads for a profile, and the addresses, from an OSM file.
pub fn load_osm_routing_par<P: AsRef<Path>>(
    path: P,
    profile: impl Into<ProfileSpec>,
) -> std::io::Result<OsmParse> {
    let profile: ProfileSpec = profile.into();
    let profile = &profile;
    let path = path.as_ref();
    println!("[osm] opening {} (parallel)", path.display());
    let unblocked = profile.unblocked();

    let t = std::time::Instant::now();
    let read = blocks(path, |_| true, |block| {
        let mut acc = ParseAcc::default();
        let mut with_nodes = false;
        let mut left_out = LeftOut::default();
        for group in block.groups() {
            with_nodes |= group.nodes().next().is_some() || group.dense_nodes().next().is_some();
            for w in group.ways() {
                let mut addr = NodeAddr::default();
                if profile.addresses() {
                    w.tags().for_each(|(k, v)| NodeAddr::read(k, v, &mut addr));
                }
                if let Some(way) = read_way(w.id(), w.tags(), || w.refs().collect(), profile) {
                    acc.ways.push(way);
                } else if let Some(way) = unblocked
                    .as_ref()
                    .and_then(|all| read_way(w.id(), w.tags(), || w.refs().collect(), all))
                    .filter(|way| !way.local_only)
                {
                    let mut refs = way.refs;
                    if matches!(way.oneway, OneWay::Backward) {
                        refs.reverse();
                    }
                    left_out.push(way.id, !matches!(way.oneway, OneWay::No), &refs);
                }
                // Address-bearing way (independent of being drivable).
                if let Some(rule) = addr.interpolation.clone() {
                    acc.interp_ways.push((w.refs().collect(), rule));
                }
                if addr.housenumber.is_some() && addr.street.is_some() {
                    acc.way_addrs.push((w.refs().collect(), addr));
                }
            }
            for r in group.relations() {
                acc.restrictions.extend(read_restriction(&r, profile));
            }
        }
        (acc, with_nodes, left_out)
    })?;
    let mut acc = ParseAcc::default();
    let mut with_nodes = HashSet::new();
    let mut left_out = Vec::new();
    for (i, (part, nodes, roads)) in read {
        acc.merge(part);
        if nodes {
            with_nodes.insert(i);
        }
        left_out.push((i, roads));
    }
    if let Some(all) = &unblocked {
        let (ferries, roads): (Vec<_>, Vec<_>) = acc.ways.iter().partition(|w| w.flags & flag::FERRY != 0);
        // Only which way round matters here, so a road driven against its
        // direction is turned.
        let turned: Vec<Vec<i64>> = roads
            .iter()
            .filter(|w| matches!(w.oneway, OneWay::Backward))
            .map(|w| w.refs.iter().rev().copied().collect())
            .collect();
        let along = roads.iter().filter(|w| !matches!(w.oneway, OneWay::Backward));
        let along = along.map(|w| (matches!(w.oneway, OneWay::Forward), &w.refs[..]));
        let kept = crate::ferries::well_connected(along.chain(turned.iter().map(|r| (true, &r[..]))), None);
        drop(turned);
        let mut quays: Vec<i64> = ferries.iter().flat_map(|w| [w.refs[0], w.refs[w.refs.len() - 1]]).collect();
        quays.sort_unstable();
        quays.dedup();
        let wanted = crate::ferries::roads_to(&quays, &kept, &left_out);
        let extra = blocks(path, |i| wanted.contains_key(&i), |block| {
            let ways = block.groups().flat_map(|g| g.ways());
            ways.filter_map(|w| read_way(w.id(), w.tags(), || w.refs().collect(), all)).collect::<Vec<_>>()
        })?;
        let before = acc.ways.len();
        for (i, ways) in extra {
            acc.ways.extend(ways.into_iter().filter(|w| wanted[&i].contains(&w.id)));
        }
        println!("[osm] ferries: {} small roads kept to reach {} quays", acc.ways.len() - before, quays.len());
    }
    drop(left_out);
    let refs = acc.ways.iter().map(|w| &w.refs);
    let refs = refs.chain(acc.way_addrs.iter().map(|w| &w.0)).chain(acc.interp_ways.iter().map(|w| &w.0));
    let mut needed: Vec<i64> = refs.flatten().copied().collect();
    needed.par_sort_unstable();
    needed.dedup();
    println!(
        "[osm] ways: {:.2} s — {} drivable, {} nodes needed",
        t.elapsed().as_secs_f64(),
        acc.ways.len(),
        needed.len()
    );

    let t = std::time::Instant::now();
    let read = blocks(path, |i| with_nodes.contains(&i), |block| {
        let mut acc = ParseAcc::default();
        for elem in block.elements() {
            match elem {
                Element::Node(n) => {
                    acc.node(n.id(), (n.decimicro_lat(), n.decimicro_lon()), n.tags(), &needed, profile)
                }
                Element::DenseNode(n) => {
                    acc.node(n.id(), (n.decimicro_lat(), n.decimicro_lon()), n.tags(), &needed, profile)
                }
                _ => {}
            }
        }
        acc
    })?;
    drop(needed);
    read.into_iter().for_each(|(_, part)| acc.merge(part));
    let ParseAcc { ways, nodes, addr_nodes, way_addrs, interp_ways, obstacles, restrictions } = acc;
    let places = Places::new(nodes);
    println!(
        "[osm] nodes: {:.2} s — {} kept, {} addr-nodes",
        t.elapsed().as_secs_f64(),
        places.ids.len(),
        addr_nodes.len(),
    );

    let addresses = resolve_addresses(addr_nodes, way_addrs, interp_ways, &places);
    println!("[osm] addresses: {} points (nodes + way centroids + interpolation)", addresses.len());
    let mut parse = finalize_csr(ways, places, addresses, obstacles, restrictions, profile)?;
    parse.streets.data_version = data_version(path);
    Ok(parse)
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
    /// Road segments and way attributes for the `.streets` sidecar.
    pub streets: streets::Parsed,
}

/// When the OSM data was current, from the file header (`""` if unknown).
fn data_version(path: &Path) -> String {
    let header = BlobReader::from_path(path).ok().and_then(|mut r| r.next()?.ok()?.to_headerblock().ok());
    let Some(t) = header.and_then(|h| h.osmosis_replication_timestamp()) else { return String::new() };
    // Days → civil date (Howard Hinnant's algorithm).
    let (days, secs) = (t.div_euclid(86_400), t.rem_euclid(86_400));
    let z = days + 719_468;
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + z.div_euclid(146_097) * 400 + (m <= 2) as i64;
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", secs / 3600, secs / 60 % 60, secs % 60)
}

fn finalize_csr(
    ways: Vec<WayRec>,
    mut places: Places,
    addresses: Vec<AddrRec>,
    obstacles: Vec<(i64, Obstacle)>,
    restrictions: Vec<Restriction>,
    profile: &ProfileSpec,
) -> std::io::Result<OsmParse> {
    use crate::names::NO_NAME;
    let t = std::time::Instant::now();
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
    let mut local_only: Vec<bool> = Vec::with_capacity(edges.capacity());
    let signals: HashSet<i64> =
        obstacles.iter().filter(|(_, o)| *o == Obstacle::Signals).map(|(id, _)| *id).collect();
    let mut dropped = 0usize;
    let mut st = streets::Parsed::default();
    let (mut clockwise, mut counter) = (0u32, 0u32);
    for way in &ways {
        let WayRec { refs, oneway, speed_mps, name: wname, local_only: local, .. } = way;
        let way_idx = st.way_id.len() as u32;
        st.way_id.push(way.id);
        st.way_flags.push(way.flags);
        st.way_class.push(way.class);
        let [reference, dest, exits, pron, fwd, bwd] = way.texts.clone();
        let text = [&wname, &reference, &dest, &exits, &pron, &fwd, &bwd].map(|t| st.texts.add(t.as_deref().unwrap_or("")));
        st.way_text.push(text);
        let mut speed_mps = *speed_mps;
        if let Some(secs) = way.duration_s {
            // A timetable beats any assumed speed.
            let p: Vec<_> = refs.iter().filter_map(|r| places.get(r)).map(|&p| degrees(p)).collect();
            let len: f32 = p.windows(2).map(|w| haversine_m(w[0].0, w[0].1, w[1].0, w[1].1)).sum();
            let v = (len / secs).max(0.1);
            speed_mps = (v, v);
        }
        if way.flags & (flag::ROUNDABOUT | flag::CIRCULAR) != 0 && refs.len() > 3 && refs.first() == refs.last() {
            // Traffic circulates clockwise where people drive on the left.
            let p: Vec<_> = refs.iter().filter_map(|r| places.get(r)).collect();
            let o = *p[0];
            let area: f64 = p
                .windows(2)
                .map(|w| {
                    let d = |q: &Pos| ((q.1 - o.1) as f64, (q.0 - o.0) as f64);
                    let ((x0, y0), (x1, y1)) = (d(w[0]), d(w[1]));
                    x0 * y1 - x1 * y0
                })
                .sum();
            if (area < 0.0) != matches!(oneway, OneWay::Backward) { clockwise += 1 } else { counter += 1 }
        }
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
            let mut node = |id: i64| {
                let i = places.find(id)?;
                if places.road[i] == NONE {
                    let p = places.pos[i];
                    places.road[i] = coords.len() as u32;
                    coords.push(degrees(p));
                    st.pos.push(((p.0 + 5).div_euclid(10), (p.1 + 5).div_euclid(10)));
                    st.osm_id.push(id);
                    node_name.push(NO_NAME);
                }
                Some(places.road[i])
            };
            let Some(a_idx) = node(win[0]) else {
                dropped += 1;
                continue;
            };
            let Some(b_idx) = node(win[1]) else {
                dropped += 1;
                continue;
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
            let (pa, pb) = (st.pos[a_idx as usize], st.pos[b_idx as usize]);
            let lon_lat = |p: Pos| (p.1 as f64 / 1e6, p.0 as f64 / 1e6);
            if profile.avoids(lon_lat(pa), lon_lat(pb)) {
                continue;
            }
            let dist_m = (streets::metres(pa, pb) as f32).max(1e-3);
            // Time to reach `to`, including the average wait if it is a signal.
            let wait = |to: i64| if signals.contains(&to) { SIGNAL_WAIT_S } else { 0.0 };
            let mut secs = (f32::INFINITY, f32::INFINITY);
            if !matches!(oneway, OneWay::Backward) {
                secs.0 = (dist_m / speed_mps.0).max(1e-4);
                edges.push((a_idx, b_idx, secs.0 + wait(win[1]), dist_m));
                local_only.push(*local);
            }
            if !matches!(oneway, OneWay::Forward) {
                secs.1 = (dist_m / speed_mps.1).max(1e-4);
                edges.push((b_idx, a_idx, secs.1 + wait(win[0]), dist_m));
                local_only.push(*local);
            }
            st.ends.push((a_idx, b_idx));
            st.secs.push(secs);
            st.metres.push(dist_m);
            st.way.push(way_idx);
        }
    }
    println!(
        "[osm] edge construction: {:.2} s — {} edges ({} dropped) (weight = duration_s, parallel edge_dist_m)",
        t.elapsed().as_secs_f64(),
        edges.len(),
        dropped
    );

    // Compile access rules and turn restrictions into the graph (see `turns`).
    let t = std::time::Instant::now();
    let barriers: HashSet<u32> = obstacles
        .iter()
        .filter(|(_, o)| *o == Obstacle::Barrier)
        .filter_map(|(id, _)| places.road(*id))
        .collect();
    let banned = banned_paths(&restrictions, &ways, &places);
    let n_roads = coords.len();
    st.left_hand = clockwise > counter;
    let delay = profile.turn_delay().map(|most| crate::turns::Delay { most, left_hand: st.left_hand, pos: &st.pos });
    let expanded =
        crate::turns::expand(n_roads, &edges, &local_only, &barriers, &banned, profile.longest_detour(), delay.as_ref());
    let edges = expanded.edges;
    st.base = expanded.base.clone().into();
    for &b in &expanded.base[n_roads..] {
        coords.push(coords[b as usize]);
        node_name.push(node_name[b as usize]);
    }
    println!(
        "[osm] rules: {:.2} s — {} turn restrictions, {} barriers, {} access-restricted edges (+{} nodes)",
        t.elapsed().as_secs_f64(),
        restrictions.len(),
        barriers.len(),
        local_only.iter().filter(|&&l| l).count(),
        coords.len() - n_roads,
    );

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
        streets: st,
    })
}

#[derive(Clone, Copy)]
enum OneWay {
    No,
    Forward,
    Backward,
}

/// A drivable way as collected during parsing.
struct WayRec {
    id: i64,
    refs: Vec<i64>,
    oneway: OneWay,
    /// Travel speed along / against the way's direction, m/s.
    speed_mps: (f32, f32),
    /// OSM `name=*` (the street name), used for geocoding.
    name: Option<Box<str>>,
    /// Only for reaching places on it (`access=private|destination|…`).
    local_only: bool,
    /// `streets::flag` bits and road class.
    flags: u16,
    class: u8,
    /// Ref, destinations, exits, pronunciation, lanes forward and backward.
    texts: [Option<Box<str>>; 6],
    /// `duration=*` of a ferry.
    duration_s: Option<f32>,
}

/// Importance of a road, 0 (motorway) to 10; links share their road's class
/// and are told apart by `flag::RAMP`.
fn road_class(highway: &str) -> u8 {
    match highway.trim_end_matches("_link") {
        "motorway" => 0,
        "trunk" => 1,
        "primary" => 2,
        "secondary" => 3,
        "tertiary" => 4,
        "unclassified" | "road" | "ferry" => 5,
        "residential" => 6,
        "living_street" => 7,
        "service" => 8,
        "track" => 9,
        _ => 10,
    }
}

/// `HH:MM`, `HH:MM:SS`, minutes, or ISO 8601 (`PT1H30M`) → seconds.
fn parse_duration(v: &str) -> Option<f32> {
    let secs = if let Some(iso) = v.strip_prefix("PT") {
        let (mut sum, mut num) = (0.0, String::new());
        for c in iso.chars() {
            let unit = match c {
                'H' => 3600.0,
                'M' => 60.0,
                'S' => 1.0,
                _ => {
                    num.push(c);
                    continue;
                }
            };
            sum += num.parse::<f32>().ok()? * unit;
            num.clear();
        }
        sum
    } else {
        let p: Vec<f32> = v.split(':').map(|x| x.trim().parse()).collect::<Result<_, _>>().ok()?;
        match p[..] {
            [m] => m * 60.0,
            [h, m] => h * 3600.0 + m * 60.0,
            [h, m, s] => h * 3600.0 + m * 60.0 + s,
            _ => return None,
        }
    };
    (secs > 0.0).then_some(secs)
}

/// Assumed speed of a ferry without a `duration`.
const FERRY_KMH: f32 = 5.0;

/// Average delay at a traffic signal (OSRM's car profile uses the same).
const SIGNAL_WAIT_S: f32 = 2.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Obstacle {
    Barrier,
    Signals,
}

/// A `type=restriction` relation that applies to the profile.
struct Restriction {
    /// `only_*` (everything but `to` is banned) rather than `no_*`.
    only: bool,
    from: Vec<i64>,
    via_node: Option<i64>,
    via_ways: Vec<i64>,
    to: Vec<i64>,
}

/// Access tag keys for a mode, most specific first.
fn access_keys(profile: &ProfileSpec) -> &'static [&'static str] {
    match profile.mode() {
        _ if profile.vehicle().hgv => &["hgv", "motor_vehicle", "vehicle", "access"],
        Profile::Car => &["motorcar", "motor_vehicle", "vehicle", "access"],
        Profile::Motorcycle => &["motorcycle", "motor_vehicle", "vehicle", "access"],
        Profile::Bicycle => &["bicycle", "vehicle", "access"],
        Profile::Foot => &["foot", "access"],
    }
}

fn is_motor(mode: Profile) -> bool {
    matches!(mode, Profile::Car | Profile::Motorcycle)
}

fn parse_oneway(v: &str) -> Option<OneWay> {
    match v {
        "yes" | "true" | "1" => Some(OneWay::Forward),
        "-1" | "reverse" => Some(OneWay::Backward),
        "no" | "false" | "0" => Some(OneWay::No),
        _ => None,
    }
}

/// Turn a way's tags into a routable record, or `None` if the profile may not
/// use it at all.
fn read_way<'a>(
    id: i64,
    tags: impl Iterator<Item = (&'a str, &'a str)>,
    refs: impl FnOnce() -> Vec<i64>,
    profile: &ProfileSpec,
) -> Option<WayRec> {
    let mode = profile.mode();
    let keys = access_keys(profile);
    let mut highway = None;
    let (mut limit, mut limit_fwd, mut limit_bwd) = (None, None, None);
    let (mut oneway, mut oneway_mode) = (None, None);
    let mut roundabout = false;
    let mut name = None;
    let mut surface = None;
    let mut access: Option<(usize, &str)> = None;
    let (mut circular, mut toll, mut tunnel, mut ferry, mut duration) = (false, false, false, false, None);
    let (mut refs_tag, mut int_ref, mut exits, mut pron) = (None, None, None, None);
    // `destination`, `destination:ref`, each also per direction.
    let mut dest: [[Option<&str>; 3]; 2] = Default::default();
    let mut lanes: [Option<&str>; 3] = [None; 3];
    for (k, v) in profile.vehicle().tags(tags)? {
        match k {
            "highway" => highway = Some(v),
            "route" => ferry = v == "ferry",
            "duration" => duration = parse_duration(v),
            "toll" => toll = v == "yes",
            "tunnel" => tunnel = v != "no",
            "ref" => refs_tag = Some(v),
            "int_ref" => int_ref = Some(v),
            "junction:ref" => exits = Some(v),
            "name:pronunciation" => pron = Some(v),
            "destination" => dest[0][0] = Some(v),
            "destination:forward" => dest[0][1] = Some(v),
            "destination:backward" => dest[0][2] = Some(v),
            "destination:ref" => dest[1][0] = Some(v),
            "destination:ref:forward" => dest[1][1] = Some(v),
            "destination:ref:backward" => dest[1][2] = Some(v),
            "turn:lanes" => lanes[0] = Some(v),
            "turn:lanes:forward" => lanes[1] = Some(v),
            "turn:lanes:backward" => lanes[2] = Some(v),
            "maxspeed" => limit = parse_maxspeed(v),
            "maxspeed:forward" => limit_fwd = parse_maxspeed(v),
            "maxspeed:backward" => limit_bwd = parse_maxspeed(v),
            "name" => name = Some(v),
            "surface" => surface = surface_cap_kmh(v),
            // Changes direction by schedule: neither direction can be promised.
            "oneway" if v == "reversible" && is_motor(mode) => return None,
            "oneway" => oneway = parse_oneway(v),
            "oneway:motor_vehicle" | "oneway:motorcar" if is_motor(mode) => {
                oneway_mode = parse_oneway(v)
            }
            "oneway:bicycle" if mode == Profile::Bicycle => oneway_mode = parse_oneway(v),
            "oneway:foot" if mode == Profile::Foot => oneway_mode = parse_oneway(v),
            "junction" => {
                roundabout = v == "roundabout";
                circular = v == "circular";
            }
            // A square, not a road along its outline.
            "area" if v == "yes" && is_motor(mode) => return None,
            _ => {
                if let Some(rank) = keys.iter().position(|key| *key == k) {
                    if access.map_or(true, |(r, _)| rank < r) {
                        access = Some((rank, v));
                    }
                }
            }
        }
    }
    let highway = match highway {
        Some(h) if profile.accepts(h) => h,
        None if ferry => "ferry",
        _ => return None,
    };
    let ferry = highway == "ferry";
    let local_only = match access.map(|(_, v)| v) {
        Some("private" | "destination" | "customers" | "delivery" | "residents" | "permit") => true,
        Some(
            "no" | "agricultural" | "forestry" | "emergency" | "psv" | "bus" | "military"
            | "use_sidepath",
        ) => return None,
        _ => false,
    };
    let implied = if highway == "motorway" || highway == "motorway_link" || roundabout || circular {
        OneWay::Forward
    } else {
        OneWay::No
    };
    let oneway = match mode {
        // One-way streets bind vehicles, not pedestrians.
        Profile::Foot => oneway_mode.unwrap_or(OneWay::No),
        _ => oneway_mode.or(oneway).unwrap_or(implied),
    };
    let speed = |dir: Option<f32>| {
        if ferry {
            return kmh_to_mps(FERRY_KMH);
        }
        let mut kmh = profile.speed_kmh(highway, dir.or(limit));
        if let (true, Some(cap)) = (is_motor(mode), surface) {
            kmh = kmh.min(cap);
        }
        kmh_to_mps(kmh).max(0.5)
    };
    let speed_mps = (speed(limit_fwd), speed(limit_bwd));
    let refs = refs();
    let mut flags = 0;
    for (on, bit) in [
        (roundabout, flag::ROUNDABOUT),
        (circular, flag::CIRCULAR),
        (toll, flag::TOLL),
        (highway.starts_with("motorway"), flag::MOTORWAY),
        (ferry, flag::FERRY),
        (tunnel, flag::TUNNEL),
        (highway.ends_with("_link"), flag::RAMP),
        (local_only, flag::RESTRICTED),
    ] {
        flags |= if on { bit } else { 0 };
    }
    // Signs on the direction that can be driven (a plain tag applies to
    // one-way roads, as in OSRM).
    let backward = matches!(oneway, OneWay::Backward);
    let sign = |t: [Option<&str>; 3]| {
        let plain = if matches!(oneway, OneWay::No) { None } else { t[0] };
        t[if backward { 2 } else { 1 }].or(plain).map(|v| v.split(';').map(str::trim).collect::<Vec<_>>().join(", "))
    };
    let destinations = match (sign(dest[1]), sign(dest[0])) {
        (Some(r), Some(d)) => Some(format!("{r}: {d}")),
        (r, d) => r.or(d),
    };
    let joined = |v: &str| v.split(';').map(str::trim).collect::<Vec<_>>().join("; ");
    let own = |v: Option<&str>| v.map(Into::into);
    let texts = [
        refs_tag.or(int_ref).map(|v| joined(v).into()),
        destinations.map(Into::into),
        own(exits),
        own(pron),
        own(if backward { None } else { lanes[1].or(if matches!(oneway, OneWay::Forward) { lanes[0] } else { None }) }),
        own(lanes[2].or(if backward { lanes[0] } else { None })),
    ];
    (refs.len() >= 2).then(|| WayRec {
        flags,
        class: road_class(highway),
        texts,
        duration_s: duration.filter(|_| ferry),
        id,
        refs,
        oneway,
        speed_mps,
        name: name.map(Into::into),
        local_only,
    })
}

/// Barriers and signals matter to motor traffic only.
fn read_obstacle<'a>(
    tags: impl Iterator<Item = (&'a str, &'a str)>,
    profile: &ProfileSpec,
) -> Option<Obstacle> {
    let mode = profile.mode();
    if !is_motor(mode) {
        return None;
    }
    let keys = access_keys(profile);
    let mut access: Option<(usize, &str)> = None;
    let (mut barrier, mut signals, mut rising, mut flat_kerb) = (None, false, false, false);
    let Some(tags) = profile.vehicle().tags(tags) else {
        return Some(Obstacle::Barrier);
    };
    for (k, v) in tags {
        match k {
            "barrier" => barrier = Some(v),
            "highway" => signals = v == "traffic_signals",
            "bollard" => rising = v == "rising",
            "kerb" => flat_kerb = v == "lowered" || v == "flush",
            _ => {
                if let Some(rank) = keys.iter().position(|key| *key == k) {
                    if access.map_or(true, |(r, _)| rank < r) {
                        access = Some((rank, v));
                    }
                }
            }
        }
    }
    let blocked = match (access.map(|(_, v)| v), barrier) {
        (Some("no" | "agricultural" | "forestry" | "emergency" | "psv" | "bus"), _) => true,
        (Some(_), _) | (None, None) => false,
        (
            None,
            Some(
                "cattle_grid" | "border_control" | "toll_booth" | "sally_port" | "gate"
                | "lift_gate" | "swing_gate" | "no" | "entrance" | "height_restrictor" | "arch",
            ),
        ) => false,
        (None, Some(_)) => !rising && !flat_kerb,
    };
    if blocked {
        Some(Obstacle::Barrier)
    } else {
        signals.then_some(Obstacle::Signals)
    }
}

fn read_restriction(rel: &osmpbf::Relation, profile: &ProfileSpec) -> Option<Restriction> {
    let own_keys: &[&str] = match profile.mode() {
        _ if profile.vehicle().hgv => &["hgv", "motor_vehicle", "vehicle"],
        Profile::Car => &["motorcar", "motor_vehicle", "vehicle"],
        Profile::Motorcycle => &["motorcycle", "motor_vehicle", "vehicle"],
        Profile::Bicycle => &["bicycle", "vehicle"],
        Profile::Foot => return None,
    };
    let mut kind = None;
    let mut is_restriction = false;
    for (k, v) in profile.vehicle().rules(rel.tags()) {
        match k {
            "type" => is_restriction = v == "restriction",
            "except" if v.split(';').any(|m| own_keys.contains(&m.trim())) => return None,
            "restriction" => kind = kind.or(Some(v)),
            _ => {
                if let Some(m) = k.strip_prefix("restriction:") {
                    if own_keys.contains(&m) {
                        kind = Some(v);
                    }
                }
            }
        }
    }
    let kind = kind.filter(|_| is_restriction)?;
    let only = kind.starts_with("only_");
    if !only && !kind.starts_with("no_") {
        return None;
    }
    let mut r = Restriction { only, from: vec![], via_node: None, via_ways: vec![], to: vec![] };
    for m in rel.members() {
        use osmpbf::RelMemberType::{Node, Way};
        match (m.role().unwrap_or(""), m.member_type) {
            ("from", Way) => r.from.push(m.member_id),
            ("to", Way) => r.to.push(m.member_id),
            ("via", Node) => r.via_node = Some(m.member_id),
            ("via", Way) => r.via_ways.push(m.member_id),
            _ => {}
        }
    }
    Some(r)
}

/// Translate restriction relations into node paths that must not be driven.
/// Relations that don't fit together (gaps, members outside the extract) are
/// skipped.
fn banned_paths(
    restrictions: &[Restriction],
    ways: &[WayRec],
    places: &Places,
) -> Vec<Vec<u32>> {
    let wanted: HashSet<i64> = restrictions
        .iter()
        .flat_map(|r| r.from.iter().chain(&r.via_ways).chain(&r.to).copied())
        .collect();
    let mut way_refs: HashMap<i64, &[i64]> = HashMap::new();
    // Neighbours at the nodes where an `only_*` bans everything else.
    let mut around: HashMap<i64, Vec<i64>> = HashMap::new();
    for r in restrictions.iter().filter(|r| r.only) {
        around.extend(r.via_node.map(|v| (v, Vec::new())));
    }
    for w in ways {
        if wanted.contains(&w.id) {
            way_refs.insert(w.id, &w.refs);
        }
    }
    for w in restrictions.iter().filter(|r| r.only).flat_map(|r| &r.via_ways) {
        around.extend(way_refs.get(w).into_iter().flat_map(|r| r.iter()).map(|&v| (v, Vec::new())));
    }
    for w in ways {
        for p in w.refs.windows(2) {
            if let Some(a) = around.get_mut(&p[0]) {
                a.push(p[1]);
            }
            if let Some(a) = around.get_mut(&p[1]) {
                a.push(p[0]);
            }
        }
    }
    let neighbours = |way: i64, node: i64| -> Vec<i64> {
        let refs = way_refs.get(&way).copied().unwrap_or(&[]);
        let mut v = Vec::new();
        for i in (0..refs.len()).filter(|&i| refs[i] == node) {
            v.extend(i.checked_sub(1).map(|j| refs[j]));
            v.extend(refs.get(i + 1));
        }
        v
    };

    let mut out: Vec<Vec<i64>> = Vec::new();
    for r in restrictions {
        for &from in &r.from {
            // Node chains from the end of `from` to the start of `to`.
            let mut chains: Vec<Vec<i64>> = match r.via_node {
                Some(v) => vec![vec![v]],
                None => {
                    let ends = way_refs.get(&from).map_or(vec![], |w| vec![w[0], w[w.len() - 1]]);
                    ends.into_iter().map(|e| vec![e]).collect()
                }
            };
            for via in &r.via_ways {
                let Some(refs) = way_refs.get(via) else {
                    chains.clear();
                    break;
                };
                chains = chains
                    .into_iter()
                    .filter_map(|mut c| {
                        let end = *c.last().unwrap();
                        if refs[0] == end {
                            c.extend(&refs[1..]);
                        } else if refs[refs.len() - 1] == end {
                            c.extend(refs.iter().rev().skip(1));
                        } else {
                            return None;
                        }
                        Some(c)
                    })
                    .collect();
            }
            for chain in chains {
                let last = *chain.last().unwrap();
                let exits: Vec<i64> = r.to.iter().flat_map(|&t| neighbours(t, last)).collect();
                if exits.is_empty() {
                    continue;
                }
                for a in neighbours(from, chain[0]) {
                    let mut path = vec![a];
                    if !r.only {
                        path.extend(&chain);
                        out.extend(exits.iter().map(|&w| [&path[..], &[w]].concat()));
                        continue;
                    }
                    for (i, &v) in chain.iter().enumerate() {
                        let prev = path[path.len() - 1];
                        path.push(v);
                        for &w in around.get(&v).into_iter().flatten() {
                            let allowed = match chain.get(i + 1) {
                                Some(&next) => w == next,
                                None => exits.contains(&w),
                            };
                            if !allowed && w != prev {
                                out.push([&path[..], &[w]].concat());
                            }
                        }
                    }
                }
            }
        }
    }
    let mut out: Vec<Vec<u32>> = out
        .iter()
        .filter_map(|p| p.iter().map(|&id| places.road(id)).collect())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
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
    use super::*;

    fn way(tags: &[(&'static str, &'static str)], mode: Profile) -> Option<WayRec> {
        read_way(1, tags.iter().copied(), || vec![1, 2], &mode.into())
    }

    #[test]
    fn access_tags_follow_the_most_specific_key() {
        let car = |t: &[(&'static str, &'static str)]| way(t, Profile::Car).map(|w| w.local_only);
        assert_eq!(car(&[("highway", "service")]), Some(false));
        assert_eq!(car(&[("highway", "service"), ("access", "private")]), Some(true));
        assert_eq!(car(&[("highway", "service"), ("motor_vehicle", "no")]), None);
        assert_eq!(
            car(&[("highway", "service"), ("motor_vehicle", "yes"), ("access", "no")]),
            Some(false)
        );
        assert!(way(&[("highway", "service"), ("motor_vehicle", "no")], Profile::Foot).is_some());
    }

    #[test]
    fn a_lorry_in_the_morning() {
        let p = crate::osm_profile::CustomProfile::parse("base = car\nheight = 4\nweight = 18\nhgv = true\nat = Tu 08:00", "x");
        let p: ProfileSpec = p.unwrap().into();
        let way = |t: &[(&'static str, &'static str)]| read_way(1, t.iter().copied(), || vec![1, 2], &p);
        let road = ("highway", "secondary");
        assert!(way(&[road, ("maxheight", "3.5")]).is_none());
        assert!(way(&[road, ("hgv", "no")]).is_none());
        assert!(way(&[road, ("motorcar", "no")]).is_some());
        assert!(way(&[road, ("motor_vehicle:conditional", "no @ (Mo-Fr 07:00-09:00)")]).is_none());
        assert!(way(&[road, ("motor_vehicle:conditional", "no @ (Sa,Su)")]).is_some());
        let one = way(&[road, ("oneway", "no"), ("oneway:conditional", "yes @ (07:00-10:00)")]).unwrap();
        assert!(matches!(one.oneway, OneWay::Forward));
        assert!(matches!(read_obstacle([("maxheight", "2")].into_iter(), &p), Some(Obstacle::Barrier)));
    }

    #[test]
    fn oneway_and_directional_limits() {
        let w = way(&[("highway", "motorway"), ("oneway", "no")], Profile::Car).unwrap();
        assert!(matches!(w.oneway, OneWay::No));
        let t = [("highway", "residential"), ("oneway", "yes"), ("oneway:bicycle", "no")];
        assert!(matches!(way(&t, Profile::Car).unwrap().oneway, OneWay::Forward));
        assert!(matches!(way(&t, Profile::Bicycle).unwrap().oneway, OneWay::No));
        assert!(matches!(way(&t, Profile::Foot).unwrap().oneway, OneWay::No));
        let w = way(
            &[("highway", "primary"), ("maxspeed", "80"), ("maxspeed:backward", "60")],
            Profile::Car,
        )
        .unwrap();
        assert!((w.speed_mps.0 * 3.6 - 64.0).abs() < 0.01 && (w.speed_mps.1 * 3.6 - 48.0).abs() < 0.01);
    }

    #[test]
    fn restrictions_become_node_paths() {
        // 1─2─3 crossed at 2 by 4─2─5; via way 2─6, then 6─7.
        let mk = |id, refs: &[i64]| WayRec {
            id,
            refs: refs.to_vec(),
            oneway: OneWay::No,
            speed_mps: (1.0, 1.0),
            name: None,
            local_only: false,
            flags: 0,
            class: 5,
            texts: Default::default(),
            duration_s: None,
        };
        let ways = [mk(10, &[1, 2]), mk(11, &[2, 3]), mk(12, &[4, 2]), mk(13, &[2, 5]), mk(14, &[2, 6]), mk(15, &[7, 6])];
        let mut ids = Places::new((1..8).map(|i| (i, (0, 0))).collect());
        ids.road = (1..8).collect();
        let r = |only, via_node, via_ways: &[i64], to| Restriction {
            only,
            from: vec![10],
            via_node,
            via_ways: via_ways.to_vec(),
            to: vec![to],
        };
        assert_eq!(banned_paths(&[r(false, Some(2), &[], 13)], &ways, &ids), [[1, 2, 5]]);
        assert_eq!(
            banned_paths(&[r(true, Some(2), &[], 11)], &ways, &ids),
            [[1, 2, 4], [1, 2, 5], [1, 2, 6]]
        );
        assert_eq!(banned_paths(&[r(false, None, &[14], 15)], &ways, &ids), [[1, 2, 6, 7]]);
        // A member missing from the extract: ignored, not misapplied.
        assert!(banned_paths(&[r(false, Some(2), &[], 99)], &ways, &ids).is_empty());
    }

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

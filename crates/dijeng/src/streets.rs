//! The street map behind the routing graph (`.streets` sidecar): road segments
//! with their geometry, names, signs and lanes, OSM node ids, and a spatial
//! index — everything needed to snap to a position *along* a road and to
//! describe a route in words.
//!
//! Written once at build time and memory-mapped, so opening it is instant and
//! only the parts a query touches are ever read.

use crate::big::Big;
use crate::buffer::Buffer;
use crate::graph::CsrGraph;
use crate::search::NONE;
#[cfg(feature = "native")]
use memmap2::Mmap;
use std::collections::HashMap;
#[cfg(feature = "native")]
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"MPEESTR2";
const PARTS: usize = 24;

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

/// Properties of a way (bit flags).
pub mod flag {
    pub const ROUNDABOUT: u16 = 1;
    /// `junction=circular`: a rotary.
    pub const CIRCULAR: u16 = 2;
    pub const TOLL: u16 = 4;
    pub const MOTORWAY: u16 = 8;
    pub const FERRY: u16 = 16;
    pub const TUNNEL: u16 = 32;
    /// A `*_link` road.
    pub const RAMP: u16 = 64;
    /// Only for reaching places on it.
    pub const RESTRICTED: u16 = 128;
    /// Traffic keeps left, in a map where that differs from place to place.
    pub const LEFT_HAND: u16 = 256;
}

/// Classes that requests may `exclude`, with their OSRM names.
pub const CLASSES: [(&str, u16); 5] = [
    ("toll", flag::TOLL),
    ("motorway", flag::MOTORWAY),
    ("ferry", flag::FERRY),
    ("tunnel", flag::TUNNEL),
    ("restricted", flag::RESTRICTED),
];

/// Where the hierarchy of `map` without some classes of road is kept.
pub fn excluding_path(map: &str, exclude: u16) -> String {
    let names: Vec<&str> = CLASSES.iter().filter(|c| c.1 & exclude != 0).map(|c| c.0).collect();
    format!("{map}.no-{}.ch", names.join("-"))
}

/// Segment flags.
mod seg {
    /// A route starting on the segment towards `b` (`a`) continues from the
    /// road node itself, not the copy a passing route would be on (`turns`).
    pub const PLAIN_B: u8 = 1;
    pub const PLAIN_A: u8 = 2;
    /// Connected to the main road network.
    pub const MAIN: u8 = 4;
    /// One can both get to and leave from the road node at that end.
    pub const NODE_A: u8 = 8;
    pub const NODE_B: u8 = 16;
}

/// Text attributes of a way, in storage order.
#[derive(Clone, Copy)]
pub enum Text {
    Name,
    Ref,
    Destinations,
    Exits,
    Pronunciation,
    LanesForward,
    LanesBackward,
}
const TEXTS: usize = 7;

#[derive(Default)]
pub struct Streets {
    /// Graph node → the road node it stands for (itself unless a copy).
    pub base: Buffer<u32>,
    /// Road node → the node that routes to it end at (see `turns`).
    pub sink: Buffer<u32>,
    /// Position per node: latitude, longitude in 1e-6 degrees.
    pub pos: Buffer<(i32, i32)>,
    pub osm_id: Buffer<i64>,
    /// Per segment.
    pub ends: Buffer<(u32, u32)>,
    /// Travel seconds a→b and b→a, without waiting at signals; infinite when
    /// driving that way is not allowed.
    pub secs: Buffer<(f32, f32)>,
    pub metres: Buffer<f32>,
    pub way: Buffer<u32>,
    seg_flags: Buffer<u8>,
    /// Segments at each node: `segment << 1 | (node is its b end)`.
    adj_head: Buffer<u32>,
    adj: Buffer<u32>,
    /// Grid of segments.
    cell_head: Buffer<u32>,
    cell_segs: Buffer<u32>,
    grid: Grid,
    /// Per way.
    pub way_id: Buffer<i64>,
    way_text: Buffer<[u32; TEXTS]>,
    pub way_flags: Buffer<u16>,
    /// Importance, 0 = motorway (see `osm::road_class`).
    pub way_class: Buffer<u8>,
    text_off: Buffer<u32>,
    text: Buffer<u8>,
    pub left_hand: bool,
    /// Timestamp of the OSM data, if the extract carries one.
    pub data_version: String,
    /// Name of the profile the map was built for.
    pub profile: String,
    /// Segments off the main network (sorted), and which of the small networks
    /// each belongs to.
    small: Buffer<u32>,
    small_net: Buffer<u32>,
}

#[derive(Clone, Copy, Default)]
struct Grid {
    lat0: f64,
    lon0: f64,
    cell: f64,
    rows: u32,
    cols: u32,
}

/// A position on a road segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snap {
    pub seg: u32,
    /// Fraction of the way from `a` to `b`.
    pub ratio: f64,
    /// 1e-6 degrees.
    pub lat: i32,
    pub lon: i32,
    /// Metres from the requested point.
    pub off: f64,
    /// Which directions of travel may be used here.
    pub to_b: bool,
    pub to_a: bool,
    /// Set when this is a road node, free to leave and reach in any direction.
    pub node: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Approach {
    #[default]
    Unrestricted,
    /// Arrive and leave with the place on the kerb side.
    Curb,
    Opposite,
}

/// Which segments a point may snap to.
#[derive(Clone, Copy, Debug)]
pub struct SnapRules {
    pub radius: f64,
    /// Direction of travel and tolerance, in degrees.
    pub bearing: Option<(f64, f64)>,
    pub approach: Approach,
    /// Also ferries and the like, where trips don't normally start.
    pub any: bool,
    /// Also roads without a connection to the main network.
    pub cut_off: bool,
    /// Way flags to stay off.
    pub exclude: u16,
}

impl Default for SnapRules {
    fn default() -> Self {
        SnapRules { radius: f64::INFINITY, bearing: None, approach: Approach::Unrestricted, any: false, cut_off: false, exclude: 0 }
    }
}

/// Closer to a road node than this is at the node.
const AT_NODE_M: f64 = 0.25;

pub const EARTH_M: f64 = 6_371_000.0;

/// Metres per degree of latitude and longitude around a latitude, on the
/// WGS 84 ellipsoid (as OSRM has it, from Mapbox's cheap-ruler).
pub fn metres_per_degree(lat: f64) -> (f64, f64) {
    const EQUATOR_M: f64 = 6_378_137.0;
    const FLATTENING: f64 = 1.0 / 298.257223563;
    const E2: f64 = FLATTENING * (2.0 - FLATTENING);
    let cos = lat.to_radians().cos();
    let w2 = 1.0 / (1.0 - E2 * (1.0 - cos * cos));
    let m = EQUATOR_M.to_radians() * w2.sqrt();
    (m * w2 * (1.0 - E2), m * cos)
}

/// Metres between two positions in 1e-6 degrees.
pub fn metres(a: (i32, i32), b: (i32, i32)) -> f64 {
    let (dy, dx) = ((b.0 - a.0) as f64 / 1e6, (b.1 as f64 - a.1 as f64) / 1e6);
    // Flat enough for exact answers, as every stretch of road is.
    if dy.abs() < 1.0 && dx.abs() < 1.0 {
        let (my, mx) = metres_per_degree((a.0 as f64 + b.0 as f64) / 2e6);
        return (dy * my).hypot(dx * mx);
    }
    let rad = |v: i32| (v as f64 / 1e6).to_radians();
    let (la, lb) = (rad(a.0), rad(b.0));
    let (dla, dlo) = (lb - la, rad(b.1) - rad(a.1));
    let h = (dla / 2.0).sin().powi(2) + la.cos() * lb.cos() * (dlo / 2.0).sin().powi(2);
    2.0 * EARTH_M * h.sqrt().asin()
}

/// Compass bearing from `a` to `b`, 0 ≤ x < 360.
pub fn bearing(a: (i32, i32), b: (i32, i32)) -> f64 {
    let rad = |v: i32| (v as f64 / 1e6).to_radians();
    let (la, lb, dlo) = (rad(a.0), rad(b.0), rad(b.1) - rad(a.1));
    let (y, x) = (dlo.sin() * lb.cos(), la.cos() * lb.sin() - la.sin() * lb.cos() * dlo.cos());
    y.atan2(x).to_degrees().rem_euclid(360.0)
}

/// Smallest angle between two bearings.
pub fn angle_between(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

impl Streets {
    pub fn len(&self) -> usize {
        self.ends.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn position(&self, node: u32) -> (i32, i32) {
        self.pos[node as usize]
    }

    /// Segments at a road node: `(segment, node at the other end, whether the
    /// segment runs away from this node, i.e. a→b)`.
    pub fn at(&self, node: u32) -> impl Iterator<Item = (u32, u32, bool)> + '_ {
        let node = self.base[node as usize] as usize;
        let r = self.adj_head[node] as usize..self.adj_head[node + 1] as usize;
        self.adj[r].iter().map(|&x| {
            let (s, is_b) = (x >> 1, x & 1 == 1);
            let (a, b) = self.ends[s as usize];
            (s, if is_b { a } else { b }, !is_b)
        })
    }

    /// Travel seconds along a segment in the given direction.
    pub fn travel(&self, seg: u32, forward: bool) -> f32 {
        let (ab, ba) = self.secs[seg as usize];
        if forward { ab } else { ba }
    }

    /// The segment a route takes from road node `u` to its neighbour `v`:
    /// `(segment, forward)`. The fastest if there are several.
    pub fn between(&self, u: u32, v: u32) -> Option<(u32, bool)> {
        let v = self.base[v as usize];
        self.at(u)
            .filter(|&(_, w, _)| w == v)
            .map(|(s, _, f)| (s, f))
            .min_by(|&(s, f), &(t, g)| self.travel(s, f).total_cmp(&self.travel(t, g)))
    }

    pub fn text(&self, way: u32, what: Text) -> &str {
        let id = self.way_text[way as usize][what as usize] as usize;
        let r = self.text_off[id] as usize..self.text_off[id + 1] as usize;
        std::str::from_utf8(&self.text[r]).unwrap_or("")
    }
    pub fn name(&self, seg: u32) -> &str {
        self.text(self.way[seg as usize], Text::Name)
    }
    pub fn flags(&self, seg: u32) -> u16 {
        self.way_flags[self.way[seg as usize] as usize]
    }

    /// Whether traffic keeps left there.
    pub fn left_hand(&self, seg: u32) -> bool {
        self.left_hand || self.flags(seg) & flag::LEFT_HAND != 0
    }

    pub fn starts_plain(&self, seg: u32, to_b: bool) -> bool {
        self.seg_flags[seg as usize] & if to_b { seg::PLAIN_B } else { seg::PLAIN_A } != 0
    }

    /// The `k` nearest road positions, closest first.
    pub fn nearest(&self, lat: f64, lon: f64, k: usize, rules: &SnapRules) -> Vec<Snap> {
        let g = self.grid;
        let mut best: Vec<Snap> = Vec::new();
        if g.rows == 0 || k == 0 {
            return best;
        }
        // Work in metres on a plane through the point.
        let (my, mx) = metres_per_degree(lat.clamp(-89.0, 89.0));
        let (row, col) = (((lat - g.lat0) / g.cell).floor(), ((lon - g.lon0) / g.cell).floor());
        let (r0, c0) = (row.clamp(0.0, g.rows as f64 - 1.0) as i64, col.clamp(0.0, g.cols as f64 - 1.0) as i64);
        // Distance to the nearest unvisited cell, once rings 0..=ring are done.
        let reach = |ring: i64| {
            let y0 = g.lat0 + (r0 - ring) as f64 * g.cell;
            let x0 = g.lon0 + (c0 - ring) as f64 * g.cell;
            let side = (2 * ring + 1) as f64 * g.cell;
            // Rings only grow over cells that exist; outside there is nothing.
            let edge = |at: f64, lo: f64, lo_open: bool, hi_open: bool, m: f64| {
                let a = if lo_open { ((at - lo) * m).max(0.0) } else { f64::INFINITY };
                let b = if hi_open { ((lo + side - at) * m).max(0.0) } else { f64::INFINITY };
                a.min(b)
            };
            edge(lat, y0, r0 - ring > 0, r0 + ring + 1 < g.rows as i64, my)
                .min(edge(lon, x0, c0 - ring > 0, c0 + ring + 1 < g.cols as i64, mx))
        };
        let mut ring = 0i64;
        loop {
            for r in (r0 - ring).max(0)..=(r0 + ring).min(g.rows as i64 - 1) {
                let whole = r == r0 - ring || r == r0 + ring;
                let step = if whole || ring == 0 { 1 } else { 2 * ring };
                let mut c = c0 - ring;
                while c <= c0 + ring {
                    if (0..g.cols as i64).contains(&c) {
                        let cell = (r * g.cols as i64 + c) as usize;
                        let range = self.cell_head[cell] as usize..self.cell_head[cell + 1] as usize;
                        for &s in &self.cell_segs[range] {
                            let limit = if best.len() == k { best[k - 1].off } else { rules.radius };
                            if let Some(snap) = self.project(s, lat, lon, mx, my, limit, rules) {
                                if best.iter().any(|b| b.seg == s) {
                                    continue;
                                }
                                let at = best.partition_point(|b| b.off <= snap.off);
                                best.insert(at, snap);
                                best.truncate(k);
                            }
                        }
                    }
                    c += step;
                }
            }
            let next = reach(ring);
            if next == f64::INFINITY || next > rules.radius || (best.len() == k && best[k - 1].off <= next) {
                return best;
            }
            ring += 1;
        }
    }

    /// Closest position on segment `s`, if within `limit` metres and allowed.
    fn project(&self, s: u32, lat: f64, lon: f64, mx: f64, my: f64, limit: f64, rules: &SnapRules) -> Option<Snap> {
        if !rules.cut_off && self.seg_flags[s as usize] & seg::MAIN == 0 {
            return None;
        }
        let (a, b) = self.ends[s as usize];
        let (pa, pb) = (self.pos[a as usize], self.pos[b as usize]);
        let (ax, ay) = ((pa.1 as f64 / 1e6 - lon) * mx, (pa.0 as f64 / 1e6 - lat) * my);
        let (bx, by) = ((pb.1 as f64 / 1e6 - lon) * mx, (pb.0 as f64 / 1e6 - lat) * my);
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = dx * dx + dy * dy;
        // The nearest place as on a sphere, how far as on the ellipsoid; that
        // is a few centimetres off and the way OSRM has it.
        let x2 = (my / mx * lat.to_radians().cos()).powi(2);
        let across = dx * dx * x2 + dy * dy;
        let mut ratio = if across > 0.0 { (-(ax * dx * x2 + ay * dy) / across).clamp(0.0, 1.0) } else { 0.0 };
        // Within a hand's breadth of a junction is at the junction.
        let near = AT_NODE_M / len2.sqrt().max(AT_NODE_M);
        if ratio.min(1.0 - ratio) <= near {
            ratio = ratio.round();
        }
        let (x, y) = (ax + ratio * dx, ay + ratio * dy);
        let off = x.hypot(y);
        if off > limit {
            return None;
        }
        let flags = self.flags(s);
        if flags & rules.exclude != 0 || (!rules.any && flags & flag::FERRY != 0) {
            return None;
        }
        let (ab, ba) = self.secs[s as usize];
        let (mut to_b, mut to_a) = (ab.is_finite(), ba.is_finite());
        if let Some((want, range)) = rules.bearing {
            let along = bearing(pa, pb);
            to_b &= angle_between(along, want) <= range;
            to_a &= angle_between(along + 180.0, want) <= range;
        }
        if rules.approach != Approach::Unrestricted && to_a && to_b && off > 0.0 {
            // Which side of a→b the point is on.
            let right = dx * -ay - dy * -ax < 0.0;
            let kerb_to_b = right != self.left_hand(s);
            let want_b = kerb_to_b == (rules.approach == Approach::Curb);
            (to_b, to_a) = (want_b, !want_b);
        }
        if !to_a && !to_b {
            return None;
        }
        let mix = |p: i32, q: i32| (p as f64 + (q as f64 - p as f64) * ratio).round() as i32;
        let at_ends = self.seg_flags[s as usize];
        let free = rules.bearing.is_none() && rules.approach == Approach::Unrestricted;
        let node = match ratio {
            0.0 if free && at_ends & seg::NODE_A != 0 => Some(a),
            1.0 if free && at_ends & seg::NODE_B != 0 => Some(b),
            _ => None,
        };
        Some(Snap { node, seg: s, ratio, lat: mix(pa.0, pb.0), lon: mix(pa.1, pb.1), off, to_b, to_a })
    }

    /// The small network a segment belongs to; none if it is the main one.
    pub fn small_network(&self, seg: u32) -> Option<u32> {
        self.small.binary_search(&seg).ok().map(|i| self.small_net[i])
    }

    /// Segments in a bounding box, in 1e-6 degrees.
    pub fn in_box(&self, south: i32, west: i32, north: i32, east: i32) -> Vec<u32> {
        let g = self.grid;
        let cell = |v: i32, lo: f64, n: u32| (((v as f64 / 1e6 - lo) / g.cell).floor()).clamp(0.0, n as f64 - 1.0) as usize;
        let mut out = Vec::new();
        if g.rows == 0 {
            return out;
        }
        for r in cell(south, g.lat0, g.rows)..=cell(north, g.lat0, g.rows) {
            for c in cell(west, g.lon0, g.cols)..=cell(east, g.lon0, g.cols) {
                let i = r * g.cols as usize + c;
                out.extend_from_slice(&self.cell_segs[self.cell_head[i] as usize..self.cell_head[i + 1] as usize]);
            }
        }
        out.sort_unstable();
        out.dedup();
        out.retain(|&s| {
            let (a, b) = self.ends[s as usize];
            let (p, q) = (self.pos[a as usize], self.pos[b as usize]);
            p.0.max(q.0) >= south && p.0.min(q.0) <= north && p.1.max(q.1) >= west && p.1.min(q.1) <= east
        });
        out
    }
}

/// What the OSM parser hands over, in parse order.
#[derive(Default)]
pub struct Parsed {
    pub base: Big<u32>,
    pub pos: Big<(i32, i32)>,
    pub osm_id: Big<i64>,
    pub ends: Big<(u32, u32)>,
    pub secs: Big<(f32, f32)>,
    pub metres: Big<f32>,
    pub way: Big<u32>,
    pub way_id: Vec<i64>,
    /// Numbers of texts in `texts`.
    pub way_text: Vec<[u32; TEXTS]>,
    pub texts: Texts,
    pub way_flags: Vec<u16>,
    pub way_class: Vec<u8>,
    pub left_hand: bool,
    pub data_version: String,
}

/// Texts, every one stored once. Number 0 is none.
pub struct Texts {
    ids: HashMap<Box<str>, u32>,
    off: Vec<u32>,
    text: Vec<u8>,
}

impl Default for Texts {
    fn default() -> Texts {
        Texts { ids: HashMap::from([("".into(), 0)]), off: vec![0, 0], text: Vec::new() }
    }
}

impl Texts {
    pub fn add(&mut self, text: &str) -> u32 {
        if let Some(&id) = self.ids.get(text) {
            return id;
        }
        let id = self.ids.len() as u32;
        self.ids.insert(text.into(), id);
        self.text.extend_from_slice(text.as_bytes());
        self.off.push(self.text.len() as u32);
        id
    }
}

/// Where in a file the travel times are.
#[cfg(feature = "native")]
pub(crate) fn secs_at(path: &std::path::Path) -> std::io::Result<usize> {
    use std::io::Read;
    /// Which of the parts, as `save` writes them.
    const SECS: usize = 5;
    let mut head = vec![0; MAGIC.len() + 8 * PARTS];
    std::fs::File::open(path)?.read_exact(&mut head)?;
    let lens = head[MAGIC.len()..].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize);
    Ok(head.len() + lens.take(SECS).map(|n| n.next_multiple_of(8)).sum::<usize>())
}

impl Parsed {
    /// Turn into the stored form. `new_id` is the node renumbering of `net`.
    pub fn finish(mut self, new_id: &[u32], net: &Net) -> Streets {
        let n = new_id.len();
        let mut base = Big::filled(0u32, n);
        let mut pos = Big::filled((0, 0), n);
        let mut osm_id = Big::filled(0i64, n);
        for old in 0..n {
            let (new, b) = (new_id[old] as usize, self.base[old] as usize);
            base[new] = new_id[b];
            pos[new] = self.pos[b];
            osm_id[new] = self.osm_id[b];
        }
        (self.base, self.pos, self.osm_id) = Default::default();
        self.ends.iter_mut().for_each(|e| *e = (new_id[e.0 as usize], new_id[e.1 as usize]));
        let nets = networks(&net.graph);
        let (up, down) = core_reach(net, &nets);
        let mut sink: Big<u32> = (0..n as u32).collect();
        for v in 0..n {
            for (to, _, d) in net.out(v as u32) {
                if d == 0.0 && base[v] == v as u32 {
                    sink[v] = to;
                }
            }
        }
        // A road node is reachable if any of its copies is.
        let mut arrives = vec![false; n];
        for v in 0..n {
            arrives[base[v] as usize] |= down[v];
        }
        // A route starting on u→v may be in an access zone whose passers-by
        // get no way out; one that starts there does (see `turns`).
        let plain = |u: u32, v: u32| {
            net.head_of(u, v, &base).is_some_and(|(h, _)| {
                !up[h as usize] && up[v as usize] && net.out(h).any(|(_, _, d)| d != 0.0)
            })
        };
        let m = self.ends.len();
        let mut flags = Big::filled(0u8, m);
        let (mut small, mut small_net) = (Vec::new(), Vec::new());
        let mut adj_head = Big::filled(0u32, n + 1);
        for (s, &(x, y)) in self.ends.iter().enumerate() {
            if plain(x, y) {
                flags[s] |= seg::PLAIN_B;
            }
            if plain(y, x) {
                flags[s] |= seg::PLAIN_A;
            }
            let (ab, ba) = self.secs[s];
            // Driving off the end of the segment, which a barrier or a banned
            // turn there may prevent…
            let leaves = |u: u32, v: u32, plain: u8| match net.head_of(u, v, &base) {
                Some((h, _)) => up[h as usize] || flags[s] & plain != 0,
                None => up[v as usize],
            };
            // … and turning onto it from some way of getting to its start.
            let reached = |u: u32, v: u32| {
                let mut any = false;
                let mut open = false;
                let mut from = |x: u32| {
                    if net.head_of(x, v, &base).is_some() {
                        any = true;
                        open |= down[x as usize];
                    }
                };
                from(u);
                let t = sink[u as usize] as usize;
                if t != u as usize {
                    let r = net.reverse.head[t] as usize..net.reverse.head[t + 1] as usize;
                    net.reverse.edge_to[r].iter().for_each(|&x| from(x));
                }
                if any { open } else { arrives[u as usize] }
            };
            let leave = (ab.is_finite() && leaves(x, y, seg::PLAIN_B)) || (ba.is_finite() && leaves(y, x, seg::PLAIN_A));
            let reach = (ab.is_finite() && reached(x, y)) || (ba.is_finite() && reached(y, x));
            if leave && reach {
                flags[s] |= seg::MAIN;
            } else if ab.is_finite() || ba.is_finite() {
                small.push(s as u32);
                // Between two of them, a network of its own.
                let (p, q) = (nets[x as usize], nets[y as usize]);
                small_net.push(if p == q { p } else { (net.graph.n + s) as u32 });
            }
            for (v, bit) in [(x, seg::NODE_A), (y, seg::NODE_B)] {
                if up[v as usize] && arrives[v as usize] {
                    flags[s] |= bit;
                }
            }
            adj_head[x as usize + 1] += 1;
            adj_head[y as usize + 1] += 1;
        }
        for i in 0..n {
            adj_head[i + 1] += adj_head[i];
        }
        let mut cur = Big::copy(&adj_head);
        let mut adj = Big::filled(0u32, 2 * m);
        for (s, &(x, y)) in self.ends.iter().enumerate() {
            for (v, bit) in [(x, 0), (y, 1)] {
                adj[cur[v as usize] as usize] = (s as u32) << 1 | bit;
                cur[v as usize] += 1;
            }
        }
        let (grid, cell_head, cell_segs) = index(&self.ends, &pos, |s| self.secs[s].0.is_finite() || self.secs[s].1.is_finite());

        Streets {
            base: base.into(),
            sink: sink.into(),
            pos: pos.into(),
            osm_id: osm_id.into(),
            ends: self.ends.into(),
            secs: self.secs.into(),
            metres: self.metres.into(),
            way: self.way.into(),
            seg_flags: flags.into(),
            adj_head: adj_head.into(),
            adj: adj.into(),
            cell_head: cell_head.into(),
            cell_segs: cell_segs.into(),
            grid,
            way_id: self.way_id.into(),
            way_text: self.way_text.into(),
            way_flags: self.way_flags.into(),
            way_class: self.way_class.into(),
            text_off: self.texts.off.into(),
            text: self.texts.text.into(),
            left_hand: self.left_hand,
            data_version: self.data_version,
            profile: String::new(),
            small: small.into(),
            small_net: small_net.into(),
        }
    }
}

/// The road graph the hierarchy was built from: plain adjacency both ways.
pub struct Net {
    pub graph: CsrGraph,
    pub reverse: CsrGraph,
    /// Metres per edge of `graph`; exactly 0 for edges into sinks.
    pub dist: Buffer<f32>,
}

impl Default for Net {
    fn default() -> Self {
        let empty = || CsrGraph { n: 0, head: vec![0].into(), edge_to: Vec::new().into(), edge_w: Vec::new().into() };
        Net { graph: empty(), reverse: empty(), dist: Vec::new().into() }
    }
}

impl Net {
    /// Recover it from a hierarchy: its edges that aren't shortcuts.
    pub fn from_ch(ch: &crate::ch::ContractionHierarchy, inv_perm: &[u32]) -> Net {
        let n = ch.graph_fwd.n;
        let plain = |g: &CsrGraph, via: &[u32], dist: &[f32]| {
            let (mut head, mut to, mut w, mut d) = (vec![0u32], Vec::new(), Vec::new(), Vec::new());
            for v in 0..n {
                let u = ch.perm[v] as usize;
                for k in g.head[u] as usize..g.head[u + 1] as usize {
                    if via[k] == u32::MAX {
                        to.push(inv_perm[g.edge_to[k] as usize]);
                        w.push(g.edge_w[k]);
                        d.push(dist.get(k).copied().unwrap_or(1.0));
                    }
                }
                head.push(to.len() as u32);
            }
            (CsrGraph { n, head: head.into(), edge_to: to.into(), edge_w: w.into() }, d)
        };
        let (graph, dist) = plain(&ch.graph_fwd, &ch.via_fwd, &ch.edge_dist_fwd);
        let (reverse, _) = plain(&ch.graph_bwd, &ch.via_bwd, &ch.edge_dist_bwd);
        Net { graph, reverse, dist: dist.into() }
    }

    /// Edges out of `v`: `(to, seconds, metres)`.
    pub fn out(&self, v: u32) -> impl Iterator<Item = (u32, f32, f32)> + '_ {
        let r = self.graph.head[v as usize] as usize..self.graph.head[v as usize + 1] as usize;
        r.map(|k| (self.graph.edge_to[k], self.graph.edge_w[k], self.dist[k]))
    }

    /// Where driving from node `u` along its road to `v` leads: `v` or a copy
    /// of it, and the seconds it takes (with any wait there).
    pub fn head_of(&self, u: u32, v: u32, base: &[u32]) -> Option<(u32, f32)> {
        self.out(u)
            .filter(|&(to, _, d)| d != 0.0 && base[to as usize] == v)
            .map(|(to, w, _)| (to, w))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Street map for a graph that came without one: no names or signs.
    pub fn streets(&self, coords: &[(f32, f32)]) -> Streets {
        let n = self.graph.n;
        let mut base: Vec<u32> = (0..n as u32).collect();
        let mut sinks: HashMap<u32, u32> = HashMap::new();
        for v in 0..n as u32 {
            for (to, w, d) in self.out(v) {
                if d == 0.0 && w.to_bits() == 0 {
                    base[to as usize] = v;
                    sinks.insert(to, v);
                }
            }
        }
        for v in 0..n as u32 {
            for (to, w, d) in self.out(v) {
                if d == 0.0 && w.to_bits() != 0 {
                    base[v as usize] = sinks.get(&to).copied().unwrap_or(v);
                }
            }
        }
        let mut roads: HashMap<(u32, u32), (f32, f32, f32)> = HashMap::new();
        for v in 0..n as u32 {
            for (to, w, d) in self.out(v) {
                let (a, b) = (base[v as usize], base[to as usize]);
                if a == b {
                    continue;
                }
                let e = roads.entry((a.min(b), a.max(b))).or_insert((f32::INFINITY, f32::INFINITY, d));
                let slot = if a < b { &mut e.0 } else { &mut e.1 };
                *slot = slot.min(w);
            }
        }
        let mut roads: Vec<_> = roads.into_iter().collect();
        roads.sort_unstable_by_key(|r| r.0);
        let micro = |v: f32| (v as f64 * 1e6).round() as i32;
        let ids: Vec<u32> = (0..n as u32).collect();
        Parsed {
            pos: coords.iter().map(|&(la, lo)| (micro(la), micro(lo))).collect(),
            osm_id: vec![0; n].into(),
            ends: roads.iter().map(|r| r.0).collect(),
            secs: roads.iter().map(|r| (r.1.0, r.1.1)).collect(),
            metres: roads.iter().map(|r| r.1.2).collect(),
            way: vec![0; roads.len()].into(),
            way_id: vec![0],
            way_text: vec![Default::default()],
            way_flags: vec![0],
            way_class: vec![5],
            base: base.into(),
            ..Default::default()
        }
        .finish(&ids, self)
    }
}

/// Strongly connected component of every node (Tarjan's algorithm, without
/// recursion): inside one, every place can be reached from every other.
pub(crate) fn networks(g: &CsrGraph) -> Big<u32> {
    let mut comp = Big::filled(NONE, g.n);
    let (mut order, mut low) = (Big::filled(NONE, g.n), Big::filled(0u32, g.n));
    let (mut time, mut found) = (0, 0);
    let mut open: Vec<u32> = Vec::new();
    let mut stack: Vec<(u32, u32)> = Vec::new();
    for root in 0..g.n as u32 {
        if order[root as usize] != NONE {
            continue;
        }
        stack.push((root, g.head[root as usize]));
        while let Some(&mut (v, ref mut k)) = stack.last_mut() {
            let i = v as usize;
            if order[i] == NONE {
                (order[i], low[i]) = (time, time);
                time += 1;
                open.push(v);
            }
            if *k < g.head[i + 1] {
                let w = g.edge_to[*k as usize];
                *k += 1;
                if order[w as usize] == NONE {
                    stack.push((w, g.head[w as usize]));
                } else if comp[w as usize] == NONE {
                    low[i] = low[i].min(order[w as usize]);
                }
                continue;
            }
            stack.pop();
            if let Some(&(up, _)) = stack.last() {
                low[up as usize] = low[up as usize].min(low[i]);
            }
            if low[i] == order[i] {
                while let Some(w) = open.pop() {
                    comp[w as usize] = found;
                    if w == v {
                        break;
                    }
                }
                found += 1;
            }
        }
    }
    comp
}

/// Per node: can it reach, and be reached from, a network worth driving in?
/// Those are the ones with 1000 stretches of road between junctions, one per
/// direction — OSRM's measure — or the largest if there are none: there may be
/// several, on islands, but a fenced-off yard isn't one.
fn core_reach(net: &Net, nets: &[u32]) -> (Vec<bool>, Vec<bool>) {
    const STRETCHES: u32 = 1000;
    let (g, rev) = (&net.graph, &net.reverse);
    let mut size = vec![0u32; nets.iter().max().map_or(0, |&m| m as usize + 1)];
    let mut around: Vec<u32> = Vec::new();
    for v in 0..g.n {
        around.clear();
        let out = net.out(v as u32).filter(|e| e.2 != 0.0).map(|e| e.0);
        around.extend(out);
        let leaving = around.len() as u32;
        around.extend_from_slice(&rev.edge_to[rev.head[v] as usize..rev.head[v + 1] as usize]);
        around.sort_unstable();
        around.dedup();
        // Two neighbours: just a bend in the road.
        if around.len() != 2 {
            size[nets[v] as usize] += leaving;
        }
    }
    let largest = size.iter().copied().max().unwrap_or(0);
    let main = |v: usize| size[nets[v] as usize] >= STRETCHES.min(largest);
    let sweep = |g: &CsrGraph| {
        let mut seen: Vec<bool> = (0..g.n).map(main).collect();
        let mut stack: Vec<u32> = (0..g.n as u32).filter(|&v| seen[v as usize]).collect();
        while let Some(v) = stack.pop() {
            for k in g.head[v as usize] as usize..g.head[v as usize + 1] as usize {
                let w = g.edge_to[k];
                if !std::mem::replace(&mut seen[w as usize], true) {
                    stack.push(w);
                }
            }
        }
        seen
    };
    (sweep(rev), sweep(g))
}

fn index(ends: &[(u32, u32)], pos: &[(i32, i32)], keep: impl Fn(usize) -> bool) -> (Grid, Vec<u32>, Vec<u32>) {
    let kept: Vec<u32> = (0..ends.len()).filter(|&s| keep(s)).map(|s| s as u32).collect();
    if kept.is_empty() {
        return (Grid::default(), vec![0], Vec::new());
    }
    let (mut lo, mut hi) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
    for &s in &kept {
        for v in [ends[s as usize].0, ends[s as usize].1] {
            let p = pos[v as usize];
            lo = (lo.0.min(p.0), lo.1.min(p.1));
            hi = (hi.0.max(p.0), hi.1.max(p.1));
        }
    }
    let (h, w) = ((hi.0 - lo.0) as f64 / 1e6, (hi.1 as f64 - lo.1 as f64) / 1e6);
    let cell = (h * w / (kept.len() as f64 / 4.0)).sqrt().clamp(0.0005, 0.05);
    let grid = Grid {
        lat0: lo.0 as f64 / 1e6,
        lon0: lo.1 as f64 / 1e6,
        cell,
        rows: (h / cell) as u32 + 1,
        cols: (w / cell) as u32 + 1,
    };
    // Every cell the segment's bounding box touches; segments are short.
    let cells = |s: u32| {
        let (a, b) = ends[s as usize];
        let (p, q) = (pos[a as usize], pos[b as usize]);
        let at = |v: i32, lo: f64, n: u32| (((v as f64 / 1e6 - lo) / cell) as u32).min(n - 1);
        let r = at(p.0.min(q.0), grid.lat0, grid.rows)..=at(p.0.max(q.0), grid.lat0, grid.rows);
        let c = at(p.1.min(q.1), grid.lon0, grid.cols)..=at(p.1.max(q.1), grid.lon0, grid.cols);
        r.flat_map(move |r| c.clone().map(move |c| (r * grid.cols + c) as usize))
    };
    let mut head = vec![0u32; (grid.rows * grid.cols) as usize + 1];
    for &s in &kept {
        cells(s).for_each(|c| head[c + 1] += 1);
    }
    for i in 1..head.len() {
        head[i] += head[i - 1];
    }
    let mut cur = head.clone();
    let mut items = vec![0u32; *head.last().unwrap() as usize];
    for &s in &kept {
        cells(s).for_each(|c| {
            items[cur[c] as usize] = s;
            cur[c] += 1;
        });
    }
    (grid, head, items)
}

/// Where each array comes from when loading.
enum Source<'a> {
    #[cfg(feature = "native")]
    Map(&'a Arc<Mmap>),
    Bytes(&'a [u8]),
}

fn invalid(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("streets: {what}"))
}

impl Streets {
    #[cfg(feature = "native")]
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        fn raw<T>(v: &[T]) -> &[u8] {
            // Safety: only called with padding-free integer/float data.
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
        }
        let g = self.grid;
        let meta = [g.lat0, g.lon0, g.cell, g.rows as f64, g.cols as f64, self.left_hand as u8 as f64];
        let parts: [&[u8]; PARTS] = [
            raw(&meta),
            raw(&self.base),
            raw(&self.pos),
            raw(&self.osm_id),
            raw(&self.ends),
            raw(&self.secs),
            raw(&self.metres),
            raw(&self.way),
            raw(&self.seg_flags),
            raw(&self.adj_head),
            raw(&self.adj),
            raw(&self.cell_head),
            raw(&self.cell_segs),
            raw(&self.way_id),
            raw(&self.way_text),
            raw(&self.way_flags),
            raw(&self.way_class),
            raw(&self.text_off),
            raw(&self.text),
            raw(&self.sink),
            self.data_version.as_bytes(),
            self.profile.as_bytes(),
            raw(&self.small),
            raw(&self.small_net),
        ];
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
        w.write_all(MAGIC)?;
        for p in &parts {
            w.write_all(&(p.len() as u64).to_le_bytes())?;
        }
        for p in &parts {
            w.write_all(p)?;
            w.write_all(&[0; 8][..(8 - p.len() % 8) % 8])?;
        }
        w.flush()
    }

    #[cfg(feature = "native")]
    pub fn load_mmap(path: &std::path::Path, nodes: usize) -> std::io::Result<Streets> {
        let map = Arc::new(unsafe { Mmap::map(&std::fs::File::open(path)?)? });
        Streets::load(Source::Map(&map), &map, nodes)
    }

    pub fn load_bytes(bytes: &[u8], nodes: usize) -> std::io::Result<Streets> {
        Streets::load(Source::Bytes(bytes), bytes, nodes)
    }

    fn load(source: Source, bytes: &[u8], nodes: usize) -> std::io::Result<Streets> {
        let mut offset = 8 + PARTS * 8;
        if bytes.len() < offset || &bytes[..8] != MAGIC {
            return Err(invalid("not a streets file, or from another version"));
        }
        let mut parts = [(0usize, 0usize); PARTS];
        for (i, p) in parts.iter_mut().enumerate() {
            let len = u64::from_le_bytes(bytes[8 + i * 8..16 + i * 8].try_into().unwrap()) as usize;
            *p = (offset, len);
            offset = len.checked_add(offset + (8 - len % 8) % 8).ok_or_else(|| invalid("bad header"))?;
        }
        if offset > bytes.len() {
            return Err(invalid("file is truncated"));
        }
        fn part<T>(source: &Source, (offset, len): (usize, usize)) -> Buffer<T> {
            let count = len / size_of::<T>();
            match source {
                #[cfg(feature = "native")]
                Source::Map(m) => Buffer::from_mmap(Arc::clone(m), offset, count),
                Source::Bytes(b) => Buffer::from_bytes_copy(b, offset, count),
            }
        }
        let string = |(at, len): (usize, usize)| String::from_utf8_lossy(&bytes[at..at + len]).into_owned();
        let s = &source;
        let meta: Buffer<f64> = part(s, parts[0]);
        let out = Streets {
            base: part(s, parts[1]),
            pos: part(s, parts[2]),
            osm_id: part(s, parts[3]),
            ends: part(s, parts[4]),
            secs: part(s, parts[5]),
            metres: part(s, parts[6]),
            way: part(s, parts[7]),
            seg_flags: part(s, parts[8]),
            adj_head: part(s, parts[9]),
            adj: part(s, parts[10]),
            cell_head: part(s, parts[11]),
            cell_segs: part(s, parts[12]),
            way_id: part(s, parts[13]),
            way_text: part(s, parts[14]),
            way_flags: part(s, parts[15]),
            way_class: part(s, parts[16]),
            text_off: part(s, parts[17]),
            text: part(s, parts[18]),
            sink: part(s, parts[19]),
            grid: Grid { lat0: meta[0], lon0: meta[1], cell: meta[2], rows: meta[3] as u32, cols: meta[4] as u32 },
            left_hand: meta[5] != 0.0,
            data_version: string(parts[20]),
            profile: string(parts[21]),
            small: part(s, parts[22]),
            small_net: part(s, parts[23]),
        };
        if out.base.len() != nodes {
            return Err(invalid("belongs to a different map build"));
        }
        Ok(out)
    }
}

//! Route objects: legs, geometry, annotations.

use crate::Mode;
use crate::json::Json;
use crate::params::{Geometries, Overview, Params, Place, annotate};
use crate::steps::{self, Step};
use dijeng::places::{Leg, Piece};
use dijeng::routing::RoutingService;
use dijeng::streets::{Snap, Text};

pub struct Route {
    pub secs: f64,
    pub metres: f64,
    pub legs: Vec<RouteLeg>,
    pub overview: Option<Vec<(i32, i32)>>,
}

/// How much to find out about a leg.
#[derive(Clone, Copy, PartialEq)]
enum Detail {
    Lengths,
    Line,
    All,
}

/// What happens between two waypoints.
pub struct RouteLeg {
    pub secs: f64,
    pub metres: f64,
    /// Positions; one more than there are pieces.
    pub line: Vec<(i32, i32)>,
    pub pieces: Vec<Piece>,
    /// OSM ids of the nodes at (or, at the ends, just beyond) `line`.
    pub nodes: Vec<i64>,
    pub summary: String,
    pub steps: Vec<Step>,
}

impl Route {
    /// `legs`: per leg of the route, the parts it was computed in. `places`
    /// tells which side of the road the stops are on.
    pub fn new(svc: &RoutingService, mode: Mode, legs: &[Vec<Leg>], places: &[Place], p: &Params) -> Route {
        let input = |s: &Snap| places.iter().find(|q| q.snap == *s).map(|q| q.input);
        // Lengths alone don't need the path taken apart, a line only half.
        let detail = match p.overview {
            _ if p.steps || p.annotations != 0 => Detail::All,
            Overview::None => Detail::Lengths,
            _ => Detail::Line,
        };
        let legs: Vec<RouteLeg> = legs
            .iter()
            .map(|parts| {
                let ends = if p.steps { (input(&parts[0].from), input(&parts[parts.len() - 1].to)) } else { (None, None) };
                RouteLeg::new(svc, mode, parts, detail, p.steps, ends)
            })
            .collect();
        let overview = match p.overview {
            Overview::None => None,
            full => Some(join(&legs, full == Overview::Simplified)),
        };
        Route { secs: legs.iter().map(|l| l.secs).sum(), metres: legs.iter().map(|l| l.metres).sum(), legs, overview }
    }

    pub fn write(&self, j: &mut Json, p: &Params, confidence: Option<f64>) {
        j.open('{');
        if let Some(c) = confidence {
            j.key("confidence").num(c);
        }
        if let Some(line) = &self.overview {
            geometry(j.key("geometry"), line, p.geometries);
        }
        j.key("legs").open('[');
        for l in &self.legs {
            l.write(j, p);
        }
        j.close(']');
        j.key("distance").tenth(self.metres).key("duration").tenth(self.secs);
        j.key("weight_name").str("duration").key("weight").tenth(self.secs).close('}');
    }
}

fn tenth(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

impl RouteLeg {
    fn new(
        svc: &RoutingService,
        mode: Mode,
        parts: &[Leg],
        detail: Detail,
        with_steps: bool,
        inputs: (Option<(i32, i32)>, Option<(i32, i32)>),
    ) -> RouteLeg {
        let st = &svc.streets;
        // Rounded first, so that legs add up to the route.
        let mut leg = RouteLeg {
            secs: tenth(parts.iter().map(|l| l.secs as f64).sum()),
            metres: tenth(parts.iter().map(|l| l.metres as f64).sum()),
            line: Vec::new(),
            pieces: Vec::new(),
            nodes: Vec::new(),
            summary: String::new(),
            steps: Vec::new(),
        };
        if detail == Detail::Lengths {
            return leg;
        }
        let (from, to) = (&parts[0].from, &parts[parts.len() - 1].to);
        leg.line.push((from.lat, from.lon));
        if detail == Detail::Line {
            for part in parts {
                svc.line(part, &mut leg.line);
            }
            if leg.line.len() == 1 {
                leg.line.push((to.lat, to.lon));
            }
            return leg;
        }
        for part in parts {
            for piece in svc.pieces(part) {
                leg.line.push(piece.to);
                leg.pieces.push(piece);
            }
        }
        let id = |n: u32| st.osm_id.get(st.base[n as usize] as usize).copied().unwrap_or(0);
        let ends = |p: &Piece| {
            let (a, b) = st.ends[p.seg as usize];
            if p.forward { (a, b) } else { (b, a) }
        };
        match leg.pieces.first() {
            Some(p) => {
                leg.nodes.push(id(ends(p).0));
                leg.nodes.extend(leg.pieces.iter().map(|p| id(ends(p).1)));
            }
            None => {
                // Going nowhere still has a beginning and an end.
                leg.line.push((to.lat, to.lon));
                let (a, b) = st.ends[from.seg as usize];
                leg.nodes = vec![id(a), id(b)];
            }
        }
        if with_steps {
            leg.steps = steps::steps(svc, mode, &leg.line, &leg.pieces, from, to, inputs);
            leg.summary = summary(svc, &leg.pieces);
        }
        leg
    }

    fn write(&self, j: &mut Json, p: &Params) {
        j.open('{').key("summary").str(&self.summary);
        j.key("weight").tenth(self.secs).key("duration").tenth(self.secs);
        j.key("steps").open('[');
        for s in &self.steps {
            s.write(j, &self.line, p.geometries);
        }
        j.close(']').key("distance").tenth(self.metres);
        if p.annotations != 0 {
            self.annotation(j.key("annotation"), p.annotations);
        }
        j.close('}');
    }

    fn annotation(&self, j: &mut Json, kinds: u8) {
        // One entry per stretch between two positions, of which there is
        // always at least one.
        let none = self.pieces.is_empty() as usize;
        let list = |j: &mut Json, bit: u8, name: &str, value: &dyn Fn(&Piece) -> f64| {
            if kinds & bit != 0 {
                j.key(name).open('[');
                self.pieces.iter().for_each(|p| { j.num(value(p)); });
                (0..none).for_each(|_| { j.int(0); });
                j.close(']');
            }
        };
        j.open('{');
        list(j, annotate::SPEED, "speed", &|p| if p.secs > 0.0 { tenth(p.metres as f64 / p.secs as f64) } else { 0.0 });
        list(j, annotate::WEIGHT, "weight", &|p| tenth(p.secs as f64));
        list(j, annotate::DURATION, "duration", &|p| tenth(p.secs as f64));
        list(j, annotate::DATASOURCES, "datasources", &|_| 0.0);
        list(j, annotate::DISTANCE, "distance", &|p| (p.metres as f64 * 1e4).round() / 1e4);
        if kinds & annotate::NODES != 0 {
            j.key("nodes").open('[');
            self.nodes.iter().for_each(|&n| { j.int(n); });
            j.close(']');
        }
        if kinds & annotate::DATASOURCES != 0 {
            j.key("metadata").open('{').key("datasource_names").open('[');
            j.str("lua profile").close(']').close('}');
        }
        j.close('}');
    }
}

/// The two roads most time is spent on, in the order they are driven.
fn summary(svc: &RoutingService, pieces: &[Piece]) -> String {
    let st = &svc.streets;
    let mut roads: Vec<(&str, f32)> = Vec::new();
    for p in pieces {
        let way = st.way[p.seg as usize];
        let name = match st.text(way, Text::Name) {
            "" => st.text(way, Text::Ref),
            n => n,
        };
        if !name.is_empty() {
            match roads.iter_mut().find(|r| r.0 == name) {
                Some(r) => r.1 += p.secs,
                None => roads.push((name, p.secs)),
            }
        }
    }
    let mut by_time: Vec<usize> = (0..roads.len()).collect();
    by_time.sort_by(|&a, &b| roads[b].1.total_cmp(&roads[a].1));
    by_time.truncate(2);
    by_time.sort_unstable();
    by_time.iter().map(|&i| roads[i].0).collect::<Vec<_>>().join(", ")
}

pub fn geometry(j: &mut Json, line: &[(i32, i32)], kind: Geometries) {
    match kind {
        Geometries::GeoJson => {
            j.open('{').key("coordinates").open('[');
            line.iter().for_each(|&p| { j.at(p); });
            // A line needs two positions.
            if line.len() == 1 {
                j.at(line[0]);
            }
            j.close(']').key("type").str("LineString").close('}');
        }
        Geometries::Polyline => {
            j.str(&polyline(line, 10));
        }
        Geometries::Polyline6 => {
            j.str(&polyline(line, 1));
        }
    }
}

/// `unit`: how many 1e-6 degrees make one step of the encoding.
pub fn polyline(line: &[(i32, i32)], unit: i32) -> String {
    let mut out = String::with_capacity(line.len() * 5);
    let mut last = (0i64, 0i64);
    let round = |v: i32| (v as f64 / unit as f64).round() as i64;
    for &(lat, lon) in line {
        let now = (round(lat), round(lon));
        for d in [now.0 - last.0, now.1 - last.1] {
            let mut v = (d << 1) ^ (d >> 63);
            while v >= 0x20 {
                out.push(((v & 0x1f | 0x20) as u8 + 63) as char);
                v >>= 5;
            }
            out.push((v as u8 + 63) as char);
        }
        last = now;
    }
    out
}

/// Spherical mercator, in degrees × 1e6 like the positions themselves.
fn mercator(p: (i32, i32)) -> (f64, f64) {
    let lat = (p.0 as f64 / 1e6).clamp(-85.051_128, 85.051_128).to_radians();
    (p.1 as f64, (std::f64::consts::FRAC_PI_4 + lat / 2.0).tan().ln().to_degrees() * 1e6)
}

/// The whole route as one line, thinned to what can be seen when all of it
/// is on the screen.
fn join(legs: &[RouteLeg], simplify: bool) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = Vec::new();
    let mut tolerance = 0.0;
    if simplify {
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        let (mut south_west, mut north_east) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
        for p in legs.iter().flat_map(|l| &l.line) {
            south_west = (south_west.0.min(p.0), south_west.1.min(p.1));
            north_east = (north_east.0.max(p.0), north_east.1.max(p.1));
        }
        for q in [mercator(south_west), mercator(north_east)] {
            lo = (lo.0.min(q.0), lo.1.min(q.1));
            hi = (hi.0.max(q.0), hi.1.max(q.1));
        }
        // Zoom at which it fits a screen of 8×5 tiles, as OSRM has it.
        let tiles = ((hi.0 - lo.0) / 8.0).max((hi.1 - lo.1) / 5.0) / 360e6;
        let zoom = if tiles > 0.0 { (-tiles.log2()).clamp(1.0, 18.0).floor() } else { 1.0 };
        // Five pixels, squared.
        tolerance = (360e6 / 256.0 / zoom.exp2() * 5.0).powi(2);
    }
    for (i, l) in legs.iter().enumerate() {
        let line = if simplify { thin(&l.line, tolerance) } else { l.line.clone() };
        // Consecutive legs share a position.
        out.extend(&line[(i > 0) as usize..]);
    }
    out
}

/// Douglas–Peucker.
fn thin(line: &[(i32, i32)], tolerance: f64) -> Vec<(i32, i32)> {
    let flat: Vec<(f64, f64)> = line.iter().map(|&p| mercator(p)).collect();
    let mut keep = vec![false; line.len()];
    keep[0] = true;
    keep[line.len() - 1] = true;
    let mut todo = vec![(0, line.len() - 1)];
    while let Some((a, b)) = todo.pop() {
        let (p, q) = (flat[a], flat[b]);
        let d = (q.0 - p.0, q.1 - p.1);
        let len2 = d.0 * d.0 + d.1 * d.1;
        let mut worst = (tolerance, None);
        for i in a + 1..b {
            let r = (flat[i].0 - p.0, flat[i].1 - p.1);
            let t = if len2 > 0.0 { ((r.0 * d.0 + r.1 * d.1) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let off = (r.0 - t * d.0).powi(2) + (r.1 - t * d.1).powi(2);
            if off > worst.0 {
                worst = (off, Some(i));
            }
        }
        if let Some(i) = worst.1 {
            keep[i] = true;
            todo.extend([(a, i), (i, b)]);
        }
    }
    line.iter().zip(keep).filter(|k| k.1).map(|k| *k.0).collect()
}

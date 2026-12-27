//! Vector tiles of the road network with speeds, turns and nodes: OSRM's
//! debug tiles, layer for layer.

use dijeng::routing::RoutingService;
use dijeng::streets::{bearing, metres};
use std::collections::HashMap;

const EXTENT: f64 = 4096.0;
const BUFFER: f64 = 128.0;
/// From this zoom on there is room for turns.
const TURNS_ZOOM: u32 = 15;

/// Just enough protobuf.
#[derive(Default)]
struct Pbf(Vec<u8>);

impl Pbf {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn uint(&mut self, field: u32, v: u64) {
        self.varint((field << 3) as u64);
        self.varint(v);
    }
    fn bytes(&mut self, field: u32, v: &[u8]) {
        self.varint((field << 3 | 2) as u64);
        self.varint(v.len() as u64);
        self.0.extend_from_slice(v);
    }
    fn packed(&mut self, field: u32, v: &[u32]) {
        let mut p = Pbf::default();
        v.iter().for_each(|&x| p.varint(x as u64));
        self.bytes(field, &p.0);
    }
}

fn zigzag(v: i64) -> u32 {
    ((v << 1) ^ (v >> 63)) as u32
}

enum Value<'a> {
    Text(&'a str),
    Double(f64),
    Float(f32),
    Uint(u64),
    Sint(i64),
    Bool(bool),
}

/// A layer under construction; equal keys and values are stored once.
struct Layer {
    body: Pbf,
    keys: Vec<&'static str>,
    values: Vec<Vec<u8>>,
    known: HashMap<Vec<u8>, u32>,
}

impl Layer {
    fn new(name: &str) -> Layer {
        let mut body = Pbf::default();
        body.uint(15, 2);
        body.bytes(1, name.as_bytes());
        Layer { body, keys: Vec::new(), values: Vec::new(), known: HashMap::new() }
    }

    fn feature(&mut self, id: u64, kind: u64, geometry: &[u32], tags: &[(&'static str, Value)]) {
        let mut ids = Vec::with_capacity(tags.len() * 2);
        for (key, value) in tags {
            let k = self.keys.iter().position(|x| x == key).unwrap_or_else(|| {
                self.keys.push(key);
                self.keys.len() - 1
            });
            let mut v = Pbf::default();
            match *value {
                Value::Text(t) => v.bytes(1, t.as_bytes()),
                Value::Float(x) => {
                    v.varint(2 << 3 | 5);
                    v.0.extend_from_slice(&x.to_le_bytes());
                }
                Value::Double(x) => {
                    v.varint(3 << 3 | 1);
                    v.0.extend_from_slice(&x.to_le_bytes());
                }
                Value::Uint(x) => v.uint(5, x),
                Value::Sint(x) => v.uint(6, ((x << 1) ^ (x >> 63)) as u64),
                Value::Bool(x) => v.uint(7, x as u64),
            }
            let next = self.values.len() as u32;
            let values = &mut self.values;
            let at = *self.known.entry(v.0).or_insert_with_key(|v| {
                values.push(v.clone());
                next
            });
            ids.extend([k as u32, at]);
        }
        let mut f = Pbf::default();
        f.uint(1, id);
        f.packed(2, &ids);
        f.uint(3, kind);
        f.packed(4, geometry);
        self.body.bytes(2, &f.0);
    }

    fn finish(mut self, tile: &mut Pbf) {
        self.keys.iter().for_each(|k| self.body.bytes(3, k.as_bytes()));
        self.values.iter().for_each(|v| self.body.bytes(4, v));
        self.body.uint(5, EXTENT as u64);
        tile.bytes(3, &self.body.0);
    }
}

/// Clip a line to the tile and a margin (Liang–Barsky).
fn clip(a: (f64, f64), b: (f64, f64)) -> Option<((f64, f64), (f64, f64))> {
    let (lo, hi) = (-BUFFER, EXTENT + BUFFER);
    let d = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-d.0, a.0 - lo), (d.0, hi - a.0), (-d.1, a.1 - lo), (d.1, hi - a.1)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    let at = |t: f64| ((a.0 + t * d.0).round(), (a.1 + t * d.1).round());
    (t0 < t1).then(|| (at(t0), at(t1)))
}

pub fn encode(svc: &RoutingService, x: u32, y: u32, z: u32) -> Vec<u8> {
    let st = &svc.streets;
    let n = (1u64 << z) as f64;
    // Degrees → position within the tile.
    let place = |p: (i32, i32)| {
        let lat = (p.0 as f64 / 1e6).to_radians();
        let fx = (p.1 as f64 / 1e6 + 180.0) / 360.0;
        let fy = 0.5 - (std::f64::consts::FRAC_PI_4 + lat / 2.0).tan().ln() / std::f64::consts::TAU;
        (((fx * n - x as f64) * EXTENT).round(), ((fy * n - y as f64) * EXTENT).round())
    };
    let corner = |x: f64, y: f64| {
        let lat = (std::f64::consts::PI * (1.0 - 2.0 * y / n)).sinh().atan().to_degrees();
        ((lat * 1e6) as i32, ((x / n * 360.0 - 180.0) * 1e6) as i32)
    };
    let m = BUFFER / EXTENT;
    let (north, west) = corner(x as f64 - m, y as f64 - m);
    let (south, east) = corner(x as f64 + 1.0 + m, y as f64 + 1.0 + m);
    let segs = st.in_box(south, west, north, east);

    let mut tile = Pbf::default();
    let mut speeds = Layer::new("speeds");
    let mut id = 0;
    for &s in &segs {
        let (a, b) = st.ends[s as usize];
        for (from, to, forward) in [(a, b, true), (b, a, false)] {
            let secs = st.travel(s, forward) as f64;
            let line = clip(place(st.position(from)), place(st.position(to)));
            let (true, Some((p, q))) = (secs.is_finite() && secs > 0.0, line) else { continue };
            if p == q {
                continue;
            }
            id += 1;
            let speed = st.metres[s as usize] as f64 / secs;
            let rounded = |v: f64| (v * 10.0).round() / 10.0;
            let geometry =
                [9, zigzag(p.0 as i64), zigzag(p.1 as i64), 10, zigzag((q.0 - p.0) as i64), zigzag((q.1 - p.1) as i64)];
            speeds.feature(id, 2, &geometry, &[
                ("speed", Value::Uint((speed * 3.6).round().min(127.0) as u64)),
                ("is_small", Value::Bool(false)),
                ("datasource", Value::Text("lua profile")),
                ("weight", Value::Double(rounded(secs))),
                ("duration", Value::Double(rounded(secs))),
                ("name", Value::Text(st.name(s))),
                ("rate", Value::Double(rounded(speed))),
                ("is_startpoint", Value::Bool(true)),
            ]);
        }
    }
    speeds.finish(&mut tile);

    let mut nodes: Vec<u32> = segs.iter().flat_map(|&s| [st.ends[s as usize].0, st.ends[s as usize].1]).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let inside = |p: (f64, f64)| {
        let ok = |v: f64| (-BUFFER..=EXTENT + BUFFER).contains(&v);
        ok(p.0) && ok(p.1)
    };
    nodes.retain(|&v| inside(place(st.position(v))));
    let point = |v: u32| {
        let p = place(st.position(v));
        [9, zigzag(p.0 as i64), zigzag(p.1 as i64)]
    };

    if z >= TURNS_ZOOM {
        let mut turns = Layer::new("turns");
        let mut id = 0;
        for &v in &nodes {
            if st.at(v).count() < 3 {
                continue;
            }
            let here = st.position(v);
            for (s, u, away) in st.at(v) {
                // Coming in from `u`: whatever that leads to knows what's allowed.
                if !st.travel(s, !away).is_finite() {
                    continue;
                }
                let Some((at, w)) = svc.net.head_of(u, v, &st.base) else { continue };
                let coming = bearing(st.position(u), here);
                for (to, _, d) in svc.net.out(at) {
                    let to = st.base[to as usize];
                    if d == 0.0 || to == u || metres(here, st.position(to)) == 0.0 {
                        continue;
                    }
                    let angle = (bearing(here, st.position(to)) - coming + 540.0) % 360.0 - 180.0;
                    let wait = (w - st.travel(s, !away)).max(0.0);
                    id += 1;
                    turns.feature(id, 1, &point(v), &[
                        ("bearing_in", Value::Sint(coming.round() as i64)),
                        ("turn_angle", Value::Sint(angle.round() as i64)),
                        ("cost", Value::Float(wait)),
                        ("weight", Value::Float(wait)),
                        ("type", Value::Text("turn")),
                        ("modifier", Value::Text(crate::steps::modifier(angle))),
                    ]);
                }
            }
        }
        turns.finish(&mut tile);
    }

    let mut osm = Layer::new("osmnodes");
    for &v in &nodes {
        osm.feature(st.osm_id.get(v as usize).map_or(0, |&i| i as u64), 1, &point(v), &[]);
    }
    osm.finish(&mut tile);
    Layer::new("internal-nodes").finish(&mut tile);
    tile.0
}

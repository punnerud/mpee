//! Answers as flatbuffers, laid out as OSRM's `fbresult.fbs`: made from the
//! JSON, so that every service has both.

use flatbuffers::{FlatBufferBuilder, Follow, Push, UOffsetT, VOffsetT, WIPOffset};
use serde_json::Value;

type Fbb = FlatBufferBuilder<'static>;
type Ref = WIPOffset<UOffsetT>;

/// `struct Position`: longitude, latitude.
#[derive(Clone, Copy)]
#[repr(C)]
struct Position([f32; 2]);

/// `struct Uint64Pair`.
#[derive(Clone, Copy)]
#[repr(C)]
struct Pair([u64; 2]);

macro_rules! plain_struct {
    ($t:ty, $n:literal) => {
        impl Push for $t {
            type Output = $t;
            unsafe fn push(&self, dst: &mut [u8], _: usize) {
                for (to, v) in dst.chunks_exact_mut($n).zip(self.0) {
                    to.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        impl<'a> Follow<'a> for $t {
            type Inner = &'a [u8];
            unsafe fn follow(buf: &'a [u8], at: usize) -> &'a [u8] {
                &buf[at..at + 2 * $n]
            }
        }
    };
}
plain_struct!(Position, 4);
plain_struct!(Pair, 8);

/// A field of a table, whatever it refers to already written.
enum Field {
    F32(f32),
    F64(f64),
    U32(u32),
    U16(u16),
    U8(u8),
    Bool(bool),
    To(Ref),
    At(Position),
    Both(Pair),
}
use Field::*;

/// Fields by their place in the schema; what is absent has the default value.
fn table(b: &mut Fbb, fields: Vec<(VOffsetT, Option<Field>)>) -> Ref {
    let start = b.start_table();
    for (i, field) in fields {
        let slot = 4 + 2 * i;
        match field {
            None => {}
            Some(F32(v)) => b.push_slot(slot, v, 0.0),
            Some(F64(v)) => b.push_slot(slot, v, 0.0),
            Some(U32(v)) => b.push_slot(slot, v, 0),
            Some(U16(v)) => b.push_slot(slot, v, 0),
            Some(U8(v)) => b.push_slot(slot, v, 0),
            Some(Bool(v)) => b.push_slot(slot, v, false),
            Some(To(v)) => b.push_slot_always(slot, v),
            Some(At(v)) => b.push_slot_always(slot, v),
            Some(Both(v)) => b.push_slot_always(slot, v),
        }
    }
    WIPOffset::new(b.end_table(start).value())
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], |a| a)
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn float(v: &Value) -> Option<Field> {
    Some(F32(number(v) as f32))
}

fn double(v: &Value) -> Option<Field> {
    Some(F64(number(v)))
}

fn int(v: &Value) -> Option<Field> {
    v.as_u64().map(|v| U32(v as u32))
}

fn position(v: &Value) -> Position {
    Position([number(&v[0]) as f32, number(&v[1]) as f32])
}

fn text(b: &mut Fbb, v: &Value) -> Option<Field> {
    v.as_str().map(|s| To(WIPOffset::new(b.create_string(s).value())))
}

fn vector<T: Push<Output: 'static> + Copy>(b: &mut Fbb, v: &[T]) -> Option<Field> {
    Some(To(WIPOffset::new(b.create_vector(v).value())))
}

fn tables(b: &mut Fbb, v: &Value, each: impl Fn(&mut Fbb, &Value) -> Ref) -> Option<Field> {
    let all: Vec<Ref> = list(v).iter().map(|x| each(b, x)).collect();
    vector(b, &all)
}

fn texts(b: &mut Fbb, v: &Value) -> Option<Field> {
    tables(b, v, |b, s| WIPOffset::new(b.create_string(s.as_str().unwrap_or("")).value()))
}

/// Encoded polyline, or coordinates.
fn geometry(b: &mut Fbb, v: &Value) -> [Option<Field>; 2] {
    if v.is_object() {
        let line: Vec<Position> = list(&v["coordinates"]).iter().map(position).collect();
        return [None, vector(b, &line)];
    }
    [text(b, v), None]
}

const TURNS: [&str; 9] =
    ["none", "uturn", "sharp right", "right", "slight right", "straight", "slight left", "left", "sharp left"];

const MANEUVERS: [&str; 16] = [
    "turn", "new name", "depart", "arrive", "merge", "on ramp", "off ramp", "fork", "end of road", "continue",
    "roundabout", "rotary", "roundabout turn", "notification", "exit roundabout", "exit rotary",
];

fn code(of: &[&str], v: &Value) -> Option<Field> {
    let v = v.as_str()?;
    of.iter().position(|x| *x == v).map(|i| U8(i as u8))
}

fn waypoint(b: &mut Fbb, v: &Value) -> Ref {
    // A fix that isn't part of any matching.
    if v.is_null() {
        return table(b, vec![]);
    }
    let (hint, name) = (text(b, &v["hint"]), text(b, &v["name"]));
    let nodes = v["nodes"].as_array().map(|n| Both(Pair([number(&n[0]) as u64, number(&n[1]) as u64])));
    let fields = vec![
        (0, hint),
        (1, float(&v["distance"])),
        (2, name),
        (3, Some(At(position(&v["location"])))),
        (4, nodes),
        (5, int(&v["matchings_index"])),
        (6, int(&v["waypoint_index"])),
        (7, int(&v["alternatives_count"])),
        (8, int(&v["trips_index"])),
    ];
    table(b, fields)
}

fn intersection(b: &mut Fbb, v: &Value) -> Ref {
    let bearings: Vec<i16> = list(&v["bearings"]).iter().map(|x| number(x) as i16).collect();
    let entry: Vec<bool> = list(&v["entry"]).iter().map(|x| x == &Value::Bool(true)).collect();
    let (bearings, entry, classes) = (vector(b, &bearings), vector(b, &entry), texts(b, &v["classes"]));
    let lanes = tables(b, &v["lanes"], |b, lane| {
        let turn = |t: &Value| match code(&TURNS, t) {
            Some(U8(i)) => i,
            _ => 0,
        };
        let turns: Vec<u8> = list(&lane["indications"]).iter().map(turn).collect();
        let turns = vector(b, &turns);
        table(b, vec![(0, turns), (1, lane["valid"].as_bool().map(Bool))])
    });
    // At the start there is no way in, at the end none out.
    let index = |v: &Value| int(v).or(Some(U32(u32::MAX)));
    let fields = vec![
        (0, Some(At(position(&v["location"])))),
        (1, bearings),
        (2, classes),
        (3, entry),
        (4, index(&v["in"])),
        (5, index(&v["out"])),
        (6, lanes),
    ];
    table(b, fields)
}

fn step(b: &mut Fbb, v: &Value) -> Ref {
    let [line, points] = geometry(b, &v["geometry"]);
    let m = &v["maneuver"];
    let bearing = |v: &Value| Some(U16(number(v) as u16));
    let maneuver = table(
        b,
        vec![
            (0, Some(At(position(&m["location"])))),
            (1, bearing(&m["bearing_before"])),
            (2, bearing(&m["bearing_after"])),
            (3, code(&MANEUVERS, &m["type"])),
            (4, code(&TURNS, &m["modifier"])),
            (5, m["exit"].as_u64().map(|e| U8(e as u8))),
        ],
    );
    let mut fields = vec![
        (0, float(&v["distance"])),
        (1, float(&v["duration"])),
        (2, line),
        (3, points),
        (4, float(&v["weight"])),
        (11, Some(To(maneuver))),
        (12, tables(b, &v["intersections"], intersection)),
        (15, Some(Bool(v["driving_side"] == "left"))),
    ];
    for (i, name) in [
        (5, "name"),
        (6, "ref"),
        (7, "pronunciation"),
        (8, "destinations"),
        (9, "exits"),
        (10, "mode"),
        (13, "rotary_name"),
        (14, "rotary_pronunciation"),
    ] {
        fields.push((i, text(b, &v[name])));
    }
    table(b, fields)
}

fn annotation(b: &mut Fbb, v: &Value) -> Option<Field> {
    if !v.is_object() {
        return None;
    }
    let mut fields = Vec::new();
    for (i, name) in [(0, "distance"), (1, "duration"), (2, "datasources"), (3, "nodes"), (4, "weight")] {
        if v[name].is_array() {
            // As in the schema: whole metres and seconds, and the low half of
            // node ids.
            let whole: Vec<u32> = list(&v[name]).iter().map(|x| number(x) as u64 as u32).collect();
            fields.push((i, vector(b, &whole)));
        }
    }
    if v["speed"].is_array() {
        let speed: Vec<f32> = list(&v["speed"]).iter().map(|x| number(x) as f32).collect();
        fields.push((5, vector(b, &speed)));
    }
    if v["metadata"].is_object() {
        let names = texts(b, &v["metadata"]["datasource_names"]);
        fields.push((6, Some(To(table(b, vec![(0, names)])))));
    }
    Some(To(table(b, fields)))
}

fn leg(b: &mut Fbb, v: &Value) -> Ref {
    let summary = text(b, &v["summary"]);
    let (notes, steps) = (annotation(b, &v["annotation"]), tables(b, &v["steps"], step));
    let fields = vec![
        (0, double(&v["distance"])),
        (1, double(&v["duration"])),
        (2, double(&v["weight"])),
        (3, summary),
        (4, notes),
        (5, steps),
    ];
    table(b, fields)
}

fn route(b: &mut Fbb, v: &Value) -> Ref {
    let [line, points] = geometry(b, &v["geometry"]);
    let (name, legs) = (text(b, &v["weight_name"]), tables(b, &v["legs"], leg));
    let fields = vec![
        (0, float(&v["distance"])),
        (1, float(&v["duration"])),
        (2, float(&v["weight"])),
        (3, name),
        (4, float(&v["confidence"])),
        (5, line),
        (6, points),
        (7, legs),
    ];
    table(b, fields)
}

/// Durations and distances row by row; 0 where there is no route.
fn matrix(b: &mut Fbb, v: &Value) -> Ref {
    let flat = |v: &Value| list(v).iter().flat_map(list).map(|x| number(x) as f32).collect::<Vec<f32>>();
    let mut fields = Vec::new();
    let (mut rows, mut cols) = (0, 0);
    for (i, name) in [(0, "durations"), (3, "distances")] {
        if let Some(all) = v[name].as_array() {
            (rows, cols) = (all.len(), all.first().map_or(0, |r| list(r).len()));
            fields.push((i, vector(b, &flat(&v[name]))));
        }
    }
    if v["destinations"].is_array() {
        fields.push((4, tables(b, &v["destinations"], waypoint)));
    }
    if v["fallback_speed_cells"].is_array() {
        let cells: Vec<u32> = flat(&v["fallback_speed_cells"]).iter().map(|&x| x as u32).collect();
        fields.push((5, vector(b, &cells)));
    }
    fields.extend([(1, Some(U16(rows as u16))), (2, Some(U16(cols as u16)))]);
    table(b, fields)
}

/// `FBResult` for an answer in JSON.
pub fn encode(json: &[u8]) -> Vec<u8> {
    let v: Value = serde_json::from_slice(json).unwrap_or_default();
    let b = &mut FlatBufferBuilder::new();
    let mut fields = Vec::new();
    if v["code"] != "Ok" {
        let (what, message) = (text(b, &v["code"]), text(b, &v["message"]));
        let error = table(b, vec![(0, what), (1, message)]);
        fields.extend([(0, Some(Bool(true))), (1, Some(To(error)))]);
    }
    if v["data_version"].is_string() {
        fields.push((2, text(b, &v["data_version"])));
    }
    // In the order routes first, as they may be called matchings and trips.
    for name in ["routes", "matchings", "trips"] {
        if v[name].is_array() {
            fields.push((4, tables(b, &v[name], route)));
        }
    }
    for name in ["waypoints", "tracepoints", "sources"] {
        if v[name].is_array() {
            fields.push((3, tables(b, &v[name], waypoint)));
        }
    }
    if v["durations"].is_array() || v["distances"].is_array() {
        fields.push((5, Some(To(matrix(b, &v)))));
    }
    let root = table(b, fields);
    b.finish(root, None);
    b.finished_data().to_vec()
}

//! Ventesteder for taxi: veiklasse per kant og merkede steder i OSM (`.spots`).
//!
//! Sidefilen ligger ved siden av `.pp` (`x.osm.pbf.taxi.spots`) og har to deler:
//!
//! * per rettet kant i `.pp`-grafen (samme rekkefølge som `graph.edge_to`): veiklasse
//!   (`highway=*`, se [`class`]) og flagg (tunnel, bru, lukket vei, rundkjøring,
//!   parkeringsgate, innkjørsel, enveis, gateparkering, se [`flag`]);
//! * merkede steder ([`kind`]): taxiholdeplass, snuplass/snusløyfe, minirundkjøring,
//!   parkering (ikke privat, ikke i hus/under bakken), innkjøring til parkering,
//!   busslomme og lomme/gateparkering, med koordinat, navn, kapasitet og veinoden
//!   stedet ligger på (snuplasser) når den finnes.
//!
//! [`build_for_pp`] lager filen for et kart som allerede er bygd (to raske pass over
//! PBF-en, uten nytt CH-bygg); nodene finnes igjen i `.pp` via koordinatene, som er
//! de samme `f32`-verdiene. [`wait_spot`] bruker filen (og klarer seg uten) til å si om
//! et punkt er et godt sted for en taxi å vente: veiklasse, gjennomkjøringsvei, og
//! `loop_s`, korteste tur ut fra punktet og tilbake uten å snu på stedet.
//!
//! Format (små-endian, uten serde): magi `MPEESPT1`, skjema (u32), antall noder og
//! kanter i grafen (u32, u32), antall steder (u32), så `m` byte klasse, `m` byte
//! flagg og stedene.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ordered_float::OrderedFloat;

use crate::buffer::Buffer;
use crate::graph::CsrGraph;
use crate::osm_profile::{parse_maxspeed, Dir, ProfileSpec, WayClass, WayTags};

pub const SPOTS_MAGIC: &[u8; 8] = b"MPEESPT1";
/// Øk når innholdet i `.spots` endrer betydning; eldre filer avvises da og kan lages på nytt.
pub const SPOTS_SCHEMA: u32 = 1;
const HEADER: usize = 8 + 4 * 4;
/// Lengste ring (meter rundt) som blir et `loop_road`-sted.
pub const LOOP_ROAD_MAX_M: f32 = 400.0;
/// Avstand mellom stedene langs en ring.
const LOOP_ROAD_STEP_M: f32 = 30.0;

/// Veiklasse per kant (`highway=*`).
pub mod class {
    pub const UNKNOWN: u8 = 0;
    pub const MOTORWAY: u8 = 1;
    pub const MOTORWAY_LINK: u8 = 2;
    pub const TRUNK: u8 = 3;
    pub const TRUNK_LINK: u8 = 4;
    pub const PRIMARY: u8 = 5;
    pub const PRIMARY_LINK: u8 = 6;
    pub const SECONDARY: u8 = 7;
    pub const SECONDARY_LINK: u8 = 8;
    pub const TERTIARY: u8 = 9;
    pub const TERTIARY_LINK: u8 = 10;
    pub const UNCLASSIFIED: u8 = 11;
    pub const RESIDENTIAL: u8 = 12;
    pub const LIVING_STREET: u8 = 13;
    pub const SERVICE: u8 = 14;
    pub const TRACK: u8 = 15;
    pub const ROAD: u8 = 16;
    pub const BUSWAY: u8 = 17;
    pub const OTHER: u8 = 18;
    pub const NAMES: [&str; 19] = [
        "unknown", "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
        "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service",
        "track", "road", "busway", "other",
    ];

    pub fn of(highway: &str) -> u8 {
        NAMES.iter().position(|&n| n == highway).map_or(OTHER, |i| i as u8)
    }

    pub fn name(c: u8) -> &'static str {
        NAMES.get(c as usize).copied().unwrap_or("unknown")
    }

    /// Hovedveier (motorvei til fylkesvei/`tertiary`, med ramper): gjennomkjøring.
    pub fn is_main(c: u8) -> bool {
        (MOTORWAY..=TERTIARY_LINK).contains(&c)
    }

    /// Motorvei og motortrafikkvei (`trunk`), med ramper: aldri stans.
    pub fn is_motorway(c: u8) -> bool {
        (MOTORWAY..=TRUNK_LINK).contains(&c)
    }
}

/// Flagg per kant.
pub mod flag {
    pub const TUNNEL: u8 = 1;
    pub const BRIDGE: u8 = 2;
    /// Lukket vei (første node = siste), f.eks. en snusløyfe rundt en øy av hus.
    pub const RING: u8 = 4;
    pub const ROUNDABOUT: u8 = 8;
    pub const PARKING_AISLE: u8 = 16;
    pub const DRIVEWAY: u8 = 32;
    /// `oneway=yes/-1` i OSM (kanten finnes bare i én retning).
    pub const ONEWAY: u8 = 64;
    /// Gateparkering merket på veien (`parking:lane:*`, `parking:both|left|right`).
    pub const STREET_PARKING: u8 = 128;
}

/// Slag merkede steder.
pub mod kind {
    pub const TAXI: u8 = 1;
    pub const TURNING_CIRCLE: u8 = 2;
    pub const TURNING_LOOP: u8 = 3;
    pub const MINI_ROUNDABOUT: u8 = 4;
    pub const PARKING: u8 = 5;
    pub const PARKING_ENTRANCE: u8 = 6;
    pub const BUS_BAY: u8 = 7;
    /// `amenity=parking` med `parking=layby|street_side|lane`.
    pub const LAYBY: u8 = 8;
    /// Lukket rolig vei (boliggate/tjenestevei, ikke rundkjøring) på høyst [`super::LOOP_ROAD_MAX_M`]
    /// rundt, f.eks. en snusløyfe rundt en øy av hus. Ett sted per ca. 30 m langs ringen.
    pub const LOOP_ROAD: u8 = 9;
    pub const COUNT: usize = 10;
    pub const NAMES: [&str; COUNT] = [
        "", "taxi", "turning_circle", "turning_loop", "mini_roundabout", "parking", "parking_entrance", "bus_bay", "layby",
        "loop_road",
    ];

    pub fn name(k: u8) -> &'static str {
        NAMES.get(k as usize).copied().unwrap_or("")
    }

    pub fn of(name: &str) -> Option<u8> {
        NAMES.iter().skip(1).position(|&n| n == name).map(|i| i as u8 + 1)
    }

    /// Merkede noder der en bil kan snu (brukes av turen i `wait_spot`).
    pub fn is_turn(k: u8) -> bool {
        matches!(k, TURNING_CIRCLE | TURNING_LOOP | MINI_ROUNDABOUT)
    }
}

/// Adgang til et merket sted.
pub mod access {
    pub const PUBLIC: u8 = 0;
    /// `customers`, `destination`, `permit`, `delivery` o.l.: kort stans går som regel.
    pub const LIMITED: u8 = 1;
}

/// Ett merket sted.
#[derive(Debug, Clone, PartialEq)]
pub struct Spot {
    pub lat: f32,
    pub lon: f32,
    pub kind: u8,
    pub access: u8,
    /// `capacity=*` (0 = ukjent).
    pub capacity: u16,
    /// Veinoden (`.pp`-nummer) stedet ligger på, eller `u32::MAX`.
    pub node: u32,
    pub osm_id: i64,
    /// OSM-veien (område) i stedet for en node; koordinaten er da midtpunktet.
    pub osm_way: bool,
    pub name: String,
}

/// En lastet `.spots`. Kantdelen er minnemappet.
pub struct Spots {
    pub n: usize,
    pub class: Buffer<u8>,
    pub flags: Buffer<u8>,
    /// Sortert på breddegrad (for [`Spots::near`]).
    pub spots: Vec<Spot>,
    turn_nodes: HashSet<u32>,
}

/// Sti til `.spots` for et `.pp`-kart.
pub fn spots_path(pp_path: &Path) -> PathBuf {
    crate::edge_info::sidecar_path(pp_path, "spots")
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Skriv `.spots` (via en midlertidig fil, så en leser aldri ser en halv fil).
pub fn save(path: &Path, n: usize, class: &[u8], flags: &[u8], spots: &[Spot]) -> io::Result<()> {
    if class.len() != flags.len() {
        return Err(bad("klasse og flagg må ha samme lengde"));
    }
    let mut b: Vec<u8> = Vec::with_capacity(HEADER + 2 * class.len() + 48 * spots.len());
    b.extend_from_slice(SPOTS_MAGIC);
    for v in [SPOTS_SCHEMA, n as u32, class.len() as u32, spots.len() as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(class);
    b.extend_from_slice(flags);
    for s in spots {
        b.extend_from_slice(&s.lat.to_le_bytes());
        b.extend_from_slice(&s.lon.to_le_bytes());
        b.extend_from_slice(&[s.kind, s.access, s.osm_way as u8]);
        b.extend_from_slice(&s.capacity.to_le_bytes());
        b.extend_from_slice(&s.node.to_le_bytes());
        b.extend_from_slice(&s.osm_id.to_le_bytes());
        b.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
        b.extend_from_slice(s.name.as_bytes());
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&b)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        if self.0.len() < N {
            return Err(bad("avkortet .spots"));
        }
        let (a, b) = self.0.split_at(N);
        self.0 = b;
        Ok(a.try_into().unwrap())
    }
    fn bytes(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.0.len() < n {
            return Err(bad("avkortet .spots"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
}

fn parse_spots(bytes: &[u8], count: usize, n: usize) -> io::Result<Vec<Spot>> {
    let mut c = Cur(bytes);
    let mut out = Vec::with_capacity(count.min(1 << 22));
    for _ in 0..count {
        let lat = f32::from_le_bytes(c.take()?);
        let lon = f32::from_le_bytes(c.take()?);
        let [kind, access, way] = c.take()?;
        let capacity = u16::from_le_bytes(c.take()?);
        let node = u32::from_le_bytes(c.take()?);
        if node != u32::MAX && node as usize >= n {
            return Err(bad("nodenummer utenfor grafen i .spots"));
        }
        let osm_id = i64::from_le_bytes(c.take()?);
        let len = u32::from_le_bytes(c.take()?) as usize;
        let name = String::from_utf8(c.bytes(len)?.to_vec()).map_err(|_| bad("ugyldig UTF-8 i .spots"))?;
        out.push(Spot { lat, lon, kind, access, capacity, node, osm_id, osm_way: way != 0, name });
    }
    Ok(out)
}

impl Spots {
    fn new(n: usize, class: Buffer<u8>, flags: Buffer<u8>, mut spots: Vec<Spot>) -> Self {
        spots.sort_by(|a, b| a.lat.total_cmp(&b.lat).then(a.lon.total_cmp(&b.lon)));
        let turn_nodes = spots.iter().filter(|s| kind::is_turn(s.kind) && s.node != u32::MAX).map(|s| s.node).collect();
        Self { n, class, flags, spots, turn_nodes }
    }

    /// Bygg fra minnet (tester og [`build_for_pp`]).
    pub fn from_parts(n: usize, class: Vec<u8>, flags: Vec<u8>, spots: Vec<Spot>) -> Self {
        Self::new(n, class.into(), flags.into(), spots)
    }

    /// Les `.spots`. `n`/`m` er grafens noder og kanter; en fil for et annet kart avvises.
    pub fn load_mmap(path: &Path, n: usize, m: usize) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file)? });
        let b: &[u8] = &mmap;
        if b.len() < HEADER || &b[..8] != SPOTS_MAGIC {
            return Err(bad("ikke en .spots-fil (feil magi)"));
        }
        let u = |i: usize| u32::from_le_bytes(b[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        let (schema, fn_, fm, count) = (u(0), u(1), u(2), u(3));
        if schema != SPOTS_SCHEMA as usize {
            return Err(bad(&format!(".spots har skjema {schema}, forventet {SPOTS_SCHEMA}")));
        }
        if fn_ != n || fm != m {
            return Err(bad(&format!(".spots er for et annet kart ({fn_} noder/{fm} kanter, kartet har {n}/{m})")));
        }
        if b.len() < HEADER + 2 * m {
            return Err(bad("avkortet .spots"));
        }
        let spots = parse_spots(&b[HEADER + 2 * m..], count, n)?;
        let class = Buffer::from_mmap(mmap.clone(), HEADER, m);
        let flags = Buffer::from_mmap(mmap, HEADER + m, m);
        Ok(Self::new(n, class, flags, spots))
    }

    /// Les `.spots` ved siden av `pp_path`; `Ok(None)` når filen ikke finnes (eldre kart).
    pub fn load_for_pp(pp_path: &Path, n: usize, m: usize) -> io::Result<Option<Self>> {
        let p = spots_path(pp_path);
        if !p.is_file() {
            return Ok(None);
        }
        Self::load_mmap(&p, n, m).map(Some)
    }

    /// Om noden er en snuplass/snusløyfe/minirundkjøring (der kan bilen snu).
    pub fn is_turn_node(&self, node: u32) -> bool {
        self.turn_nodes.contains(&node)
    }

    /// Merkede steder innen `radius_m` fra punktet, nærmeste først: `(meter, sted)`.
    /// `kinds` tom = alle slag.
    pub fn near(&self, lat: f32, lon: f32, radius_m: f32, kinds: &[u8]) -> Vec<(f32, &Spot)> {
        let dlat = radius_m / 111_000.0 + 1e-6;
        let lo = self.spots.partition_point(|s| s.lat < lat - dlat);
        let mut out: Vec<(f32, &Spot)> = self.spots[lo..]
            .iter()
            .take_while(|s| s.lat <= lat + dlat)
            .filter(|s| kinds.is_empty() || kinds.contains(&s.kind))
            .map(|s| (haversine_m(lat, lon, s.lat, s.lon), s))
            .filter(|(d, _)| *d <= radius_m)
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.osm_id.cmp(&b.1.osm_id)));
        // En ring har flere punkter: behold bare det nærmeste per OSM-element.
        let mut seen: HashSet<(i64, bool, u8)> = HashSet::new();
        out.retain(|(_, s)| seen.insert((s.osm_id, s.osm_way, s.kind)));
        out
    }
}

pub fn haversine_m(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let r = 6_371_000.0_f64;
    let (l1, l2) = ((lat1 as f64).to_radians(), (lat2 as f64).to_radians());
    let dlat = (lat2 as f64 - lat1 as f64).to_radians();
    let dlon = (lon2 as f64 - lon1 as f64).to_radians();
    let a = (dlat / 2.0).sin().powi(2) + l1.cos() * l2.cos() * (dlon / 2.0).sin().powi(2);
    (r * 2.0 * a.sqrt().asin()) as f32
}

// ---------------------------------------------------------------------------
// Bygg fra PBF
// ---------------------------------------------------------------------------

/// En kjørbar vei slik profilen ser den, med klasse og flagg.
struct RoadWay {
    id: i64,
    refs: Vec<i64>,
    class: u8,
    flags: u8,
    /// Adgangsfaktor > 1 (destination o.l.).
    limited: bool,
    name: Option<String>,
}

/// Et merket sted før koordinat og veinode er funnet.
struct RawSpot {
    id: i64,
    way: Option<Vec<i64>>,
    lat: f32,
    lon: f32,
    kind: u8,
    access: u8,
    capacity: u16,
    name: String,
}

#[derive(Default)]
struct Acc {
    roads: Vec<RoadWay>,
    spots: Vec<RawSpot>,
}

/// Opptelling fra [`build_for_pp`].
#[derive(Debug, Clone, Default)]
pub struct SpotsBuild {
    pub path: PathBuf,
    pub edges: usize,
    /// Kanter som fikk veiklasse (resten er ferjer, koblinger o.l.).
    pub edges_tagged: usize,
    pub spots: usize,
    /// Antall per slag, indeksert som [`kind::NAMES`].
    pub per_kind: [usize; kind::COUNT],
    pub secs: f64,
}

fn falsy(v: &str) -> bool {
    matches!(v, "no" | "none" | "0" | "false")
}

fn is_street_parking_value(v: &str) -> bool {
    matches!(
        v,
        "parallel" | "diagonal" | "perpendicular" | "marked" | "lane" | "street_side" | "on_kerb" | "half_on_kerb"
            | "shoulder" | "yes"
    )
}

/// Merkene til ett OSM-element som `.spots` trenger (nodestedene og områdene).
fn spot_of(tags: &mut dyn Iterator<Item = (&str, &str)>) -> Option<(u8, u8, u16, String)> {
    let (mut highway, mut amenity, mut parking, mut acc, mut bus_bay) = (None, None, None, None, false);
    let (mut capacity, mut name) = (0u16, String::new());
    for (k, v) in tags {
        match k {
            "highway" => highway = Some(v),
            "amenity" => amenity = Some(v),
            "parking" => parking = Some(v),
            "access" => acc = Some(v),
            "bus_bay" => bus_bay = matches!(v, "yes" | "both" | "left" | "right"),
            "capacity" => capacity = v.trim().parse::<u32>().map_or(0, |c| c.min(u16::MAX as u32) as u16),
            "name" => name = v.to_string(),
            _ => {}
        }
    }
    let access = match acc {
        Some("private" | "no") => return None,
        Some("customers" | "destination" | "permit" | "delivery" | "residents") => access::LIMITED,
        _ => access::PUBLIC,
    };
    let k = match (amenity, highway) {
        (Some("taxi"), _) => kind::TAXI,
        (Some("parking"), _) => match parking {
            Some("underground" | "multi-storey" | "rooftop" | "garage_boxes" | "carports") => return None,
            Some("layby" | "street_side" | "lane") => kind::LAYBY,
            _ => kind::PARKING,
        },
        (Some("parking_entrance"), _) => kind::PARKING_ENTRANCE,
        (_, Some("turning_circle")) => kind::TURNING_CIRCLE,
        (_, Some("turning_loop")) => kind::TURNING_LOOP,
        (_, Some("mini_roundabout")) => kind::MINI_ROUNDABOUT,
        (_, Some("bus_stop")) if bus_bay => kind::BUS_BAY,
        _ => return None,
    };
    Some((k, access, capacity, name))
}

/// Les én OSM-vei: kjørbar vei (etter profilen) med klasse og flagg, og/eller et område-sted.
fn read_way(w: &osmpbf::Way, profile: &ProfileSpec, acc: &mut Acc) {
    let mut t = WayTags::default();
    let (mut tunnel, mut bridge, mut service, mut street_parking, mut name) = (false, false, None, false, None);
    let mut area = false;
    for (k, v) in w.tags() {
        match k {
            "highway" => t.highway = Some(v),
            "route" => t.route_ferry |= v == "ferry",
            "maxspeed" => t.maxspeed = parse_maxspeed(v),
            "oneway" => match v {
                "yes" | "true" | "1" => t.oneway = Dir::Forward,
                "-1" | "reverse" => t.oneway = Dir::Backward,
                _ => {}
            },
            "junction" => t.roundabout |= v == "roundabout" || v == "circular",
            "access" => t.access = Some(v),
            "vehicle" => t.vehicle = Some(v),
            "motor_vehicle" => t.motor_vehicle = Some(v),
            "motorcar" => t.motorcar = Some(v),
            "psv" => t.psv = Some(v),
            "taxi" => t.taxi = Some(v),
            "tunnel" => tunnel = !falsy(v),
            "bridge" => bridge = !falsy(v),
            "service" => service = Some(v),
            "name" => name = Some(v),
            "amenity" => area |= v == "taxi" || v == "parking",
            "parking:both" | "parking:left" | "parking:right" => street_parking |= is_street_parking_value(v),
            _ if k.starts_with("parking:lane:") && !k[13..].contains(':') => street_parking |= is_street_parking_value(v),
            _ => {}
        }
    }
    if t.highway.is_some() {
        if let Some(WayClass::Road { factor, .. }) = profile.classify(&t) {
            let refs: Vec<i64> = w.refs().collect();
            if refs.len() >= 2 {
                let mut flags = 0u8;
                if tunnel {
                    flags |= flag::TUNNEL;
                }
                if bridge {
                    flags |= flag::BRIDGE;
                }
                if t.roundabout {
                    flags |= flag::ROUNDABOUT;
                } else if refs.len() >= 4 && refs.first() == refs.last() {
                    flags |= flag::RING;
                }
                match service {
                    Some("parking_aisle") => flags |= flag::PARKING_AISLE,
                    Some("driveway") => flags |= flag::DRIVEWAY,
                    _ => {}
                }
                if t.oneway != Dir::Both {
                    flags |= flag::ONEWAY;
                }
                if street_parking {
                    flags |= flag::STREET_PARKING;
                }
                let class = class::of(t.highway.unwrap());
                let name = name.map(str::to_string);
                acc.roads.push(RoadWay { id: w.id(), refs, class, flags, limited: factor > 1.0, name });
            }
        }
    }
    if area {
        if let Some((k, access, capacity, name)) = spot_of(&mut w.tags()) {
            let refs: Vec<i64> = w.refs().collect();
            if !refs.is_empty() {
                acc.spots.push(RawSpot { id: w.id(), way: Some(refs), lat: 0.0, lon: 0.0, kind: k, access, capacity, name });
            }
        }
    }
}

fn node_spot(id: i64, lat: f64, lon: f64, tags: &mut dyn Iterator<Item = (&str, &str)>, acc: &mut Acc) {
    if let Some((k, access, capacity, name)) = spot_of(tags) {
        acc.spots.push(RawSpot { id, way: None, lat: lat as f32, lon: lon as f32, kind: k, access, capacity, name });
    }
}

/// Kjør `f` på hver blokk i PBF-en parallelt og slå sammen resultatene.
fn par_blocks<T: Send + Default>(
    pbf: &Path,
    f: impl Fn(&osmpbf::PrimitiveBlock) -> T + Sync + Send,
    merge: impl Fn(T, T) -> T + Sync + Send,
) -> io::Result<T> {
    use osmpbf::{BlobDecode, BlobReader};
    use rayon::prelude::*;
    let reader = BlobReader::from_path(pbf).map_err(|e| io::Error::other(e.to_string()))?;
    Ok(reader
        .par_bridge()
        .filter_map(|r| r.ok())
        .filter_map(|blob| match blob.decode() {
            Ok(BlobDecode::OsmData(block)) => Some(block),
            _ => None,
        })
        .map(|b| f(&b))
        .reduce(T::default, merge))
}

fn coord_key(p: (f32, f32)) -> u64 {
    ((p.0.to_bits() as u64) << 32) | p.1.to_bits() as u64
}

/// Lag `.spots` for et ferdig bygd kart (`pp_path`) fra samme PBF og profil. Koster to
/// parallelle pass over PBF-en; `.pp`, `.ch` og de andre sidefilene røres ikke.
pub fn build_for_pp(pbf: &Path, pp_path: &Path, profile: &ProfileSpec, progress: bool) -> io::Result<SpotsBuild> {
    use osmpbf::Element;
    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    let pp = crate::cache_pp::load_mmap(pp_path)?;
    let (g, coords) = (&pp.graph, pp.coords.as_slice());

    // Pass 1: kjørbare veier, områder og nodesteder.
    let acc = par_blocks(
        pbf,
        |block| {
            let mut a = Acc::default();
            for e in block.elements() {
                match e {
                    Element::Way(w) => read_way(&w, profile, &mut a),
                    Element::Node(n) => node_spot(n.id(), n.lat(), n.lon(), &mut n.tags(), &mut a),
                    Element::DenseNode(n) => node_spot(n.id(), n.lat(), n.lon(), &mut n.tags(), &mut a),
                    Element::Relation(_) => {}
                }
            }
            a
        },
        |mut a, mut b| {
            a.roads.append(&mut b.roads);
            a.spots.append(&mut b.spots);
            a
        },
    )?;
    let Acc { mut roads, mut spots } = acc;
    roads.sort_by_key(|r| r.id);
    spots.sort_by_key(|s| (s.way.is_some(), s.id));
    if progress {
        println!(
            "[spots] pass 1: {:.2} s — {} roads, {} tagged places",
            t0.elapsed().as_secs_f64(),
            roads.len(),
            spots.len()
        );
    }

    // Pass 2: koordinatene til nodene vi trenger.
    let mut ids: Vec<i64> = roads.iter().flat_map(|r| r.refs.iter().copied()).collect();
    ids.extend(spots.iter().filter_map(|s| s.way.as_ref()).flatten().copied());
    ids.par_sort_unstable();
    ids.dedup();
    let ids_ref = &ids;
    let found: Vec<(u32, f32, f32)> = par_blocks(
        pbf,
        |block| {
            let mut out = Vec::new();
            let mut take = |id: i64, la: f64, lo: f64| {
                if let Ok(i) = ids_ref.binary_search(&id) {
                    out.push((i as u32, la as f32, lo as f32));
                }
            };
            for e in block.elements() {
                match e {
                    Element::Node(n) => take(n.id(), n.lat(), n.lon()),
                    Element::DenseNode(n) => take(n.id(), n.lat(), n.lon()),
                    _ => {}
                }
            }
            out
        },
        |mut a, mut b| {
            a.append(&mut b);
            a
        },
    )?;
    let mut node_xy = vec![(f32::NAN, f32::NAN); ids.len()];
    for (i, la, lo) in found {
        node_xy[i as usize] = (la, lo);
    }
    let xy = |id: i64| ids.binary_search(&id).ok().map(|i| node_xy[i]).filter(|p| p.0.is_finite());

    // `.pp`-nodene etter koordinat. Like koordinater (sjeldent) gir flere kandidater.
    let mut by_key: Vec<(u64, u32)> = coords.iter().enumerate().map(|(i, &p)| (coord_key(p), i as u32)).collect();
    by_key.par_sort_unstable();
    let pp_nodes = |p: (f32, f32)| {
        let k = coord_key(p);
        let lo = by_key.partition_point(|e| e.0 < k);
        by_key[lo..].iter().take_while(move |e| e.0 == k).map(|e| e.1)
    };
    let edge_idx = |a: u32, b: u32| {
        let (s, e) = (g.head[a as usize] as usize, g.head[a as usize + 1] as usize);
        (s..e).find(|&k| g.edge_to[k] == b)
    };

    let m = g.m();
    let hits: Vec<(u32, u8, u8)> = roads
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            for w in r.refs.windows(2) {
                let (Some(pa), Some(pb)) = (xy(w[0]), xy(w[1])) else { continue };
                for a in pp_nodes(pa) {
                    for b in pp_nodes(pb) {
                        for k in [edge_idx(a, b), edge_idx(b, a)].into_iter().flatten() {
                            out.push((k as u32, r.class, r.flags));
                        }
                    }
                }
            }
            out
        })
        .collect();
    let (mut cls, mut flg) = (vec![class::UNKNOWN; m], vec![0u8; m]);
    for (k, c, f) in hits {
        // Første (laveste way-id) vinner når to veier deler en kant.
        if cls[k as usize] == class::UNKNOWN {
            cls[k as usize] = c;
            flg[k as usize] = f;
        }
    }
    let edges_tagged = cls.iter().filter(|&&c| c != class::UNKNOWN).count();

    let mut out: Vec<Spot> = Vec::with_capacity(spots.len());
    for s in spots {
        let (lat, lon) = match &s.way {
            None => (s.lat, s.lon),
            Some(refs) => {
                // Midtpunktet av nodene (lukket vei: uten den doble sluttnoden).
                let n = if refs.len() > 1 && refs.first() == refs.last() { refs.len() - 1 } else { refs.len() };
                let pts: Vec<(f32, f32)> = refs[..n].iter().filter_map(|&r| xy(r)).collect();
                if pts.is_empty() {
                    continue;
                }
                let k = pts.len() as f64;
                let lat = pts.iter().map(|p| p.0 as f64).sum::<f64>() / k;
                let lon = pts.iter().map(|p| p.1 as f64).sum::<f64>() / k;
                (lat as f32, lon as f32)
            }
        };
        let node = if s.way.is_none() { pp_nodes((lat, lon)).next().unwrap_or(u32::MAX) } else { u32::MAX };
        // Snuplasser og minirundkjøringer som ikke ligger på en vei bilen kan kjøre, hoppes over.
        if kind::is_turn(s.kind) && node == u32::MAX {
            continue;
        }
        out.push(Spot {
            lat,
            lon,
            kind: s.kind,
            access: s.access,
            capacity: s.capacity,
            node,
            osm_id: s.id,
            osm_way: s.way.is_some(),
            name: s.name,
        });
    }
    // Korte lukkede rolige veier (snusløyfer o.l.): ett sted per ca. 30 m langs ringen.
    for r in &roads {
        let quiet = matches!(r.class, class::RESIDENTIAL | class::LIVING_STREET | class::SERVICE | class::UNCLASSIFIED);
        if r.flags & flag::RING == 0 || !quiet || r.flags & (flag::DRIVEWAY | flag::PARKING_AISLE) != 0 {
            continue;
        }
        let pts: Option<Vec<(f32, f32)>> = r.refs.iter().map(|&id| xy(id)).collect();
        let Some(pts) = pts else { continue };
        let len: f32 = pts.windows(2).map(|w| haversine_m(w[0].0, w[0].1, w[1].0, w[1].1)).sum();
        if len > LOOP_ROAD_MAX_M {
            continue;
        }
        let mut since = f32::INFINITY;
        for (i, &p) in pts[..pts.len() - 1].iter().enumerate() {
            if i > 0 {
                since += haversine_m(pts[i - 1].0, pts[i - 1].1, p.0, p.1);
            }
            if since < LOOP_ROAD_STEP_M {
                continue;
            }
            since = 0.0;
            out.push(Spot {
                lat: p.0,
                lon: p.1,
                kind: kind::LOOP_ROAD,
                access: if r.limited { access::LIMITED } else { access::PUBLIC },
                capacity: 0,
                node: pp_nodes(p).next().unwrap_or(u32::MAX),
                osm_id: r.id,
                osm_way: true,
                name: r.name.clone().unwrap_or_default(),
            });
        }
    }
    let mut per_kind = [0usize; kind::COUNT];
    for s in &out {
        per_kind[s.kind as usize] += 1;
    }
    let path = spots_path(pp_path);
    save(&path, g.n, &cls, &flg, &out)?;
    let res = SpotsBuild { path, edges: m, edges_tagged, spots: out.len(), per_kind, secs: t0.elapsed().as_secs_f64() };
    if progress {
        println!(
            "[spots] {} of {} edges classified, {} places {:?} → {} ({:.2} s)",
            res.edges_tagged,
            res.edges,
            res.spots,
            per_kind,
            res.path.display(),
            res.secs
        );
    }
    Ok(res)
}

// ---------------------------------------------------------------------------
// Spørring: er dette et godt ventested?
// ---------------------------------------------------------------------------

/// Fart over dette (km/t) regnes som gjennomkjøring.
pub const THROUGH_KMH: f32 = 55.0;
/// Uten `.spots` (ukjent klasse): fart fra og med dette regnes som gjennomkjøring.
pub const THROUGH_KMH_UNKNOWN: f32 = 45.0;
/// Høyeste fart (km/t) der det går an å stoppe og vente.
pub const STOP_KMH: f32 = 50.5;
/// Hvor langt unna et merket sted tas med i [`WaitSpot::spot`].
pub const SPOT_NEAR_M: f32 = 50.0;

/// Svar fra [`wait_spot`].
#[derive(Debug, Clone, PartialEq)]
pub struct WaitSpot {
    /// Nærmeste punkt på nærmeste kjørbare veistykke.
    pub snapped: (f32, f32),
    pub snap_m: f32,
    /// Endenoden til veistykket som ligger nærmest det snappede punktet.
    pub node: u32,
    /// Kanten (indeks i `.pp`-grafen) for veistykket.
    pub edge: u32,
    pub class: u8,
    pub flags: u8,
    pub name: Option<String>,
    /// Fart på veistykket etter profilen, uten adgangsfaktor.
    pub speed_kmh: f32,
    pub oneway: bool,
    /// Antall naboer (begge retninger) til `node`; 1 = blindvei, ≥ 3 = kryss.
    pub degree: u32,
    /// CH-rang for `node` som andel (0–1); høy = viktig for gjennomgangstrafikk.
    pub rank_pct: Option<f32>,
    pub through: bool,
    /// Korteste tur ut fra `node` og tilbake uten å snu på stedet (snu går bare på
    /// merkede snuplasser), i sekunder (vekt) og meter. `None` når den er lengre enn grensen.
    pub loop_s: Option<f32>,
    pub loop_m: Option<f32>,
    /// Nærmeste merkede sted innen [`SPOT_NEAR_M`] fra spørrepunktet: `(meter, sted)`.
    pub spot: Option<(f32, Spot)>,
    pub stop_ok: bool,
}

impl WaitSpot {
    pub fn class_name(&self) -> &'static str {
        class::name(self.class)
    }
    pub fn has(&self, f: u8) -> bool {
        self.flags & f != 0
    }
}

/// Avstand (m) fra `p` til stykket `a`–`b` og nærmeste punkt på stykket (flat tilnærming).
fn project(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> (f32, (f32, f32), f32) {
    let kx = (p.0 as f64).to_radians().cos();
    let to = |q: (f32, f32)| (((q.1 - p.1) as f64) * kx, (q.0 - p.0) as f64);
    let (ax, ay) = to(a);
    let (bx, by) = to(b);
    let (dx, dy) = (bx - ax, by - ay);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (-(ax * dx + ay * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let q = (a.0 + (b.0 - a.0) * t as f32, a.1 + (b.1 - a.1) * t as f32);
    (haversine_m(p.0, p.1, q.0, q.1), q, t as f32)
}

fn edge_between(g: &CsrGraph, a: u32, b: u32) -> Option<usize> {
    let (s, e) = (g.head[a as usize] as usize, g.head[a as usize + 1] as usize);
    (s..e).find(|&k| g.edge_to[k] == b)
}

/// Korteste lukkede tur fra `s` og tilbake til `s` i den rettede grafen `g`, der bilen
/// aldri kjører rett tilbake der den kom fra (unntatt der `turn(node)` sier at den kan
/// snu) og aldri bruker kanter der `skip(kant)` er sann (f.eks. innkjørsler). Kantbasert
/// Dijkstra, avbrutt ved `max_s`. Gir `(sekunder, meter)`.
pub fn shortest_loop(
    g: &CsrGraph,
    dist: &[f32],
    s: u32,
    turn: impl Fn(u32) -> bool,
    skip: impl Fn(usize) -> bool,
    max_s: f32,
) -> Option<(f32, f32)> {
    let mut best: HashMap<u32, f32> = HashMap::new();
    let mut heap: BinaryHeap<Reverse<(OrderedFloat<f32>, u32, u32, OrderedFloat<f32>)>> = BinaryHeap::new();
    let out = |u: u32| g.head[u as usize] as usize..g.head[u as usize + 1] as usize;
    let meters = |k: usize| dist.get(k).copied().unwrap_or(0.0);
    for k in out(s) {
        let (v, w) = (g.edge_to[k], g.edge_w[k]);
        if v != s && w <= max_s && !skip(k) {
            best.insert(k as u32, w);
            heap.push(Reverse((OrderedFloat(w), k as u32, s, OrderedFloat(meters(k)))));
        }
    }
    while let Some(Reverse((OrderedFloat(c), k, from, OrderedFloat(m)))) = heap.pop() {
        if best.get(&k).is_some_and(|&b| c > b) {
            continue;
        }
        let x = g.edge_to[k as usize];
        if x == s {
            return Some((c, m));
        }
        let can_turn = turn(x);
        for j in out(x) {
            let y = g.edge_to[j];
            if y == x || (y == from && !can_turn) || skip(j) {
                continue;
            }
            let nc = c + g.edge_w[j];
            if nc > max_s || best.get(&(j as u32)).is_some_and(|&b| nc >= b) {
                continue;
            }
            best.insert(j as u32, nc);
            heap.push(Reverse((OrderedFloat(nc), j as u32, x, OrderedFloat(m + meters(j)))));
        }
    }
    None
}

/// Hvor godt egnet er punktet `(lat, lon)` for en taxi å vente/hente på? Snapper til
/// nærmeste kjørbare veistykke (i snappenettet til `svc`, så samme veier som `route`) og
/// gir veiklasse, fart, enveis, gjennomkjøring, `loop_s` og nærmeste merkede sted.
/// `g`/`dist` er `.pp`-grafen og kantlengdene, `rev` den omvendte grafen (for enveiskjørte
/// stykker der den nærmeste noden er enden). `spots` kan mangle (eldre kart): da er klassen
/// ukjent og gjennomkjøring avgjøres av fart og CH-rang. `None` når grafen er tom.
#[allow(clippy::too_many_arguments)]
pub fn wait_spot(
    svc: &crate::routing::RoutingService,
    g: &CsrGraph,
    rev: Option<&CsrGraph>,
    dist: &[f32],
    spots: Option<&Spots>,
    lat: f32,
    lon: f32,
    max_loop_s: f32,
) -> Option<WaitSpot> {
    let p = (lat, lon);
    let coords = svc.coords.as_slice();
    // (meter, kant, a, b, t)
    let mut best: Option<(f32, usize, u32, u32, (f32, f32), f32)> = None;
    let consider = |k: usize, a: u32, b: u32, best: &mut Option<(f32, usize, u32, u32, (f32, f32), f32)>| {
        if a == b {
            return;
        }
        let (d, q, t) = project(p, coords[a as usize], coords[b as usize]);
        if best.as_ref().map_or(true, |x| d < x.0 - 1e-3 || (d <= x.0 + 1e-3 && k < x.1)) {
            *best = Some((d, k, a, b, q, t));
        }
    };
    for (u, _, _) in svc.nearest_nodes(lat, lon, 8) {
        for k in g.head[u as usize] as usize..g.head[u as usize + 1] as usize {
            consider(k, u, g.edge_to[k], &mut best);
        }
        if let Some(r) = rev {
            for kr in r.head[u as usize] as usize..r.head[u as usize + 1] as usize {
                let v = r.edge_to[kr];
                if let Some(k) = edge_between(g, v, u) {
                    consider(k, v, u, &mut best);
                }
            }
        }
    }
    let (snap_m, k, a, b, snapped, t) = best?;
    let node = if t < 0.5 { a } else { b };
    let (cls, flags) = spots.map_or((class::UNKNOWN, 0), |s| (s.class[k], s.flags[k]));
    let factor = svc.access_factor(a, b);
    let w = g.edge_w[k] / factor.max(1.0);
    let speed_kmh = if w > 0.0 { dist.get(k).copied().unwrap_or(0.0) / w * 3.6 } else { 0.0 };
    let oneway = edge_between(g, b, a).is_none();
    let mut nb: Vec<u32> = g.edge_to[g.head[node as usize] as usize..g.head[node as usize + 1] as usize].to_vec();
    if let Some(r) = rev {
        nb.extend_from_slice(&r.edge_to[r.head[node as usize] as usize..r.head[node as usize + 1] as usize]);
    }
    nb.retain(|&x| x != node);
    nb.sort_unstable();
    nb.dedup();
    let rank_pct = svc.node_rank_pct(node);
    // CH-rangen er med i svaret, men er et svakt tegn på formnoder midt på en vei (median ca. 0,68
    // både for primary og residential i Oslo), så den avgjør ikke gjennomkjøring.
    let through = class::is_main(cls)
        || speed_kmh > THROUGH_KMH
        || (cls == class::UNKNOWN && speed_kmh >= THROUGH_KMH_UNKNOWN);
    let turn = |x: u32| spots.is_some_and(|s| s.is_turn_node(x));
    // Innkjørsler til private hus er ingen vei å kjøre rundt på (med mindre punktet ligger på en).
    let own_driveway = flags & flag::DRIVEWAY != 0;
    let skip = |j: usize| !own_driveway && spots.is_some_and(|s| s.flags[j] & flag::DRIVEWAY != 0);
    let lp = shortest_loop(g, dist, node, turn, skip, max_loop_s);
    let spot = spots.and_then(|s| s.near(lat, lon, SPOT_NEAR_M, &[]).into_iter().next().map(|(d, sp)| (d, sp.clone())));
    let stop_ok = !class::is_motorway(cls)
        && flags & (flag::TUNNEL | flag::BRIDGE | flag::ROUNDABOUT) == 0
        && speed_kmh <= STOP_KMH;
    Some(WaitSpot {
        snapped,
        snap_m,
        node,
        edge: k as u32,
        class: cls,
        flags,
        name: svc.node_name(node).map(str::to_string),
        speed_kmh,
        oneway,
        degree: nb.len() as u32,
        rank_pct,
        through,
        loop_s: lp.map(|x| x.0),
        loop_m: lp.map(|x| x.1),
        spot,
        stop_ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Graf: en firkant 0→1→2→3→0 (enveis rundt), en toveis blindvei 0–4–5 med snuplass i 5,
    /// og en toveis blindvei 3–6 uten snuplass.
    fn graph() -> (CsrGraph, Vec<f32>) {
        let mut e: Vec<(u32, u32, f32, f32)> = vec![(0, 1, 10.0, 100.0), (1, 2, 10.0, 100.0), (2, 3, 10.0, 100.0), (3, 0, 10.0, 100.0)];
        for (a, b) in [(0, 4), (4, 5), (3, 6)] {
            e.push((a, b, 5.0, 50.0));
            e.push((b, a, 5.0, 50.0));
        }
        CsrGraph::from_edges_with_dist(7, &e)
    }

    #[test]
    fn loop_goes_round_and_never_turns_on_the_spot() {
        let (g, d) = graph();
        // Rundt firkanten: 40 s, 400 m.
        assert_eq!(shortest_loop(&g, &d, 1, |_| false, |_| false, 180.0), Some((40.0, 400.0)));
        // Fra 4 på blindveien: uten snuplass må bilen rundt firkanten (5 + 40 + 5).
        assert_eq!(shortest_loop(&g, &d, 4, |_| false, |_| false, 180.0), Some((50.0, 500.0)));
        // Med snuplass i 5: 4 → 5, snu, tilbake.
        assert_eq!(shortest_loop(&g, &d, 4, |n| n == 5, |_| false, 180.0), Some((10.0, 100.0)));
        // Grensen gjelder.
        assert_eq!(shortest_loop(&g, &d, 4, |_| false, |_| false, 45.0), None);
        // Fra enden av blindveien 3–6 (uten snuplass): ut, rundt firkanten og inn igjen.
        assert_eq!(shortest_loop(&g, &d, 6, |_| false, |_| false, 1000.0), Some((50.0, 500.0)));
        // En toveis vei uten ring: ingen tur tilbake uten å snu, med mindre enden er en snuplass.
        let (line, ld) = CsrGraph::from_edges_with_dist(3, &[(0, 1, 5.0, 50.0), (1, 0, 5.0, 50.0), (1, 2, 5.0, 50.0), (2, 1, 5.0, 50.0)]);
        assert_eq!(shortest_loop(&line, &ld, 1, |_| false, |_| false, 1000.0), None);
        assert_eq!(shortest_loop(&line, &ld, 1, |n| n == 2, |_| false, 1000.0), Some((10.0, 100.0)));
        // Uten kanten 2 → 3 (f.eks. en innkjørsel) finnes ingen tur rundt firkanten.
        let k23 = edge_between(&g, 2, 3).unwrap();
        assert_eq!(shortest_loop(&g, &d, 1, |_| false, |k| k == k23, 180.0), None);
    }

    #[test]
    fn roundtrip_and_near() {
        let spots = vec![
            Spot { lat: 59.8787, lon: 10.8053, kind: kind::TAXI, access: access::PUBLIC, capacity: 4, node: u32::MAX, osm_id: 7, osm_way: false, name: "Taxi Karlsrud".into() },
            Spot { lat: 59.8776, lon: 10.8055, kind: kind::TURNING_LOOP, access: access::PUBLIC, capacity: 0, node: 3, osm_id: 8, osm_way: false, name: String::new() },
            Spot { lat: 59.9000, lon: 10.8000, kind: kind::PARKING, access: access::LIMITED, capacity: 51, node: u32::MAX, osm_id: 9, osm_way: true, name: "P".into() },
        ];
        let p = std::env::temp_dir().join(format!("mpee-spots-{}.spots", std::process::id()));
        save(&p, 7, &[class::RESIDENTIAL, class::TERTIARY], &[flag::RING, flag::ONEWAY | flag::BRIDGE], &spots).unwrap();
        let s = Spots::load_mmap(&p, 7, 2).unwrap();
        assert_eq!(s.class.as_slice(), &[class::RESIDENTIAL, class::TERTIARY]);
        assert_eq!(s.flags[1], flag::ONEWAY | flag::BRIDGE);
        assert_eq!(s.spots.len(), 3);
        assert!(s.is_turn_node(3) && !s.is_turn_node(0));
        let near = s.near(59.8787, 10.8053, 200.0, &[]);
        assert_eq!(near.iter().map(|x| x.1.osm_id).collect::<Vec<_>>(), vec![7, 8]);
        assert!(near[0].0 < 1.0 && (near[1].0 - 123.0).abs() < 5.0, "{near:?}");
        assert_eq!(s.near(59.8787, 10.8053, 200.0, &[kind::TURNING_LOOP]).len(), 1);
        assert_eq!(s.spots.iter().find(|x| x.osm_id == 9).unwrap().name, "P");
        // Feil kart eller feil skjema avvises.
        assert!(Spots::load_mmap(&p, 8, 2).is_err());
        assert!(Spots::load_mmap(&p, 7, 3).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn names_and_classes() {
        assert_eq!(class::of("residential"), class::RESIDENTIAL);
        assert_eq!(class::of("weird"), class::OTHER);
        assert_eq!(class::name(class::TRUNK_LINK), "trunk_link");
        assert!(class::is_main(class::TERTIARY) && !class::is_main(class::RESIDENTIAL));
        assert_eq!(kind::of("turning_circle"), Some(kind::TURNING_CIRCLE));
        assert_eq!(kind::of(""), None);
        assert_eq!(kind::name(kind::BUS_BAY), "bus_bay");
        let tags = [("amenity", "parking"), ("parking", "underground")];
        assert!(spot_of(&mut tags.iter().copied()).is_none());
        let tags = [("amenity", "parking"), ("access", "customers"), ("capacity", "90")];
        assert_eq!(spot_of(&mut tags.iter().copied()), Some((kind::PARKING, access::LIMITED, 90, String::new())));
        let tags = [("highway", "bus_stop"), ("bus_bay", "right")];
        assert_eq!(spot_of(&mut tags.iter().copied()).map(|x| x.0), Some(kind::BUS_BAY));
        let tags = [("highway", "bus_stop")];
        assert!(spot_of(&mut tags.iter().copied()).is_none());
        let tags = [("amenity", "parking"), ("access", "private")];
        assert!(spot_of(&mut tags.iter().copied()).is_none());
    }
}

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
//! et punkt er et godt sted for en taxi å vente: veiklasse, gjennomkjøringsvei,
//! `loop_s` (korteste tur ut fra punktet og tilbake uten å snu på stedet) og hvor langt
//! det er til og fra gjennomkjøringsveiene (`access_s`, `junction_m`, `through_m`, `pull_in`).
//! [`roadside_spots`] finner steder rett ved gjennomkjøringsveiene, også umerkede: de første
//! ca. 20 m av hver sidevei fra et kryss, gateparkering og merkede lommer ved veien. Alt
//! regnes ut fra grafen og `.spots` ved spørring (ingen ny sidefil).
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
            "service" => {
                service = Some(v);
                t.service = Some(v);
            }
            // Samme merker som osm::read_way gir gangprofilen, så kantene stemmer med `.pp`.
            "foot" => t.foot = Some(v),
            "area" => t.area = v == "yes",
            "motorroad" => t.motorroad = v == "yes",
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

/// Lengste kjøring (s) hver vei mellom et sted og en gjennomkjøringsvei som `access_s` leter etter.
pub const ACCESS_MAX_S: f32 = 300.0;
/// Lengste luftlinje (m) til en gjennomkjøringsvei som `through_m` leter etter.
pub const THROUGH_NEAR_M: f32 = 150.0;
/// Et merket sted (lomme, busslomme, innkjøring, taxi) så nær gjennomkjøringsveien er «rett ved» den.
pub const PULL_IN_THROUGH_M: f32 = 25.0;
/// Et punkt i en sidevei så nær (kjøreavstand) krysset med gjennomkjøringsveien er «rett inn fra» den.
pub const PULL_IN_JUNCTION_M: f32 = 40.0;
/// Parkeringsområder har koordinaten midt i området, så de får litt lengre grenser.
const PULL_IN_PARKING_M: f32 = 50.0;
const PULL_IN_PARKING_JUNCTION_M: f32 = 60.0;
/// Hvor langt inn i sideveien et munningssted (`roadside_spots`) legges, og korteste som godtas.
pub const MOUTH_M: f32 = 20.0;
const MOUTH_MIN_M: f32 = 8.0;

/// Slag stopp rett ved gjennomkjøringsveien (`WaitSpot::pull_in`), best først. 0 = ingen.
pub mod pull {
    pub const NONE: u8 = 0;
    pub const TAXI: u8 = 1;
    pub const LAYBY: u8 = 2;
    pub const BUS_BAY: u8 = 3;
    pub const PARKING_ENTRANCE: u8 = 4;
    pub const PARKING: u8 = 5;
    pub const STREET_PARKING: u8 = 6;
    pub const SIDE_STREET: u8 = 7;
    pub const NAMES: [&str; 8] = ["", "taxi", "layby", "bus_bay", "parking_entrance", "parking", "street_parking", "side_street"];

    pub fn name(p: u8) -> &'static str {
        NAMES.get(p as usize).copied().unwrap_or("")
    }

    /// Merkede steder som er en lomme å stoppe i når de ligger ved gjennomkjøringsveien.
    pub fn of_kind(k: u8) -> u8 {
        use super::kind;
        match k {
            kind::TAXI => TAXI,
            kind::LAYBY => LAYBY,
            kind::BUS_BAY => BUS_BAY,
            kind::PARKING_ENTRANCE => PARKING_ENTRANCE,
            kind::PARKING => PARKING,
            _ => NONE,
        }
    }
}

const PULL_KINDS: [u8; 5] = [kind::TAXI, kind::LAYBY, kind::BUS_BAY, kind::PARKING_ENTRANCE, kind::PARKING];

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
    /// Gatenavnet på veistykket (navnene ligger per node; i et kryss velges noden som ikke er krysset).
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
    /// Adgangsfaktor > 1 på veistykket (`destination`, `customers` o.l.).
    pub limited: bool,
    /// Kjøring fra nærmeste gjennomkjøringsvei inn til punktet pluss fra punktet ut til en
    /// gjennomkjøringsvei igjen (sann tid i sekunder, uten adgangsfaktor, og meter). 0 på en gjennomkjøringsvei;
    /// `None` når en av veiene er lengre enn [`ACCESS_MAX_S`].
    pub access_s: Option<f32>,
    pub access_m: Option<f32>,
    /// Kjøreavstand (m) mellom punktet og nærmeste kryss med en gjennomkjøringsvei (korteste av
    /// inn og ut), og krysset. 0 og punktet selv på en gjennomkjøringsvei.
    pub junction_m: Option<f32>,
    pub junction: Option<(f32, f32)>,
    /// Luftlinje (m) fra det snappede punktet til nærmeste gjennomkjøringsvei (høyst
    /// [`THROUGH_NEAR_M`]), og den veiens klasse og navn.
    pub through_m: Option<f32>,
    pub through_class: u8,
    pub through_name: Option<String>,
    /// Bilen kan stoppe rett ved gjennomkjøringsveien her ([`pull`]): taxiholdeplass, lomme,
    /// busslomme, innkjøring til parkering eller parkering innen ca. 25 m fra veien,
    /// gateparkering på eller rett ved den, eller de første 40 m av en sidevei. 0 = nei.
    pub pull_in: u8,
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

/// Kompassretning (grader fra nord) fra `a` til `b`.
pub fn bearing_deg(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (l1, l2) = ((a.0 as f64).to_radians(), (b.0 as f64).to_radians());
    let dl = ((b.1 - a.1) as f64).to_radians();
    let y = dl.sin() * l2.cos();
    let x = l1.cos() * l2.sin() - l1.sin() * l2.cos() * dl.cos();
    (y.atan2(x).to_degrees().rem_euclid(360.0)) as f32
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

/// Grafen og sidefilene som spørringene trenger, samlet. `rev` er den omvendte grafen (uten den
/// finnes verken enveiskjørte stykker der nærmeste node er enden, eller `access_s`).
#[derive(Clone, Copy)]
pub struct Net<'a> {
    pub svc: &'a crate::routing::RoutingService,
    pub g: &'a CsrGraph,
    pub rev: Option<&'a CsrGraph>,
    pub dist: &'a [f32],
    pub spots: Option<&'a Spots>,
}

/// Snappet punkt: `(meter, kant, a, b, punktet, t)` der kanten er `a → b` og `t` andelen fra `a`.
type Snap = (f32, usize, u32, u32, (f32, f32), f32);

impl Net<'_> {
    fn out(&self, u: u32) -> std::ops::Range<usize> {
        self.g.head[u as usize] as usize..self.g.head[u as usize + 1] as usize
    }

    /// Kantene inn til `u` som `(kant i g, fra-node)`.
    fn in_edges(&self, u: u32) -> Vec<(usize, u32)> {
        let Some(r) = self.rev else { return Vec::new() };
        (r.head[u as usize] as usize..r.head[u as usize + 1] as usize)
            .filter_map(|kr| {
                let v = r.edge_to[kr];
                edge_between(self.g, v, u).map(|k| (k, v))
            })
            .collect()
    }

    fn class(&self, k: usize) -> u8 {
        self.spots.map_or(class::UNKNOWN, |s| s.class[k])
    }

    fn flags(&self, k: usize) -> u8 {
        self.spots.map_or(0, |s| s.flags[k])
    }

    fn meters(&self, k: usize) -> f32 {
        self.dist.get(k).copied().unwrap_or(0.0)
    }

    /// Fart (km/t) på kanten med adgangsfaktoren med.
    fn speed(&self, k: usize) -> f32 {
        let w = self.g.edge_w[k];
        if w > 0.0 {
            self.meters(k) / w * 3.6
        } else {
            0.0
        }
    }

    /// Gjennomkjøringskant: motorvei til `tertiary` med ramper, eller (klassifisert) fart over 55 km/t;
    /// uten `.spots` fart fra 45 km/t. Samme regel som `WaitSpot::through`.
    pub fn is_through(&self, k: usize) -> bool {
        match self.spots {
            Some(s) => {
                let c = s.class[k];
                class::is_main(c) || (c != class::UNKNOWN && self.speed(k) > THROUGH_KMH)
            }
            None => self.speed(k) >= THROUGH_KMH_UNKNOWN,
        }
    }

    fn has_out_through(&self, u: u32) -> bool {
        self.out(u).any(|k| self.is_through(k))
    }

    fn has_in_through(&self, u: u32) -> bool {
        self.in_edges(u).iter().any(|&(k, _)| self.is_through(k))
    }

    /// Naboene til `u` i begge retninger, uten `u` selv.
    fn neighbors(&self, u: u32) -> Vec<u32> {
        let mut nb: Vec<u32> = self.out(u).map(|k| self.g.edge_to[k]).collect();
        if let Some(r) = self.rev {
            nb.extend_from_slice(&r.edge_to[r.head[u as usize] as usize..r.head[u as usize + 1] as usize]);
        }
        nb.retain(|&x| x != u);
        nb.sort_unstable();
        nb.dedup();
        nb
    }

    /// Navnet på veistykket `k = a → b`. Navnene ligger per node, så i et kryss kan noden ha
    /// sideveiens navn: bruk en ende som ikke er et kryss, ellers den første slike noden et par
    /// stykker videre langs veien (samme klasse) til hver side.
    fn edge_name(&self, k: usize, a: u32, b: u32) -> Option<String> {
        let name = |x: u32| self.svc.node_name(x).map(str::to_string);
        // Innkjørsler og parkeringsgater gjør ikke en node til et kryss (de har sjelden eget navn).
        let plain = |x: u32| self.svc.node_name(x).is_some() && (self.neighbors(x).len() <= 2 || self.arms(x).len() <= 2);
        // To kryss rett etter hverandre (forskjøvet kryss) har gjerne sideveiens navn begge to.
        if self.svc.node_name(a) == self.svc.node_name(b) && (plain(a) || plain(b)) {
            return name(a);
        }
        let coords = self.svc.coords.as_slice();
        for (from, start) in [(a, b), (b, a)] {
            let (mut prev, mut cur) = (from, start);
            for _ in 0..4 {
                if plain(cur) {
                    return name(cur);
                }
                // Videre langs veien (samme klasse): den eneste slike kanten, ellers den som går rettest fram
                // (høyst 30° av), ellers stopp; i et kryss mellom like veier er en tilfeldig arm feil gate.
                let ahead = bearing_deg(coords[prev as usize], coords[cur as usize]);
                let turn = |j: usize| {
                    let d = (bearing_deg(coords[cur as usize], coords[self.g.edge_to[j] as usize]) - ahead).rem_euclid(360.0);
                    d.min(360.0 - d)
                };
                let same: Vec<usize> = self.out(cur).filter(|&j| self.g.edge_to[j] != prev && self.class(j) == self.class(k)).collect();
                let next = match same.len() {
                    1 => Some(same[0]),
                    _ => same.into_iter().map(|j| (turn(j), j)).filter(|x| x.0 <= 30.0).min_by(|x, y| x.0.total_cmp(&y.0)).map(|x| x.1),
                };
                let Some(j) = next else { break };
                (prev, cur) = (cur, self.g.edge_to[j]);
            }
        }
        // Ingen navngitt node uten kryss i nærheten: en ende som ikke er et kryss, kan godt være uten navn
        // (tjenestevei); da skal ikke kryssets navn (gjennomkjøringsveien) lånes.
        let deg2 = |x: u32| self.neighbors(x).len() <= 2;
        if deg2(b) {
            name(b)
        } else if deg2(a) {
            name(a)
        } else {
            name(b).or_else(|| name(a))
        }
    }

    /// Sann kjøretid (s) på kanten `k = a → b`, uten adgangsfaktoren: en taxi som skal hente
    /// noen, er ærend-trafikk (`destination`).
    fn time(&self, k: usize, a: u32, b: u32) -> f32 {
        self.g.edge_w[k] / self.svc.access_factor(a, b).max(1.0)
    }

    fn snap(&self, lat: f32, lon: f32) -> Option<Snap> {
        let p = (lat, lon);
        let coords = self.svc.coords.as_slice();
        let mut best: Option<Snap> = None;
        let mut consider = |k: usize, a: u32, b: u32| {
            if a == b {
                return;
            }
            let (d, q, t) = project(p, coords[a as usize], coords[b as usize]);
            if best.as_ref().map_or(true, |x| d < x.0 - 1e-3 || (d <= x.0 + 1e-3 && k < x.1)) {
                best = Some((d, k, a, b, q, t));
            }
        };
        for (u, _, _) in self.svc.nearest_nodes(lat, lon, 8) {
            for k in self.out(u) {
                consider(k, u, self.g.edge_to[k]);
            }
            for (k, v) in self.in_edges(u) {
                consider(k, v, u);
            }
        }
        best
    }

    /// Kjøring mellom et punkt og nærmeste gjennomkjøringsvei. `forward`: fra punktet ut til en node
    /// med en utgående gjennomkjøringskant; ellers baklengs, inn fra en node med en inngående.
    /// `seeds` er `(node, sekunder, meter)` mellom punktet og nodene. Gir `(sekunder, meter, node)`.
    fn to_through(&self, seeds: &[(u32, f32, f32)], forward: bool, skip: &dyn Fn(usize) -> bool, max_s: f32) -> Option<(f32, f32, u32)> {
        let mut best: HashMap<u32, f32> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<(OrderedFloat<f32>, u32, OrderedFloat<f32>)>> = BinaryHeap::new();
        for &(u, s, m) in seeds {
            if s <= max_s && best.get(&u).map_or(true, |&b| s < b) {
                best.insert(u, s);
                heap.push(Reverse((OrderedFloat(s), u, OrderedFloat(m))));
            }
        }
        while let Some(Reverse((OrderedFloat(c), u, OrderedFloat(m)))) = heap.pop() {
            if best.get(&u).is_some_and(|&b| c > b) {
                continue;
            }
            if (forward && self.has_out_through(u)) || (!forward && self.has_in_through(u)) {
                return Some((c, m, u));
            }
            let next: Vec<(usize, u32)> =
                if forward { self.out(u).map(|k| (k, self.g.edge_to[k])).collect() } else { self.in_edges(u) };
            for (k, v) in next {
                let nc = c + if forward { self.time(k, u, v) } else { self.time(k, v, u) };
                if v == u || skip(k) || nc > max_s || best.get(&v).is_some_and(|&b| nc >= b) {
                    continue;
                }
                best.insert(v, nc);
                heap.push(Reverse((OrderedFloat(nc), v, OrderedFloat(m + self.meters(k)))));
            }
        }
        None
    }

    /// Kjøring fra punktet (andel `t` fra `a` på kanten `k = a → b`) ut til og inn fra nærmeste gjennomkjøringsvei,
    /// som [`Net::to_through`] gir den: `(ut, inn)`.
    #[allow(clippy::type_complexity)]
    fn access_at(&self, k: usize, a: u32, b: u32, t: f32, skip: &dyn Fn(usize) -> bool) -> (Option<(f32, f32, u32)>, Option<(f32, f32, u32)>) {
        let (wk, dk) = (self.time(k, a, b), self.meters(k));
        let (mut out_seeds, mut in_seeds) = (vec![(b, (1.0 - t) * wk, (1.0 - t) * dk)], vec![(a, t * wk, t * dk)]);
        if let Some(j) = edge_between(self.g, b, a) {
            let wj = self.time(j, b, a);
            out_seeds.push((a, t * wj, t * self.meters(j)));
            in_seeds.push((b, (1.0 - t) * wj, (1.0 - t) * self.meters(j)));
        }
        (self.to_through(&out_seeds, true, skip, ACCESS_MAX_S), self.to_through(&in_seeds, false, skip, ACCESS_MAX_S))
    }

    /// Kjørbar kant mellom `u` og naboen `x` (helst `u → x`) som teller som en arm i et kryss: med veiklasse
    /// (ikke ferje), ikke innkjørsel eller parkeringsgate.
    fn arm_edge(&self, u: u32, x: u32) -> Option<usize> {
        let ok = |k: &usize| self.class(*k) != class::UNKNOWN && self.flags(*k) & (flag::DRIVEWAY | flag::PARKING_AISLE) == 0;
        edge_between(self.g, u, x).filter(ok).or_else(|| edge_between(self.g, x, u).filter(ok))
    }

    /// Armene ut fra `u`: `(nabo, kant)`.
    fn arms(&self, u: u32) -> Vec<(u32, usize)> {
        self.neighbors(u).into_iter().filter_map(|x| self.arm_edge(u, x).map(|k| (x, k))).collect()
    }

    /// Nærmeste gjennomkjøringskant innen `max_m` (luftlinje) fra `p`: `(meter, kant, a, b)`.
    fn through_near(&self, p: (f32, f32), max_m: f32) -> Option<(f32, usize, u32, u32)> {
        let coords = self.svc.coords.as_slice();
        let mut best: Option<(f32, usize, u32, u32)> = None;
        // Kantene er sjelden lengre enn 150 m i tettbygd strøk; begge ender kan da ligge utenfor `max_m`.
        for u in self.svc.nodes_within(p.0, p.1, max_m + 150.0) {
            for k in self.out(u) {
                if !self.is_through(k) {
                    continue;
                }
                let v = self.g.edge_to[k];
                let d = project(p, coords[u as usize], coords[v as usize]).0;
                if d <= max_m && best.map_or(true, |b| d < b.0 - 1e-3 || (d <= b.0 + 1e-3 && k < b.1)) {
                    best = Some((d, k, u, v));
                }
            }
        }
        best
    }

    /// `WaitSpot` for punktet `snapped` på kanten `k = a → b` (andel `t` fra `a`); `query` er
    /// punktet kunden står på (for `spot` og lommene).
    #[allow(clippy::too_many_arguments)]
    fn describe(&self, k: usize, a: u32, b: u32, t: f32, snapped: (f32, f32), snap_m: f32, query: (f32, f32), max_loop_s: f32) -> WaitSpot {
        let (g, spots) = (self.g, self.spots);
        let node = if t < 0.5 { a } else { b };
        let (cls, flags) = (self.class(k), self.flags(k));
        let factor = self.svc.access_factor(a, b);
        let w = g.edge_w[k] / factor.max(1.0);
        let speed_kmh = if w > 0.0 { self.meters(k) / w * 3.6 } else { 0.0 };
        let kb = edge_between(g, b, a);
        let oneway = kb.is_none();
        let nb = self.neighbors(node);
        let rank_pct = self.svc.node_rank_pct(node);
        // CH-rangen er med i svaret, men er et svakt tegn på formnoder midt på en vei (median ca. 0,68
        // både for primary og residential i Oslo), så den avgjør ikke gjennomkjøring.
        let through = class::is_main(cls)
            || speed_kmh > THROUGH_KMH
            || (cls == class::UNKNOWN && speed_kmh >= THROUGH_KMH_UNKNOWN);
        let turn = |x: u32| spots.is_some_and(|s| s.is_turn_node(x));
        // Innkjørsler til private hus er ingen vei å kjøre rundt på (med mindre punktet ligger på en).
        let own_driveway = flags & flag::DRIVEWAY != 0;
        let skip = |j: usize| !own_driveway && spots.is_some_and(|s| s.flags[j] & flag::DRIVEWAY != 0);
        let lp = shortest_loop(g, self.dist, node, turn, skip, max_loop_s);
        let spot = spots.and_then(|s| s.near(query.0, query.1, SPOT_NEAR_M, &[]).into_iter().next().map(|(d, sp)| (d, sp.clone())));
        let stop_ok = !class::is_motorway(cls)
            && flags & (flag::TUNNEL | flag::BRIDGE | flag::ROUNDABOUT) == 0
            && speed_kmh <= STOP_KMH;

        // Hvor langt er det til og fra gjennomkjøringsveien?
        let on_through = self.is_through(k) || kb.is_some_and(|j| self.is_through(j));
        let (mut access, mut junction) = (None, None);
        if on_through {
            access = Some((0.0, 0.0));
            junction = Some((0.0, snapped));
        } else if self.rev.is_some() {
            let (out, inn) = self.access_at(k, a, b, t, &skip);
            if let (Some(o), Some(i)) = (out, inn) {
                access = Some((o.0 + i.0, o.1 + i.1));
            }
            junction = [out, inn]
                .into_iter()
                .flatten()
                .min_by(|x, y| x.1.total_cmp(&y.1))
                .map(|(_, m, n)| (m, self.svc.coords[n as usize]));
        }
        let near_road = if on_through { Some((0.0, k, a, b)) } else { self.through_near(snapped, THROUGH_NEAR_M) };
        let (through_class, through_name) = match near_road {
            Some((_, j, x, y)) if on_through && !self.is_through(j) => (self.class(kb.unwrap()), self.edge_name(kb.unwrap(), y, x)),
            Some((_, j, x, y)) => (self.class(j), self.edge_name(j, x, y)),
            None => (class::UNKNOWN, None),
        };
        let through_m = near_road.map(|x| x.0);

        // Kan bilen stoppe rett ved gjennomkjøringsveien?
        let jm = junction.map(|j| j.0);
        let close = |through_lim: f32, junction_lim: f32| {
            on_through || through_m.is_some_and(|d| d <= through_lim) || jm.is_some_and(|d| d <= junction_lim)
        };
        let mut pull_in = pull::NONE;
        let mut take = |p: u8| {
            if p != pull::NONE && (pull_in == pull::NONE || p < pull_in) {
                pull_in = p;
            }
        };
        if let Some(s) = spots {
            for (d, sp) in s.near(query.0, query.1, PULL_IN_PARKING_M, &PULL_KINDS) {
                let parking = sp.kind == kind::PARKING;
                let (near_m, junction_lim) =
                    if parking { (PULL_IN_PARKING_M, PULL_IN_PARKING_JUNCTION_M) } else { (PULL_IN_THROUGH_M, PULL_IN_JUNCTION_M) };
                // Stedet selv må ligge ved veien: det snappede punktet er ikke langt unna, og det er nær
                // gjennomkjøringsveien (luftlinje eller kjøring fra krysset).
                if d <= near_m && snap_m <= near_m && close(near_m, junction_lim) {
                    take(pull::of_kind(sp.kind));
                }
            }
        }
        if flags & flag::STREET_PARKING != 0 && stop_ok && close(0.0, PULL_IN_JUNCTION_M) {
            take(pull::STREET_PARKING);
        }
        if flags & flag::PARKING_AISLE != 0 && jm.is_some_and(|d| d <= PULL_IN_PARKING_JUNCTION_M) {
            take(pull::PARKING);
        }
        if !on_through && stop_ok && !own_driveway && jm.is_some_and(|d| d <= PULL_IN_JUNCTION_M) {
            take(pull::SIDE_STREET);
        }

        WaitSpot {
            snapped,
            snap_m,
            node,
            edge: k as u32,
            class: cls,
            flags,
            name: self.edge_name(k, a, b),
            speed_kmh,
            oneway,
            degree: nb.len() as u32,
            rank_pct,
            through,
            loop_s: lp.map(|x| x.0),
            loop_m: lp.map(|x| x.1),
            spot,
            stop_ok,
            limited: factor > 1.0,
            access_s: access.map(|x| x.0),
            access_m: access.map(|x| x.1),
            junction_m: jm,
            junction: junction.map(|j| j.1),
            through_m,
            through_class,
            through_name,
            pull_in,
        }
    }
}

/// Hvor godt egnet er punktet `(lat, lon)` for en taxi å vente/hente på? Snapper til
/// nærmeste kjørbare veistykke (i snappenettet til `svc`, så samme veier som `route`) og
/// gir veiklasse, fart, enveis, gjennomkjøring, `loop_s`, nærmeste merkede sted og hvor
/// langt det er til gjennomkjøringsveiene (`access_s`, `junction_m`, `through_m`, `pull_in`).
/// `g`/`dist` er `.pp`-grafen og kantlengdene, `rev` den omvendte grafen (for enveiskjørte
/// stykker der den nærmeste noden er enden, og for `access_s`). `spots` kan mangle (eldre kart):
/// da er klassen ukjent og gjennomkjøring avgjøres av fart. `None` når grafen er tom.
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
    let net = Net { svc, g, rev, dist, spots };
    let (snap_m, k, a, b, snapped, t) = net.snap(lat, lon)?;
    Some(net.describe(k, a, b, t, snapped, snap_m, (lat, lon), max_loop_s))
}

/// Et sted rett ved gjennomkjøringsveien fra [`roadside_spots`].
#[derive(Debug, Clone, PartialEq)]
pub struct Roadside {
    /// `side_street_mouth` (ca. 20 m inn i en sidevei fra krysset), `parking_mouth` (det samme inn
    /// i en parkeringsgate), `street_parking` (gateparkering på gjennomkjøringsveien) eller slaget
    /// til et merket sted (`taxi`, `layby`, `bus_bay`, `parking_entrance`, `parking`).
    pub kind: &'static str,
    /// Der bilen stopper (og kunden går til).
    pub point: (f32, f32),
    /// Luftlinje fra spørrepunktet.
    pub distance_m: f32,
    /// Munninger: retningen fra krysset inn i sideveien, og gjennomkjøringsveiens retning i krysset.
    pub heading_deg: Option<f32>,
    pub road_heading_deg: Option<f32>,
    pub info: WaitSpot,
    /// Bare for `junction` ([`junction_spots`]): krysset stedet hører til.
    pub junction: Option<Junction>,
}

/// Krysset et `junction`-sted ligger ved.
#[derive(Debug, Clone, PartialEq)]
pub struct Junction {
    /// Kryssnoden (`.pp`-nummer) og koordinaten.
    pub node: u32,
    pub point: (f32, f32),
    /// Kjørbare armer (uten innkjørsler og parkeringsgater): 3 = T-kryss, 4 = firevegskryss.
    pub degree: u32,
    /// Kjøreavstand (m) langs armen fra kryssnoden til stedet.
    pub arm_m: f32,
    /// Gatenavnene på armene, armen stedet ligger på først.
    pub streets: Vec<String>,
}

/// Sideveier som kan få et munningssted: rolige kjørbare veier, ikke innkjørsel, tunnel, bru eller rundkjøring.
fn is_side(net: &Net, k: usize) -> bool {
    let c = net.class(k);
    matches!(c, class::RESIDENTIAL | class::SERVICE | class::UNCLASSIFIED | class::LIVING_STREET)
        && !net.is_through(k)
        && net.flags(k) & (flag::DRIVEWAY | flag::TUNNEL | flag::BRIDGE | flag::ROUNDABOUT) == 0
}

/// En munning: kryssnoden `j`, første kant `k0` inn i sideveien, punktet (`k = a → b`, andel `t`), og
/// gjennomkjøringsveiens retning i krysset.
struct Mouth {
    j: u32,
    k0: usize,
    k: usize,
    a: u32,
    b: u32,
    t: f32,
    p: (f32, f32),
    road_heading: Option<f32>,
}

/// Munningene fra kryssene `nodes` med en gjennomkjøringsvei (ikke motorvei): ca. [`MOUTH_M`] inn i hver sidevei,
/// gjennom noder uten avkjørsler.
fn mouths(net: &Net, nodes: &[u32]) -> Vec<Mouth> {
    let (g, coords) = (net.g, net.svc.coords.as_slice());
    let mut out = Vec::new();
    for &j in nodes {
        let main: Vec<usize> = net.out(j).filter(|&k| net.is_through(k)).collect();
        let main_in = net.in_edges(j).into_iter().filter(|&(k, _)| net.is_through(k)).map(|x| x.0);
        let all_main: Vec<usize> = main.iter().copied().chain(main_in).collect();
        if all_main.is_empty() || all_main.iter().all(|&k| matches!(net.class(k), class::MOTORWAY | class::MOTORWAY_LINK)) {
            continue;
        }
        let road_heading = all_main.first().map(|&k| {
            let (x, y) = if main.contains(&k) { (j, g.edge_to[k]) } else { (net.in_edges(j).iter().find(|e| e.0 == k).unwrap().1, j) };
            bearing_deg(coords[x as usize], coords[y as usize])
        });
        for k0 in net.out(j) {
            if !is_side(net, k0) {
                continue;
            }
            // Følg sideveien gjennom noder uten avkjørsler til ca. MOUTH_M inn.
            let (mut prev, mut cur, mut k, mut acc) = (j, g.edge_to[k0], k0, 0.0f32);
            let at = loop {
                let len = net.meters(k);
                if acc + len >= MOUTH_M {
                    break Some((k, prev, cur, ((MOUTH_M - acc) / len.max(1e-3)).clamp(0.0, 1.0)));
                }
                acc += len;
                let nb = net.neighbors(cur);
                let next = if nb.len() == 2 { nb.iter().copied().find(|&x| x != prev) } else { None };
                match next.and_then(|x| edge_between(g, cur, x).map(|e| (x, e))) {
                    Some((x, e)) if is_side(net, e) => {
                        (prev, cur, k) = (cur, x, e);
                    }
                    _ => break (acc >= MOUTH_MIN_M).then_some((k, prev, cur, 1.0)),
                }
            };
            let Some((k, a, b, t)) = at else { continue };
            let (pa, pb) = (coords[a as usize], coords[b as usize]);
            let p = (pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t);
            out.push(Mouth { j, k0, k, a, b, t, p, road_heading });
        }
    }
    out
}

/// Steder der en taxi kan stoppe rett ved gjennomkjøringsveiene innen `radius_m` (luftlinje fra
/// punktet til stedet), også der OSM ikke har merket noe: ca. [`MOUTH_M`] inn i hver sidevei
/// (boliggate, tjenestevei, `unclassified`, gatetun; ikke innkjørsel) fra et kryss med en
/// gjennomkjøringsvei, gateparkering langs gjennomkjøringsveien, og merkede steder (taxi, lomme,
/// busslomme, innkjøring, parkering) som ligger rett ved den (`pull_in`). Nærmeste først, med
/// `WaitSpot` for hvert sted. Tom uten `.spots` (klassene trengs for å skille sidevei fra hovedvei).
#[allow(clippy::too_many_arguments)]
pub fn roadside_spots(
    svc: &crate::routing::RoutingService,
    g: &CsrGraph,
    rev: Option<&CsrGraph>,
    dist: &[f32],
    spots: Option<&Spots>,
    lat: f32,
    lon: f32,
    radius_m: f32,
    max_loop_s: f32,
) -> Vec<Roadside> {
    let Some(s) = spots else { return Vec::new() };
    let net = Net { svc, g, rev, dist, spots };
    let coords = svc.coords.as_slice();
    let q = (lat, lon);
    let mut out: Vec<Roadside> = Vec::new();
    let mut nodes = svc.nodes_within(lat, lon, radius_m + MOUTH_M + 10.0);
    nodes.sort_unstable();

    // Munninger: fra hvert kryss med en gjennomkjøringsvei (ikke motorvei) inn i hver sidevei.
    for Mouth { j, k0, k, a, b, t, p, road_heading } in mouths(&net, &nodes) {
        let d = haversine_m(lat, lon, p.0, p.1);
        if d > radius_m {
            continue;
        }
        let info = net.describe(k, a, b, t, p, 0.0, p, max_loop_s);
        if !info.stop_ok {
            continue;
        }
        let kind = if net.flags(k0) & flag::PARKING_AISLE != 0 { "parking_mouth" } else { "side_street_mouth" };
        let heading = Some(bearing_deg(coords[j as usize], p));
        out.push(Roadside { kind, point: p, distance_m: d, heading_deg: heading, road_heading_deg: road_heading, info, junction: None });
    }

    // Gateparkering på gjennomkjøringsveien: punktet på kanten nærmest spørrepunktet.
    for &u in &nodes {
        for k in net.out(u) {
            let v = g.edge_to[k];
            if !net.is_through(k) || net.flags(k) & flag::STREET_PARKING == 0 {
                continue;
            }
            let (d, p, t) = project(q, coords[u as usize], coords[v as usize]);
            if d > radius_m {
                continue;
            }
            let info = net.describe(k, u, v, t, p, 0.0, p, max_loop_s);
            if info.stop_ok {
                let heading = Some(bearing_deg(coords[u as usize], coords[v as usize]));
                out.push(Roadside { kind: "street_parking", point: p, distance_m: d, heading_deg: None, road_heading_deg: heading, info, junction: None });
            }
        }
    }

    // Merkede steder rett ved gjennomkjøringsveien.
    for (d, sp) in s.near(lat, lon, radius_m, &PULL_KINDS) {
        let Some((snap_m, k, a, b, snapped, t)) = net.snap(sp.lat, sp.lon) else { continue };
        let info = net.describe(k, a, b, t, snapped, snap_m, (sp.lat, sp.lon), max_loop_s);
        if info.pull_in != pull::NONE && info.pull_in <= pull::PARKING {
            out.push(Roadside { kind: kind::name(sp.kind), point: (sp.lat, sp.lon), distance_m: d, heading_deg: None, road_heading_deg: None, info, junction: None });
        }
    }

    out.sort_by(|x, y| x.distance_m.total_cmp(&y.distance_m).then(x.kind.cmp(y.kind)));
    // Samme slag innen 15 m (f.eks. gateparkering på to kanter av samme vei, eller begge retninger) er ett sted.
    let mut kept: Vec<Roadside> = Vec::with_capacity(out.len());
    for r in out {
        let dup = kept.iter().any(|x| {
            (x.kind == r.kind && haversine_m(x.point.0, x.point.1, r.point.0, r.point.1) < 15.0)
                || (r.kind == "street_parking" && x.kind == "street_parking" && x.info.through_name.is_some() && x.info.through_name == r.info.through_name)
        });
        if !dup {
            kept.push(r);
        }
    }
    kept
}

/// Hvor langt ut på armen fra kryssnoden et `junction`-sted legges (standard), og grensene for `arm_m`.
pub const JUNCTION_ARM_M: f32 = 10.0;
pub const JUNCTION_ARM_MIN_M: f32 = 8.0;
pub const JUNCTION_ARM_MAX_M: f32 = 30.0;
/// Stans er forbudt i krysset og nærmere enn 5 m fra kanten av den kryssende kjørebanen (trafikkreglene § 17);
/// kanten ligger ca. 3 m fra midtlinjen, så stedet holdes minst 8 m fra neste kryssnode på armen.
const JUNCTION_CLEAR_M: f32 = 8.0;
/// Kryss og steder så nær hverandre (eller en munning) er ett sted.
const JUNCTION_MERGE_M: f32 = 15.0;
/// En arm som er tjenestevei (ofte inn til garasjer eller parkering) velges bare når den sparer mer enn så mye `access_s`.
const JUNCTION_SERVICE_S: f32 = 10.0;

/// Et punkt på en arm: `(kant a → b, a, b, t, punkt, meter fra krysset)`.
type ArmAt = (usize, u32, u32, f32, (f32, f32), f32);
/// Rangering av armene: `(access_s med påslag, tjenestevei, enveis, kant)`, lavest først.
type ArmKey = (f32, u8, bool, usize);

/// Rolige veier et kryssted kan ligge på.
fn is_quiet(c: u8) -> bool {
    matches!(c, class::RESIDENTIAL | class::LIVING_STREET | class::UNCLASSIFIED | class::SERVICE)
}

/// Punktet `want_m` ut på armen fra krysset `j` mot naboen `x` (gjennom noder med to armer; innkjørsler teller
/// ikke), men aldri nærmere neste kryss enn [`JUNCTION_CLEAR_M`]: `(kant a → b, a, b, t, punkt, meter fra krysset)`.
/// `None` når det blir kortere enn [`JUNCTION_ARM_MIN_M`], eller armen fram til punktet går gjennom tunnel, bru,
/// rundkjøring eller ikke er en rolig vei.
fn arm_point(net: &Net, j: u32, x: u32, want_m: f32) -> Option<ArmAt> {
    let mut segs: Vec<(u32, u32, usize, f32)> = Vec::new();
    let (mut prev, mut cur, mut acc) = (j, x, 0.0f32);
    let end_clear = loop {
        let k = net.arm_edge(prev, cur)?;
        let len = net.meters(k);
        segs.push((prev, cur, k, len));
        acc += len;
        if acc >= want_m + JUNCTION_CLEAR_M || segs.len() > 64 {
            break 0.0;
        }
        let arms = net.arms(cur);
        match arms.len() {
            1 => break 0.0,
            2 if cur != j => (prev, cur) = (cur, arms.iter().find(|a| a.0 != prev).map_or(prev, |a| a.0)),
            _ => break JUNCTION_CLEAR_M,
        }
    };
    let pos = want_m.min(acc - end_clear);
    if pos < JUNCTION_ARM_MIN_M {
        return None;
    }
    let mut s = 0.0f32;
    for &(u, v, k, len) in &segs {
        if net.is_through(k) || !is_quiet(net.class(k)) || net.flags(k) & (flag::TUNNEL | flag::BRIDGE | flag::ROUNDABOUT) != 0 {
            return None;
        }
        if s + len >= pos {
            let f = ((pos - s) / len.max(1e-3)).clamp(0.0, 1.0);
            let (pu, pv) = (net.svc.coords[u as usize], net.svc.coords[v as usize]);
            let p = (pu.0 + (pv.0 - pu.0) * f, pu.1 + (pv.1 - pu.1) * f);
            // Kanten i gangretningen når den finnes, ellers den motsatte (enveis mot krysset).
            return Some(match edge_between(net.g, u, v) {
                Some(e) => (e, u, v, f, p, pos),
                None => (k, v, u, 1.0 - f, p, pos),
            });
        }
        s += len;
    }
    None
}

/// Steder like ved kryss mellom rolige gater inne i et felt (T-kryss og firevegskryss mellom boliggater o.l.): lette
/// å finne, og bilen kan komme fra begge kanter og snu i krysset. For hvert kryss innen `radius_m` med minst tre
/// kjørbare armer (ikke innkjørsel, parkeringsgate eller rundkjøring), minst to av dem gater (ikke tjenestevei), og uten
/// gjennomkjøringsvei (de har munningene i [`roadside_spots`]) legges ett sted `arm_m` (8–30 m, standard 10) ut på den
/// armen som gir kortest kjøring inn fra og ut til gjennomkjøringsveiene (`access_s`; en tjenestevei må spare over 10 s),
/// aldri nærmere neste kryss enn 8 m og ikke i tunnel eller på bru. Kryss
/// som ligger innen 15 m fra hverandre er ett (det med lavest `access_s` vinner), og et sted innen 15 m fra en munning
/// er munningen. Nærmeste først, med `WaitSpot` for punktet og [`Junction`]. Tom uten `.spots`.
#[allow(clippy::too_many_arguments)]
pub fn junction_spots(
    svc: &crate::routing::RoutingService,
    g: &CsrGraph,
    rev: Option<&CsrGraph>,
    dist: &[f32],
    spots: Option<&Spots>,
    lat: f32,
    lon: f32,
    radius_m: f32,
    arm_m: f32,
    max_loop_s: f32,
) -> Vec<Roadside> {
    if spots.is_none() {
        return Vec::new();
    }
    let net = Net { svc, g, rev, dist, spots };
    let coords = svc.coords.as_slice();
    let arm_m = if arm_m.is_finite() { arm_m.clamp(JUNCTION_ARM_MIN_M, JUNCTION_ARM_MAX_M) } else { JUNCTION_ARM_M };
    let mut nodes = svc.nodes_within(lat, lon, radius_m + arm_m + 10.0);
    nodes.sort_unstable();
    let skip = |k: usize| net.flags(k) & flag::DRIVEWAY != 0;
    let through_arm = |j: u32, x: u32| [edge_between(g, j, x), edge_between(g, x, j)].into_iter().flatten().any(|k| net.is_through(k));
    let roundabout = |j: u32| net.out(j).chain(net.in_edges(j).into_iter().map(|e| e.0)).any(|k| net.flags(k) & flag::ROUNDABOUT != 0);

    // Beste arm per kryss: (access_s, kryss, armene, punktet).
    let mut found: Vec<(f32, u32, Vec<(u32, usize)>, ArmAt)> = Vec::new();
    for &j in &nodes {
        let arms = net.arms(j);
        // Minst to armer er gater (ikke tjenestevei): kryss bare mellom tjenesteveier ligger gjerne i garasje- og parkeringsanlegg.
        let streets = arms.iter().filter(|&&(_, k)| net.class(k) != class::SERVICE).count();
        if arms.len() < 3 || streets < 2 || arms.iter().any(|&(x, _)| through_arm(j, x)) || roundabout(j) {
            continue;
        }
        let mut best: Option<(ArmKey, ArmAt)> = None;
        for &(x, _) in &arms {
            let Some(at) = arm_point(&net, j, x, arm_m) else { continue };
            let (k, a, b, t) = (at.0, at.1, at.2, at.3);
            let service = net.class(k) == class::SERVICE;
            let access = match net.access_at(k, a, b, t, &skip) {
                (Some(o), Some(i)) => o.0 + i.0 + if service { JUNCTION_SERVICE_S } else { 0.0 },
                _ => f32::INFINITY,
            };
            // Kortest inn og ut (tjenestevei med påslag); så gate før tjenestevei, toveis før enveis.
            let key = (access, service as u8, edge_between(g, b, a).is_none(), k);
            if best.as_ref().is_none_or(|(bk, _)| key.0 < bk.0 - 1e-3 || ((key.0 - bk.0).abs() <= 1e-3 && (key.1, key.2, key.3) < (bk.1, bk.2, bk.3))) {
                best = Some((key, at));
            }
        }
        if let Some((key, at)) = best {
            found.push((key.0, j, arms, at));
        }
    }
    found.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));

    let mut near_nodes = svc.nodes_within(lat, lon, radius_m + arm_m + MOUTH_M + JUNCTION_MERGE_M + 10.0);
    near_nodes.sort_unstable();
    let mouth_pts: Vec<(f32, f32)> = mouths(&net, &near_nodes).into_iter().map(|m| m.p).collect();
    let close = |p: (f32, f32), q: (f32, f32)| haversine_m(p.0, p.1, q.0, q.1) < JUNCTION_MERGE_M;
    let mut out: Vec<Roadside> = Vec::new();
    for (_, j, arms, (k, a, b, t, p, pos)) in found {
        let jp = coords[j as usize];
        let merged = out.iter().any(|r| r.junction.as_ref().is_some_and(|x| close(x.point, jp)) || close(r.point, p));
        if merged || mouth_pts.iter().any(|&m| close(m, p)) {
            continue;
        }
        let info = net.describe(k, a, b, t, p, 0.0, p, max_loop_s);
        if !info.stop_ok {
            continue;
        }
        let mut streets: Vec<String> = info.name.iter().cloned().collect();
        for &(x, e) in &arms {
            let (u, v) = if g.edge_to[e] == x { (j, x) } else { (x, j) };
            if let Some(n) = net.edge_name(e, u, v).filter(|n| !streets.contains(n)) {
                streets.push(n);
            }
        }
        let junction = Junction { node: j, point: jp, degree: arms.len() as u32, arm_m: pos, streets };
        let (d, heading) = (haversine_m(lat, lon, p.0, p.1), Some(bearing_deg(jp, p)));
        out.push(Roadside { kind: "junction", point: p, distance_m: d, heading_deg: heading, road_heading_deg: None, info, junction: Some(junction) });
    }
    // Kryssene ble hentet litt utenfor radien (punktet kan ligge innenfor); bare punkter innenfor tas med.
    out.retain(|r| r.distance_m <= radius_m);
    out.sort_by(|x, y| x.distance_m.total_cmp(&y.distance_m));
    out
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

    #[test]
    fn pull_kinds_and_bearing() {
        assert_eq!(pull::name(pull::SIDE_STREET), "side_street");
        assert_eq!(pull::of_kind(kind::BUS_BAY), pull::BUS_BAY);
        assert_eq!(pull::of_kind(kind::LOOP_ROAD), pull::NONE);
        assert!(pull::TAXI < pull::LAYBY && pull::PARKING < pull::STREET_PARKING && pull::STREET_PARKING < pull::SIDE_STREET);
        assert!(bearing_deg((60.0, 10.0), (60.001, 10.0)) < 0.01);
        assert!((bearing_deg((60.0, 10.0), (60.0, 10.001)) - 90.0).abs() < 0.01);
        assert!((bearing_deg((60.0, 10.0), (59.999, 10.0)) - 180.0).abs() < 0.01);
    }
}

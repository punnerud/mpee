//! OSRM's API on MPEE's engine.
//!
//! [`Engine::query`] answers the URLs `osrm-routed` answers, with the same
//! options, result objects and error codes. The HTTP server, the C library
//! and the Python module are all thin layers over it, and it in turn asks the
//! one engine in `dijeng` — routes, tables, trips and matching share its
//! search and its N×N code — so every interface gives the same answer.

mod datex;
mod extras;
mod flat;
pub mod hint;
pub mod http;
mod json;
pub mod live;
pub mod packed;
pub mod params;
mod route;
mod steps;
mod tile;
pub mod tools;
pub mod vehicles;

use dijeng::places::Leg;
use dijeng::routing::RoutingService;
use dijeng::streets::{self, SnapRules, Snap};
use json::Json;
use params::{Params, Place, Service};
use rayon::prelude::*;

/// What went wrong, in OSRM's terms.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Error { code, message: message.into() }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for Error {}

/// Largest requests to accept; negative means any size. The defaults are
/// those of `osrm-routed`.
#[derive(Clone, Debug)]
pub struct Limits {
    pub viaroute: i64,
    pub trip: i64,
    pub table: i64,
    pub matching: i64,
    pub nearest: i64,
    pub alternatives: i64,
    /// Metres; the most a match request may ask for.
    pub matching_radius: f64,
    /// Metres; for requests that don't give one. Negative: unlimited.
    pub default_radius: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            viaroute: 500,
            trip: 100,
            table: 100,
            matching: 100,
            nearest: 100,
            alternatives: 3,
            matching_radius: -1.0,
            default_radius: -1.0,
        }
    }
}

impl Limits {
    pub fn none() -> Self {
        Limits { viaroute: -1, trip: -1, table: -1, matching: -1, nearest: -1, alternatives: i64::MAX, ..Default::default() }
    }
}

fn over(limit: i64, n: usize) -> bool {
    limit > 0 && n as i64 > limit
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Driving,
    Cycling,
    Walking,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Driving => "driving",
            Mode::Cycling => "cycling",
            Mode::Walking => "walking",
        }
    }
    /// m/s; what map matching believes possible. From OSRM's profiles.
    fn max_speed(self) -> f64 {
        match self {
            Mode::Driving => 180.0 / 3.6,
            Mode::Cycling => 110.0 / 3.6,
            Mode::Walking => 40.0 / 3.6,
        }
    }
}

pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

const JSON: &str = "application/json; charset=UTF-8";
const TILE: &str = "application/x-protobuf";
const FLAT: &str = "application/x-flatbuffers;schema=osrm.engine.api.fbresult";

impl Response {
    pub fn error(e: &Error) -> Self {
        let mut j = Json::new();
        j.open('{').key("code").str(e.code).key("message").str(&e.message).close('}');
        Response { status: 400, content_type: JSON, body: j.finish() }
    }
}

impl From<Result<String, Error>> for Response {
    fn from(r: Result<String, Error>) -> Self {
        match r {
            Ok(s) => Response { status: 200, content_type: JSON, body: s.into_bytes() },
            Err(e) => Response::error(&e),
        }
    }
}

/// `/route/…?a=1&vehicle=height:4&b=2` → `/route/…?a=1&b=2` and `height:4`.
fn split_vehicle(target: &str) -> Option<(String, &str)> {
    let (path, query) = target.split_once('?')?;
    let vehicle = query.split('&').find_map(|p| p.strip_prefix("vehicle="))?;
    let rest: Vec<&str> = query.split('&').filter(|p| !p.starts_with("vehicle=")).collect();
    Some((if rest.is_empty() { path.to_owned() } else { format!("{path}?{}", rest.join("&")) }, vehicle))
}

pub struct Engine {
    pub svc: RoutingService,
    /// The map without some classes of road, by `streets::flag`s.
    without: Vec<RoutingService>,
    pub limits: Limits,
    pub mode: Mode,
    /// Identifies the map in hints.
    checksum: u32,
    /// Learns travel times from reports, if so asked.
    pub live: Option<std::sync::Arc<live::Live>>,
    /// Makes maps for vehicles described in requests, if so asked.
    pub vehicles: Option<std::sync::Arc<vehicles::Vehicles>>,
}

impl Engine {
    /// `map` is what the cache files are called without `.pp`, `.ch`, ….
    pub fn open(map: &str, limits: Limits) -> std::io::Result<Self> {
        let svc = RoutingService::open_map(map)?;
        let mode = match svc.streets.profile.as_str() {
            "bicycle" => Mode::Cycling,
            "foot" => Mode::Walking,
            _ => Mode::Driving,
        };
        let mut without = Vec::new();
        for set in 1..1u16 << streets::CLASSES.len() {
            let flags = (0..streets::CLASSES.len()).filter(|i| set >> i & 1 == 1).map(|i| streets::CLASSES[i].1).sum();
            if std::path::Path::new(&streets::excluding_path(map, flags)).is_file() {
                without.push(RoutingService::open_excluding(map, flags)?);
            }
        }
        Ok(Self::with_service(svc, without, limits, mode))
    }

    pub fn with_service(svc: RoutingService, without: Vec<RoutingService>, limits: Limits, mode: Mode) -> Self {
        let st = &svc.streets;
        let mut h = 0x811c_9dc5u32;
        let mut mix = |v: u32| h = (h ^ v).wrapping_mul(0x0100_0193);
        mix(st.len() as u32);
        mix(st.pos.len() as u32);
        let step = (st.len() / 1000).max(1);
        for s in (0..st.len()).step_by(step) {
            let p = st.position(st.ends[s].0);
            [p.0 as u32, p.1 as u32, st.ends[s].1, st.secs[s].0.to_bits()].into_iter().for_each(&mut mix);
        }
        Engine { svc, without, limits, mode, checksum: h, live: None, vehicles: None }
    }

    /// Answer a URL (path and query, as in an HTTP request line).
    pub fn query(&self, target: &str) -> Response {
        let target = percent_decode(target);
        let Some((target, vehicle)) = split_vehicle(&target) else { return self.answer(&target) };
        let wanted = target.split(['?', '&']).find_map(|p| p.strip_prefix("exclude=")).unwrap_or("");
        let exclude = streets::CLASSES.iter().filter(|c| wanted.split(',').any(|w| w == c.0)).map(|c| c.1).sum();
        match self.for_vehicle(vehicle, exclude) {
            Ok(engine) => engine.answer(&target),
            Err(e) => Response::error(&e),
        }
    }

    /// Lets requests describe their vehicle: `osm` is the file `map` was made
    /// from. See [`vehicles`].
    pub fn with_vehicles(&mut self, map: &str, osm: &str, named: &[String], at_most: usize) -> Result<(), String> {
        let v = vehicles::Vehicles::new(map, osm, self.mode.name(), named, self.limits.clone(), at_most)?;
        self.vehicles = Some(std::sync::Arc::new(v));
        Ok(())
    }

    /// The map for a vehicle described as in [`vehicles`].
    pub(crate) fn for_vehicle(&self, vehicle: &str, exclude: u16) -> Result<std::sync::Arc<Engine>, Error> {
        let none = || Error::new("InvalidValue", format!("vehicle={vehicle}: this server has no maps for vehicles (--vehicles)"));
        self.vehicles.as_ref().ok_or_else(none)?.engine(vehicle, exclude)
    }

    fn answer(&self, target: &str) -> Response {
        let malformed = || {
            let shown = target.replace('"', "\\\"");
            Error::new("InvalidUrl", format!("URL string malformed close to position 1: \"{shown}\""))
        };
        // /service/version/profile/query
        let mut parts = target.strip_prefix('/').unwrap_or(target).splitn(4, '/');
        let (Some(service), Some(version), Some(profile), Some(rest)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Response::error(&malformed());
        };
        let v = version.strip_prefix('v').and_then(|v| v.parse::<u32>().ok());
        let Some(v) = v.filter(|_| !service.is_empty()) else { return Response::error(&malformed()) };
        let kind = match service {
            "nearest" => Service::Nearest,
            "route" => Service::Route,
            "table" => Service::Table,
            "match" => Service::Match,
            "trip" => Service::Trip,
            "tile" => {
                return if v == 1 {
                    self.tile_query(rest)
                } else {
                    Response::error(&Error::new("InvalidVersion", "Service tile not found!"))
                };
            }
            "matrix" if v == 1 => {
                return match params::parse(Service::Table, rest) {
                    Ok(p) => p.check(Service::Table).map_or_else(|e| Response::error(&e), |()| self.packed(&p)),
                    Err(_) => Response::error(&malformed()),
                };
            }
            _ => {
                let none = || Response::error(&Error::new("InvalidService", format!("Service {service} not found!")));
                return self.extra(service, profile, rest).unwrap_or_else(none);
            }
        };
        if v != 1 {
            return Response::error(&Error::new("InvalidVersion", format!("Service {service} not found!")));
        }
        let before = target.len() - rest.len();
        match params::parse(kind, rest) {
            Ok(p) => self.run(kind, &p),
            Err(at) => Response::error(&Error::new(
                "InvalidQuery",
                format!("Query string malformed close to position {}", before + at),
            )),
        }
    }

    pub fn run(&self, service: Service, p: &Params) -> Response {
        if let Err(e) = p.check(service) {
            return Response::error(&e);
        }
        let answer = match service {
            Service::Nearest => self.nearest(p),
            Service::Route => self.route(p),
            Service::Table => self.table(p),
            Service::Match => self.matching(p),
            Service::Trip => self.trip(p),
        };
        let r = Response::from(answer);
        if p.flatbuffers { Response { content_type: FLAT, body: flat::encode(&r.body), ..r } } else { r }
    }

    fn tile_query(&self, rest: &str) -> Response {
        let number = |s: &str| s.parse::<u32>().ok();
        let xyz = rest
            .strip_prefix("tile(")
            .and_then(|r| r.strip_suffix(").mvt"))
            .map(|r| r.split(',').map(number).collect::<Vec<_>>());
        match xyz.as_deref() {
            Some(&[Some(x), Some(y), Some(z)]) => self.tile(x, y, z),
            _ => Response::error(&Error::new("InvalidQuery", "Query string malformed close to position 0")),
        }
    }

    pub fn tile(&self, x: u32, y: u32, z: u32) -> Response {
        if !(12..20).contains(&z) || x >> z != 0 || y >> z != 0 {
            return Response::error(&Error::new("InvalidOptions", "Invalid coodinates. Only zoomlevel 12+ is supported"));
        }
        Response { status: 200, content_type: TILE, body: tile::encode(&self.svc, x, y, z) }
    }

    /// The service to ask, given what to exclude.
    fn service(&self, p: &Params) -> Result<&RoutingService, Error> {
        if p.exclude.is_empty() {
            return Ok(&self.svc);
        }
        let mut flags = 0;
        for name in &p.exclude {
            flags |= streets::CLASSES.iter().find(|c| c.0 == name).map_or(1 << 15, |c| c.1);
        }
        self.without
            .iter()
            .find(|s| s.exclude == flags)
            .ok_or_else(|| Error::new("InvalidValue", "Exclude flag combination is not supported."))
    }

    fn rules(&self, svc: &RoutingService, p: &Params, i: usize) -> SnapRules {
        let default = if self.limits.default_radius < 0.0 { f64::INFINITY } else { self.limits.default_radius };
        SnapRules {
            radius: p.radiuses.get(i).copied().flatten().unwrap_or(default),
            bearing: p.bearings.get(i).copied().flatten().map(|(b, r)| (b as f64, r as f64)),
            approach: p.approaches.get(i).copied().flatten().unwrap_or_default(),
            any: p.snapping_any,
            cut_off: false,
            exclude: svc.exclude,
        }
    }

    fn valid(&self, p: &Params, code: &'static str, message: &str) -> Result<(), Error> {
        let bad = |c: &(i32, i32)| c.0.abs() > 90_000_000 || c.1.abs() > 180_000_000;
        if p.coordinates.iter().any(bad) { Err(Error::new(code, message)) } else { Ok(()) }
    }

    fn from_hint(&self, p: &Params, i: usize) -> Option<Snap> {
        let h = p.hint(i)?;
        let st = &self.svc.streets;
        let s = h.place.snap;
        (h.map == self.checksum
            && h.place.input == p.coordinates[i]
            && (s.seg as usize) < st.len()
            && s.node.is_none_or(|n| n == st.ends[s.seg as usize].0 || n == st.ends[s.seg as usize].1))
        .then_some(s)
    }

    fn places(&self, svc: &RoutingService, p: &Params) -> Result<Vec<Place>, Error> {
        let n = p.coordinates.len();
        // Off the main network only when all places are on the same small one,
        // or when there is nothing else within reach.
        let closest = |i: usize| {
            let at = p.coordinates[i];
            let rules = SnapRules { cut_off: true, ..self.rules(svc, p, i) };
            svc.streets.nearest(at.0 as f64 / 1e6, at.1 as f64 / 1e6, 1, &rules).pop()
        };
        let find = |i: usize| {
            let input = p.coordinates[i];
            let (lat, lon) = (input.0 as f64 / 1e6, input.1 as f64 / 1e6);
            self.from_hint(p, i)
                .or_else(|| svc.streets.nearest(lat, lon, 1, &self.rules(svc, p, i)).pop())
                .or_else(|| closest(i))
                .map(|snap| Place { input, snap })
                .ok_or(i)
        };
        let network = |s: Option<Snap>| s.and_then(|s| svc.streets.small_network(s.seg));
        let first = network(closest(0));
        if first.is_some() && (1..n).all(|i| network(closest(i)) == first) {
            return Ok((0..n).filter_map(|i| Some(Place { input: p.coordinates[i], snap: closest(i)? })).collect());
        }
        let found: Vec<_> =
            if n > 256 { (0..n).into_par_iter().map(find).collect() } else { (0..n).map(find).collect() };
        found.into_iter().collect::<Result<_, _>>().map_err(|i| {
            Error::new("NoSegment", format!("Could not find a matching segment for coordinate {i}"))
        })
    }

    /// The fields every waypoint object has; the caller closes it.
    fn waypoint(&self, j: &mut Json, place: &Place, hints: bool) {
        j.open('{');
        if hints {
            j.key("hint").str(&hint::encode(place, self.checksum));
        }
        j.key("name").str(self.svc.streets.name(place.snap.seg));
        j.key("distance").num(streets::metres(place.input, (place.snap.lat, place.snap.lon)));
        j.key("location").at((place.snap.lat, place.snap.lon));
    }

    fn waypoints(&self, j: &mut Json, places: &[Place], hints: bool) {
        j.open('[');
        for p in places {
            self.waypoint(j, p, hints);
            j.close('}');
        }
        j.close(']');
    }

    fn nearest(&self, p: &Params) -> Result<String, Error> {
        if over(self.limits.nearest, p.number as usize) {
            return Err(Error::new(
                "TooBig",
                format!("Number of results {} is higher than current maximum ({})", p.number, self.limits.nearest),
            ));
        }
        self.valid(p, "InvalidOptions", "Coordinates are invalid")?;
        let svc = self.service(p)?;
        let st = &svc.streets;
        let input = p.coordinates[0];
        let found = match self.from_hint(p, 0) {
            Some(s) => vec![s],
            None => {
                let rules = SnapRules { cut_off: true, ..self.rules(svc, p, 0) };
                st.nearest(input.0 as f64 / 1e6, input.1 as f64 / 1e6, p.number as usize, &rules)
            }
        };
        if found.is_empty() {
            return Err(Error::new("NoSegment", "Could not find a matching segments for coordinate"));
        }
        let mut j = Json::new();
        j.open('{').key("code").str("Ok");
        if !p.skip_waypoints {
            j.key("waypoints").open('[');
            for snap in found {
                self.waypoint(&mut j, &Place { input, snap }, p.generate_hints);
                let (a, b) = st.ends[snap.seg as usize];
                // In the direction of travel, where there is only one.
                let (from, to) = if snap.to_b { (a, b) } else { (b, a) };
                let id = |n: u32| st.osm_id.get(n as usize).copied().unwrap_or(0);
                j.key("nodes").open('[').int(id(from)).int(id(to)).close(']').close('}');
            }
            j.close(']');
        }
        j.close('}');
        Ok(j.text())
    }

    fn check_waypoints(p: &Params) -> Result<(), Error> {
        let n = p.coordinates.len();
        match p.waypoints[..] {
            [] => Ok(()),
            [0, .., last] if last == n - 1 => Ok(()),
            _ => Err(Error::new("InvalidValue", "First and last coordinates must be specified as waypoints.")),
        }
    }

    /// Whether stops on the way are passed without turning round.
    pub fn keeps_straight(&self, p: &Params) -> bool {
        p.continue_straight.unwrap_or(self.mode == Mode::Driving)
    }

    fn route(&self, p: &Params) -> Result<String, Error> {
        let l = &self.limits;
        let n = p.coordinates.len();
        if over(l.viaroute, n) {
            return Err(Error::new(
                "TooBig",
                format!("Number of entries {n} is higher than current maximum ({})", l.viaroute),
            ));
        }
        if p.alternatives as i64 > l.alternatives {
            return Err(Error::new(
                "TooBig",
                format!("Requested number of alternatives is higher than current maximum ({})", l.alternatives),
            ));
        }
        self.valid(p, "InvalidValue", "Invalid coordinate value.")?;
        Self::check_waypoints(p)?;
        let svc = self.service(p)?;
        let places = self.places(svc, p)?;
        let snaps: Vec<Snap> = places.iter().map(|p| p.snap).collect();
        let none = || Error::new("NoRoute", "No route found between points");
        let routes: Vec<Vec<Leg>> = if n == 2 {
            // As far off as OSRM's defaults: 25 % longer, 75 % in common.
            svc.leg_alternatives(&snaps[0], &snaps[1], p.alternatives as usize, 0.25, 0.75)
                .into_iter()
                .map(|l| vec![l])
                .collect()
        } else {
            vec![svc.legs(&snaps, self.keeps_straight(p)).ok_or_else(none)?]
        };
        if routes.is_empty() {
            return Err(none());
        }
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("routes").open('[');
        for legs in &routes {
            let r = route::Route::new(svc, self.mode, &collapse(legs, &p.waypoints), &places, p);
            r.write(&mut j, p, None);
        }
        j.close(']');
        if !p.skip_waypoints {
            self.waypoints(j.key("waypoints"), &places, p.generate_hints);
        }
        j.close('}');
        Ok(j.text())
    }

    /// The numbers of a table as such: seconds and metres, row-major, infinite
    /// where there is no route.
    pub fn matrix(&self, p: &Params) -> Result<(Vec<f32>, Vec<f32>), Error> {
        p.check(Service::Table)?;
        self.valid(p, "InvalidOptions", "Coordinates are invalid")?;
        let svc = self.service(p)?;
        let places = self.places(svc, p)?;
        let pick = |v: &Vec<usize>| -> Vec<Snap> {
            if v.is_empty() { places.iter().map(|p| p.snap).collect() } else { v.iter().map(|&i| places[i].snap).collect() }
        };
        let (from, to) = (pick(&p.sources), pick(&p.destinations));
        let table = svc.table(&from, &to).ok_or_else(|| Error::new("NoTable", "No table found"))?;
        Ok(table.compute(p.distances))
    }

    fn table(&self, p: &Params) -> Result<String, Error> {
        self.valid(p, "InvalidOptions", "Coordinates are invalid")?;
        let all: Vec<usize> = (0..p.coordinates.len()).collect();
        let pick = |v: &Vec<usize>| if v.is_empty() { all.clone() } else { v.clone() };
        let (from, to) = (pick(&p.sources), pick(&p.destinations));
        let limit = self.limits.table;
        if limit > 0 && from.len() as i64 * to.len() as i64 > limit * limit {
            return Err(Error::new("TooBig", "Too many table coordinates"));
        }
        let svc = self.service(p)?;
        let places = self.places(svc, p)?;
        let srcs: Vec<Snap> = from.iter().map(|&i| places[i].snap).collect();
        let dsts: Vec<Snap> = to.iter().map(|&i| places[i].snap).collect();
        let table = svc.table(&srcs, &dsts).ok_or_else(|| Error::new("NoTable", "No table found"))?;

        // Straight from the engine to text, a block of rows at a time: the
        // matrix never exists as a whole.
        let n = to.len();
        let (mut secs_text, mut metres_text) = (String::new(), String::new());
        let mut estimated: Vec<(usize, usize)> = Vec::new();
        let guess = |row: usize, col: usize| {
            let at = |x: &Place| if p.fallback_snapped { (x.snap.lat, x.snap.lon) } else { x.input };
            streets::metres(at(&places[from[row]]), at(&places[to[col]]))
        };
        table.stream(256 << 20, |first, last, secs, metres| {
            let rows: Vec<_> = (0..last - first)
                .into_par_iter()
                .map(|r| {
                    let mut guessed = Vec::new();
                    let (mut s, mut m) = (Vec::new(), Vec::new());
                    for c in 0..n {
                        let k = r * n + c;
                        let (mut sec, mut met) = (secs[k] as f64, metres[k] as f64);
                        if let (false, Some(speed)) = (sec.is_finite(), p.fallback_speed) {
                            met = guess(first + r, c);
                            sec = met / speed;
                            guessed.push((first + r, c));
                        }
                        if p.durations {
                            json::tenths(&mut s, sec * p.scale_factor);
                        }
                        if p.distances {
                            json::tenths(&mut m, met);
                        }
                    }
                    (s, m, guessed)
                })
                .collect();
            for (s, m, guessed) in rows {
                for (out, row, wanted) in [(&mut secs_text, s, p.durations), (&mut metres_text, m, p.distances)] {
                    if wanted {
                        out.push_str(if out.is_empty() { "[" } else { ",[" });
                        // Each cell ends in a comma; the last one's becomes the bracket.
                        out.push_str(std::str::from_utf8(&row[..row.len() - 1]).unwrap());
                        out.push(']');
                    }
                }
                estimated.extend(guessed);
            }
        });

        let mut j = Json::new();
        j.open('{').key("code").str("Ok");
        if p.durations {
            j.key("durations").raw("[").raw(&secs_text).raw("]");
            drop(secs_text);
        }
        if p.distances {
            j.key("distances").raw("[").raw(&metres_text).raw("]");
            drop(metres_text);
        }
        if !p.skip_waypoints {
            for (name, ids) in [("sources", &from), ("destinations", &to)] {
                let chosen: Vec<Place> = ids.iter().map(|&i| places[i]).collect();
                self.waypoints(j.key(name), &chosen, p.generate_hints);
            }
        }
        if p.fallback_speed.is_some() {
            j.key("fallback_speed_cells").open('[');
            for (r, c) in estimated {
                j.open('[').int(r as i64).int(c as i64).close(']');
            }
            j.close(']');
        }
        j.close('}');
        Ok(j.text())
    }

    fn trip(&self, p: &Params) -> Result<String, Error> {
        let n = p.coordinates.len();
        // A one-way trip needs at least one end to hold on to.
        if !p.roundtrip && !p.source_first && !p.destination_last {
            return Err(Error::new("NotImplemented", "This request is not supported"));
        }
        if over(self.limits.trip, n) {
            return Err(Error::new("TooBig", "Too many trip coordinates"));
        }
        self.valid(p, "InvalidValue", "Invalid coordinate value.")?;
        Self::check_waypoints(p)?;
        let svc = self.service(p)?;
        let places = self.places(svc, p)?;
        let snaps: Vec<Snap> = places.iter().map(|p| p.snap).collect();
        let (secs, _) =
            svc.table(&snaps, &snaps).ok_or_else(|| Error::new("NoTrips", "No table found"))?.compute(false);
        if secs.iter().any(|s| !s.is_finite()) {
            return Err(Error::new("NoTrips", "No trip visiting all destinations possible."));
        }
        let order = trip_order(&secs, n, p.roundtrip, p.source_first, p.destination_last);
        let mut stops: Vec<Snap> = order.iter().map(|&i| snaps[i]).collect();
        if p.roundtrip {
            stops.push(stops[0]);
        }
        let legs = svc
            .legs(&stops, self.keeps_straight(p))
            .ok_or_else(|| Error::new("NoTrips", "No trip visiting all destinations possible."))?;
        let mut rank = vec![0; n];
        order.iter().enumerate().for_each(|(k, &i)| rank[i] = k);
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("trips").open('[');
        route::Route::new(svc, self.mode, &collapse(&legs, &[]), &places, p).write(&mut j, p, None);
        j.close(']');
        if !p.skip_waypoints {
            j.key("waypoints").open('[');
            for (i, place) in places.iter().enumerate() {
                self.waypoint(&mut j, place, p.generate_hints);
                j.key("trips_index").int(0).key("waypoint_index").int(rank[i] as i64).close('}');
            }
            j.close(']');
        }
        j.close('}');
        Ok(j.text())
    }

    fn matching(&self, p: &Params) -> Result<String, Error> {
        use dijeng::matching::{Fix, GPS_ERROR_M, REACH};
        let n = p.coordinates.len();
        let l = &self.limits;
        if over(l.matching, n) {
            return Err(Error::new("TooBig", "Too many trace coordinates"));
        }
        self.valid(p, "InvalidValue", "Invalid coordinate value.")?;
        if l.matching_radius > 0.0 && p.radiuses.iter().flatten().any(|&r| r > l.matching_radius) {
            return Err(Error::new("TooBig", "Radius search size is too large for map matching."));
        }
        if p.timestamps.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::new("InvalidValue", "Timestamps need to be monotonically increasing."));
        }
        Self::check_waypoints(p)?;
        let svc = self.service(p)?;
        let kept = if p.tidy { tidy(p) } else { (0..n).collect() };
        let trace: Vec<Fix> = kept
            .iter()
            .map(|&i| {
                let given = p.radiuses.get(i).copied().flatten();
                let reach = match given {
                    Some(r) => r * REACH,
                    None if l.default_radius >= 0.0 => l.default_radius,
                    None => GPS_ERROR_M * REACH,
                };
                Fix {
                    lat: p.coordinates[i].0 as f64 / 1e6,
                    lon: p.coordinates[i].1 as f64 / 1e6,
                    rules: SnapRules { radius: reach, any: true, cut_off: true, ..self.rules(svc, p, i) },
                    error: given.unwrap_or(GPS_ERROR_M),
                    time: p.timestamps.get(i).copied(),
                }
            })
            .collect();
        let found = svc.match_trace(&trace, !p.ignore_gaps, self.mode.max_speed()).map_err(|nowhere| {
            if nowhere {
                Error::new("NoSegment", "Could not find a matching segment for any coordinate.")
            } else {
                Error::new("NoMatch", "Could not match the trace.")
            }
        })?;
        if !p.waypoints.is_empty() {
            if found.len() > 1 {
                return Err(Error::new("NoMatch", "Could not match the trace with the given waypoints."));
            }
            let used = |w: &usize| found[0].fixes.iter().any(|&f| kept[f] == *w);
            if !p.waypoints.iter().all(used) {
                return Err(Error::new("NoMatch", "Requested waypoint parameter could not be matched."));
            }
        }
        // Per coordinate: matching, position in it.
        let mut at: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("matchings").open('[');
        for (m, found) in found.iter().enumerate() {
            found.fixes.iter().enumerate().for_each(|(k, &f)| at[kept[f]] = Some((m, k)));
            let legs = svc
                .legs(&found.places, false)
                .ok_or_else(|| Error::new("NoMatch", "Could not match the trace."))?;
            let stops: Vec<usize> = if p.waypoints.is_empty() {
                Vec::new()
            } else {
                (0..found.fixes.len()).filter(|&k| p.waypoints.contains(&kept[found.fixes[k]])).collect()
            };
            let places: Vec<Place> = found
                .places
                .iter()
                .zip(&found.fixes)
                .map(|(&snap, &f)| Place { input: p.coordinates[kept[f]], snap })
                .collect();
            let r = route::Route::new(svc, self.mode, &collapse(&legs, &stops), &places, p);
            r.write(&mut j, p, Some(found.confidence));
        }
        j.close(']').key("tracepoints").open('[');
        for (i, at) in at.iter().enumerate() {
            let Some((m, k)) = *at else {
                j.null();
                continue;
            };
            let place = Place { input: p.coordinates[i], snap: found[m].places[k] };
            self.waypoint(&mut j, &place, p.generate_hints);
            j.key("matchings_index").int(m as i64);
            j.key("alternatives_count").int(found[m].alternatives[k] as i64);
            j.key("waypoint_index");
            match p.waypoints.iter().position(|&w| w == i) {
                _ if p.waypoints.is_empty() => j.int(k as i64),
                Some(w) => j.int(w as i64),
                None => j.null(),
            };
            j.close('}');
        }
        j.close(']').close('}');
        Ok(j.text())
    }
}

/// Legs between `waypoints` only; the other coordinates are just passed.
fn collapse(legs: &[Leg], waypoints: &[usize]) -> Vec<Vec<Leg>> {
    if waypoints.is_empty() {
        return legs.iter().map(|l| vec![l.clone()]).collect();
    }
    // In any order, and perhaps repeated.
    let stops = std::collections::BTreeSet::from_iter(waypoints);
    stops.iter().zip(stops.iter().skip(1)).map(|(&&a, &&b)| legs[a..b].to_vec()).collect()
}

/// Best order to visit all places in.
fn trip_order(secs: &[f32], n: usize, roundtrip: bool, first: bool, last: bool) -> Vec<usize> {
    if n == 1 {
        return vec![0];
    }
    if first && last {
        // Fixed ends; a round trip then also drives from the last to the first.
        return dijeng::trip::tsp_order(secs, n, false);
    }
    let mut cost = secs.to_vec();
    if !roundtrip {
        // An open trip is a round trip whose way back is free.
        for i in 0..n {
            if first {
                cost[i * n] = 0.0;
            } else {
                cost[(n - 1) * n + i] = 0.0;
            }
        }
    }
    let mut order = dijeng::trip::tsp_order(&cost, n, true);
    if last {
        let end = order.iter().position(|&i| i == n - 1).unwrap();
        // One-way: finish there. Round trip: OSRM starts there.
        order.rotate_left(if roundtrip { end } else { (end + 1) % n });
    }
    order
}

/// Fixes worth keeping: at least 15 m and 5 s apart, as in OSRM.
fn tidy(p: &Params) -> Vec<usize> {
    let n = p.coordinates.len();
    let mut keep = vec![0];
    let (mut metres, mut secs) = (0.0, 0);
    for i in 1..n - 1 {
        metres += streets::metres(p.coordinates[i - 1], p.coordinates[i]);
        if !p.timestamps.is_empty() {
            secs += p.timestamps[i] - p.timestamps[i - 1];
        }
        let far = metres >= 15.0 && (p.timestamps.is_empty() || secs >= 5);
        if far || p.waypoints.contains(&i) {
            keep.push(i);
            (metres, secs) = (0.0, 0);
        }
    }
    keep.push(n - 1);
    keep
}

fn percent_decode(s: &str) -> String {
    if !s.contains('%') {
        return s.to_owned();
    }
    let (b, mut out, mut i) = (s.as_bytes(), Vec::with_capacity(s.len()), 0);
    while i < b.len() {
        let hex = (b[i] == b'%').then(|| s.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(c) => {
                out.push(c);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

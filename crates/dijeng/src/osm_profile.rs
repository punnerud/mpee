//! Routing profiles: which OSM ways a vehicle can use, and how fast.
//!
//! A `Profile` answers two questions per OSM way:
//!
//!   1. **`accepts(highway)`** — is this kind of road/path usable at all?
//!   2. **`speed_kmh(highway, maxspeed)`** — what's the realistic speed?
//!
//! From these two, the OSM loader produces a `CsrGraph` with edge weight =
//! traversal time in seconds. The CH is then built on those weights, so a
//! query gives the fastest legal route for that profile.
//!
//! For an entirely non-OSM domain (Internet routing, supply networks,
//! social-graph distances, …), don't go through this module at all — build
//! your own `CsrGraph` with whatever weight you like and feed it to
//! `ch::build`. The CH library is graph-agnostic.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Standard private car / passenger vehicle.
    Car,
    /// Motorcycle: same network as car but ignores HOV/bus lane restrictions
    /// (we don't model those anyway) and is slightly faster on small roads.
    Motorcycle,
    /// Bicycle: avoids motorways, prefers cycleway/track, ignores `maxspeed`.
    Bicycle,
    /// Pedestrian: footway/path/steps/pedestrian and ordinary roads, constant
    /// 5 km/h. Respects `foot`/`access` (private land is not walkable) and
    /// ignores `oneway`; see [`foot_classify`].
    Foot,
}

impl Profile {
    pub fn name(&self) -> &'static str {
        match self {
            Profile::Car => "car",
            Profile::Motorcycle => "motorcycle",
            Profile::Bicycle => "bicycle",
            Profile::Foot => "foot",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "car" | "driving" => Some(Profile::Car),
            "motorcycle" | "moto" => Some(Profile::Motorcycle),
            "bicycle" | "bike" | "cycling" => Some(Profile::Bicycle),
            "foot" | "walk" | "walking" | "pedestrian" => Some(Profile::Foot),
            _ => None,
        }
    }

    /// Whether the profile is allowed to use this `highway=*` value.
    pub fn accepts(&self, highway: &str) -> bool {
        match self {
            Profile::Car | Profile::Motorcycle => CAR_DRIVABLE.iter().any(|h| *h == highway),
            Profile::Bicycle => BIKE_RIDEABLE.iter().any(|h| *h == highway),
            Profile::Foot => FOOT_WALKABLE.iter().any(|h| *h == highway),
        }
    }

    /// Realistic traversal speed in km/h. `maxspeed_tag` is the parsed
    /// `maxspeed=*` value if any; profiles that don't legally have a speed
    /// (bike, foot) ignore it.
    pub fn speed_kmh(&self, highway: &str, maxspeed_tag: Option<f32>) -> f32 {
        match self {
            Profile::Car => maxspeed_tag.unwrap_or_else(|| car_speed(highway)),
            // Motorcycles obey speed limits but cap at the same class default
            // when the limit is missing. Slight bonus on small roads.
            Profile::Motorcycle => {
                let base = maxspeed_tag.unwrap_or_else(|| car_speed(highway));
                let bonus = match highway {
                    "tertiary" | "tertiary_link" | "unclassified" | "residential" => 1.05,
                    _ => 1.0,
                };
                base * bonus
            }
            // Bikes ignore maxspeed; we use a flat per-class cycling speed.
            Profile::Bicycle => bike_speed(highway),
            // Walkers go a constant ~5 km/h regardless of road class.
            Profile::Foot => 5.0,
        }
    }
}

/// Drivable for cars + motorcycles.
const CAR_DRIVABLE: &[&str] = &[
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
];

/// Rideable on a bicycle. No motorway/trunk; allows cycleway + path.
const BIKE_RIDEABLE: &[&str] = &[
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
    "cycleway",
    "path",
    "track",
    "bridleway",
];

/// Walkable on foot. Adds footway/pedestrian/steps; excludes high-speed roads.
const FOOT_WALKABLE: &[&str] = &[
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
    "footway",
    "path",
    "pedestrian",
    "steps",
    "track",
    "bridleway",
    "cycleway",
];

fn car_speed(highway: &str) -> f32 {
    match highway {
        "motorway" => 110.0,
        "motorway_link" => 70.0,
        "trunk" => 90.0,
        "trunk_link" => 60.0,
        "primary" => 75.0,
        "primary_link" => 50.0,
        "secondary" => 65.0,
        "secondary_link" => 45.0,
        "tertiary" => 55.0,
        "tertiary_link" => 40.0,
        "unclassified" => 40.0,
        "residential" => 30.0,
        "living_street" => 10.0,
        "service" => 20.0,
        "road" => 35.0,
        _ => 25.0,
    }
}

fn bike_speed(highway: &str) -> f32 {
    match highway {
        // Off-road dedicated cycling is fast and uninterrupted.
        "cycleway" => 22.0,
        // Mixed but quiet roads.
        "primary" | "primary_link" | "secondary" | "secondary_link" => 16.0,
        "tertiary" | "tertiary_link" | "unclassified" => 18.0,
        "residential" | "living_street" | "service" | "road" => 16.0,
        // Mixed surfaces are slower.
        "path" | "track" | "bridleway" => 12.0,
        _ => 14.0,
    }
}

// ============================================================================
// Custom profiles — the OSRM-Lua / Valhalla-costing equivalent.
// ============================================================================

/// A user-defined routing profile: per-class speeds, allow/block lists,
/// penalties and an optional programmable hook — everything OSRM's Lua
/// profiles are used for in practice, without a scripting runtime in the
/// engine. Loaded from a dependency-free line format:
///
/// ```text
/// # delivery_van.profile
/// name = delivery_van
/// base = car                  # inherit accepts/speeds from a builtin
/// speed motorway = 95         # km/h override per highway class
/// speed residential = 25
/// allow track = 15            # additionally usable class (with speed)
/// block living_street         # never use this class
/// penalty service = 1.5       # time multiplier on a class
/// respect_maxspeed = true     # cap class speeds at the OSM maxspeed tag
/// speed_factor = 0.9          # global realism multiplier on every speed
/// ```
///
/// The programmable path: embedders (the Python surface compiles a PySpell
/// expression, any Rust caller passes a closure) set [`CustomProfile::speed_fn`]
/// — called as `f(highway, maxspeed_kmh) -> Option<speed_kmh>` per way, with
/// `None` falling through to the declarative rules above. This is the hook the
/// engine exposes instead of embedding Lua.
#[derive(Clone, Default)]
pub struct CustomProfile {
    pub name: String,
    /// Builtin profile providing accepts/speed fallbacks for classes not
    /// mentioned in this file.
    pub base: Option<Profile>,
    /// Per-class speed overrides (km/h). Also implies the class is accepted.
    pub speeds: Vec<(String, f32)>,
    /// Extra accepted classes, optionally with a speed (else class default).
    pub allow: Vec<(String, Option<f32>)>,
    /// Classes never used, regardless of base/allow.
    pub block: Vec<String>,
    /// Per-class travel-time multipliers (> 1 = slower).
    pub penalties: Vec<(String, f32)>,
    /// Cap speeds at the way's `maxspeed` tag.
    pub respect_maxspeed: bool,
    /// Global multiplier applied to every resulting speed.
    pub speed_factor: f32,
    /// Programmable override: `f(highway, maxspeed_kmh)` → `Some(speed_kmh)`
    /// decides the way outright (`Some(0.0)` rejects it); `None` falls through
    /// to the declarative rules. This is where PySpell/closures plug in.
    pub speed_fn:
        Option<std::sync::Arc<dyn Fn(&str, Option<f32>) -> Option<f32> + Send + Sync>>,
    /// Ferjer (`route=ferry`). `Off` er standard, så eksisterende profiler er uendret.
    pub ferry: FerryMode,
    /// Overfartsfart i km/t når ferja mangler `duration`.
    pub ferry_speed: f32,
    /// Fast ventekostnad (s) på kanten ut fra hver ferjekai. Brukes bare til rutevalg.
    pub ferry_wait: f32,
    /// Adgangsregler (`access`, `motor_vehicle`, `motorcar`). `Ignore` er standard.
    pub access: AccessMode,
    /// Hva `access=private` betyr når `access = strict`.
    pub access_private: PrivateMode,
    /// Tidsfaktor på veier med `destination`/`delivery`/`customers` (og `private`
    /// når `access_private = destination`). Påvirker bare rutevalget.
    pub destination_factor: f32,
    /// Taxi kan kjøre der `taxi=yes` eller `psv=yes` er satt, selv om
    /// `motor_vehicle=no`/`access=no` stenger veien for andre.
    pub psv_taxi: bool,
}

/// Hvilke ferjer profilen bruker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FerryMode {
    /// Ingen ferjer (som før).
    #[default]
    Off,
    /// Bare ferjer merket for bil (`motor_vehicle=yes` eller `motorcar=yes`).
    Explicit,
    /// Også ferjer uten `motor_vehicle`/`motorcar`, men aldri dem med `=no`.
    IncludeUntagged,
    /// Som `Explicit`, pluss umerkede ferjer med bilferjehint (`ferry=<veiklasse>`,
    /// `hgv=yes/designated`, `motorcycle=yes`, `charge:motor*`/`charge:car*` eller
    /// `capacity:cars`/`capacity:motorcar`). Umerkede passasjerruter og eksplisitt `no` er fortsatt ute.
    ExplicitOrClassified,
}

/// Om profilen leser adgangsmerker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessMode {
    #[default]
    Ignore,
    Strict,
}

/// Behandling av `access=private` når adgangsregler er på.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrivateMode {
    #[default]
    Drop,
    Destination,
}

/// Kjøreretning for en vei eller ferje.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dir {
    #[default]
    Both,
    Forward,
    Backward,
}

/// Merkene fra én OSM-vei som profilen trenger for å klassifisere den. Fylles
/// av `osm::read_way`, så begge parserne leser merkene likt.
#[derive(Debug, Clone, Default)]
pub struct WayTags<'a> {
    pub highway: Option<&'a str>,
    pub route_ferry: bool,
    pub maxspeed: Option<f32>,
    pub oneway: Dir,
    pub roundabout: bool,
    pub duration: Option<&'a str>,
    pub access: Option<&'a str>,
    pub vehicle: Option<&'a str>,
    pub motor_vehicle: Option<&'a str>,
    pub motorcar: Option<&'a str>,
    pub psv: Option<&'a str>,
    pub taxi: Option<&'a str>,
    /// Bilferjehint på `route=ferry` (se [`FerryMode::ExplicitOrClassified`]).
    pub ferry_class: Option<&'a str>,
    pub hgv: Option<&'a str>,
    pub motorcycle: Option<&'a str>,
    /// Veien har et `charge:motor*`- eller `charge:car*`-merke.
    pub car_charge: bool,
    /// `capacity:cars` eller `capacity:motorcar`.
    pub capacity_cars: Option<&'a str>,
    /// `foot=*` (bare gangprofilen leser det).
    pub foot: Option<&'a str>,
    /// `service=*` (driveway, parking_aisle …; bare gangprofilen leser det).
    pub service: Option<&'a str>,
    /// `area=yes`: veien er et område (plass, gårdsrom), ikke en linje å gå langs.
    pub area: bool,
    /// `motorroad=yes` (motortrafikkvei: forbudt for gående i Norge).
    pub motorroad: bool,
}

impl WayTags<'_> {
    /// Om en ferje har merker som bare gir mening for bilferjer: veiklasse i
    /// `ferry=*`, tungtransport, motorsykkel, billettpris for bil eller plass til biler.
    pub fn car_ferry_hint(&self) -> bool {
        const ROAD: [&str; 7] = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"];
        self.ferry_class.is_some_and(|v| ROAD.contains(&v))
            || self.hgv.is_some_and(|v| matches!(v, "yes" | "designated"))
            || self.motorcycle == Some("yes")
            || self.car_charge
            || self.capacity_cars.is_some_and(|v| v.trim().parse::<f32>().map_or(true, |n| n > 0.0) && !falsy(v.trim()))
    }
}

/// Hva profilen gjør med en vei.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WayClass {
    /// Kjørbar vei. `factor` (≥ 1) ganges med kjøretiden og brukes bare til rutevalg.
    Road { speed_kmh: f32, dir: Dir, factor: f32 },
    /// Ferje. `duration_s` er tolket fra `duration=*` når den finnes.
    Ferry { dir: Dir, duration_s: Option<f32> },
}

#[inline]
fn truthy(v: &str) -> bool {
    matches!(v, "yes" | "true" | "1" | "designated" | "permissive")
}

#[inline]
fn falsy(v: &str) -> bool {
    matches!(v, "no" | "false" | "0")
}

/// Tolk `duration=*` på en ferje til sekunder: `HH:MM`, `H:MM:SS`, minutter
/// (`15`, `12.5`) og ISO 8601 (`PT15M`, `PT1H30M`, `P0DT1H`).
pub fn parse_duration(value: &str) -> Option<f32> {
    let v = value.trim();
    if v.is_empty() {
        return None;
    }
    let secs = if let Some(iso) = v.strip_prefix('P').or_else(|| v.strip_prefix('p')) {
        let mut total = 0f64;
        let mut num = String::new();
        let mut time_part = false;
        let mut any = false;
        for ch in iso.chars() {
            match ch.to_ascii_uppercase() {
                'T' => time_part = true,
                c if c.is_ascii_digit() || c == '.' => num.push(c),
                c => {
                    let n: f64 = num.parse().ok()?;
                    num.clear();
                    total += n * match (c, time_part) {
                        ('D', false) => 86400.0,
                        ('H', true) => 3600.0,
                        ('M', true) => 60.0,
                        ('S', true) => 1.0,
                        _ => return None,
                    };
                    any = true;
                }
            }
        }
        if !num.is_empty() || !any {
            return None;
        }
        total
    } else if v.contains(':') {
        let parts: Vec<f64> = v.split(':').map(|p| p.trim().parse::<f64>()).collect::<Result<_, _>>().ok()?;
        match parts.as_slice() {
            [h, m] => h * 3600.0 + m * 60.0,
            [h, m, s] => h * 3600.0 + m * 60.0 + s,
            _ => return None,
        }
    } else {
        v.parse::<f64>().ok()? * 60.0
    };
    (secs.is_finite() && secs > 0.0).then_some(secs as f32)
}

impl std::fmt::Debug for CustomProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomProfile")
            .field("name", &self.name)
            .field("base", &self.base)
            .field("speeds", &self.speeds)
            .field("allow", &self.allow)
            .field("block", &self.block)
            .field("penalties", &self.penalties)
            .field("respect_maxspeed", &self.respect_maxspeed)
            .field("speed_factor", &self.speed_factor)
            .field("speed_fn", &self.speed_fn.as_ref().map(|_| "<fn>"))
            .field("ferry", &self.ferry)
            .field("ferry_speed", &self.ferry_speed)
            .field("ferry_wait", &self.ferry_wait)
            .field("access", &self.access)
            .field("access_private", &self.access_private)
            .field("destination_factor", &self.destination_factor)
            .field("psv_taxi", &self.psv_taxi)
            .finish()
    }
}

impl CustomProfile {
    /// Parse the line format documented on the type. Unknown keys error so a
    /// typo can't silently produce a default profile.
    pub fn parse(text: &str, fallback_name: &str) -> Result<Self, String> {
        let mut p = CustomProfile {
            name: fallback_name.to_string(),
            speed_factor: 1.0,
            respect_maxspeed: true,
            ferry_speed: 20.0,
            ferry_wait: 600.0,
            destination_factor: 5.0,
            ..Default::default()
        };
        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let err = |msg: &str| format!("profile line {}: {} ({:?})", lineno + 1, msg, raw);
            // Forms: `key = value`, `speed <class> = <kmh>`,
            // `allow <class> [= kmh]`, `block <class>`, `penalty <class> = x`.
            let (head, value) = match line.split_once('=') {
                Some((h, v)) => (h.trim(), Some(v.trim())),
                None => (line, None),
            };
            let mut words = head.split_whitespace();
            let key = words.next().ok_or_else(|| err("empty key"))?;
            let arg = words.next();
            if words.next().is_some() {
                return Err(err("too many tokens before '='"));
            }
            match (key, arg) {
                ("name", None) => p.name = value.ok_or_else(|| err("name needs a value"))?.to_string(),
                ("base", None) => {
                    let v = value.ok_or_else(|| err("base needs a value"))?;
                    p.base = Some(
                        Profile::from_name(v).ok_or_else(|| err("unknown base profile"))?,
                    );
                }
                ("respect_maxspeed", None) => {
                    p.respect_maxspeed = value == Some("true") || value == Some("1");
                }
                ("speed_factor", None) => {
                    p.speed_factor = value
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| err("speed_factor needs a number"))?;
                }
                ("speed", Some(class)) => {
                    let v: f32 = value
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| err("speed needs `speed <class> = <kmh>`"))?;
                    p.speeds.push((class.to_string(), v));
                }
                ("allow", Some(class)) => {
                    let v: Option<f32> = match value {
                        Some(v) => Some(v.parse().map_err(|_| err("allow speed must be a number"))?),
                        None => None,
                    };
                    p.allow.push((class.to_string(), v));
                }
                ("block", Some(class)) => {
                    if value.is_some() {
                        return Err(err("block takes no value"));
                    }
                    p.block.push(class.to_string());
                }
                ("penalty", Some(class)) => {
                    let v: f32 = value
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| err("penalty needs `penalty <class> = <factor>`"))?;
                    if v <= 0.0 {
                        return Err(err("penalty must be > 0"));
                    }
                    p.penalties.push((class.to_string(), v));
                }
                ("ferry", None) => {
                    p.ferry = match value {
                        Some("off") | Some("no") => FerryMode::Off,
                        Some("explicit") | Some("yes") => FerryMode::Explicit,
                        Some("include_untagged") => FerryMode::IncludeUntagged,
                        Some("explicit_or_classified") => FerryMode::ExplicitOrClassified,
                        _ => return Err(err("ferry must be off, explicit, explicit_or_classified or include_untagged")),
                    };
                }
                ("ferry_speed", None) | ("ferry_wait", None) | ("destination_factor", None) => {
                    let v: f32 = value
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| err("needs a number"))?;
                    match key {
                        "ferry_speed" if v > 0.0 => p.ferry_speed = v,
                        "ferry_wait" if v >= 0.0 => p.ferry_wait = v,
                        "destination_factor" if v >= 1.0 => p.destination_factor = v,
                        _ => return Err(err("value out of range")),
                    }
                }
                ("access", None) => {
                    p.access = match value {
                        Some("strict") => AccessMode::Strict,
                        Some("ignore") | Some("off") => AccessMode::Ignore,
                        _ => return Err(err("access must be strict or ignore")),
                    };
                }
                ("access_private", None) => {
                    p.access_private = match value {
                        Some("drop") => PrivateMode::Drop,
                        Some("destination") => PrivateMode::Destination,
                        _ => return Err(err("access_private must be drop or destination")),
                    };
                }
                ("psv_taxi", None) => {
                    p.psv_taxi = match value {
                        Some("yes") | Some("true") | Some("1") => true,
                        Some("no") | Some("false") | Some("0") => false,
                        _ => return Err(err("psv_taxi must be yes or no")),
                    };
                }
                _ => return Err(err("unknown directive")),
            }
        }
        if p.speed_factor <= 0.0 {
            return Err("speed_factor must be > 0".to_string());
        }
        Ok(p)
    }

    /// Om profilen bruker ferjer eller adgangsregler, altså trenger sidefilene
    /// `.ferry`/`.restrict` og en `.meta` med riktig skjemaversjon.
    pub fn has_edge_rules(&self) -> bool {
        self.ferry != FerryMode::Off || self.access == AccessMode::Strict
    }

    /// Klassifiser en vei for denne profilen. `None` betyr at veien ikke brukes.
    /// Logikken for ferje og adgang følger `mpee-planet/src/profile.rs::classify`.
    pub fn classify(&self, t: &WayTags) -> Option<WayClass> {
        if t.route_ferry && self.ferry != FerryMode::Off {
            // Mest spesifikke merke vinner: motorcar før motor_vehicle.
            let motor = t.motorcar.or(t.motor_vehicle);
            let motor_yes = motor.is_some_and(truthy);
            let motor_no = motor.is_some_and(|v| !truthy(v));
            let access_no = t.access.is_some_and(|v| falsy(v) || v == "private");
            let ok = match self.ferry {
                FerryMode::Explicit => motor_yes,
                FerryMode::IncludeUntagged => !motor_no && (motor_yes || !access_no),
                FerryMode::ExplicitOrClassified => motor_yes || (motor.is_none() && !access_no && t.car_ferry_hint()),
                FerryMode::Off => false,
            };
            return ok.then(|| WayClass::Ferry { dir: t.oneway, duration_s: t.duration.and_then(parse_duration) });
        }
        let h = t.highway?;
        if !self.accepts(h) {
            return None;
        }
        let mut factor = 1.0f32;
        if self.access == AccessMode::Strict {
            let taxi_ok = self.psv_taxi
                && match t.taxi {
                    Some(v) => truthy(v),
                    None => t.psv.is_some_and(truthy),
                };
            // Mest spesifikke merke vinner: motorcar > motor_vehicle > vehicle > access.
            let eff = t.motorcar.or(t.motor_vehicle).or(t.vehicle).or(t.access);
            match eff {
                Some("no") | Some("agricultural") | Some("forestry") | Some("emergency")
                | Some("military") | Some("false") | Some("0") => {
                    if !taxi_ok {
                        return None;
                    }
                }
                Some("private") => {
                    if !taxi_ok {
                        match self.access_private {
                            PrivateMode::Drop => return None,
                            PrivateMode::Destination => factor = self.destination_factor.max(1.0),
                        }
                    }
                }
                Some("destination") | Some("delivery") | Some("customers") => {
                    factor = self.destination_factor.max(1.0);
                }
                _ => {}
            }
        }
        Some(WayClass::Road { speed_kmh: self.speed_kmh(h, t.maxspeed), dir: road_dir(h, t), factor })
    }

    /// Load from a `.profile` file; the profile name defaults to the file stem.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "custom".to_string());
        Self::parse(&text, &stem)
    }

    fn lookup<'a, T>(list: &'a [(String, T)], class: &str) -> Option<&'a T> {
        list.iter().find(|(c, _)| c == class).map(|(_, v)| v)
    }

    pub fn accepts(&self, highway: &str) -> bool {
        if self.block.iter().any(|c| c == highway) {
            return false;
        }
        if Self::lookup(&self.speeds, highway).is_some()
            || self.allow.iter().any(|(c, _)| c == highway)
        {
            return true;
        }
        self.base.map_or(false, |b| b.accepts(highway))
    }

    pub fn speed_kmh(&self, highway: &str, maxspeed_tag: Option<f32>) -> f32 {
        if let Some(f) = &self.speed_fn {
            if let Some(v) = f(highway, maxspeed_tag) {
                return v * self.speed_factor;
            }
        }
        let class_speed = if let Some(&v) = Self::lookup(&self.speeds, highway) {
            v
        } else if let Some(v) = self.allow.iter().find(|(c, _)| c == highway).map(|(_, v)| *v) {
            v.unwrap_or_else(|| class_speed_kmh(highway))
        } else if let Some(b) = self.base {
            // Builtins already handle maxspeed their own way; avoid double-capping.
            return b.speed_kmh(highway, if self.respect_maxspeed { maxspeed_tag } else { None })
                * self.speed_factor
                / Self::lookup(&self.penalties, highway).copied().unwrap_or(1.0);
        } else {
            class_speed_kmh(highway)
        };
        let capped = match (self.respect_maxspeed, maxspeed_tag) {
            (true, Some(ms)) => class_speed.min(ms),
            _ => class_speed,
        };
        capped * self.speed_factor / Self::lookup(&self.penalties, highway).copied().unwrap_or(1.0)
    }
}

/// Retning for en vei: `oneway`-merket, ellers enveis for motorvei og rundkjøring
/// (samme regel som parseren alltid har brukt).
fn road_dir(highway: &str, t: &WayTags) -> Dir {
    if t.oneway == Dir::Both && (highway == "motorway" || highway == "motorway_link" || t.roundabout) {
        Dir::Forward
    } else {
        t.oneway
    }
}

/// A routing profile argument: a builtin (`car`, `bicycle`, …) or a custom
/// `.profile` file. Everything that builds a graph takes `impl Into<ProfileSpec>`,
/// so existing `Profile::Car` call sites keep compiling.
#[derive(Debug, Clone)]
pub enum ProfileSpec {
    Builtin(Profile),
    Custom(std::sync::Arc<CustomProfile>),
}

impl From<Profile> for ProfileSpec {
    fn from(p: Profile) -> Self {
        ProfileSpec::Builtin(p)
    }
}

impl From<CustomProfile> for ProfileSpec {
    fn from(p: CustomProfile) -> Self {
        ProfileSpec::Custom(std::sync::Arc::new(p))
    }
}

impl ProfileSpec {
    /// Resolve a CLI/API profile argument: builtin name, or a path to a
    /// `.profile` file (recognised by extension or path separator).
    pub fn from_arg(arg: &str) -> Result<Self, String> {
        if let Some(p) = Profile::from_name(arg) {
            return Ok(ProfileSpec::Builtin(p));
        }
        if arg.ends_with(".profile") || arg.contains('/') || arg.contains('\\') {
            return CustomProfile::load(std::path::Path::new(arg)).map(Into::into);
        }
        Err(format!(
            "unknown profile '{arg}' (builtins: car, motorcycle, bicycle, foot — or a path to a .profile file)"
        ))
    }

    pub fn name(&self) -> &str {
        match self {
            ProfileSpec::Builtin(p) => p.name(),
            ProfileSpec::Custom(c) => &c.name,
        }
    }

    pub fn accepts(&self, highway: &str) -> bool {
        match self {
            ProfileSpec::Builtin(p) => p.accepts(highway),
            ProfileSpec::Custom(c) => c.accepts(highway),
        }
    }

    pub fn speed_kmh(&self, highway: &str, maxspeed_tag: Option<f32>) -> f32 {
        match self {
            ProfileSpec::Builtin(p) => p.speed_kmh(highway, maxspeed_tag),
            ProfileSpec::Custom(c) => c.speed_kmh(highway, maxspeed_tag),
        }
    }

    /// Klassifiser en vei. Innebygde profiler gir nøyaktig det parseren alltid
    /// har gjort: bare `highway` teller, ingen ferjer og ingen adgangsregler.
    pub fn classify(&self, t: &WayTags) -> Option<WayClass> {
        match self {
            ProfileSpec::Builtin(Profile::Foot) => foot_classify(t),
            ProfileSpec::Builtin(p) => {
                let h = t.highway?;
                p.accepts(h).then(|| WayClass::Road {
                    speed_kmh: p.speed_kmh(h, t.maxspeed),
                    dir: road_dir(h, t),
                    factor: 1.0,
                })
            }
            ProfileSpec::Custom(c) => c.classify(t),
        }
    }

    /// Om profilen bruker ferjer eller adgangsregler (se [`CustomProfile::has_edge_rules`]).
    pub fn has_edge_rules(&self) -> bool {
        matches!(self, ProfileSpec::Custom(c) if c.has_edge_rules())
    }

    /// `(ferry_speed_kmh, ferry_wait_s)` for profilen.
    pub fn ferry_params(&self) -> (f32, f32) {
        match self {
            ProfileSpec::Custom(c) => (c.ferry_speed.max(1.0), c.ferry_wait.max(0.0)),
            ProfileSpec::Builtin(_) => (20.0, 600.0),
        }
    }
}

/// Tidsfaktor for gange på innkjørsler (`service=driveway`) uten eget `foot`-merke.
/// En innkjørsel fører nesten alltid bare til ett hus; faktoren gjør at den ikke
/// blir en snarvei gjennom en tomt, men den kan fortsatt brukes helt fram til døra.
pub const FOOT_DRIVEWAY_FACTOR: f32 = 3.0;

/// Gangprofilen (innebygd `foot`) for norske forhold. Bare `highway` + adgang teller:
///
/// - Gangveier, stier, trapper, gågater, gatetun, boliggater, tjenesteveier,
///   skogsbilveier, sykkelveier og vanlige veier (fortau er sjelden kartlagt
///   for seg, så `primary`–`tertiary` må med).
/// - Motorvei bare med `foot=yes/designated/permissive`. Stamvei (`trunk`) er med
///   unntatt motortrafikkvei (`motorroad=yes`) eller `foot=no`, siden riksveier i
///   bygdene ofte er eneste vei mellom husene.
/// - `foot=no/private/use_sidepath` stenger alltid. `foot=yes/designated/permissive`
///   åpner selv om `access=private/no`.
/// - Uten `foot`: `access=private/no/military` stenger (privat grunn, også
///   private innkjørsler og hagestier som er merket).
/// - Områder (`area=yes`) er ute: kanten rundt en plass er ingen ekte gangvei.
/// - `oneway` gjelder ikke gående. Innkjørsler uten `foot`-merke får
///   [`FOOT_DRIVEWAY_FACTOR`] i rutevalget.
pub fn foot_classify(t: &WayTags) -> Option<WayClass> {
    let h = t.highway?;
    if t.area {
        return None;
    }
    let foot_yes = t.foot.is_some_and(|v| matches!(v, "yes" | "designated" | "permissive" | "official" | "true" | "1"));
    let foot_no = t.foot.is_some_and(|v| matches!(v, "no" | "private" | "use_sidepath" | "false" | "0"));
    if foot_no {
        return None;
    }
    let class_ok = match h {
        "motorway" | "motorway_link" => foot_yes,
        "trunk" | "trunk_link" => foot_yes || !t.motorroad,
        _ => Profile::Foot.accepts(h),
    };
    if !class_ok {
        return None;
    }
    if !foot_yes && t.access.is_some_and(|v| matches!(v, "private" | "no" | "military" | "false" | "0")) {
        return None;
    }
    let factor = if t.service == Some("driveway") && t.foot.is_none() { FOOT_DRIVEWAY_FACTOR } else { 1.0 };
    Some(WayClass::Road { speed_kmh: Profile::Foot.speed_kmh(h, t.maxspeed), dir: Dir::Both, factor })
}

// ============================================================================
// `maxspeed` tag parsing — kept here so the OSM parser has a single import.
// ============================================================================

/// Parse an OSM `maxspeed` tag value into km/h, if possible. Recognises bare
/// numbers (assumed km/h), `"<n> km/h"`/`"kmh"`/`"kph"`, `"<n> mph"`, and
/// `"<n> knots"`. Returns `None` for advisory values like `"signals"` or
/// `"none"`.
pub fn parse_maxspeed(value: &str) -> Option<f32> {
    let v = value.trim().to_ascii_lowercase();
    if v.is_empty() || v == "none" || v == "signals" || v == "walk" || v == "variable" {
        return None;
    }
    let (num_str, suffix) = split_number_unit(&v);
    let n: f32 = num_str.parse().ok()?;
    if !n.is_finite() || n <= 0.0 {
        return None;
    }
    match suffix {
        "" | "km/h" | "kmh" | "kph" => Some(n),
        "mph" => Some(n * 1.609_344),
        "knots" => Some(n * 1.852),
        _ => Some(n),
    }
}

fn split_number_unit(s: &str) -> (&str, &str) {
    let mut i = 0;
    for (idx, ch) in s.char_indices() {
        if ch.is_ascii_digit() || ch == '.' || ch == '-' {
            i = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    let num = &s[..i];
    let rest = s[i..].trim();
    (num, rest)
}

#[inline]
pub fn kmh_to_mps(kmh: f32) -> f32 {
    kmh / 3.6
}

// ============================================================================
// Backwards-compat shims — let existing callers keep using the old free
// functions until they're migrated to `Profile`.
// ============================================================================

#[deprecated = "use Profile::Car.speed_kmh(highway, None)"]
pub fn class_speed_kmh(highway: &str) -> f32 {
    Profile::Car.speed_kmh(highway, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_names_roundtrip() {
        for p in [Profile::Car, Profile::Motorcycle, Profile::Bicycle, Profile::Foot] {
            assert_eq!(Profile::from_name(p.name()), Some(p));
        }
        // Aliases.
        assert_eq!(Profile::from_name("driving"), Some(Profile::Car));
        assert_eq!(Profile::from_name("bike"), Some(Profile::Bicycle));
        assert_eq!(Profile::from_name("walking"), Some(Profile::Foot));
        assert_eq!(Profile::from_name("nonsense"), None);
    }

    #[test]
    fn car_excludes_no_pedestrian() {
        assert!(Profile::Car.accepts("residential"));
        assert!(!Profile::Car.accepts("footway"));
        assert!(!Profile::Car.accepts("cycleway"));
    }

    #[test]
    fn bike_excludes_motorway() {
        assert!(!Profile::Bicycle.accepts("motorway"));
        assert!(!Profile::Bicycle.accepts("trunk"));
        assert!(Profile::Bicycle.accepts("cycleway"));
        assert!(Profile::Bicycle.accepts("residential"));
    }

    #[test]
    fn foot_constant_speed() {
        assert_eq!(Profile::Foot.speed_kmh("residential", None), 5.0);
        assert_eq!(Profile::Foot.speed_kmh("residential", Some(50.0)), 5.0);
        assert_eq!(Profile::Foot.speed_kmh("footway", None), 5.0);
    }

    #[test]
    fn car_uses_maxspeed_when_present() {
        assert_eq!(Profile::Car.speed_kmh("residential", None), 30.0);
        assert_eq!(Profile::Car.speed_kmh("residential", Some(50.0)), 50.0);
    }

    #[test]
    fn maxspeed_parsing_unchanged() {
        assert_eq!(parse_maxspeed("50"), Some(50.0));
        assert_eq!(parse_maxspeed("none"), None);
        assert!((parse_maxspeed("30 mph").unwrap() - 48.28).abs() < 0.1);
    }

    #[test]
    fn custom_profile_parses_and_costs() {
        let p = CustomProfile::parse(
            "
            name = delivery_van
            base = car
            speed motorway = 95
            speed residential = 25
            allow track = 15
            block living_street
            penalty service = 2.0
            respect_maxspeed = true
            speed_factor = 0.9
            ",
            "fallback",
        )
        .expect("parses");
        assert_eq!(p.name, "delivery_van");
        // Blocked class loses even though base=car accepts it.
        assert!(!p.accepts("living_street"));
        // Allowed extra class.
        assert!(p.accepts("track"));
        assert!((p.speed_kmh("track", None) - 15.0 * 0.9).abs() < 1e-4);
        // Explicit speed, capped by maxspeed, scaled by factor.
        assert!((p.speed_kmh("motorway", None) - 95.0 * 0.9).abs() < 1e-4);
        assert!((p.speed_kmh("motorway", Some(80.0)) - 80.0 * 0.9).abs() < 1e-4);
        // Base fallback with penalty: car service = 20 km/h → /2 ×0.9.
        assert!(p.accepts("service"));
        assert!((p.speed_kmh("service", None) - 20.0 * 0.9 / 2.0).abs() < 1e-4);
        // Unknown class not in base list → rejected.
        assert!(!p.accepts("runway"));
    }

    #[test]
    fn custom_profile_speed_fn_overrides() {
        let mut p = CustomProfile::parse("base = car", "x").unwrap();
        p.speed_fn = Some(std::sync::Arc::new(|hw, _ms| {
            (hw == "residential").then_some(7.5)
        }));
        // Hook decides residential; everything else falls through to base.
        assert!((p.speed_kmh("residential", None) - 7.5).abs() < 1e-4);
        assert!((p.speed_kmh("motorway", None) - 110.0).abs() < 1e-4);
    }

    #[test]
    fn custom_profile_rejects_typos() {
        assert!(CustomProfile::parse("sped motorway = 95", "x").is_err());
        assert!(CustomProfile::parse("base = hovercraft", "x").is_err());
        assert!(CustomProfile::parse("speed_factor = -1", "x").is_err());
    }

    fn taxi() -> CustomProfile {
        CustomProfile::parse(
            "base = car\nferry = explicit\naccess = strict\naccess_private = drop\n\
             destination_factor = 5\npsv_taxi = yes",
            "taxi",
        )
        .unwrap()
    }

    fn tags<'a>(kv: &[(&'a str, &'a str)]) -> WayTags<'a> {
        let mut t = WayTags::default();
        for &(k, v) in kv {
            match k {
                "highway" => t.highway = Some(v),
                "route" => t.route_ferry = v == "ferry",
                "duration" => t.duration = Some(v),
                "access" => t.access = Some(v),
                "vehicle" => t.vehicle = Some(v),
                "motor_vehicle" => t.motor_vehicle = Some(v),
                "motorcar" => t.motorcar = Some(v),
                "psv" => t.psv = Some(v),
                "taxi" => t.taxi = Some(v),
                "ferry" => t.ferry_class = Some(v),
                "hgv" => t.hgv = Some(v),
                "motorcycle" => t.motorcycle = Some(v),
                "charge:car" | "charge:motorcar" => t.car_charge = true,
                "capacity:cars" | "capacity:motorcar" => t.capacity_cars = Some(v),
                "oneway" => t.oneway = if v == "yes" { Dir::Forward } else { Dir::Both },
                "junction" => t.roundabout = v == "roundabout",
                "foot" => t.foot = Some(v),
                "service" => t.service = Some(v),
                "area" => t.area = v == "yes",
                "motorroad" => t.motorroad = v == "yes",
                k if k.starts_with("charge:") => t.car_charge |= k.starts_with("charge:motor") || k.starts_with("charge:car"),
                _ => panic!("ukjent merke {k}"),
            }
        }
        t
    }

    fn factor(c: Option<WayClass>) -> Option<f32> {
        match c {
            Some(WayClass::Road { factor, .. }) => Some(factor),
            _ => None,
        }
    }

    #[test]
    fn durations_in_all_formats() {
        assert_eq!(parse_duration("00:15"), Some(900.0));
        assert_eq!(parse_duration("1:05:30"), Some(3930.0));
        assert_eq!(parse_duration("25"), Some(1500.0));
        assert_eq!(parse_duration("12.5"), Some(750.0));
        assert_eq!(parse_duration("PT15M"), Some(900.0));
        assert_eq!(parse_duration("PT1H30M"), Some(5400.0));
        assert_eq!(parse_duration("P0DT1H"), Some(3600.0));
        assert_eq!(parse_duration("PT45S"), Some(45.0));
        for bad in ["", "ca. 20 min", "PT", "P1M", "0", "-5", "1:2:3:4"] {
            assert_eq!(parse_duration(bad), None, "{bad}");
        }
    }

    #[test]
    fn classify_ferries() {
        let p = taxi();
        let car = |kv| tags(kv);
        assert_eq!(
            p.classify(&car(&[("route", "ferry"), ("motor_vehicle", "yes"), ("duration", "00:15")])),
            Some(WayClass::Ferry { dir: Dir::Both, duration_s: Some(900.0) })
        );
        assert!(matches!(p.classify(&car(&[("route", "ferry"), ("motorcar", "yes")])), Some(WayClass::Ferry { .. })));
        // explicit: umerket og motor_vehicle=no tas ikke med.
        assert_eq!(p.classify(&car(&[("route", "ferry")])), None);
        assert_eq!(p.classify(&car(&[("route", "ferry"), ("motor_vehicle", "no")])), None);
        // include_untagged: umerket med, motor_vehicle=no og access=no fortsatt ute.
        let mut u = taxi();
        u.ferry = FerryMode::IncludeUntagged;
        assert!(matches!(u.classify(&car(&[("route", "ferry")])), Some(WayClass::Ferry { .. })));
        assert_eq!(u.classify(&car(&[("route", "ferry"), ("motor_vehicle", "no")])), None);
        assert_eq!(u.classify(&car(&[("route", "ferry"), ("access", "no")])), None);
        // explicit_or_classified: eksplisitt bil som før, umerket bare med bilferjehint.
        let mut c = taxi();
        c.ferry = FerryMode::ExplicitOrClassified;
        let ferry = |t: &[(&'static str, &'static str)]| {
            let mut kv = vec![("route", "ferry")];
            kv.extend_from_slice(t);
            matches!(c.classify(&tags(&kv)), Some(WayClass::Ferry { .. }))
        };
        assert!(ferry(&[("motor_vehicle", "yes")]) && ferry(&[("motorcar", "permissive")]));
        for hint in [("ferry", "trunk"), ("ferry", "unclassified"), ("hgv", "yes"), ("hgv", "designated"),
                     ("motorcycle", "yes"), ("charge:car", "250 NOK"), ("charge:motorcar", "x"), ("capacity:cars", "40"),
                     ("capacity:motorcar", "5")] {
            assert!(ferry(&[hint]), "{hint:?}");
            // Eksplisitt nei og access=no vinner over hintet.
            assert!(!ferry(&[hint, ("motor_vehicle", "no")]), "{hint:?} + motor_vehicle=no");
            assert!(!ferry(&[hint, ("motorcar", "no")]), "{hint:?} + motorcar=no");
            assert!(!ferry(&[hint, ("access", "no")]), "{hint:?} + access=no");
        }
        // Umerkede passasjerruter og svake hint tas ikke med.
        for plain in [&[][..], &[("foot", "yes")][..], &[("ferry", "footway")][..], &[("hgv", "no")][..],
                      &[("motorcycle", "no")][..], &[("capacity:cars", "0")][..], &[("duration", "00:20")][..]] {
            assert!(!ferry(plain), "{plain:?}");
        }
        // off og innebygd bil: ferjer finnes ikke.
        u.ferry = FerryMode::Off;
        assert_eq!(u.classify(&car(&[("route", "ferry"), ("motor_vehicle", "yes")])), None);
        let builtin = ProfileSpec::Builtin(Profile::Car);
        assert_eq!(builtin.classify(&car(&[("route", "ferry"), ("motor_vehicle", "yes")])), None);
    }

    #[test]
    fn classify_access_rules() {
        let p = taxi();
        let t = |kv| p.classify(&tags(kv));
        assert_eq!(factor(t(&[("highway", "residential")])), Some(1.0));
        assert_eq!(t(&[("highway", "residential"), ("access", "private")]), None);
        assert_eq!(t(&[("highway", "residential"), ("access", "no")]), None);
        assert_eq!(factor(t(&[("highway", "residential"), ("access", "destination")])), Some(5.0));
        assert_eq!(factor(t(&[("highway", "service"), ("access", "delivery")])), Some(5.0));
        assert_eq!(factor(t(&[("highway", "service"), ("access", "customers")])), Some(5.0));
        // Mest spesifikke merke vinner.
        assert_eq!(factor(t(&[("highway", "service"), ("access", "no"), ("motorcar", "yes")])), Some(1.0));
        assert_eq!(factor(t(&[("highway", "service"), ("access", "no"), ("motor_vehicle", "destination")])), Some(5.0));
        assert_eq!(t(&[("highway", "service"), ("vehicle", "no")]), None);
        // Taxi i kollektivfelt.
        assert_eq!(factor(t(&[("highway", "unclassified"), ("motor_vehicle", "no"), ("psv", "yes")])), Some(1.0));
        assert_eq!(factor(t(&[("highway", "unclassified"), ("motor_vehicle", "no"), ("taxi", "yes")])), Some(1.0));
        assert_eq!(t(&[("highway", "unclassified"), ("motor_vehicle", "no"), ("psv", "yes"), ("taxi", "no")]), None);
        let mut nopsv = taxi();
        nopsv.psv_taxi = false;
        assert_eq!(nopsv.classify(&tags(&[("highway", "unclassified"), ("motor_vehicle", "no"), ("psv", "yes")])), None);
        // access_private = destination gir faktor i stedet for å fjerne veien.
        let mut pd = taxi();
        pd.access_private = PrivateMode::Destination;
        assert_eq!(factor(pd.classify(&tags(&[("highway", "residential"), ("access", "private")]))), Some(5.0));
        assert_eq!(pd.classify(&tags(&[("highway", "residential"), ("access", "no")])), None);
        // Innebygd bil og profiler uten `access` ser ikke adgangsmerker (uendret).
        let builtin = ProfileSpec::Builtin(Profile::Car);
        assert_eq!(factor(builtin.classify(&tags(&[("highway", "residential"), ("access", "private")]))), Some(1.0));
        let plain = CustomProfile::parse("base = car", "x").unwrap();
        assert!(!plain.has_edge_rules());
        assert_eq!(factor(plain.classify(&tags(&[("highway", "residential"), ("access", "no")]))), Some(1.0));
        assert!(p.has_edge_rules());
    }

    #[test]
    fn classify_keeps_builtin_oneway_rules() {
        let b = ProfileSpec::Builtin(Profile::Car);
        let dir = |kv| match b.classify(&tags(kv)) {
            Some(WayClass::Road { dir, .. }) => dir,
            other => panic!("{other:?}"),
        };
        assert_eq!(dir(&[("highway", "motorway")]), Dir::Forward);
        assert_eq!(dir(&[("highway", "residential"), ("junction", "roundabout")]), Dir::Forward);
        assert_eq!(dir(&[("highway", "residential")]), Dir::Both);
        assert_eq!(dir(&[("highway", "residential"), ("oneway", "yes")]), Dir::Forward);
        assert_eq!(b.classify(&tags(&[("highway", "footway")])), None);
    }

    fn walk(kv: &[(&str, &str)]) -> Option<f32> {
        match ProfileSpec::Builtin(Profile::Foot).classify(&tags(kv)) {
            Some(WayClass::Road { speed_kmh, dir, factor }) => {
                assert_eq!((speed_kmh, dir), (5.0, Dir::Both), "{kv:?}");
                Some(factor)
            }
            Some(other) => panic!("{other:?}"),
            None => None,
        }
    }

    #[test]
    fn foot_walks_the_public_network() {
        for h in ["footway", "path", "pedestrian", "steps", "living_street", "residential", "service", "unclassified",
                  "track", "cycleway", "tertiary", "tertiary_link", "secondary", "primary", "road", "bridleway"] {
            assert_eq!(walk(&[("highway", h)]), Some(1.0), "{h}");
        }
        // Stamvei er med (riksvei gjennom bygda), men ikke som motortrafikkvei eller med foot=no.
        assert_eq!(walk(&[("highway", "trunk")]), Some(1.0));
        assert_eq!(walk(&[("highway", "trunk"), ("motorroad", "yes")]), None);
        assert_eq!(walk(&[("highway", "trunk_link"), ("foot", "no")]), None);
        assert_eq!(walk(&[("highway", "trunk"), ("motorroad", "yes"), ("foot", "yes")]), Some(1.0));
        // Motorvei bare med eksplisitt foot.
        assert_eq!(walk(&[("highway", "motorway")]), None);
        assert_eq!(walk(&[("highway", "motorway_link")]), None);
        assert_eq!(walk(&[("highway", "motorway"), ("foot", "designated")]), Some(1.0));
        // Ikke veier.
        for h in ["construction", "proposed", "raceway", "bus_guideway", "abandoned"] {
            assert_eq!(walk(&[("highway", h)]), None, "{h}");
        }
        assert_eq!(walk(&[("route", "ferry"), ("foot", "yes")]), None);
        // Sykkelvei uten foot=no er gangbar; med foot=no ikke.
        assert_eq!(walk(&[("highway", "cycleway"), ("foot", "no")]), None);
    }

    #[test]
    fn foot_never_crosses_private_land() {
        for access in ["private", "no", "military"] {
            for h in ["footway", "path", "service", "residential", "track", "steps"] {
                assert_eq!(walk(&[("highway", h), ("access", access)]), None, "{h} access={access}");
            }
        }
        // Privat innkjørsel og hagesti er ute.
        assert_eq!(walk(&[("highway", "service"), ("service", "driveway"), ("access", "private")]), None);
        assert_eq!(walk(&[("highway", "footway"), ("access", "private")]), None);
        assert_eq!(walk(&[("highway", "path"), ("foot", "private")]), None);
        assert_eq!(walk(&[("highway", "residential"), ("foot", "use_sidepath")]), None);
        // foot=yes/designated/permissive åpner privat grunn (merket offentlig gangvei).
        for v in ["yes", "designated", "permissive"] {
            assert_eq!(walk(&[("highway", "service"), ("access", "private"), ("foot", v)]), Some(1.0), "{v}");
            assert_eq!(walk(&[("highway", "track"), ("access", "no"), ("foot", v)]), Some(1.0), "{v}");
        }
        // Begrensninger for kjøretøy gjelder ikke gående.
        assert_eq!(walk(&[("highway", "residential"), ("motor_vehicle", "no")]), Some(1.0));
        assert_eq!(walk(&[("highway", "service"), ("vehicle", "private")]), Some(1.0));
        assert_eq!(walk(&[("highway", "service"), ("access", "destination")]), Some(1.0));
        assert_eq!(walk(&[("highway", "service"), ("access", "customers")]), Some(1.0));
        // Innkjørsel uten adgangsmerke: gangbar, men dyr i rutevalget, så den ikke blir snarvei over en tomt.
        assert_eq!(walk(&[("highway", "service"), ("service", "driveway")]), Some(FOOT_DRIVEWAY_FACTOR));
        assert_eq!(walk(&[("highway", "service"), ("service", "driveway"), ("foot", "yes")]), Some(1.0));
        assert_eq!(walk(&[("highway", "service"), ("service", "parking_aisle")]), Some(1.0));
    }

    #[test]
    fn foot_skips_areas_and_ignores_oneway() {
        assert_eq!(walk(&[("highway", "pedestrian"), ("area", "yes")]), None);
        assert_eq!(walk(&[("highway", "footway"), ("area", "yes")]), None);
        assert_eq!(walk(&[("highway", "service"), ("area", "yes")]), None);
        assert_eq!(walk(&[("highway", "pedestrian"), ("area", "no")]), Some(1.0));
        // Gående går begge veier i enveiskjørte gater og rundkjøringer (walk() sjekker Dir::Both).
        assert_eq!(walk(&[("highway", "residential"), ("oneway", "yes")]), Some(1.0));
        assert_eq!(walk(&[("highway", "primary"), ("junction", "roundabout")]), Some(1.0));
    }

    #[test]
    fn car_and_taxi_ignore_the_foot_tags() {
        let extra: &[(&str, &str)] = &[("foot", "no"), ("service", "driveway"), ("area", "yes"), ("motorroad", "yes")];
        for kv in [&[("highway", "residential")][..], &[("highway", "service"), ("access", "destination")][..],
                   &[("highway", "motorway")][..], &[("highway", "footway")][..]] {
            let mut with = kv.to_vec();
            with.extend_from_slice(extra);
            let car = ProfileSpec::Builtin(Profile::Car);
            assert_eq!(car.classify(&tags(kv)), car.classify(&tags(&with)), "{kv:?}");
            let t = taxi();
            assert_eq!(t.classify(&tags(kv)), t.classify(&tags(&with)), "{kv:?}");
            let b = ProfileSpec::Builtin(Profile::Bicycle);
            assert_eq!(b.classify(&tags(kv)), b.classify(&tags(&with)), "{kv:?}");
        }
    }

    #[test]
    fn taxi_profile_file_parses() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/profiles/taxi.profile");
        let p = CustomProfile::load(&path).unwrap();
        assert_eq!(p.name, "taxi");
        assert_eq!(p.base, Some(Profile::Car));
        assert_eq!(p.ferry, FerryMode::ExplicitOrClassified);
        assert_eq!((p.ferry_speed, p.ferry_wait, p.destination_factor), (17.0, 600.0, 5.0));
        assert_eq!((p.access, p.access_private, p.psv_taxi), (AccessMode::Strict, PrivateMode::Drop, true));
        assert!(CustomProfile::parse("ferry = sometimes", "x").is_err());
        assert!(CustomProfile::parse("destination_factor = 0.5", "x").is_err());
    }

    #[test]
    fn profile_spec_from_arg() {
        assert!(matches!(
            ProfileSpec::from_arg("car"),
            Ok(ProfileSpec::Builtin(Profile::Car))
        ));
        assert!(ProfileSpec::from_arg("warpdrive").is_err());
    }
}

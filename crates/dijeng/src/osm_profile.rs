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
    /// Pedestrian: avoids motorways/trunks, includes pedestrian/footway,
    /// constant 5 km/h.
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
            Profile::Car => car_travel_speed(highway, maxspeed_tag),
            // As a car, with a slight bonus on small roads.
            Profile::Motorcycle => {
                let base = car_travel_speed(highway, maxspeed_tag);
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

/// Share of the speed limit a car averages once bends, traffic and slowing for
/// junctions are counted. A limit is a ceiling, not a travel speed; 0.8 is what
/// OSRM's car profile uses.
const LIMIT_TO_TRAVEL_SPEED: f32 = 0.8;

fn car_travel_speed(highway: &str, maxspeed_tag: Option<f32>) -> f32 {
    match maxspeed_tag {
        Some(limit) => limit * LIMIT_TO_TRAVEL_SPEED,
        None => car_speed(highway),
    }
}

/// Average travel speed on roads without a `maxspeed` tag (as OSRM's car
/// profile). Already a travel speed, so not scaled further.
fn car_speed(highway: &str) -> f32 {
    match highway {
        "motorway" => 90.0,
        "motorway_link" => 45.0,
        "trunk" => 85.0,
        "trunk_link" => 40.0,
        "primary" => 65.0,
        "primary_link" => 30.0,
        "secondary" => 55.0,
        "secondary_link" => 25.0,
        "tertiary" => 40.0,
        "tertiary_link" => 20.0,
        "unclassified" => 25.0,
        "residential" => 25.0,
        "living_street" => 10.0,
        "service" => 15.0,
        _ => 25.0,
    }
}

/// Highest realistic car speed on a `surface=*` value, if it limits at all.
pub fn surface_cap_kmh(surface: &str) -> Option<f32> {
    Some(match surface {
        "cement" | "compacted" | "fine_gravel" => 80.0,
        "paving_stones" | "metal" | "bricks" => 60.0,
        "grass" | "wood" | "sett" | "grass_paver" | "gravel" | "unpaved" | "ground" | "dirt"
        | "pebblestone" => 40.0,
        "cobblestone" | "clay" => 30.0,
        "earth" | "stone" | "rocky" | "sand" => 20.0,
        "mud" => 10.0,
        _ => return None,
    })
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
/// turn_delay = 7.5            # seconds the sharpest turn takes; a larger map
/// top_speed = 80              # km/h, whatever the road allows
/// speed_factor = 0.9          # global realism multiplier on every speed
/// height = 3.8                # metres; also width, length
/// weight = 18                 # tonnes; also axleload
/// hgv = true                  # a goods vehicle: OSM's hgv=* holds
/// at = Tu 08:00               # `:conditional` rules as they are then
/// avoid = 10.73 59.91 10.75 59.91 10.74 59.92  # no road in this area (lon lat …)
/// ferry_access = true         # keep the blocked roads that lead to a ferry
/// addresses = false           # leave house numbers out of the map
/// longest_detour = 60         # seconds to look for a way round a banned turn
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
    /// km/h it never goes faster than.
    pub top_speed: f32,
    /// How long a way round a banned turn is looked for, in seconds, and so how
    /// far on a driver is kept from turning back to undo it. Less where the
    /// side roads one would use aren't in the map.
    pub longest_detour: Option<f32>,
    /// Seconds the sharpest turn at a junction takes.
    pub turn_delay: Option<f32>,
    /// Size, weight and the time the map is for.
    pub vehicle: crate::vehicle::Vehicle,
    /// Areas to stay out of: corners as longitude, latitude.
    pub avoid: Vec<Vec<(f64, f64)>>,
    /// Keep blocked roads that lead from a ferry to the nearest other road.
    pub ferry_access: bool,
    /// Leave house numbers out of the map.
    pub no_addresses: bool,
    /// Programmable override: `f(highway, maxspeed_kmh)` → `Some(speed_kmh)`
    /// decides the way outright (`Some(0.0)` rejects it); `None` falls through
    /// to the declarative rules. This is where PySpell/closures plug in.
    pub speed_fn:
        Option<std::sync::Arc<dyn Fn(&str, Option<f32>) -> Option<f32> + Send + Sync>>,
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
            .field("top_speed", &self.top_speed)
            .field("longest_detour", &self.longest_detour)
            .field("turn_delay", &self.turn_delay)
            .field("vehicle", &self.vehicle)
            .field("avoid", &self.avoid)
            .field("ferry_access", &self.ferry_access)
            .field("no_addresses", &self.no_addresses)
            .field("speed_fn", &self.speed_fn.as_ref().map(|_| "<fn>"))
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
            top_speed: f32::INFINITY,
            respect_maxspeed: true,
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
                ("longest_detour", None) => {
                    let v = value.and_then(|v| v.parse().ok()).filter(|v: &f32| *v >= 0.0);
                    p.longest_detour = Some(v.ok_or_else(|| err("longest_detour needs seconds"))?);
                }
                ("height" | "width" | "length" | "weight" | "axleload", None) => {
                    let v = value.and_then(|v| v.parse().ok()).filter(|v: &f32| *v > 0.0);
                    let v = Some(v.ok_or_else(|| err("needs a number: metres, or tonnes"))?);
                    match key {
                        "height" => p.vehicle.height = v,
                        "width" => p.vehicle.width = v,
                        "length" => p.vehicle.length = v,
                        "weight" => p.vehicle.weight = v,
                        _ => p.vehicle.axleload = v,
                    }
                }
                ("hgv", None) => {
                    p.vehicle.hgv = match value {
                        Some("true") => true,
                        Some("false") => false,
                        _ => return Err(err("hgv is true or false")),
                    }
                }
                ("at", None) => {
                    let at = value.and_then(crate::vehicle::parse_at);
                    p.vehicle.at = Some(at.ok_or_else(|| err("at is a day and a time: `at = Tu 08:00`"))?);
                }
                ("avoid", None) => {
                    let numbers = value.unwrap_or("").split_whitespace().map(|v| v.parse::<f64>().ok());
                    let area: Option<Vec<f64>> = numbers.collect();
                    let area: Vec<(f64, f64)> =
                        area.filter(|a| a.len() % 2 == 0).unwrap_or_default().chunks(2).map(|c| (c[0], c[1])).collect();
                    if area.len() < 3 || area.iter().any(|c| !(c.0.abs() <= 180.0 && c.1.abs() <= 90.0)) {
                        return Err(err("avoid needs three corners or more: `avoid = lon lat lon lat lon lat`"));
                    }
                    p.avoid.push(area);
                }
                ("ferry_access", None) => {
                    p.ferry_access = match value {
                        Some("true") => true,
                        Some("false") => false,
                        _ => return Err(err("ferry_access is true or false")),
                    }
                }
                ("addresses", None) => {
                    p.no_addresses = match value {
                        Some("true") => false,
                        Some("false") => true,
                        _ => return Err(err("addresses is true or false")),
                    }
                }
                ("turn_delay", None) => {
                    let v = value.and_then(|v| v.parse().ok()).filter(|v: &f32| (0.0..=60.0).contains(v));
                    p.turn_delay = Some(v.ok_or_else(|| err("turn_delay needs seconds, up to 60"))?).filter(|v| *v > 0.0);
                }
                ("top_speed", None) => {
                    let v = value.and_then(|v| v.parse().ok()).filter(|v: &f32| *v > 0.0);
                    p.top_speed = v.ok_or_else(|| err("top_speed needs km/h"))?;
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
                    // These are not kinds of roads, and would block nothing.
                    if ["toll", "ferry", "tunnel"].contains(&class) {
                        return Err(err(&format!("block takes a kind of road; leave out {class}s with exclude={class} in the request")));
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
                _ => return Err(err("unknown directive")),
            }
        }
        if p.speed_factor <= 0.0 {
            return Err("speed_factor must be > 0".to_string());
        }
        Ok(p)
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
        self.road_speed(highway, maxspeed_tag).min(self.top_speed)
    }

    fn road_speed(&self, highway: &str, maxspeed_tag: Option<f32>) -> f32 {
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

type Point = (f64, f64);

/// Whether the line from `a` to `b` has a part in the area.
fn touches(area: &[Point], a: Point, b: Point) -> bool {
    // Most roads are far off.
    let off = |of: fn(&Point) -> f64| {
        let (low, high) = (of(&a).min(of(&b)), of(&a).max(of(&b)));
        area.iter().all(|c| of(c) < low) || area.iter().all(|c| of(c) > high)
    };
    if off(|p| p.0) || off(|p| p.1) {
        return false;
    }
    let side = |p: Point, q: Point, r: Point| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
    let mut inside = false;
    for (i, &p) in area.iter().enumerate() {
        let q = area[(i + 1) % area.len()];
        if side(p, q, a) * side(p, q, b) <= 0.0 && side(a, b, p) * side(a, b, q) <= 0.0 && (a != b) {
            return true;
        }
        if (p.1 > a.1) != (q.1 > a.1) && a.0 < (q.0 - p.0) * (a.1 - p.1) / (q.1 - p.1) + p.0 {
            inside = !inside;
        }
    }
    inside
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
    #[cfg(feature = "native")]
    pub fn longest_detour(&self) -> f32 {
        match self {
            ProfileSpec::Custom(c) => c.longest_detour.unwrap_or(crate::turns::MAX_DETOUR_S),
            _ => crate::turns::MAX_DETOUR_S,
        }
    }

    /// The profile with the roads it blocks, if it wants the ones that lead to
    /// the ferries.
    pub fn unblocked(&self) -> Option<ProfileSpec> {
        match self {
            ProfileSpec::Custom(c) if c.ferry_access => {
                Some(CustomProfile { block: Vec::new(), ..(**c).clone() }.into())
            }
            _ => None,
        }
    }

    /// Whether the road from `a` to `b` (longitude, latitude) touches an area
    /// to avoid.
    pub fn avoids(&self, a: (f64, f64), b: (f64, f64)) -> bool {
        match self {
            ProfileSpec::Custom(c) => c.avoid.iter().any(|area| touches(area, a, b)),
            ProfileSpec::Builtin(_) => false,
        }
    }

    pub fn turn_delay(&self) -> Option<f32> {
        match self {
            ProfileSpec::Custom(c) => c.turn_delay,
            ProfileSpec::Builtin(_) => None,
        }
    }

    pub fn vehicle(&self) -> &crate::vehicle::Vehicle {
        static ANY: crate::vehicle::Vehicle = crate::vehicle::Vehicle {
            height: None,
            width: None,
            length: None,
            weight: None,
            axleload: None,
            hgv: false,
            at: None,
        };
        match self {
            ProfileSpec::Custom(c) => &c.vehicle,
            ProfileSpec::Builtin(_) => &ANY,
        }
    }

    /// Whether the map gets house numbers.
    pub fn addresses(&self) -> bool {
        !matches!(self, ProfileSpec::Custom(c) if c.no_addresses)
    }

    /// Resolve a CLI/API profile argument: builtin name, or a path to a
    /// `.profile` file (recognised by extension or path separator).
    pub fn from_arg(arg: &str) -> Result<Self, String> {
        // Comes with the program: the larger roads, for a map of the world.
        if arg == "main_roads" {
            let text = include_str!("../profiles/main_roads.profile");
            return CustomProfile::parse(text, arg).map(Into::into);
        }
        if let Some(p) = Profile::from_name(arg) {
            return Ok(ProfileSpec::Builtin(p));
        }
        if arg.ends_with(".profile") || arg.contains('/') || arg.contains('\\') {
            return CustomProfile::load(std::path::Path::new(arg)).map(Into::into);
        }
        Err(format!(
            "unknown profile '{arg}' (builtins: car, motorcycle, bicycle, foot, main_roads — or a path to a .profile file)"
        ))
    }

    pub fn name(&self) -> &str {
        match self {
            ProfileSpec::Builtin(p) => p.name(),
            ProfileSpec::Custom(c) => &c.name,
        }
    }

    /// The builtin whose traffic rules (access tags, one-ways, turn
    /// restrictions) apply: custom profiles follow their `base`, else a car.
    pub fn mode(&self) -> Profile {
        match self {
            ProfileSpec::Builtin(p) => *p,
            ProfileSpec::Custom(c) => c.base.unwrap_or(Profile::Car),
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
    fn roads_through_an_area_are_known() {
        let p: ProfileSpec = CustomProfile::parse("avoid = 0 0 2 0 2 2 1 1 0 2", "x").unwrap().into();
        assert!(p.avoids((0.5, 0.5), (0.6, 0.5)), "within");
        assert!(p.avoids((-1.0, 0.5), (3.0, 0.5)), "across");
        assert!(p.avoids((-1.0, 0.5), (0.5, 0.5)), "into");
        assert!(!p.avoids((0.9, 1.9), (1.1, 1.9)), "in the dent");
        assert!(!p.avoids((3.0, 0.0), (3.0, 2.0)) && !p.avoids((-1.0, -0.1), (3.0, -0.1)), "beside");
        assert!(!ProfileSpec::from(Profile::Car).avoids((0.5, 0.5), (0.6, 0.5)));
        for bad in ["avoid = 1 2 3 4", "avoid = 1 2 3 4 5", "avoid = 0 0 1 95 2 2", "avoid"] {
            assert!(CustomProfile::parse(bad, "x").is_err(), "{bad}");
        }
    }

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
        assert_eq!(Profile::Car.speed_kmh("residential", None), 25.0);
        // A limit is a ceiling: 50 km/h roads are driven at ~40 on average.
        assert_eq!(Profile::Car.speed_kmh("residential", Some(50.0)), 40.0);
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
        // Base fallback with penalty: car service = 15 km/h → /2 ×0.9.
        assert!(p.accepts("service"));
        assert!((p.speed_kmh("service", None) - 15.0 * 0.9 / 2.0).abs() < 1e-4);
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
        assert!((p.speed_kmh("motorway", None) - 90.0).abs() < 1e-4);
    }

    #[test]
    fn custom_profile_rejects_typos() {
        assert!(CustomProfile::parse("sped motorway = 95", "x").is_err());
        assert!(CustomProfile::parse("base = hovercraft", "x").is_err());
        assert!(CustomProfile::parse("speed_factor = -1", "x").is_err());
        let slow = CustomProfile::parse("base = car\ntop_speed = 80", "x").unwrap();
        assert_eq!(slow.speed_kmh("motorway", Some(130.0)), 80.0);
        assert_eq!(slow.speed_kmh("trunk", Some(50.0)), Profile::Car.speed_kmh("trunk", Some(50.0)));
    }

    #[test]
    fn profile_spec_from_arg() {
        assert!(matches!(
            ProfileSpec::from_arg("car"),
            Ok(ProfileSpec::Builtin(Profile::Car))
        ));
        assert!(ProfileSpec::from_arg("warpdrive").is_err());
        let main = ProfileSpec::from_arg("main_roads").unwrap();
        assert!(main.name() == "main_roads" && main.accepts("trunk") && !main.accepts("residential"));
    }
}

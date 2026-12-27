//! Requests: OSRM's query language, parsed the way OSRM does — down to where
//! it says a malformed query went wrong.

use crate::{Error, hint};
use dijeng::streets::{Approach, Snap};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Service {
    Nearest,
    Route,
    Table,
    Match,
    Trip,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Geometries {
    #[default]
    Polyline,
    Polyline6,
    GeoJson,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Overview {
    #[default]
    Simplified,
    Full,
    None,
}

/// Bits of `Params::annotations`.
pub mod annotate {
    pub const DURATION: u8 = 1;
    pub const NODES: u8 = 2;
    pub const DISTANCE: u8 = 4;
    pub const WEIGHT: u8 = 8;
    pub const DATASOURCES: u8 = 16;
    pub const SPEED: u8 = 32;
    pub const ALL: u8 = 63;
}

/// A request to any service; each looks at the options it knows.
#[derive(Clone, Debug)]
pub struct Params {
    /// Latitude, longitude in 1e-6 degrees.
    pub coordinates: Vec<(i32, i32)>,
    pub radiuses: Vec<Option<f64>>,
    /// Bearing and tolerance.
    pub bearings: Vec<Option<(i16, i16)>>,
    pub approaches: Vec<Option<Approach>>,
    /// Outer `None`: none given; inner: made for another map or place.
    pub hints: Vec<Option<hint::Hint>>,
    pub exclude: Vec<String>,
    pub snapping_any: bool,
    pub generate_hints: bool,
    pub skip_waypoints: bool,
    pub flatbuffers: bool,
    // nearest
    pub number: u32,
    // route, match, trip
    pub steps: bool,
    pub alternatives: u32,
    pub annotations: u8,
    pub geometries: Geometries,
    pub overview: Overview,
    pub continue_straight: Option<bool>,
    pub waypoints: Vec<usize>,
    // table
    pub sources: Vec<usize>,
    pub destinations: Vec<usize>,
    pub durations: bool,
    pub distances: bool,
    pub fallback_speed: Option<f64>,
    pub fallback_snapped: bool,
    pub scale_factor: f64,
    // match
    pub timestamps: Vec<u32>,
    pub ignore_gaps: bool,
    pub tidy: bool,
    // trip
    pub roundtrip: bool,
    pub source_first: bool,
    pub destination_last: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            coordinates: Vec::new(),
            radiuses: Vec::new(),
            bearings: Vec::new(),
            approaches: Vec::new(),
            hints: Vec::new(),
            exclude: Vec::new(),
            snapping_any: false,
            generate_hints: true,
            skip_waypoints: false,
            flatbuffers: false,
            number: 1,
            steps: false,
            alternatives: 0,
            annotations: 0,
            geometries: Geometries::Polyline,
            overview: Overview::Simplified,
            continue_straight: None,
            waypoints: Vec::new(),
            sources: Vec::new(),
            destinations: Vec::new(),
            durations: true,
            distances: false,
            fallback_speed: None,
            fallback_snapped: false,
            scale_factor: 1.0,
            timestamps: Vec::new(),
            ignore_gaps: false,
            tidy: false,
            roundtrip: true,
            source_first: false,
            destination_last: false,
        }
    }
}

/// Degrees → 1e-6 degrees; out-of-range values stay out of range.
pub fn fixed(degrees: f64) -> i32 {
    (degrees * 1e6).round() as i32
}

impl Params {
    /// Do the options fit together? (`InvalidOptions`)
    pub fn check(&self, service: Service) -> Result<(), Error> {
        let bad = |m: String| Err(Error::new("InvalidOptions", m));
        let n = self.coordinates.len();
        if service == Service::Nearest {
            if n != 1 {
                return bad("Only one input coordinate is supported".into());
            }
        }
        if service == Service::Table {
            if self.fallback_speed.is_some_and(|s| !(s > 0.0)) {
                return bad("fallback_speed must be > 0".into());
            }
            if !(self.scale_factor > 0.0) {
                return bad("scale_factor must be > 0".into());
            }
        }
        for (name, len) in [
            ("hints", self.hints.len()),
            ("bearings", self.bearings.len()),
            ("radiuses", self.radiuses.len()),
            ("approaches", self.approaches.len()),
            ("timestamps", if service == Service::Match { self.timestamps.len() } else { 0 }),
        ] {
            if len > 0 && len != n {
                return bad(format!("Number of elements in {name} size {len} does not match coordinate size {n}"));
            }
        }
        if n < 2 && service != Service::Nearest {
            return bad("Number of coordinates needs to be at least two.".into());
        }
        let index = |v: &[usize]| v.iter().any(|&i| i >= n);
        let ok = !self.bearings.iter().flatten().any(|&(b, r)| !(0..=360).contains(&b) || !(0..=180).contains(&r))
            && !self.radiuses.iter().flatten().any(|r| !(*r >= 0.0))
            && !index(&self.sources)
            && !index(&self.destinations)
            && !index(&self.waypoints)
            && self.waypoints.windows(2).all(|w| w[0] < w[1])
            && self.number > 0;
        if ok { Ok(()) } else { bad(String::new()) }
    }

    pub fn hint(&self, i: usize) -> Option<&hint::Hint> {
        self.hints.get(i)?.as_ref()
    }
}

/// Parse everything after `/service/v1/profile/`. On failure: how far it got.
pub fn parse(service: Service, text: &str) -> Result<Params, usize> {
    let mut c = Cursor { s: text.as_bytes(), at: 0 };
    let mut p = Params::default();
    c.query(service, &mut p).map_err(|_| c.at)?;
    if c.at < c.s.len() { Err(c.at) } else { Ok(p) }
}

struct Cursor<'a> {
    s: &'a [u8],
    at: usize,
}

/// Gives up; the cursor stays where the problem is.
struct Stuck;
type Parse<T> = Result<T, Stuck>;

impl Cursor<'_> {
    fn lit(&mut self, t: &str) -> bool {
        let hit = self.s[self.at..].starts_with(t.as_bytes());
        if hit {
            self.at += t.len();
        }
        hit
    }

    fn need(&mut self, t: &str) -> Parse<()> {
        if self.lit(t) { Ok(()) } else { Err(Stuck) }
    }

    fn take(&mut self, ok: impl Fn(u8) -> bool) -> &str {
        let from = self.at;
        while self.s.get(self.at).is_some_and(|&b| ok(b)) {
            self.at += 1;
        }
        std::str::from_utf8(&self.s[from..self.at]).unwrap_or("")
    }

    /// `item % sep`, with a separator that isn't followed by an item left alone.
    fn list<T>(&mut self, sep: &str, mut item: impl FnMut(&mut Self) -> Parse<T>) -> Parse<Vec<T>> {
        let mut out = vec![item(self)?];
        loop {
            let back = self.at;
            if !self.lit(sep) {
                return Ok(out);
            }
            match item(self) {
                Ok(v) => out.push(v),
                Err(_) if self.at == back + sep.len() => {
                    self.at = back;
                    return Ok(out);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Decimal number; no exponent, and not swallowing the dot of `.json`.
    fn number(&mut self) -> Parse<f64> {
        let from = self.at;
        if matches!(self.s.get(self.at), Some(b'-' | b'+')) {
            self.at += 1;
        }
        let whole = self.take(|b| b.is_ascii_digit()).len();
        let mut part = 0;
        let rest = &self.s[self.at..];
        if rest.first() == Some(&b'.') && !rest.starts_with(b".json") && !rest.starts_with(b".flatbuffers") {
            self.at += 1;
            part = self.take(|b| b.is_ascii_digit()).len();
        }
        let text = std::str::from_utf8(&self.s[from..self.at]).unwrap_or("");
        match text.trim_start_matches('+').parse() {
            Ok(v) if whole + part > 0 => Ok(v),
            _ => {
                self.at = from;
                Err(Stuck)
            }
        }
    }

    fn int<T: std::str::FromStr>(&mut self) -> Parse<T> {
        let from = self.at;
        if self.s.get(self.at) == Some(&b'-') {
            self.at += 1;
        }
        self.take(|b| b.is_ascii_digit());
        std::str::from_utf8(&self.s[from..self.at]).ok().and_then(|t| t.parse().ok()).ok_or_else(|| {
            self.at = from;
            Stuck
        })
    }

    fn bool(&mut self) -> Parse<bool> {
        self.word(&[("true", true), ("false", false)])
    }

    fn word<T: Copy>(&mut self, words: &[(&str, T)]) -> Parse<T> {
        // Longest first, so that "polyline6" isn't read as "polyline".
        let hit = words
            .iter()
            .filter(|w| self.s[self.at..].starts_with(w.0.as_bytes()))
            .max_by_key(|w| w.0.len())
            .ok_or(Stuck)?;
        self.at += hit.0.len();
        Ok(hit.1)
    }

    /// `a;;b` — one entry per coordinate, each may be empty.
    fn per_place<T>(&mut self, mut item: impl FnMut(&mut Self) -> Parse<T>) -> Parse<Vec<Option<T>>> {
        let mut out = Vec::new();
        loop {
            let from = self.at;
            match item(self) {
                Ok(v) => out.push(Some(v)),
                Err(_) if self.at == from => out.push(None),
                Err(e) => return Err(e),
            }
            if !self.lit(";") {
                return Ok(out);
            }
        }
    }

    fn query(&mut self, service: Service, p: &mut Params) -> Parse<()> {
        if self.lit("polyline6(") {
            p.coordinates = self.polyline(1)?;
        } else if self.lit("polyline(") {
            p.coordinates = self.polyline(10)?;
        } else {
            p.coordinates = self.list(";", |c| {
                let lon = c.number()?;
                c.need(",")?;
                Ok((fixed(c.number()?), fixed(lon)))
            })?;
        }
        if self.lit(".flatbuffers") {
            p.flatbuffers = true;
        } else {
            self.lit(".json");
        }
        if self.lit("?") {
            self.list("&", |c| c.option(service, p))?;
        }
        Ok(())
    }

    fn polyline(&mut self, unit: i32) -> Parse<Vec<(i32, i32)>> {
        let text = self.take(|b| b != b')' && (0x3f..0x7f).contains(&b)).to_owned();
        if text.is_empty() {
            return Err(Stuck);
        }
        self.need(")")?;
        let (mut out, mut at, mut now) = (Vec::new(), text.bytes(), [0i32; 2]);
        'points: loop {
            for v in &mut now {
                let (mut bits, mut shift) = (0u32, 0);
                loop {
                    let Some(b) = at.next() else { break 'points };
                    let b = b as u32 - 63;
                    bits |= (b & 0x1f).checked_shl(shift).unwrap_or(0);
                    shift += 5;
                    if b < 0x20 {
                        break;
                    }
                }
                *v = v.wrapping_add((bits >> 1) as i32 ^ -((bits & 1) as i32));
            }
            out.push((now[0].wrapping_mul(unit), now[1].wrapping_mul(unit)));
        }
        Ok(out)
    }

    fn option(&mut self, service: Service, p: &mut Params) -> Parse<()> {
        use Service::*;
        // Options every service takes.
        if self.lit("radiuses=") {
            p.radiuses = self.per_place(|c| if c.lit("unlimited") { Ok(f64::INFINITY) } else { c.number() })?;
        } else if self.lit("bearings=") {
            p.bearings = self.per_place(|c| {
                let b = c.int()?;
                c.need(",")?;
                Ok((b, c.int()?))
            })?;
        } else if self.lit("hints=") {
            p.hints = self
                .per_place(|c| {
                    let from = c.at;
                    let len = c.take(|b| b.is_ascii_alphanumeric() || b"-_=".contains(&b)).len();
                    // Whole hints only; what's left over is the mistake.
                    c.at = from + len / hint::LEN * hint::LEN;
                    if c.at == from {
                        return Err(Stuck);
                    }
                    Ok(hint::decode(&c.s[from..from + hint::LEN]))
                })?
                .into_iter()
                .map(Option::flatten)
                .collect();
        } else if self.lit("approaches=") {
            p.approaches = self.per_place(|c| {
                c.word(&[
                    ("unrestricted", Approach::Unrestricted),
                    ("curb", Approach::Curb),
                    ("opposite", Approach::Opposite),
                ])
            })?;
        } else if self.lit("generate_hints=") {
            p.generate_hints = self.bool()?;
        } else if self.lit("skip_waypoints=") {
            p.skip_waypoints = self.bool()?;
        } else if self.lit("snapping=") {
            p.snapping_any = self.word(&[("default", false), ("any", true)])?;
        } else if self.lit("exclude=") {
            p.exclude = self.list(",", |c| match c.take(|b| b.is_ascii_alphanumeric()) {
                "" => Err(Stuck),
                t => Ok(t.to_owned()),
            })?;
        } else if service == Nearest && self.lit("number=") {
            p.number = self.int()?;
        } else if service == Table {
            self.table_option(p)?;
        } else if matches!(service, Route | Match | Trip) {
            self.route_option(service, p)?;
        } else {
            return Err(Stuck);
        }
        Ok(())
    }

    fn table_option(&mut self, p: &mut Params) -> Parse<()> {
        if self.lit("sources=") {
            if !self.lit("all") {
                p.sources = self.list(";", |c| c.int())?;
            }
        } else if self.lit("destinations=") {
            if !self.lit("all") {
                p.destinations = self.list(";", |c| c.int())?;
            }
        } else if self.lit("annotations=") {
            let kinds = self.list(",", |c| c.word(&[("duration", 0), ("distance", 1)]))?;
            (p.durations, p.distances) = (kinds.contains(&0), kinds.contains(&1));
        } else if self.lit("fallback_speed=") {
            p.fallback_speed = Some(self.number()?);
        } else if self.lit("fallback_coordinate=") {
            p.fallback_snapped = self.word(&[("input", false), ("snapped", true)])?;
        } else {
            self.need("scale_factor=")?;
            p.scale_factor = self.number()?;
        }
        Ok(())
    }

    fn route_option(&mut self, service: Service, p: &mut Params) -> Parse<()> {
        use annotate::*;
        if self.lit("steps=") {
            p.steps = self.bool()?;
        } else if self.lit("geometries=") {
            p.geometries = self.word(&[
                ("polyline", Geometries::Polyline),
                ("polyline6", Geometries::Polyline6),
                ("geojson", Geometries::GeoJson),
            ])?;
        } else if self.lit("overview=") {
            p.overview = self.word(&[
                ("simplified", Overview::Simplified),
                ("full", Overview::Full),
                ("false", Overview::None),
            ])?;
        } else if self.lit("annotations=") {
            if self.lit("true") {
                p.annotations = ALL;
            } else if !self.lit("false") {
                let kinds = self.list(",", |c| {
                    c.word(&[
                        ("duration", DURATION),
                        ("nodes", NODES),
                        ("distance", DISTANCE),
                        ("weight", WEIGHT),
                        ("datasources", DATASOURCES),
                        ("speed", SPEED),
                    ])
                })?;
                p.annotations = kinds.into_iter().fold(0, |a, b| a | b);
            }
        } else if self.lit("waypoints=") {
            p.waypoints = self.list(";", |c| c.int())?;
        } else if service == Service::Route && self.lit("alternatives=") {
            p.alternatives = match self.int() {
                Ok(n) => n,
                Err(_) => self.bool()? as u32,
            };
        } else if service == Service::Route && self.lit("continue_straight=") {
            p.continue_straight = if self.lit("default") { None } else { Some(self.bool()?) };
        } else if service == Service::Match && self.lit("timestamps=") {
            p.timestamps = self.list(";", |c| c.int())?;
        } else if service == Service::Match && self.lit("gaps=") {
            p.ignore_gaps = self.word(&[("split", false), ("ignore", true)])?;
        } else if service == Service::Match && self.lit("tidy=") {
            p.tidy = self.bool()?;
        } else if service == Service::Trip && self.lit("roundtrip=") {
            p.roundtrip = self.bool()?;
        } else if service == Service::Trip && self.lit("source=") {
            p.source_first = self.word(&[("any", false), ("first", true)])?;
        } else if service == Service::Trip && self.lit("destination=") {
            p.destination_last = self.word(&[("any", false), ("last", true)])?;
        } else {
            return Err(Stuck);
        }
        Ok(())
    }
}

/// A coordinate and where it met the road.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub input: (i32, i32),
    pub snap: Snap,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stuck(service: Service, s: &str) -> usize {
        parse(service, s).unwrap_err()
    }

    /// Positions as reported by osrm-routed 6.0 for the same mistakes.
    #[test]
    fn errors_are_where_osrm_says() {
        let ab = "-0.1278,51.5074;-0.0877,51.5079";
        assert_eq!(stuck(Service::Route, "-0.1278,51.5074;x"), 15);
        assert_eq!(stuck(Service::Route, &format!("{ab}?foo=1")), 32);
        assert_eq!(stuck(Service::Route, &format!("{ab}?steps=maybe")), 38);
        assert_eq!(stuck(Service::Route, &format!("{ab}?hints=abc;abc")), 38);
    }

    #[test]
    fn options() {
        let p = parse(
            Service::Route,
            "1.5,2;3,4.25.json?steps=true&annotations=nodes,speed&geometries=polyline6&radiuses=;unlimited&bearings=10,20;&alternatives=2",
        )
        .unwrap();
        assert_eq!(p.coordinates, [(2_000_000, 1_500_000), (4_250_000, 3_000_000)]);
        assert!(p.steps && p.geometries == Geometries::Polyline6 && p.alternatives == 2);
        assert_eq!(p.annotations, annotate::NODES | annotate::SPEED);
        assert_eq!(p.radiuses, [None, Some(f64::INFINITY)]);
        assert_eq!(p.bearings, [Some((10, 20)), None]);
        assert!(p.check(Service::Route).is_ok());
    }

    #[test]
    fn polyline() {
        let p = parse(Service::Table, "polyline(_p~iF~ps|U_ulLnnqC_mqNvxq`@)?sources=0").unwrap();
        assert_eq!(p.coordinates, [(38_500_000, -120_200_000), (40_700_000, -120_950_000), (43_252_000, -126_453_000)]);
        assert_eq!(p.sources, [0]);
    }
}

//! Traffic from road authorities (`osrm-routed --live 60 --live-from <URL>`).
//!
//! DATEX II version 3 is what Europe's road authorities publish. Of all it can
//! say, this takes
//!
//! - travel times between two places, where the road between them comes with
//!   them (`measurementSite`) or as a feed of its own (`PredefinedLocation`);
//! - roads closed to everyone, while they are closed: also those that close
//!   every night at ten.
//!
//! The lines are matched to the map's own roads once and remembered. A feed is
//! only read again when it has changed, and what it said holds until then:
//! closures as long as they were to last, travel times for an hour.

use dijeng::matching::Fix;
use dijeng::routing::RoutingService;
use dijeng::streets::{EARTH_M, SnapRules};
use quick_xml::events::{BytesStart, Event};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Read};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Longitude, latitude.
type Line = Vec<(f64, f64)>;

const TIMES_HOLD_S: i64 = 3600;
/// A feed with nothing but where the roads are is asked for this seldom.
const PLACES_HOLD: Duration = Duration::from_secs(3600);
/// Unpacked. The Netherlands' largest is 200 MB.
const LARGEST: u64 = 2 << 30;
/// Other maps draw the same road some metres away.
const ERROR_M: f64 = 8.0;
const RADIUS_M: f64 = 25.0;
/// Slower or faster than the map by more than this is a fault.
const FACTORS: std::ops::RangeInclusive<f32> = 0.5..=20.0;
/// Changes smaller than this are not worth working the map out again for.
const NEWS: f32 = 0.1;

/// From and to, in seconds since midnight, local time at `offset`.
#[derive(Debug, Default, Clone)]
struct Daily {
    from: Option<i64>,
    to: Option<i64>,
    offset: Option<i64>,
}

#[derive(Debug, Default, Clone)]
struct Period {
    except: bool,
    start: Option<i64>,
    end: Option<i64>,
    daily: Vec<Daily>,
    /// 0 = Monday. None means every day.
    days: Vec<i64>,
}

#[derive(Debug, Default, Clone)]
struct Closure {
    status: String,
    start: Option<i64>,
    end: Option<i64>,
    offset: i64,
    periods: Vec<Period>,
    kind: String,
    /// Only lorries, or the like.
    some_only: bool,
    one_way: bool,
    lines: Vec<Line>,
}

impl Period {
    fn covers(&self, now: i64, offset: i64) -> bool {
        if self.start.is_some_and(|s| now < s) || self.end.is_some_and(|e| now >= e) {
            return false;
        }
        let day_ok = |day: i64| self.days.is_empty() || self.days.contains(&(day + 3).rem_euclid(7));
        if self.daily.is_empty() {
            return day_ok((now + offset).div_euclid(86400));
        }
        self.daily.iter().any(|d| {
            let local = now + d.offset.unwrap_or(offset);
            let (day, t) = (local.div_euclid(86400), local.rem_euclid(86400));
            let (from, to) = (d.from.unwrap_or(0), d.to.unwrap_or(86400));
            if from < to {
                t >= from && t < to && day_ok(day)
            } else {
                // Over midnight; after it, the night belongs to the day before.
                t >= from && day_ok(day) || t < to && day_ok(day - 1)
            }
        })
    }
}

impl Closure {
    fn holds(&self, now: i64) -> bool {
        let within = self.start.is_none_or(|s| now >= s) && self.end.is_none_or(|e| now < e);
        let (except, only): (Vec<&Period>, Vec<&Period>) = self.periods.iter().partition(|p| p.except);
        self.kind == "roadClosed"
            && !self.some_only
            && !matches!(self.status.as_str(), "suspended" | "planned")
            && within
            && (only.is_empty() || only.iter().any(|p| p.covers(now, self.offset)))
            && !except.iter().any(|p| p.covers(now, self.offset))
    }
}

/// What a feed says.
#[derive(Debug, Default)]
struct News {
    published: Option<i64>,
    /// By the id of the measuring site or place.
    places: HashMap<String, Line>,
    times: HashMap<String, f32>,
    closures: Vec<Closure>,
}

/// Seconds since 1970 of `2026-12-28T19:32:00.5+01:00`, and the offset.
fn moment(text: &str) -> Option<(i64, i64)> {
    let (date, time) = text.trim().split_once('T')?;
    let mut d = date.splitn(3, '-').map(|v| v.parse::<i64>().ok());
    let (y, m, day) = (d.next()??, d.next()??, d.next()??);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) || !(0..=9999).contains(&y) {
        return None;
    }
    let (t, offset) = clock(time)?;
    // Days from civil, with years that begin in March.
    let (y, m) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    let (era, of_era) = (y.div_euclid(400), y.rem_euclid(400));
    let days = era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + (153 * m + 2) / 5 + day - 1 - 719_468;
    let offset = offset.unwrap_or(0);
    Some((days * 86400 + t - offset, offset))
}

/// Seconds since midnight of `19:00:00.000+02:00`, and the offset if given.
fn clock(text: &str) -> Option<(i64, Option<i64>)> {
    let text = text.trim();
    let hms = |t: &str| -> Option<i64> {
        let mut p = t.split(':');
        let (h, m) = (p.next()?.parse::<i64>().ok()?, p.next()?.parse::<i64>().ok()?);
        let s = p.next().map_or(Some(0.0), |s| s.parse::<f64>().ok())?;
        ((0..=24).contains(&h) && (0..60).contains(&m) && (0.0..61.0).contains(&s)).then_some(h * 3600 + m * 60 + s as i64)
    };
    if let Some(t) = text.strip_suffix('Z') {
        return Some((hms(t)?, Some(0)));
    }
    match text.rfind(['+', '-']) {
        Some(i) => {
            let offset = hms(&text[i + 1..])?;
            Some((hms(&text[..i])?, Some(if text[i..].starts_with('-') { -offset } else { offset })))
        }
        None => Some((hms(text)?, None)),
    }
}

/// Longitude and latitude of a place in UTM (WGS 84 or ETRS89, as good as the
/// same), north of the equator.
fn from_utm(zone: f64, east: f64, north: f64) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const F: f64 = 1.0 / 298.257_223_563;
    let e2 = F * (2.0 - F);
    let e1 = (1.0 - (1.0 - e2).sqrt()) / (1.0 + (1.0 - e2).sqrt());
    let mu = north / 0.9996 / (A * (1.0 - e2 / 4.0 - 3.0 * e2 * e2 / 64.0 - 5.0 * e2.powi(3) / 256.0));
    let p = mu
        + (1.5 * e1 - 27.0 / 32.0 * e1.powi(3)) * (2.0 * mu).sin()
        + (21.0 / 16.0 * e1 * e1 - 55.0 / 32.0 * e1.powi(4)) * (4.0 * mu).sin()
        + 151.0 / 96.0 * e1.powi(3) * (6.0 * mu).sin()
        + 1097.0 / 512.0 * e1.powi(4) * (8.0 * mu).sin();
    let (sin, cos, tan) = (p.sin(), p.cos(), p.tan());
    let ep = e2 / (1.0 - e2);
    let (c, t) = (ep * cos * cos, tan * tan);
    let n = A / (1.0 - e2 * sin * sin).sqrt();
    let r = A * (1.0 - e2) / (1.0 - e2 * sin * sin).powf(1.5);
    let d = (east - 500_000.0) / (n * 0.9996);
    let lat = p
        - n * tan / r
            * (d * d / 2.0 - (5.0 + 3.0 * t + 10.0 * c - 4.0 * c * c - 9.0 * ep) * d.powi(4) / 24.0
                + (61.0 + 90.0 * t + 298.0 * c + 45.0 * t * t - 252.0 * ep - 3.0 * c * c) * d.powi(6) / 720.0);
    let lon = (d - (1.0 + 2.0 * t + c) * d.powi(3) / 6.0
        + (5.0 - 2.0 * c + 28.0 * t - 3.0 * c * c + 8.0 * ep + 24.0 * t * t) * d.powi(5) / 120.0)
        / cos;
    (lon.to_degrees() + zone * 6.0 - 183.0, lat.to_degrees())
}

/// A `posList`: pairs in UTM if the reference system says so, else latitude
/// before longitude.
fn line(srs: &str, text: &str) -> Line {
    let code: String = srs.chars().rev().take_while(char::is_ascii_digit).collect::<Vec<_>>().into_iter().rev().collect();
    let utm = match (code.get(..3), code.get(3..).and_then(|z| z.parse::<f64>().ok())) {
        (Some("326" | "258"), Some(zone)) if (1.0..=60.0).contains(&zone) => Some(zone),
        _ => None,
    };
    let numbers: Vec<f64> = text.split_ascii_whitespace().filter_map(|v| v.parse().ok()).collect();
    let mut out: Line = Vec::with_capacity(numbers.len() / 2);
    for p in numbers.chunks_exact(2) {
        let (lon, lat) = utm.map_or((p[1], p[0]), |zone| from_utm(zone, p[0], p[1]));
        if lon.abs() <= 180.0 && lat.abs() <= 90.0 && out.last() != Some(&(lon, lat)) {
            out.push((lon, lat));
        }
    }
    out
}

fn attribute(e: &BytesStart, name: &str) -> Option<String> {
    let found = e.attributes().flatten().find(|a| a.key.local_name().as_ref() == name.as_bytes())?;
    Some(String::from_utf8_lossy(&found.value).into_owned())
}

fn parse(input: impl BufRead) -> Result<News, String> {
    let mut xml = quick_xml::Reader::from_reader(input);
    let (mut news, mut buf) = (News::default(), Vec::new());
    let (mut names, mut text): (Vec<String>, String) = Default::default();
    let mut place: Option<(String, Line)> = None;
    let (mut about, mut inputs, mut srs) = (None::<String>, true, String::new());
    let mut record: Option<Closure> = None;
    loop {
        buf.clear();
        let event = xml.read_event_into(&mut buf).map_err(|e| format!("not DATEX II: {e}"))?;
        let empty = matches!(event, Event::Empty(_));
        let end = match event {
            Event::Eof if names.is_empty() => return Ok(news),
            Event::Eof => return Err("not DATEX II: it ends in the middle".into()),
            Event::Text(t) => {
                text.push_str(&String::from_utf8_lossy(&t));
                false
            }
            Event::Start(e) | Event::Empty(e) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).into_owned();
                text.clear();
                match name.as_str() {
                    "measurementSite" => place = attribute(&e, "id").map(|id| (id, Vec::new())),
                    // Both the place itself and what refers to it are called this.
                    "predefinedLocationReference" if attribute(&e, "targetClass").is_none() => {
                        place = attribute(&e, "id").map(|id| (id, Vec::new()))
                    }
                    "predefinedLocationReference" | "measurementSiteReference" => about = attribute(&e, "id"),
                    "travelTime" => inputs = attribute(&e, "numberOfInputValuesUsed").is_none_or(|n| n != "0"),
                    "gmlLineString" => srs = attribute(&e, "srsName").unwrap_or_default(),
                    "situationRecord" => record = Some(Closure::default()),
                    _ => {}
                }
                if let Some(r) = &mut record {
                    match name.as_str() {
                        "forVehiclesWithCharacteristicsOf" => r.some_only = true,
                        "validPeriod" | "exceptionPeriod" => {
                            r.periods.push(Period { except: name == "exceptionPeriod", ..Default::default() })
                        }
                        "recurringTimePeriodOfDay" => {
                            if let Some(p) = r.periods.last_mut() {
                                p.daily.push(Daily::default());
                            }
                        }
                        _ => {}
                    }
                }
                names.push(name);
                empty
            }
            Event::End(_) => true,
            _ => false,
        };
        if !end {
            continue;
        }
        let name = names.pop().unwrap_or_default();
        let parent = names.last().map_or("", String::as_str);
        let value = text.trim();
        match name.as_str() {
            "publicationTime" => news.published = moment(value).map(|m| m.0),
            "posList" => {
                let l = line(&srs, value);
                if let Some(r) = &mut record {
                    r.lines.push(l);
                } else if let Some((_, p)) = &mut place {
                    // An itinerary comes in pieces.
                    p.extend(l);
                }
            }
            "measurementSite" => news.places.extend(place.take()),
            "predefinedLocationReference" if place.is_some() => news.places.extend(place.take()),
            "duration" if parent == "travelTime" && inputs => {
                if let (Some(id), Ok(secs)) = (&about, value.parse::<f32>())
                    && secs > 0.0
                {
                    news.times.insert(id.clone(), secs);
                }
            }
            "situationRecord" => news.closures.extend(record.take().filter(|r| r.kind == "roadClosed" && !r.some_only)),
            _ => {}
        }
        if let Some(r) = &mut record {
            match name.as_str() {
                "validityStatus" => r.status = value.to_owned(),
                "roadOrCarriagewayOrLaneManagementType" => r.kind = value.to_owned(),
                "alertCAffectedDirection" => r.one_way = value != "both",
                "overallStartTime" => {
                    let m = moment(value);
                    (r.start, r.offset) = (m.map(|m| m.0), m.map_or(0, |m| m.1));
                }
                "overallEndTime" => r.end = moment(value).map(|m| m.0),
                "startTimeOfPeriod" | "endTimeOfPeriod" => {
                    if let (Some(d), Some((t, offset))) = (r.periods.last_mut().and_then(|p| p.daily.last_mut()), clock(value)) {
                        d.offset = offset;
                        *(if name == "startTimeOfPeriod" { &mut d.from } else { &mut d.to }) = Some(t);
                    }
                }
                "startOfPeriod" | "endOfPeriod" => {
                    if let Some(p) = r.periods.last_mut() {
                        *(if name == "startOfPeriod" { &mut p.start } else { &mut p.end }) = moment(value).map(|m| m.0);
                    }
                }
                "applicableDay" => {
                    let days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
                    let day = days.iter().position(|d| value.eq_ignore_ascii_case(d));
                    if let (Some(p), Some(day)) = (r.periods.last_mut(), day) {
                        p.days.push(day as i64);
                    }
                }
                _ => {}
            }
        }
        text.clear();
    }
}

fn metres((x, y): (f64, f64), (u, v): (f64, f64)) -> f64 {
    let east = (u - x).to_radians() * ((y + v) / 2.0).to_radians().cos();
    EARTH_M * east.hypot((v - y).to_radians())
}

/// The map's roads along a line: OSM ids of the nodes at each end, the speed
/// there without traffic (km/h) and whether one can go back.
struct Road {
    parts: Vec<((i64, i64), f32, bool)>,
    driving: f32,
    /// At signals and the like.
    waiting: f32,
}

/// `Err(true)`: the map has no road near it at all.
fn find_road(svc: &RoutingService, line: &Line, max_speed: f64) -> Result<Road, bool> {
    let gaps: Vec<f64> = line.windows(2).map(|w| metres(w[0], w[1])).collect();
    let length: f64 = gaps.iter().sum();
    if length < 20.0 {
        return Err(false);
    }
    // Evenly spread, as corners alone may lie far apart.
    let n = ((length / 40.0).ceil() as usize).clamp(2, 400);
    let (mut trace, mut i, mut before) = (Vec::with_capacity(n + 1), 0, 0.0);
    let rules = SnapRules { radius: RADIUS_M, ..Default::default() };
    for k in 0..=n {
        let at = length * k as f64 / n as f64;
        while i + 1 < gaps.len() && before + gaps[i] < at {
            before += gaps[i];
            i += 1;
        }
        let part = if gaps[i] > 0.0 { ((at - before) / gaps[i]).clamp(0.0, 1.0) } else { 0.0 };
        let ((x, y), (u, v)) = (line[i], line[i + 1]);
        trace.push(Fix { lat: y + (v - y) * part, lon: x + (u - x) * part, rules, error: ERROR_M, time: None });
    }
    let found = svc.match_trace(&trace, true, max_speed)?;
    // In one piece and as long as it should be, or it is some other road.
    let [m] = &found[..] else { return Err(false) };
    let (st, mut road, mut metres) = (&svc.streets, Road { parts: Vec::new(), driving: 0.0, waiting: 0.0 }, 0.0f64);
    let mut covered: Vec<((u32, bool), f32)> = Vec::new();
    for leg in svc.legs(&m.places, true).ok_or(false)? {
        for p in svc.pieces(&leg) {
            road.driving += p.secs;
            road.waiting += p.wait;
            metres += p.metres as f64;
            match covered.last_mut() {
                Some((at, sum)) if *at == (p.seg, p.forward) => *sum += p.metres,
                _ => covered.push(((p.seg, p.forward), p.metres)),
            }
        }
    }
    if (metres / length - 1.0).abs() > 0.1 && (metres - length).abs() > 30.0 {
        return Err(false);
    }
    let id = |v: u32| st.osm_id[st.base[v as usize] as usize];
    for ((seg, forward), sum) in covered {
        let (all, secs) = (st.metres[seg as usize], st.travel(seg, forward));
        // Of a road that is only touched, nothing is known.
        if sum < 0.5 * all || !secs.is_finite() || secs <= 0.0 {
            continue;
        }
        let (a, b) = st.ends[seg as usize];
        let ends = if forward { (id(a), id(b)) } else { (id(b), id(a)) };
        road.parts.push((ends, all / secs * 3.6, st.travel(seg, !forward).is_finite()));
    }
    if road.parts.is_empty() { Err(false) } else { Ok(road) }
}

enum Found {
    Road(Road),
    /// On the map, but it isn't clear which road it is.
    Unclear,
    Elsewhere,
}

struct Feed {
    from: String,
    etag: Option<String>,
    modified: Option<String>,
    read: Option<Instant>,
    news: News,
}

/// How things stand, for `/live/v1/status`.
#[derive(Default, Clone, Copy)]
pub struct Summary {
    pub times: usize,
    pub closures: usize,
    pub not_found: usize,
    pub failing: usize,
    /// Stretches of road that got a speed.
    pub edges: usize,
}

pub struct Feeds {
    feeds: Vec<Feed>,
    /// Host, user, password.
    logins: Vec<[String; 3]>,
    roads: HashMap<u64, Found>,
    speeds: HashMap<(i64, i64), f32>,
    pub summary: Summary,
}

fn fingerprint(line: &Line) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    line.iter().for_each(|p| (p.0.to_bits(), p.1.to_bits()).hash(&mut h));
    h.finish()
}

/// `https://host:port/…` → scheme and host without the port.
fn host(url: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let host = rest.split(['/', '?', '#']).next()?;
    Some((scheme, host.rsplit_once(':').map_or(host, |h| h.0)))
}

impl Feeds {
    /// `from`: URLs or files. `login`: a file with `host user password` on
    /// every line, for those that need it.
    pub fn new(from: Vec<String>, login: Option<&str>) -> Result<Feeds, String> {
        let mut logins = Vec::new();
        if let Some(file) = login {
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            for (i, l) in text.lines().enumerate().filter(|l| !l.1.trim().is_empty() && !l.1.starts_with('#')) {
                let words: Vec<String> = l.split_whitespace().map(str::to_owned).collect();
                logins.push(<[String; 3]>::try_from(words).map_err(|_| format!("{file}, line {}: expected host user password", i + 1))?);
            }
        }
        for url in from.iter().filter(|f| f.contains("://")) {
            let (scheme, name) = host(url).filter(|h| matches!(h.0, "http" | "https")).ok_or_else(|| format!("bad address '{url}'"))?;
            if scheme == "http" && logins.iter().any(|l| l[0] == name) && !matches!(name, "localhost" | "127.0.0.1") {
                return Err(format!("{name}: a password is only sent over https"));
            }
        }
        let feed = |from| Feed { from, etag: None, modified: None, read: None, news: News::default() };
        Ok(Feeds {
            feeds: from.into_iter().map(feed).collect(),
            logins,
            roads: HashMap::new(),
            speeds: HashMap::new(),
            summary: Summary::default(),
        })
    }

    /// Reads a feed if it has changed.
    fn read(feed: &mut Feed, logins: &[[String; 3]]) -> Result<(), String> {
        let places_only = !feed.news.places.is_empty() && feed.news.times.is_empty() && feed.news.closures.is_empty();
        if places_only && feed.read.is_some_and(|t| t.elapsed() < PLACES_HOLD) {
            return Ok(());
        }
        let raw: Box<dyn Read> = if let Some((_, name)) = host(&feed.from) {
            let mut ask = ureq::get(&feed.from).timeout(Duration::from_secs(120));
            if let Some([_, user, password]) = logins.iter().find(|l| l[0] == name) {
                ask = ask.set("Authorization", &format!("Basic {}", base64(format!("{user}:{password}").as_bytes())));
            }
            for (header, known) in [("If-None-Match", &feed.etag), ("If-Modified-Since", &feed.modified)] {
                if let Some(v) = known {
                    ask = ask.set(header, v);
                }
            }
            let answer = ask.call().map_err(|e| match e {
                ureq::Error::Status(code, _) => format!("answered {code}"),
                ureq::Error::Transport(t) => t.kind().to_string(),
            })?;
            if answer.status() == 304 {
                return Ok(());
            }
            feed.etag = answer.header("ETag").map(str::to_owned);
            feed.modified = answer.header("Last-Modified").map(str::to_owned);
            answer.into_reader()
        } else {
            let meta = std::fs::metadata(&feed.from).map_err(|e| e.to_string())?;
            let state = Some(format!("{:?} {}", meta.modified().ok(), meta.len()));
            if feed.modified == state {
                return Ok(());
            }
            feed.modified = state;
            Box::new(std::fs::File::open(&feed.from).map_err(|e| e.to_string())?)
        };
        let mut raw = BufReader::with_capacity(1 << 16, raw);
        let packed = raw.fill_buf().map_err(|e| e.to_string())?.starts_with(&[0x1f, 0x8b]);
        let plain: Box<dyn Read> = if packed { Box::new(flate2::bufread::MultiGzDecoder::new(raw)) } else { Box::new(raw) };
        match parse(BufReader::with_capacity(1 << 16, plain.take(LARGEST))) {
            Ok(news) => {
                (feed.news, feed.read) = (news, Some(Instant::now()));
                Ok(())
            }
            Err(e) => {
                // Not to be taken for read.
                (feed.etag, feed.modified) = (None, None);
                Err(e)
            }
        }
    }

    /// Asks every feed. Returns whether the speeds are other than last time.
    pub fn update(&mut self, map: &str, max_speed: f64) -> Result<bool, String> {
        let logins = &self.logins;
        let failed: Vec<(String, String)> = self
            .feeds
            .par_iter_mut()
            .filter_map(|f| Self::read(f, logins).err().map(|e| (host(&f.from).map_or(&f.from[..], |h| h.1).to_owned(), e)))
            .collect();
        for (who, why) in &failed {
            eprintln!("[error] {who}: {why}; keeping what it said before");
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
        let places: HashMap<&str, &Line> =
            self.feeds.iter().flat_map(|f| f.news.places.iter().map(|(id, l)| (id.as_str(), l))).collect();
        let mut times: Vec<(&Line, f32)> = Vec::new();
        let mut closed: Vec<(&Line, bool)> = Vec::new();
        for f in &self.feeds {
            if f.news.published.is_none_or(|p| now - p < TIMES_HOLD_S) {
                times.extend(f.news.times.iter().filter_map(|(id, &secs)| Some((*places.get(id.as_str())?, secs))));
            }
            for c in f.news.closures.iter().filter(|c| c.holds(now)) {
                closed.extend(c.lines.iter().map(|l| (l, c.one_way)));
            }
        }
        // Of a road closed both ways, the line may be drawn against the traffic.
        let either: HashSet<u64> = closed.iter().filter(|c| !c.1).map(|c| fingerprint(c.0)).collect();
        let wanted: HashMap<u64, &Line> =
            times.iter().map(|t| t.0).chain(closed.iter().map(|c| c.0)).map(|l| (fingerprint(l), l)).collect();
        self.roads.retain(|k, _| wanted.contains_key(k));
        let new: Vec<(u64, &Line)> = wanted.into_iter().filter(|(k, _)| !self.roads.contains_key(k)).collect();
        if !new.is_empty() {
            // The map as built: in the one in use, closed roads can't be found.
            let svc = RoutingService::open_map(map).map_err(|e| format!("{map}: {e}"))?;
            // 1e-6 degrees: south, west, north, east.
            let edge = svc.streets.pos.iter().fold([i32::MAX, i32::MAX, i32::MIN, i32::MIN], |e, p| {
                [e[0].min(p.0), e[1].min(p.1), e[2].max(p.0), e[3].max(p.1)]
            });
            let within = |&(lon, lat): &(f64, f64)| {
                let (lat, lon) = ((lat * 1e6) as i32, (lon * 1e6) as i32);
                lat >= edge[0] && lon >= edge[1] && lat <= edge[2] && lon <= edge[3]
            };
            let find = |k: u64, l: &Line| match l.iter().all(within) {
                false => Found::Elsewhere,
                true => match find_road(&svc, l, max_speed).or_else(|e| match either.contains(&k) {
                    true => find_road(&svc, &l.iter().rev().copied().collect(), max_speed),
                    false => Err(e),
                }) {
                    Ok(road) => Found::Road(road),
                    Err(true) => Found::Elsewhere,
                    Err(false) => Found::Unclear,
                },
            };
            let found: Vec<_> = new.into_par_iter().map(|(k, l)| (k, find(k, l))).collect();
            self.roads.extend(found);
        }
        let mut speeds = HashMap::new();
        let mut summary = Summary { failing: failed.len(), ..Default::default() };
        // What is known of a short stretch goes before what is known of a long.
        let mut known: Vec<(&Road, f32)> = Vec::new();
        for (l, secs) in times {
            match &self.roads[&fingerprint(l)] {
                Found::Road(road) => known.push((road, secs)),
                Found::Unclear => summary.not_found += 1,
                Found::Elsewhere => {}
            }
        }
        known.sort_by(|a, b| b.0.driving.total_cmp(&a.0.driving));
        summary.times = known.len();
        for (road, secs) in known {
            // Waiting at signals is part of what was measured, and stays.
            let slower = ((secs - road.waiting) / road.driving).clamp(*FACTORS.start(), *FACTORS.end());
            for &(ends, kmh, _) in &road.parts {
                speeds.insert(ends, kmh / slower);
            }
        }
        // Small changes are not news.
        for (ends, kmh) in &mut speeds {
            if let Some(&old) = self.speeds.get(ends).filter(|&&old| (*kmh / old - 1.0).abs() < NEWS) {
                *kmh = old;
            }
        }
        let mut seen = HashSet::new();
        for (l, one_way) in closed {
            let key = fingerprint(l);
            let road = match &self.roads[&key] {
                Found::Road(road) => road,
                other => {
                    summary.not_found += matches!(other, Found::Unclear) as usize;
                    continue;
                }
            };
            summary.closures += seen.insert(key) as usize;
            for &((a, b), _, back) in &road.parts {
                speeds.insert((a, b), 0.0);
                if back && !one_way {
                    speeds.insert((b, a), 0.0);
                }
            }
        }
        summary.edges = speeds.len();
        self.summary = summary;
        let changed = speeds != self.speeds;
        self.speeds = speeds;
        Ok(changed)
    }

    pub fn speeds(&self) -> &HashMap<(i64, i64), f32> {
        &self.speeds
    }
}

fn base64(bytes: &[u8]) -> String {
    const SIGNS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { SIGNS[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t: &str) -> i64 {
        moment(t).unwrap().0
    }

    #[test]
    fn moments() {
        assert_eq!(at("1970-01-01T00:00:00Z"), 0);
        assert_eq!(at("2026-12-28T19:32:00.000901699Z"), 1_798_486_320);
        assert_eq!(at("2025-09-09T10:46:12.533+02:00"), at("2025-09-09T08:46:12Z"));
        assert_eq!(at("2024-02-29T23:59:59-01:30"), at("2024-03-01T01:29:59Z"));
        assert!(moment("yesterday").is_none() && moment("2026-13-01T00:00:00Z").is_none());
    }

    #[test]
    fn utm_as_the_mapping_authority_has_it() {
        // On the central meridian of zone 33, and Bergen far to the west of it.
        let (lon, lat) = from_utm(33.0, 500_000.0, 0.0);
        assert!((lon - 15.0).abs() < 1e-9 && lat.abs() < 1e-9);
        let (lon, lat) = line("http://www.opengis.net/gml/srs/epsg.xml#32633", "-30621 6742669")[0];
        assert!((5.0..5.7).contains(&lon) && (60.3..60.8).contains(&lat), "{lon} {lat}");
        assert_eq!(line("WGS 84", "52.1 4.8 52.2 4.9"), [(4.8, 52.1), (4.9, 52.2)]);
    }

    fn feed(records: &str) -> News {
        parse(format!(r#"<m:c xmlns:m="a" xmlns:s="b"><m:payload>{records}</m:payload></m:c>"#).as_bytes()).unwrap()
    }

    fn closure(validity: &str, more: &str) -> News {
        feed(&format!(
            r#"<s:situationRecord id="1"><s:validity><validityStatus>definedByValidityTimeSpec</validityStatus>
            <validityTimeSpecification>{validity}</validityTimeSpecification></s:validity>
            <l:gmlLineString srsName="WGS 84"><l:posList>52.1 4.8 52.2 4.9</l:posList></l:gmlLineString>{more}
            <s:roadOrCarriagewayOrLaneManagementType>roadClosed</s:roadOrCarriagewayOrLaneManagementType></s:situationRecord>"#
        ))
    }

    #[test]
    fn closed_only_while_it_says_so() {
        let n = closure(
            "<overallStartTime>2025-09-11T07:00:00+02:00</overallStartTime><overallEndTime>2025-09-15T19:00:00+02:00</overallEndTime>",
            "",
        );
        let c = &n.closures[0];
        assert!(!c.holds(at("2025-09-11T04:59:59Z")) && c.holds(at("2025-09-11T05:00:00Z")));
        assert!(c.holds(at("2025-09-15T16:59:59Z")) && !c.holds(at("2025-09-15T17:00:00Z")));
        assert!(!c.one_way && c.lines == [[(4.8, 52.1), (4.9, 52.2)]]);
    }

    #[test]
    fn closed_at_night_on_weekdays() {
        let n = closure(
            "<overallStartTime>2025-09-01T00:00:00+02:00</overallStartTime><validPeriod>
             <recurringTimePeriodOfDay><startTimeOfPeriod>22:00:00.0000000+02:00</startTimeOfPeriod>
             <endTimeOfPeriod>06:00:00.0000000+02:00</endTimeOfPeriod></recurringTimePeriodOfDay>
             <recurringDayWeekMonthPeriod><applicableDay>monday</applicableDay><applicableDay>friday</applicableDay>
             </recurringDayWeekMonthPeriod></validPeriod>",
            "",
        );
        let holds = |t| n.closures[0].holds(at(t));
        // The 8th was a Monday.
        assert!(!holds("2025-09-08T03:00:00+02:00"), "that is Sunday's night");
        assert!(!holds("2025-09-08T12:00:00+02:00"));
        assert!(holds("2025-09-08T22:00:00+02:00") && holds("2025-09-09T05:59:59+02:00"));
        assert!(!holds("2025-09-09T06:00:00+02:00") && !holds("2025-09-09T23:00:00+02:00"));
        assert!(holds("2025-09-13T01:00:00+02:00"), "Friday's night");
    }

    #[test]
    fn not_closed_to_everyone() {
        let lorries = "<s:forVehiclesWithCharacteristicsOf><c:vehicleType>lorry</c:vehicleType></s:forVehiclesWithCharacteristicsOf>";
        assert!(closure("", lorries).closures.is_empty());
        assert!(closure("", "<l:alertCAffectedDirection>aligned</l:alertCAffectedDirection>").closures[0].one_way);
    }

    #[test]
    fn times_and_the_places_they_are_for() {
        let n = feed(
            r#"<publicationTime>2026-12-28T19:31:00Z</publicationTime>
            <r:measurementSite id="A" version="1"><l:gmlLineString><l:posList>52.1 4.8 52.2 4.9</l:posList></l:gmlLineString></r:measurementSite>
            <l:predefinedLocationReference id="B" version="1"><l:gmlLineString srsName="25833"><l:posList>500000 6700000
              500100 6700000</l:posList></l:gmlLineString></l:predefinedLocationReference>
            <r:measurementSiteReference targetClass="x" id="A"/><r:travelTime><r:duration>27.5</r:duration></r:travelTime>
            <r:normallyExpectedTravelTime><r:duration>34</r:duration></r:normallyExpectedTravelTime>
            <l:predefinedLocationReference targetClass="x" id="B"/><r:travelTime><r:duration>142.0</r:duration></r:travelTime>
            <r:measurementSiteReference id="C"/><r:travelTime><r:duration>-1</r:duration></r:travelTime>
            <r:measurementSiteReference id="D"/><r:travelTime numberOfInputValuesUsed="0"><r:duration>9</r:duration></r:travelTime>"#,
        );
        assert_eq!(n.times, HashMap::from([("A".to_owned(), 27.5), ("B".to_owned(), 142.0)]));
        assert_eq!(n.places.len(), 2);
        assert!((n.places["B"][0].0 - 15.0).abs() < 1e-9 && n.places["B"].len() == 2);
        assert!(parse(&b"<a><b></b>"[..]).is_err(), "cut off");
    }

    #[test]
    fn passwords() {
        assert_eq!(base64(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(base64(b"a:bc"), "YTpiYw==");
        assert_eq!(host("https://a.no:81/x?y"), Some(("https", "a.no")));
    }
}

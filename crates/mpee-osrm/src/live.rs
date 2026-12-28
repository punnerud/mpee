//! Travel times learned from vehicles under way (`osrm-routed --live`).
//!
//! - `/live/v1/report/driving/{lon},{lat},{seconds};…` tells where a vehicle
//!   was and when. The trace is matched to roads, and what it took compared to
//!   what the map expects.
//! - A file of measured speeds (`--live-speeds`), read again when it changes,
//!   takes what someone else knows: a road authority, a traffic service.
//! - What road authorities publish (`--live-from`): [`crate::datex`].
//! - `/live/v1/status/driving` tells what is known.
//!
//! Every so often a new hierarchy is made with what has been learned, beside
//! the map as built, and taken into use. Reports are forgotten again: half of
//! a delay is gone in ten minutes.

use crate::datex::{Feeds, Summary};
use crate::json::Json;
use crate::{Engine, Error};
use dijeng::build;
use dijeng::matching::{Fix, GPS_ERROR_M, REACH};
use dijeng::streets::{CLASSES, SnapRules, Streets, excluding_path};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const HALF_LIFE_S: f64 = 600.0;
/// Slower or faster than this is likelier a stop, or a wrong match.
const FACTORS: std::ops::RangeInclusive<f32> = 0.2..=8.0;

/// A stretch of road in one direction: segment, and whether from `a` to `b`.
type Stretch = (u32, bool);

pub struct Live {
    map: String,
    /// Measured speeds from elsewhere, and what the file was like when read.
    file: Option<String>,
    read: Mutex<Option<(SystemTime, u64)>>,
    feeds: Option<Mutex<Feeds>>,
    /// What the feeds came to, readable while they are being asked.
    told: Mutex<Summary>,
    /// How many times slower than the map says, and when that was seen.
    delays: Mutex<HashMap<Stretch, (f32, Instant)>>,
    /// The same as built into the hierarchy in use.
    applied: Mutex<HashMap<Stretch, f32>>,
    changed: AtomicBool,
    rebuilding: AtomicBool,
    rebuilt: AtomicU64,
    turn: AtomicBool,
}

fn faded((factor, seen): (f32, Instant)) -> f32 {
    let left = 0.5f64.powf(seen.elapsed().as_secs_f64() / HALF_LIFE_S);
    1.0 + (factor - 1.0) * left as f32
}

impl Live {
    pub fn new(map: &str, file: Option<&str>) -> Live {
        Live::with_feeds(map, file, Vec::new(), None).expect("no feeds, nothing to go wrong")
    }

    /// `from`: addresses or files with DATEX II; `login`: a file with passwords
    /// for them.
    pub fn with_feeds(map: &str, file: Option<&str>, from: Vec<String>, login: Option<&str>) -> Result<Live, String> {
        let feeds = if from.is_empty() { None } else { Some(Mutex::new(Feeds::new(from, login)?)) };
        Ok(Live {
            map: map.to_owned(),
            file: file.map(str::to_owned),
            read: Default::default(),
            feeds,
            told: Default::default(),
            delays: Default::default(),
            applied: Default::default(),
            changed: AtomicBool::new(false),
            rebuilding: AtomicBool::new(false),
            rebuilt: AtomicU64::new(0),
            turn: AtomicBool::new(false),
        })
    }

    /// `lon,lat,seconds;…`: learns from it, and says how much.
    fn report(&self, engine: &Engine, trace: &str) -> Result<String, Error> {
        let bad = || Error::new("InvalidQuery", "Expected longitude,latitude,seconds;… in order of time");
        let mut fixes: Vec<(f64, f64, f64)> = Vec::new();
        for fix in trace.split(';') {
            let v: Vec<f64> = fix.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().map_err(|_| bad())?;
            let &[lon, lat, t] = &v[..] else { return Err(bad()) };
            if !(lat.abs() <= 90.0 && lon.abs() <= 180.0 && t >= 0.0) || fixes.last().is_some_and(|l| !(t > l.2)) {
                return Err(bad());
            }
            // The matcher counts in whole seconds.
            if fixes.last().is_none_or(|l| t - l.2 >= 1.0) {
                fixes.push((lon, lat, t));
            }
        }
        if fixes.len() < 2 {
            return Err(bad());
        }
        if engine.limits.matching > 0 && fixes.len() as i64 > engine.limits.matching {
            return Err(Error::new("TooBig", "Too many trace coordinates"));
        }
        let start = fixes[0].2;
        let rules = SnapRules { radius: GPS_ERROR_M * REACH, ..Default::default() };
        let trace: Vec<Fix> = fixes
            .iter()
            .map(|f| Fix { lat: f.1, lon: f.0, rules, error: GPS_ERROR_M, time: Some((f.2 - start) as u32) })
            .collect();
        let none = |_| Error::new("NoMatch", "Could not match the trace.");
        let found = engine.svc.match_trace(&trace, true, engine.mode.max_speed()).map_err(none)?;
        let (mut stretches, mut updated) = (0, 0);
        let applied = self.applied.lock().unwrap();
        let mut delays = self.delays.lock().unwrap();
        for m in &found {
            let Some(legs) = engine.svc.legs(&m.places, false) else { continue };
            for (leg, at) in legs.iter().zip(m.fixes.windows(2)) {
                let took = (fixes[at[1]].2 - fixes[at[0]].2) as f32;
                // Too short to tell anything from.
                if leg.secs < 0.5 || took < 0.5 {
                    continue;
                }
                stretches += 1;
                for p in engine.svc.pieces(leg) {
                    let key = (p.seg, p.forward);
                    let now = took / leg.secs * applied.get(&key).copied().unwrap_or(1.0);
                    let now = now.clamp(*FACTORS.start(), *FACTORS.end());
                    let known = delays.get(&key).map_or(1.0, |&d| faded(d));
                    delays.insert(key, ((known + now) / 2.0, Instant::now()));
                    updated += 1;
                }
            }
        }
        drop(delays);
        if updated > 0 {
            self.changed.store(true, SeqCst);
        }
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("stretches").int(stretches).key("edges_updated").int(updated);
        j.key("confidence").num(found.iter().map(|m| m.confidence).fold(0.0, f64::max)).close('}');
        Ok(j.text())
    }

    fn status(&self) -> String {
        let applied = self.applied.lock().unwrap().len();
        let delays = self.delays.lock().unwrap();
        let most = delays.values().map(|&d| faded(d)).fold(1.0, f32::max);
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("edges_with_delay").int(delays.len() as i64);
        j.key("max_factor").num((most as f64 * 100.0).round() / 100.0).key("applied_edges").int(applied as i64);
        j.key("dirty").bool(self.changed.load(SeqCst)).key("rebuilding").bool(self.rebuilding.load(SeqCst));
        j.key("last_rebuild_epoch_ms").int(self.rebuilt.load(SeqCst) as i64);
        if self.feeds.is_some() {
            let s = *self.told.lock().unwrap();
            j.key("feeds").open('{').key("travel_times").int(s.times as i64).key("closures").int(s.closures as i64);
            j.key("roads_not_found").int(s.not_found as i64).key("failing").int(s.failing as i64);
            j.key("edges").int(s.edges as i64).close('}');
        }
        j.close('}');
        j.text()
    }

    pub(crate) fn answer(&self, engine: &Engine, what: &str, rest: &str) -> Result<String, Error> {
        match what {
            "status" => Ok(self.status()),
            "report" => self.report(engine, rest.split_once('/').map_or("", |r| r.1).split('?').next().unwrap_or("")),
            _ => Err(Error::new("InvalidService", format!("Service live/{what} not found!"))),
        }
    }

    /// The map with what is known now, if that differs from what is in use.
    /// Takes as long as `osrm-contract`.
    pub fn rebuild(&self, engine: &Engine) -> Result<Option<Engine>, String> {
        let file = self.file.as_ref().and_then(|f| std::fs::metadata(f).ok()).and_then(|m| Some((m.modified().ok()?, m.len())));
        if file != *self.read.lock().unwrap() {
            self.changed.store(true, SeqCst);
        }
        if let Some(feeds) = &self.feeds {
            let mut feeds = feeds.lock().unwrap();
            if feeds.update(&self.map, engine.mode.max_speed())? {
                self.changed.store(true, SeqCst);
            }
            *self.told.lock().unwrap() = feeds.summary;
        }
        // Also when delays have only faded.
        if !self.changed.swap(false, SeqCst) && self.applied.lock().unwrap().is_empty() {
            return Ok(None);
        }
        self.rebuilding.store(true, SeqCst);
        let done = self.rebuild_with(engine);
        self.rebuilding.store(false, SeqCst);
        match done {
            Ok(_) => *self.read.lock().unwrap() = file,
            Err(_) => self.changed.store(true, SeqCst),
        }
        done.map(Some)
    }

    fn rebuild_with(&self, engine: &Engine) -> Result<Engine, String> {
        let known: HashMap<Stretch, f32> = {
            let mut delays = self.delays.lock().unwrap();
            delays.retain(|_, d| (faded(*d) - 1.0).abs() > 0.01);
            delays.iter().map(|(&k, &d)| (k, faded(d))).collect()
        };
        // Two names in turn: the other one is in use.
        let turn = self.turn.fetch_xor(true, SeqCst) as u8;
        let live = format!("{}.live{turn}", self.map);
        let mut speeds = HashMap::new();
        if let Some(feeds) = &self.feeds {
            speeds.extend(feeds.lock().unwrap().speeds());
        }
        // No file, no news from there. It goes before the feeds.
        if let Some(file) = self.file.as_ref().filter(|f| Path::new(f).is_file()) {
            crate::tools::read_speeds(file, &mut speeds)?;
        }
        // The map as built. What vehicles report comes on top.
        let nodes = engine.svc.streets.base.len();
        let file = format!("{}.streets", self.map);
        let st = &Streets::load_mmap(file.as_ref(), nodes).map_err(|e| format!("{file}: {e}"))?;
        let id = |v: u32| st.osm_id[st.base[v as usize] as usize];
        let learned: Vec<((i64, i64), f32)> = known
            .iter()
            .filter_map(|(&(s, forward), &factor)| {
                let (a, b) = st.ends[s as usize];
                let (u, v) = if forward { (a, b) } else { (b, a) };
                let key = (id(u), id(v));
                let expected = || st.metres[s as usize] / st.travel(s, forward) * 3.6;
                let kmh = speeds.get(&key).copied().unwrap_or_else(expected) / factor;
                (kmh.is_finite() && kmh > 0.0).then_some((key, kmh))
            })
            .collect();
        speeds.extend(learned);
        build::copy_map(&self.map, &live)?;
        build::set_speeds(&live, &speeds)?;
        build::contract(&live, 0)?;
        for set in 1..1u16 << CLASSES.len() {
            let flags = (0..CLASSES.len()).filter(|i| set >> i & 1 == 1).map(|i| CLASSES[i].1).sum();
            if Path::new(&excluding_path(&self.map, flags)).is_file() {
                build::contract(&live, flags)?;
            }
        }
        let new = Engine::open(&live, engine.limits.clone()).map_err(|e| e.to_string())?;
        *self.applied.lock().unwrap() = known;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        self.rebuilt.store(now, SeqCst);
        Ok(new)
    }
}

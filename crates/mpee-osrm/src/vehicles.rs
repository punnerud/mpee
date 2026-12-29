//! Vehicles described in the request (`osrm-routed --vehicles map.osm.pbf`).
//!
//! - `vehicle=height:4,weight:18,hgv:true` on any service, with whatever a
//!   `.profile` file may say, `:` for `=` and `,` for a new line;
//! - `vehicle=lorry` for one named with `--vehicle lorry=lorry.profile`, and
//!   `vehicle=lorry,height:4.2` for one that differs from it;
//! - the same in the `profile` of a vehicle in `/optimize`, so that a plan may
//!   have lorries and vans.
//!
//! The first time a kind of vehicle is asked for, its map is made from the OSM
//! file, exactly as `osrm-extract -p` and `osrm-contract` would. From then on
//! its requests, tables too, are answered as fast as any other. The files are
//! kept beside the map and used again after a restart.

use crate::{Engine, Error, Limits};
use dijeng::build;
use dijeng::osm_profile::{CustomProfile, Profile};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Not for requests: they concern the server, not the vehicle.
const KEPT_BACK: [&str; 3] = ["name", "addresses", "longest_detour"];

type Slot = Arc<Mutex<Option<Arc<Engine>>>>;

pub struct Vehicles {
    osm: PathBuf,
    map: String,
    /// Which file it is, for telling its maps from those of another one.
    stamp: String,
    base: Profile,
    named: HashMap<String, String>,
    limits: Limits,
    /// How many maps to keep.
    at_most: usize,
    made: Mutex<HashMap<(String, u16), Slot>>,
}

fn wrong(message: impl Into<String>) -> Error {
    Error::new("InvalidValue", message)
}

impl Vehicles {
    /// `map`: the one served; `osm`: the file it was made from; `named`:
    /// `name=file.profile`, or `name=height:4,hgv:true`.
    pub fn new(map: &str, osm: &str, base: &str, named: &[String], limits: Limits, at_most: usize) -> Result<Self, String> {
        let about = std::fs::metadata(osm).map_err(|e| format!("{osm}: {e}"))?;
        let changed = about.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        let mut v = Vehicles {
            osm: osm.into(),
            map: map.to_owned(),
            stamp: format!("{} {} {:?}", build::BUILD_VERSION, about.len(), changed),
            base: Profile::from_name(base).unwrap_or(Profile::Car),
            named: HashMap::new(),
            limits,
            at_most: at_most.max(1),
            made: Default::default(),
        };
        for n in named {
            let (name, what) = n.split_once('=').ok_or(format!("{n}: expected name=file.profile"))?;
            let text = if Path::new(what).is_file() {
                std::fs::read_to_string(what).map_err(|e| format!("{what}: {e}"))?
            } else {
                lines(what).map_err(|e| format!("{n}: {}", e.message))?
            };
            CustomProfile::parse(&text, name).map_err(|e| format!("{n}: {e}"))?;
            v.named.insert(name.to_owned(), text);
        }
        Ok(v)
    }

    pub(crate) fn is_named(&self, name: &str) -> bool {
        self.named.contains_key(name)
    }

    fn profile(&self, vehicle: &str) -> Result<CustomProfile, Error> {
        let (first, rest) = vehicle.split_once(',').unwrap_or((vehicle, ""));
        let text = match self.named.get(first.trim()) {
            Some(named) => format!("{named}\n{}", lines(rest)?),
            None if vehicle.trim().is_empty() => return Err(wrong("vehicle: nothing said about it")),
            None => lines(vehicle)?,
        };
        let mut p = CustomProfile::parse(&text, "vehicle").map_err(|e| wrong(format!("vehicle={vehicle}: {e}")))?;
        p.name = "vehicle".into();
        p.base = p.base.or(Some(self.base));
        p.no_addresses = true;
        Ok(p)
    }

    /// The map for a vehicle, without the kinds of road to `exclude`.
    pub fn engine(&self, vehicle: &str, exclude: u16) -> Result<Arc<Engine>, Error> {
        // Two ways of saying the same thing come to one map.
        let what = format!("{} {:?}", self.stamp, self.profile(vehicle)?);
        let map = format!("{}.v-{:016x}", self.map, hash(&what));
        let key = (map.clone(), exclude);
        let slot = {
            let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            if !made.contains_key(&key) {
                self.make_room(&made, &map)?;
            }
            made.entry(key).or_default().clone()
        };
        // Others who want the same one wait here, and nobody else does.
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(engine) = &*slot {
            return Ok(engine.clone());
        }
        let failed = |e: String| {
            eprintln!("[error] map for vehicle={vehicle}: {e}");
            Error::new("InternalError", "Could not make the map for this vehicle")
        };
        if exclude == 0 {
            self.make(vehicle, &map, &what).map_err(failed)?;
        } else {
            self.engine(vehicle, 0)?;
            if !Path::new(&dijeng::streets::excluding_path(&map, exclude)).is_file() {
                build::quietly(|| build::contract(&map, exclude)).map_err(failed)?;
            }
        }
        let engine = Arc::new(Engine::open(&map, self.limits.clone()).map_err(|e| failed(e.to_string()))?);
        *slot = Some(engine.clone());
        Ok(engine)
    }

    /// Unless it was made before.
    fn make(&self, vehicle: &str, map: &str, what: &str) -> Result<(), String> {
        let note = format!("{map}.vehicle");
        if std::fs::read_to_string(&note).is_ok_and(|n| n == what) {
            return Ok(());
        }
        let start = std::time::Instant::now();
        let profile = self.profile(vehicle).map_err(|e| e.message)?;
        build::extract(&self.osm, profile, map, false, false, None)?;
        build::quietly(|| build::contract(map, 0))?;
        std::fs::write(&note, what).map_err(|e| format!("{note}: {e}"))?;
        eprintln!("[info] map for vehicle={vehicle}: {:.1} s", start.elapsed().as_secs_f64());
        Ok(())
    }

    /// Anyone who can ask can have a map made, so there is a limit. Those of
    /// earlier runs go first; what has been used since the start stays.
    fn make_room(&self, made: &HashMap<(String, u16), Slot>, new: &str) -> Result<(), Error> {
        let used = |map: &str| made.keys().any(|k| k.0 == map);
        if used(new) {
            return Ok(());
        }
        let path = Path::new(&self.map);
        let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let start = format!("{}.v-", path.file_name().unwrap_or_default().to_string_lossy());
        let mut old: Vec<(std::time::SystemTime, String)> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|f| {
                let name = f.file_name().to_string_lossy().strip_suffix(".vehicle")?.to_owned();
                let map = format!("{}.v-{}", self.map, name.strip_prefix(&start)?);
                (map != new && !used(&map)).then_some((f.metadata().ok()?.modified().ok()?, map))
            })
            .collect();
        old.sort();
        let mut maps: Vec<&String> = made.keys().map(|k| &k.0).collect();
        maps.sort();
        maps.dedup();
        let mut old = old.into_iter();
        for _ in 0..(maps.len() + old.len() + 1).saturating_sub(self.at_most) {
            let Some((_, map)) = old.next() else {
                return Err(Error::new(
                    "TooBig",
                    format!("Maps for {} kinds of vehicles have been made, and no more are (--max-vehicles)", maps.len()),
                ));
            };
            let _ = std::fs::remove_file(format!("{map}.vehicle"));
            build::remove(&map);
        }
        Ok(())
    }
}

/// `height:4,block track` as the lines of a `.profile` file.
fn lines(vehicle: &str) -> Result<String, Error> {
    let mut text = String::new();
    for part in vehicle.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let key = part.split([':', '=', ' ']).next().unwrap_or("");
        if part.contains(['\n', '\r', '#']) || KEPT_BACK.contains(&key) {
            return Err(wrong(format!("vehicle: '{part}' is not for requests")));
        }
        if !part.contains([':', '=', ' ']) {
            return Err(wrong(format!("vehicle: there is none called '{part}'")));
        }
        text += &if part.contains('=') { part.to_owned() } else { part.replacen(':', " = ", 1) };
        text.push('\n');
    }
    Ok(text)
}

/// FNV-1a: the same from one version of the program to the next.
fn hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some() -> Vehicles {
        let here = file!();
        let osm = if Path::new(here).is_file() { here.to_owned() } else { format!("{}/src/vehicles.rs", env!("CARGO_MANIFEST_DIR")) };
        let named = ["lorry=height:3.8,hgv:true".to_owned()];
        Vehicles::new("/nowhere/map", &osm, "driving", &named, Limits::default(), 2).unwrap()
    }

    #[test]
    fn a_vehicle_is_described_in_one_line() {
        let v = some();
        let p = v.profile("height:4.1,weight:18,hgv:true,at:Tu 08:00,block track,speed motorway:70").unwrap();
        assert_eq!((p.vehicle.height, p.vehicle.weight, p.vehicle.hgv), (Some(4.1), Some(18.0), true));
        assert_eq!((p.vehicle.at, p.block.len(), p.speeds[0].1), (Some((1, 480)), 1, 70.0));
        assert_eq!(p.base, Some(Profile::Car));
        let own = v.profile("lorry,height:4.2").unwrap();
        assert_eq!((own.vehicle.height, own.vehicle.hgv), (Some(4.2), true));
        assert!(v.profile("lorry").is_ok());
        for bad in ["", "van", "height:tall", "name:x", "height:4\nname = x", "longest_detour:1000", "avoid:1 2 3 4"] {
            assert!(v.profile(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_vehicle_is_taken_out_of_the_url() {
        let split = |t: &'static str| crate::split_vehicle(t);
        assert_eq!(split("/route/v1/car/1,2;3,4?a=1&vehicle=height:4&b=2"), Some(("/route/v1/car/1,2;3,4?a=1&b=2".into(), "height:4")));
        assert_eq!(split("/route/v1/car/1,2;3,4?vehicle=x"), Some(("/route/v1/car/1,2;3,4".into(), "x")));
        assert_eq!(split("/route/v1/car/1,2;3,4?steps=true"), None);
    }
}

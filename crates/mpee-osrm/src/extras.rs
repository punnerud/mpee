//! What OSRM doesn't have, asked for in the same way:
//!
//! - `/isochrone/v1/driving/{lon},{lat}?contours=300,600` (`metric=distance` for metres)
//! - `/geocode/v1/driving/{text}?near={lon},{lat}`
//! - `/reverse/v1/driving/{lon},{lat}`
//! - `/crossing/v1/driving/{street};{street}?near={lon},{lat}`
//! - `/live/v1/report/driving/…`: see [`crate::live`]
//! - `POST /optimize/v1/driving?time_limit=5` with a VROOM problem
//! - any of them, and OSRM's own, with `vehicle=…`: see [`crate::vehicles`]

use crate::json::Json;
use crate::{Engine, Error, Response};
use brooom::matrix::{Matrix, MatrixSource};
use dijeng::streets::Snap;

/// Seconds and metres where there is no road: the solver turns such a leg down.
const NO_WAY: i32 = brooom::matrix::NO_ROUTE.0;
/// Working memory for the N×N table, besides the table itself.
const MEMORY: usize = 512 << 20;

fn param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|kv| kv.split_once('=').filter(|kv| kv.0 == key)).map(|kv| kv.1)
}

fn lon_lat(s: &str) -> Option<(f32, f32)> {
    let (lon, lat) = s.split_once(',')?;
    let (lat, lon) = (lat.trim().parse::<f32>().ok()?, lon.trim().parse::<f32>().ok()?);
    (lat.abs() <= 90.0 && lon.abs() <= 180.0).then_some((lat, lon))
}

fn micro((lat, lon): (f32, f32)) -> (i32, i32) {
    ((lat as f64 * 1e6).round() as i32, (lon as f64 * 1e6).round() as i32)
}

/// The solver's view of the routing engine.
struct Roads<'a>(&'a Engine);

/// What vehicles are called that go by the map itself.
const PLAIN: [&str; 12] = [
    "", "car", "driving", "auto", "driving-car", "bicycle", "bike", "cycling", "foot", "walk", "walking", "pedestrian",
];

impl MatrixSource for Roads<'_> {
    fn build_for(&self, profile: &str, coords: &[[f64; 2]]) -> brooom::Result<Option<Matrix>> {
        let named = self.0.vehicles.as_ref().is_some_and(|v| v.is_named(profile));
        if PLAIN.contains(&profile) && !named {
            return Ok(None);
        }
        let engine = self.0.for_vehicle(profile, 0).map_err(|e| brooom::Error::Invalid(e.message))?;
        Roads(&engine).build(coords).map(Some)
    }

    fn build(&self, coords: &[[f64; 2]]) -> brooom::Result<Matrix> {
        let svc = &self.0.svc;
        let invalid = |s: String| brooom::Error::Invalid(s);
        let places: Vec<Snap> = coords
            .iter()
            .map(|c| svc.snap(c[1], c[0]).ok_or_else(|| invalid(format!("no road near {},{}", c[0], c[1]))))
            .collect::<Result<_, _>>()?;
        let n = places.len();
        let mut durations = vec![NO_WAY; n * n];
        let mut distances = vec![NO_WAY; n * n];
        let table = svc.table(&places, &places).ok_or_else(|| invalid("the map has no hierarchy".into()))?;
        table.stream(MEMORY, |from, to, secs, metres| {
            for (out, block) in [(&mut durations, secs), (&mut distances, metres)] {
                out[from * n..to * n].iter_mut().zip(block).for_each(|(o, &v)| *o = brooom::matrix::whole(v));
            }
        });
        Ok(Matrix::new(n, durations, Some(distances)))
    }
}

impl Engine {
    /// Whether `target` is for [`Engine::optimize`]; the time limit if so.
    pub fn is_optimize(target: &str) -> Option<Option<f64>> {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        path.starts_with("/optimize/v1").then(|| param(query, "time_limit").and_then(|v| v.parse().ok()))
    }

    /// Plan routes for vehicles: a VROOM problem in, a VROOM solution out. The
    /// travel times come from the same engine as every table, already as the
    /// solver wants them. Without a limit, ten seconds.
    pub fn optimize(&self, problem: &str, time_limit: Option<f64>) -> Response {
        let solve = || -> brooom::Result<Vec<u8>> {
            let (mut problem, options) = brooom::io::parse_input_with_options(problem)?;
            if options.has_dimensions() {
                // They are set for the process as a whole, not per problem.
                return Err(brooom::Error::Invalid("options.dimensions: only from `brooom` and Python's Router".into()));
            }
            let seconds = time_limit.filter(|t| *t > 0.0).unwrap_or(10.0);
            let config = brooom::solver::SolverConfig {
                time_limit_ms: Some((seconds * 1e3) as u64),
                objective_mode: options.objective_mode()?,
                soft_search: options.soft_time_windows,
                multi_start: 8,
                ..Default::default()
            };
            let done = brooom::solver::solve_full(&mut problem, Some(&Roads(self)), config)?;
            let out = brooom::io::to_output(&problem, &done.solution, Some(&done.matrix));
            serde_json::to_vec(&out).map_err(|e| brooom::Error::Invalid(e.to_string()))
        };
        match solve() {
            Ok(body) => Response { status: 200, content_type: crate::JSON, body },
            Err(e) => Response::error(&Error::new("InvalidInput", e.to_string())),
        }
    }

    pub(crate) fn extra(&self, service: &str, profile: &str, rest: &str) -> Option<Response> {
        let (what, query) = rest.split_once('?').unwrap_or((rest, ""));
        let answer = match service {
            "isochrone" => self.isochrone(what, query),
            "geocode" => self.geocode(what, query),
            "reverse" => self.reverse(what),
            "crossing" => self.crossing(what, query),
            // /live/v1/report/driving/…
            "live" => self.live.as_ref()?.answer(self, profile, rest),
            _ => return None,
        };
        Some(answer.into())
    }

    fn isochrone(&self, what: &str, query: &str) -> Result<String, Error> {
        let (lat, lon) = lon_lat(what).ok_or_else(|| Error::new("InvalidQuery", "Expected longitude,latitude"))?;
        let bad = || Error::new("InvalidOptions", "contours: 1 to 8 positive numbers");
        let mut contours: Vec<f32> = param(query, "contours")
            .unwrap_or("300,600,900")
            .split(',')
            .map(|c| c.parse().ok().filter(|c: &f32| c.is_finite() && *c > 0.0))
            .collect::<Option<_>>()
            .ok_or_else(bad)?;
        contours.sort_by(f32::total_cmp);
        contours.dedup();
        if contours.is_empty() || contours.len() > 8 {
            return Err(bad());
        }
        let cell = param(query, "cell").and_then(|c| c.parse().ok()).unwrap_or(0.0015f32).clamp(0.0003, 0.02);
        let metres = param(query, "metric") == Some("distance");
        let bands = self
            .svc
            .isochrone(lat, lon, &contours, cell, metres)
            .ok_or_else(|| Error::new("NoSegment", "The map has no hierarchy"))?;
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("type").str("FeatureCollection").key("features").open('[');
        for b in bands {
            j.open('{').key("type").str("Feature");
            j.key("properties").open('{').key("contour").num(b.limit as f64).close('}');
            j.key("geometry").open('{').key("type").str("MultiPolygon").key("coordinates").open('[');
            for ring in b.rings {
                j.open('[').open('[');
                for p in ring {
                    j.at(micro(p));
                }
                j.close(']').close(']');
            }
            j.close(']').close('}').close('}');
        }
        j.close(']').close('}');
        Ok(j.text())
    }

    fn near(query: &str) -> Result<Option<(f32, f32)>, Error> {
        let bad = || Error::new("InvalidOptions", "near: expected longitude,latitude");
        param(query, "near").map(|v| lon_lat(v).ok_or_else(bad)).transpose()
    }

    fn address(j: &mut Json, h: &dijeng::addresses::AddressHit) {
        j.open('{').key("location").at(micro((h.lat, h.lon)));
        j.key("street").str(&h.street).key("housenumber").str(&h.housenumber);
        for (k, v) in [("city", &h.city), ("postcode", &h.postcode)] {
            if let Some(v) = v {
                j.key(k).str(v);
            }
        }
        j.key("approximate").bool(h.approximate).close('}');
    }

    fn geocode(&self, text: &str, query: &str) -> Result<String, Error> {
        let near = Self::near(query)?;
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("results").open('[');
        if let Some(h) = self.svc.address_query(text, near) {
            Self::address(&mut j, &h);
        } else {
            let hit = match near {
                Some((lat, lon)) => self.svc.geocode_near(text, lat, lon),
                None => self.svc.geocode(text),
            };
            let (lat, lon, name) = hit.ok_or_else(|| Error::new("NoMatch", "No such street or address"))?;
            j.open('{').key("location").at(micro((lat, lon))).key("street").str(name).close('}');
        }
        j.close(']').close('}');
        Ok(j.text())
    }

    fn reverse(&self, what: &str) -> Result<String, Error> {
        let (lat, lon) = lon_lat(what).ok_or_else(|| Error::new("InvalidQuery", "Expected longitude,latitude"))?;
        let mut j = Json::new();
        j.open('{').key("code").str("Ok");
        if let Some(name) = self.svc.reverse(lat, lon) {
            j.key("street").str(name);
        }
        if let Some(h) = self.svc.reverse_address(lat, lon) {
            Self::address(j.key("address"), &h);
        }
        j.close('}');
        Ok(j.text())
    }

    fn crossing(&self, what: &str, query: &str) -> Result<String, Error> {
        let (a, b) = what.split_once(';').ok_or_else(|| Error::new("InvalidQuery", "Expected street;street"))?;
        let found = match Self::near(query)? {
            Some((lat, lon)) => self.svc.intersection_near(a, b, lat, lon, None),
            None => self.svc.intersection(a, b),
        };
        if found.is_empty() {
            return Err(Error::new("NoMatch", "These streets do not cross"));
        }
        let mut j = Json::new();
        j.open('{').key("code").str("Ok").key("locations").open('[');
        found.into_iter().for_each(|p| {
            j.at(micro(p));
        });
        j.close(']').close('}');
        Ok(j.text())
    }
}

//! Google's travel times with traffic, for the cost-aware broker (feature
//! `google`).
//!
//! Google bills **per element** (one origin×destination pair), so requesting
//! only the broker's skeleton cells is a direct money saving. This is just one
//! provider: the broker is **generic over any [`CellSource`]** (Haversine, OSRM,
//! this, or your own), and they all reuse the same per-origin batching
//! (`crate::matrix::per_origin_fetch`).
//!
//! Uses `computeRouteMatrix` of the Routes API and needs a key for it. Driving
//! times are with traffic: as it is now, or as expected at `departure`. Google's
//! terms allow keeping coordinates for 30 days, but not travel times: don't
//! combine it with a cell DB on disk without an agreement that says otherwise.

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::matrix::{per_origin_fetch, CellRequest, CellResponse, CellSource, Matrix, MatrixSource};

/// Where there is no road: far longer than any route may be.
const NO_ROUTE: (i32, i32) = (10_000_000, 100_000_000);

/// Routes API client. `mode` is "driving" | "walking" | "bicycling".
#[derive(Debug, Clone)]
pub struct GoogleDistanceMatrix {
    pub api_key: String,
    pub mode: String,
    /// RFC 3339, in the future. `None` is now.
    pub departure: Option<String>,
    pub endpoint: String,
}

impl GoogleDistanceMatrix {
    pub fn new(api_key: impl Into<String>, mode: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            mode: mode.into(),
            departure: None,
            endpoint: "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix".into(),
        }
    }

    /// One origin → its destinations, as many at a time as the API takes.
    fn row(&self, coords: &[[f64; 2]], origin: u32, dests: &[u32]) -> Result<(Vec<i32>, Option<Vec<i32>>)> {
        const MOST: usize = 625;
        let place = |i: u32| {
            let [lon, lat] = coords[i as usize];
            serde_json::json!({"waypoint": {"location": {"latLng": {"latitude": lat, "longitude": lon}}}})
        };
        let bad = |what: String| Error::Http(format!("Google Routes: {what}"));
        let (mut dur, mut dist) = (Vec::with_capacity(dests.len()), Vec::with_capacity(dests.len()));
        for chunk in dests.chunks(MOST) {
            let to: Vec<_> = chunk.iter().map(|&d| place(d)).collect();
            let mut ask = serde_json::json!({"origins": [place(origin)], "destinations": to});
            ask["travelMode"] = match self.mode.as_str() {
                "walking" | "foot" => "WALK",
                "bicycling" | "cycling" | "bicycle" => "BICYCLE",
                _ => "DRIVE",
            }
            .into();
            if ask["travelMode"] == "DRIVE" {
                ask["routingPreference"] = "TRAFFIC_AWARE".into();
                if let Some(t) = &self.departure {
                    ask["departureTime"] = t.as_str().into();
                }
            }
            let answer = ureq::post(&self.endpoint)
                .timeout(std::time::Duration::from_secs(60))
                .set("X-Goog-Api-Key", &self.api_key)
                .set("X-Goog-FieldMask", "originIndex,destinationIndex,duration,distanceMeters,status,condition")
                .send_json(ask);
            let elements: Vec<Element> = match answer {
                Ok(r) => r.into_json().map_err(|e| bad(e.to_string()))?,
                // What is wrong (the key, the quota) is in the body.
                Err(ureq::Error::Status(code, r)) => {
                    let why: String = r.into_string().unwrap_or_default().chars().take(400).collect();
                    return Err(bad(format!("{code}: {why}")));
                }
                Err(e) => return Err(bad(e.to_string())),
            };
            // In any order.
            let mut row = vec![None; chunk.len()];
            for e in elements {
                if e.status.code != 0 {
                    return Err(bad(e.status.message));
                }
                let cell = if e.condition == "ROUTE_NOT_FOUND" {
                    NO_ROUTE
                } else {
                    let secs = e.duration.trim_end_matches('s').parse::<f64>().map_err(|_| bad(format!("duration '{}'", e.duration)))?;
                    (secs.round() as i32, e.distance_meters)
                };
                *row.get_mut(e.destination_index).ok_or_else(|| bad("a destination nobody asked for".into()))? = Some(cell);
            }
            for cell in row {
                let (secs, metres) = cell.ok_or_else(|| bad("an element is missing".into()))?;
                dur.push(secs);
                dist.push(metres);
            }
        }
        Ok((dur, Some(dist)))
    }
}

impl MatrixSource for GoogleDistanceMatrix {
    /// Full N×N (only used when the broker is bypassed). Tiles the whole grid
    /// through `fetch_cells` — expensive; prefer the broker.
    fn build(&self, coords: &[[f64; 2]]) -> Result<Matrix> {
        let n = coords.len();
        let pairs = (0..n as u32)
            .flat_map(|i| (0..n as u32).filter(move |&j| j != i).map(move |j| (i, j)))
            .collect();
        let resp = self.fetch_cells(coords, &CellRequest { pairs: pairs })?;
        let mut durations = vec![0i32; n * n];
        let mut distances = vec![0i32; n * n];
        let mut k = 0usize;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                durations[i * n + j] = resp.dur[k];
                if let Some(d) = &resp.dist {
                    distances[i * n + j] = d[k];
                }
                k += 1;
            }
        }
        Ok(Matrix { n, durations, distances: Some(distances) })
    }
}

impl CellSource for GoogleDistanceMatrix {
    fn fetch_cells(&self, coords: &[[f64; 2]], req: &CellRequest) -> Result<CellResponse> {
        per_origin_fetch(req, true, |origin, dests| self.row(coords, origin, dests))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Element {
    destination_index: usize,
    duration: String,
    distance_meters: i32,
    condition: String,
    status: Status,
}

impl Default for Element {
    fn default() -> Self {
        // Zeros may be left out of the answer.
        Element { destination_index: 0, duration: "0s".into(), distance_meters: 0, condition: String::new(), status: Status::default() }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Status {
    code: i32,
    message: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// Answers one request with `body`; gives back what was asked.
    fn once(code: u16, body: &'static str) -> (String, std::thread::JoinHandle<String>) {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}/", server.local_addr().unwrap());
        let asked = std::thread::spawn(move || {
            let (mut s, _) = server.accept().unwrap();
            let (mut got, mut buf) = (Vec::new(), [0; 4096]);
            loop {
                let n = s.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&got).into_owned();
                let whole = text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
                    let length = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length: ").map(|v| v.parse::<usize>().unwrap()));
                    length.is_some_and(|n| body.len() >= n)
                });
                if whole || n == 0 {
                    write!(s, "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                    return text;
                }
            }
        });
        (address, asked)
    }

    const COORDS: [[f64; 2]; 4] = [[10.75, 59.91], [10.4, 63.43], [5.32, 60.39], [10.0, 0.0]];

    #[test]
    fn traffic_in_any_order_and_no_road() {
        let (endpoint, asked) = once(
            200,
            r#"[{"originIndex":0,"destinationIndex":2,"status":{},"condition":"ROUTE_NOT_FOUND"},
                {"originIndex":0,"destinationIndex":1,"status":{},"distanceMeters":463000,"duration":"25200.4s","condition":"ROUTE_EXISTS"},
                {"status":{},"condition":"ROUTE_EXISTS","duration":"23000s","distanceMeters":494000}]"#,
        );
        let g = GoogleDistanceMatrix { endpoint, departure: Some("2030-01-07T07:00:00Z".into()), ..GoogleDistanceMatrix::new("secret", "driving") };
        let got = g.fetch_cells(&COORDS, &CellRequest { pairs: vec![(0, 1), (0, 2), (0, 3)] }).unwrap();
        assert_eq!(got.dur, [23000, 25200, NO_ROUTE.0]);
        assert_eq!(got.dist.unwrap(), [494000, 463000, NO_ROUTE.1]);
        let asked = asked.join().unwrap();
        assert!(asked.contains("TRAFFIC_AWARE") && asked.contains("2030-01-07T07:00:00Z") && asked.contains("\"DRIVE\""), "{asked}");
        assert!(!asked.lines().next().unwrap().contains("secret"), "the key does not belong in the address");
    }

    #[test]
    fn says_what_is_wrong() {
        let (endpoint, _asked) = once(403, r#"{"error":{"message":"API key not valid"}}"#);
        let g = GoogleDistanceMatrix { endpoint, ..GoogleDistanceMatrix::new("x", "driving") };
        let e = g.fetch_cells(&COORDS, &CellRequest { pairs: vec![(0, 1)] }).err().unwrap().to_string();
        assert!(e.contains("API key not valid"), "{e}");
    }
}

//! Whole tables kept small: the many-to-many engine hands its rows straight to
//! matcodec, which stores them without loss and gives any row back later. The
//! table never exists unpacked. `brooom --matrix-mtz` plans vehicles with it.

use crate::params::Params;
use crate::{Engine, Error, Response};
use dijeng::routing::RoutingService;
use dijeng::streets::Snap;
use matcodec::{HubEncoder, HubOpts, UNREACHABLE, hub_candidates};
use std::io::{self, Write};

/// Working memory for the engine.
const MEMORY: usize = 256 << 20;
pub const MTZ: &str = "application/octet-stream";

#[derive(Clone, Copy, PartialEq)]
pub enum Measure {
    /// Whole seconds.
    Duration,
    /// Whole metres.
    Distance,
}

/// All against all, to `out` as an `.mtz` file. [`UNREACHABLE`] where there is
/// no way.
pub fn write<W: Write + Send>(svc: &RoutingService, places: &[Snap], what: Measure, out: W) -> io::Result<W> {
    let n = places.len();
    if n == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "no places"));
    }
    let table = |from| svc.table(from, places).ok_or_else(|| io::Error::other("the map has no hierarchy"));
    let whole = |secs: &[f32], metres: &[f32], to: &mut Vec<i32>| {
        let cells = if what == Measure::Duration { secs } else { metres };
        to.extend(cells.iter().map(|v| if v.is_finite() { v.round() as i32 } else { UNREACHABLE }));
    };
    let opts = HubOpts::default();
    let cand = hub_candidates(n, &opts);
    let mut rows = Vec::with_capacity(cand.len() * n);
    let from: Vec<Snap> = cand.iter().map(|&i| places[i]).collect();
    table(&from)?.stream(MEMORY, |_, _, secs, metres| whole(secs, metres, &mut rows));
    let mut packer = HubEncoder::new(n, &opts, &cand, &rows, out)?;
    let mut done = Ok(());
    table(places)?.stream(MEMORY, |_, _, secs, metres| {
        rows.clear();
        whole(secs, metres, &mut rows);
        if done.is_ok() {
            done = packer.rows(&rows);
        }
    });
    done?;
    packer.finish()
}

impl Engine {
    /// `/matrix/v1/driving/{coordinates}?annotations=duration|distance`
    pub(crate) fn packed(&self, p: &Params) -> Response {
        let packed = || -> Result<Vec<u8>, Error> {
            if !p.sources.is_empty() || !p.destinations.is_empty() {
                return Err(Error::new("InvalidOptions", "A matrix is from all places to all places"));
            }
            let what = match (p.durations, p.distances) {
                (true, true) => return Err(Error::new("InvalidOptions", "One of duration and distance at a time")),
                (_, true) => Measure::Distance,
                _ => Measure::Duration,
            };
            let limit = self.limits.table;
            if limit > 0 && p.coordinates.len() as i64 > limit {
                return Err(Error::new("TooBig", "Too many table coordinates"));
            }
            self.valid(p, "InvalidOptions", "Coordinates are invalid")?;
            let svc = self.service(p)?;
            let places: Vec<Snap> = self.places(svc, p)?.iter().map(|p| p.snap).collect();
            write(svc, &places, what, Vec::new()).map_err(|e| Error::new("NoTable", e.to_string()))
        };
        match packed() {
            Ok(body) => Response { status: 200, content_type: MTZ, body },
            Err(e) => Response::error(&e),
        }
    }
}

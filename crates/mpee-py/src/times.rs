//! Planning without a map: travel times from Google, an OSRM server, a Python
//! function, or the problem itself. `mpee.solve` is the Python side.

use brooom::broker::{BrokerMatrixSource, BrokerPolicy};
use brooom::matrix::{per_origin_fetch, CellRequest, CellResponse, CellSource, Matrix, MatrixSource, OsrmClient, NO_ROUTE};
use brooom::matrix_google::GoogleDistanceMatrix;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

type Cells = Vec<Option<f64>>;

fn whole(v: Option<f64>, none: i32) -> i32 {
    v.filter(|v| v.is_finite()).map_or(none, |v| v.round().clamp(0.0, none as f64) as i32)
}

/// `f(origin, destinations)`, with places as [lon, lat], gives the seconds to
/// each, or a pair: the seconds and the metres. `None` where there is no road.
struct Function {
    f: Py<PyAny>,
    /// What it raised, to be raised again as it was.
    raised: Mutex<Option<PyErr>>,
}

impl Function {
    fn row(&self, coords: &[[f64; 2]], from: u32, to: &[u32]) -> brooom::Result<(Vec<i32>, Option<Vec<i32>>)> {
        let answer = Python::with_gil(|py| -> PyResult<(Cells, Option<Cells>)> {
            let places: Vec<Vec<f64>> = to.iter().map(|&i| coords[i as usize].to_vec()).collect();
            let got = self.f.bind(py).call1((coords[from as usize].to_vec(), places))?;
            let (secs, metres) = match got.extract::<(Cells, Cells)>() {
                Ok((s, m)) => (s, Some(m)),
                Err(_) => (got.extract::<Cells>()?, None),
            };
            for list in std::iter::once(&secs).chain(&metres) {
                if list.len() != to.len() {
                    let what = format!("asked for {} destinations, got {} answers", to.len(), list.len());
                    return Err(pyo3::exceptions::PyValueError::new_err(what));
                }
            }
            Ok((secs, metres))
        });
        let (secs, metres) = answer.map_err(|e| {
            let what = e.to_string();
            *self.raised.lock().unwrap() = Some(e);
            brooom::Error::Http(what)
        })?;
        Ok((
            secs.into_iter().map(|v| whole(v, NO_ROUTE.0)).collect(),
            metres.map(|m| m.into_iter().map(|v| whole(v, NO_ROUTE.1)).collect()),
        ))
    }
}

/// Everything goes through here, whoever answers, and is counted.
struct Source<'a> {
    from: From<'a>,
    asked: &'a AtomicU64,
}

enum From<'a> {
    Osrm(OsrmClient),
    Google(GoogleDistanceMatrix),
    Function(&'a Function),
}

impl MatrixSource for Source<'_> {
    fn build_for(&self, profile: &str, coords: &[[f64; 2]]) -> brooom::Result<Option<Matrix>> {
        let From::Osrm(o) = &self.from else { return Ok(None) };
        let got = o.build_for(profile, coords)?;
        if got.is_some() {
            self.asked.fetch_add((coords.len() * coords.len().saturating_sub(1)) as u64, Ordering::Relaxed);
        }
        Ok(got)
    }

    fn build(&self, coords: &[[f64; 2]]) -> brooom::Result<Matrix> {
        let n = coords.len();
        let pairs: Vec<(u32, u32)> =
            (0..n as u32).flat_map(|i| (0..n as u32).filter(move |&j| j != i).map(move |j| (i, j))).collect();
        let got = self.fetch_cells(coords, &CellRequest { pairs: pairs.clone() })?;
        let fill = |values: &[i32]| {
            let mut all = vec![0; n * n];
            pairs.iter().zip(values).for_each(|(&(i, j), &v)| all[i as usize * n + j as usize] = v);
            all
        };
        Ok(Matrix::new(n, fill(&got.dur), got.dist.as_deref().map(fill)))
    }
}

impl CellSource for Source<'_> {
    fn fetch_cells(&self, coords: &[[f64; 2]], req: &CellRequest) -> brooom::Result<CellResponse> {
        self.asked.fetch_add(req.pairs.len() as u64, Ordering::Relaxed);
        match &self.from {
            From::Osrm(o) => o.fetch_cells(coords, req),
            From::Google(g) => g.fetch_cells(coords, req),
            From::Function(f) => {
                // Metres count only if every answer has them.
                let mut metres = true;
                let mut got = per_origin_fetch(req, true, |from, to| {
                    let row = f.row(coords, from, to)?;
                    metres &= row.1.is_some();
                    Ok(row)
                })?;
                if !metres {
                    got.dist = None;
                }
                Ok(got)
            }
        }
    }
}

/// The plan as VROOM's JSON, and how many travel times were asked for.
#[pyfunction]
#[pyo3(signature = (problem, times, key, url, profile, departure, all_pairs, time_limit))]
#[allow(clippy::too_many_arguments)]
pub fn solve_with(
    py: Python<'_>,
    problem: &str,
    times: Option<Py<PyAny>>,
    key: Option<String>,
    url: Option<String>,
    profile: String,
    departure: Option<String>,
    all_pairs: bool,
    time_limit: f64,
) -> PyResult<(String, u64)> {
    let bad = |e: brooom::Error| PyRuntimeError::new_err(e.to_string());
    let (mut problem, options) = brooom::io::parse_input_with_options(problem).map_err(bad)?;
    let config = brooom::solver::SolverConfig {
        time_limit_ms: Some((time_limit.max(0.1) * 1e3) as u64),
        objective_mode: options.objective_mode().map_err(bad)?,
        soft_search: options.soft_time_windows,
        multi_start: 8,
        ..Default::default()
    };
    let dimensions = options.build_dimensions().map_err(bad)?;
    let _dimensions = (!dimensions.is_empty()).then(|| brooom::DimensionGuard::install(dimensions));

    let name = times.as_ref().and_then(|t| t.extract::<String>(py).ok());
    let function = match times {
        Some(f) if name.is_none() => Some(Function { f, raised: Mutex::new(None) }),
        _ => None,
    };
    let from = match (name.as_deref(), &function) {
        (Some("google"), _) => {
            let mut google = GoogleDistanceMatrix::new(key.unwrap_or_default(), profile);
            google.departure = departure;
            if let Some(url) = url {
                google.endpoint = url;
            }
            Some(From::Google(google))
        }
        (Some(_), _) => Some(From::Osrm(OsrmClient::new(url.unwrap_or_default(), profile))),
        (None, Some(f)) => Some(From::Function(f)),
        (None, None) => None,
    };
    if matches!(from, Some(From::Google(_) | From::Function(_))) {
        problem
            .check_profiles(&[])
            .map_err(|e| PyRuntimeError::new_err(format!("{e}: give each its times under \"matrices\"")))?;
    }
    let asked = AtomicU64::new(0);
    let source = from.map(|from| Source { from, asked: &asked });
    let done = py.allow_threads(|| {
        let source: Option<Box<dyn MatrixSource + '_>> = source.map(|s| -> Box<dyn MatrixSource + '_> {
            if all_pairs {
                Box::new(s)
            } else {
                Box::new(BrokerMatrixSource::new(s, BrokerPolicy::default()))
            }
        });
        let done = brooom::solver::solve_full(&mut problem, source.as_deref(), config)?;
        let out = brooom::io::to_output(&problem, &done.solution, Some(&done.matrix));
        serde_json::to_string(&out).map_err(|e| brooom::Error::Invalid(e.to_string()))
    });
    match done {
        Ok(plan) => Ok((plan, asked.load(Ordering::Relaxed))),
        Err(e) => Err(function.and_then(|f| f.raised.into_inner().unwrap()).unwrap_or_else(|| bad(e))),
    }
}

//! What `mpee/osrm.py` is made of: OSRM's API as questions and answers in text.

use mpee_osrm::{Engine, Limits, Response, tools};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyclass]
struct OsrmEngine(Engine);

type Answer<'py> = (u16, Bound<'py, PyBytes>);

fn answer(py: Python<'_>, r: Response) -> Answer<'_> {
    (r.status, PyBytes::new_bound(py, &r.body))
}

#[pymethods]
impl OsrmEngine {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        map: &str,
        viaroute: i64,
        trip: i64,
        table: i64,
        matching: i64,
        nearest: i64,
        alternatives: i64,
        matching_radius: f64,
        default_radius: f64,
    ) -> PyResult<Self> {
        let limits =
            Limits { viaroute, trip, table, matching, nearest, alternatives, matching_radius, default_radius };
        Engine::open(map, limits).map(OsrmEngine).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => PyFileNotFoundError::new_err(format!("{map}: {e}")),
            _ => PyRuntimeError::new_err(format!("{map}: {e}")),
        })
    }

    fn query<'py>(&self, py: Python<'py>, url: &str) -> Answer<'py> {
        let r = py.allow_threads(|| self.0.query(url));
        answer(py, r)
    }

    fn optimize<'py>(&self, py: Python<'py>, problem: &str, seconds: f64) -> Answer<'py> {
        let r = py.allow_threads(|| self.0.optimize(problem, Some(seconds)));
        answer(py, r)
    }
}

#[pyfunction]
fn osrm_dataset(name: &str) -> PyResult<String> {
    tools::current_dataset(name).map_err(|_| {
        PyRuntimeError::new_err("No shared memory dataset loaded: run osrm-datastore, or give a storage_config")
    })
}

#[pyfunction]
fn osrm_tool(py: Python<'_>, name: &str, args: Vec<String>) -> i32 {
    py.allow_threads(|| tools::run(name, args))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OsrmEngine>()?;
    m.add_function(wrap_pyfunction!(osrm_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(osrm_tool, m)?)
}

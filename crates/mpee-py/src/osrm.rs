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
        vehicles: &str,
        named: Vec<String>,
        max_vehicles: usize,
    ) -> PyResult<Self> {
        let limits =
            Limits { viaroute, trip, table, matching, nearest, alternatives, matching_radius, default_radius };
        let mut engine = Engine::open(map, limits).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => PyFileNotFoundError::new_err(format!("{map}: {e}")),
            _ => PyRuntimeError::new_err(format!("{map}: {e}")),
        })?;
        if !vehicles.is_empty() {
            engine.with_vehicles(map, vehicles, &named, max_vehicles).map_err(PyRuntimeError::new_err)?;
        }
        Ok(OsrmEngine(engine))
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

/// An `.mtz` file in memory: any row, without unpacking the rest.
#[pyclass]
struct PackedMatrix(std::sync::Mutex<matcodec::MtzReader>);

#[pymethods]
impl PackedMatrix {
    #[new]
    fn new(data: Vec<u8>) -> PyResult<Self> {
        let open = std::panic::catch_unwind(|| matcodec::MtzReader::open(data, 64));
        let reader = open.map_err(|_| PyRuntimeError::new_err("not a valid .mtz file"))?;
        Ok(PackedMatrix(std::sync::Mutex::new(reader.map_err(|e| PyRuntimeError::new_err(e.to_string()))?)))
    }

    #[getter]
    fn n(&self) -> usize {
        self.0.lock().unwrap().n()
    }

    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new_bound(py, self.0.lock().unwrap().bytes())
    }

    /// Row `i` as native 32-bit integers.
    fn row<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyBytes>> {
        let mut m = self.0.lock().unwrap();
        if i >= m.n() {
            return Err(pyo3::exceptions::PyIndexError::new_err("row out of range"));
        }
        let row = m.row(i).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new_bound(py, &row.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>()))
    }

    fn cell(&self, i: usize, j: usize) -> PyResult<i32> {
        let mut m = self.0.lock().unwrap();
        if i >= m.n() || j >= m.n() {
            return Err(pyo3::exceptions::PyIndexError::new_err("cell out of range"));
        }
        m.cell(i, j).map_err(|e| PyRuntimeError::new_err(e.to_string()))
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
    m.add_class::<PackedMatrix>()?;
    m.add_function(wrap_pyfunction!(osrm_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(osrm_tool, m)?)
}

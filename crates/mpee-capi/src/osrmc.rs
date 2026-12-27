//! The functions of libosrmc (`include/osrmc.h`), so programs that use it need
//! only link with this library instead.

use crate::{guard, text};
use mpee_osrm::params::{Overview, Params, Service};
use mpee_osrm::{Engine, Limits, Response};
use serde_json::Value;
use std::ffi::{CString, c_char, c_float, c_int, c_uint, c_ulong, c_void};
use std::ptr::null_mut;

const VERSION: c_uint = 5 << 16 | 3;

pub struct OsrmcError {
    code: CString,
    message: CString,
}

type Out = *mut *mut OsrmcError;

pub struct TableResponse {
    seconds: Option<Vec<f32>>,
    metres: Option<Vec<f32>>,
    rows: usize,
    columns: usize,
}

unsafe fn fail<T>(out: Out, code: &str, message: &str, value: T) -> T {
    let c = |s: &str| CString::new(s.replace('\0', "")).unwrap();
    if !out.is_null() {
        unsafe { *out = Box::into_raw(Box::new(OsrmcError { code: c(code), message: c(message) })) };
    }
    value
}

unsafe fn close<T>(p: *mut T) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

fn boxed<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

macro_rules! object {
    ($construct:ident, $destruct:ident, $type:ty, $new:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $construct(_error: Out) -> *mut $type {
            boxed($new)
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $destruct(p: *mut $type) {
            unsafe { close(p) }
        }
    };
}

object!(osrmc_route_params_construct, osrmc_route_params_destruct, Params, Params::default());
object!(osrmc_table_params_construct, osrmc_table_params_destruct, Params, Params::default());
object!(osrmc_nearest_params_construct, osrmc_nearest_params_destruct, Params, Params::default());
object!(osrmc_match_params_construct, osrmc_match_params_destruct, Params, Params::default());
// Whether to include distances; durations always are.
object!(osrmc_table_annotations_construct, osrmc_table_annotations_destruct, bool, false);

#[unsafe(no_mangle)]
pub extern "C" fn osrmc_get_version() -> c_uint {
    VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn osrmc_is_abi_compatible() -> c_int {
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_error_code(e: *mut OsrmcError) -> *const c_char {
    unsafe { (*e).code.as_ptr() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_error_message(e: *mut OsrmcError) -> *const c_char {
    unsafe { (*e).message.as_ptr() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_error_destruct(e: *mut OsrmcError) {
    unsafe { close(e) }
}

/// The map to open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_config_construct(path: *const c_char, error: Out) -> *mut String {
    // Without a path: whatever osrm-datastore has loaded.
    let map = if path.is_null() {
        mpee_osrm::tools::current_dataset("")
    } else {
        unsafe { text(path) }.map(str::to_owned)
    };
    map.map_or_else(|e| unsafe { fail(error, "Exception", &e, null_mut()) }, boxed)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_config_destruct(c: *mut String) {
    unsafe { close(c) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_osrm_construct(config: *mut String, error: Out) -> *mut Engine {
    let map = unsafe { &*config };
    let opened = guard(|| Engine::open(map, Limits::none()).map_err(|e| format!("{map}: {e}")));
    opened.map_or_else(|e| unsafe { fail(error, "Exception", &e, null_mut()) }, boxed)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_osrm_destruct(o: *mut Engine) {
    unsafe { close(o) }
}

fn micro(v: c_float) -> i32 {
    (v as f64 * 1e6).round() as i32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_params_add_coordinate(p: *mut Params, lon: c_float, lat: c_float, _error: Out) {
    let p = unsafe { &mut *p };
    p.coordinates.push((micro(lat), micro(lon)));
    // One for each coordinate, or none at all.
    if !p.radiuses.is_empty() {
        p.radiuses.push(None);
        p.bearings.push(None);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_params_add_coordinate_with(
    p: *mut Params,
    lon: c_float,
    lat: c_float,
    radius: c_float,
    bearing: c_int,
    range: c_int,
    _error: Out,
) {
    let p = unsafe { &mut *p };
    p.radiuses.resize(p.coordinates.len(), None);
    p.bearings.resize(p.coordinates.len(), None);
    p.coordinates.push((micro(lat), micro(lon)));
    p.radiuses.push(Some(radius as f64));
    p.bearings.push(Some((bearing as i16, range as i16)));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_params_add_steps(p: *mut Params, on: c_int) {
    unsafe { (*p).steps = on != 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_params_add_alternatives(p: *mut Params, on: c_int) {
    unsafe { (*p).alternatives = (on != 0) as u32 }
}

unsafe fn run(o: *mut Engine, service: Service, p: *mut Params, error: Out) -> Option<Value> {
    let done = guard(|| {
        let (o, mut p) = unsafe { (&*o, (*p).clone()) };
        p.overview = Overview::None; // there is no function to ask for it
        let Response { status, body, .. } = o.run(service, &p);
        serde_json::from_slice::<Value>(&body).map(|v| (status, v)).map_err(|e| e.to_string())
    });
    match done {
        Ok((200, v)) => Some(v),
        Ok((_, v)) => {
            let get = |k: &str| v[k].as_str().unwrap_or("");
            unsafe { fail(error, get("code"), get("message"), None) }
        }
        Err(e) => unsafe { fail(error, "Exception", &e, None) },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route(o: *mut Engine, p: *mut Params, error: Out) -> *mut Value {
    unsafe { run(o, Service::Route, p, error) }.map_or(null_mut(), boxed)
}

type OnWaypoint = extern "C" fn(*mut c_void, *const c_char, c_float, c_float);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_with(
    o: *mut Engine,
    p: *mut Params,
    handler: OnWaypoint,
    data: *mut c_void,
    error: Out,
) {
    let Some(v) = (unsafe { run(o, Service::Route, p, error) }) else { return };
    for w in v["waypoints"].as_array().into_iter().flatten() {
        let name = CString::new(w["name"].as_str().unwrap_or("")).unwrap_or_default();
        let at = |i: usize| w["location"][i].as_f64().unwrap_or(0.0) as f32;
        handler(data, name.as_ptr(), at(0), at(1));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_response_destruct(r: *mut Value) {
    unsafe { close(r) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_response_distance(r: *mut Value, _error: Out) -> c_float {
    unsafe { (&*r)["routes"][0]["distance"].as_f64() }.map_or(f32::INFINITY, |v| v as f32)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_route_response_duration(r: *mut Value, _error: Out) -> c_float {
    unsafe { (&*r)["routes"][0]["duration"].as_f64() }.map_or(f32::INFINITY, |v| v as f32)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_annotations_enable_distance(a: *mut bool, enable: bool, _error: Out) {
    unsafe { *a = enable }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_params_set_annotations(p: *mut Params, a: *mut bool, _error: Out) {
    unsafe { (*p).distances = *a }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_params_add_source(p: *mut Params, index: usize, _error: Out) {
    unsafe { (*p).sources.push(index) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_params_add_destination(p: *mut Params, index: usize, _error: Out) {
    unsafe { (*p).destinations.push(index) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table(o: *mut Engine, p: *mut Params, error: Out) -> *mut TableResponse {
    let (o, p) = unsafe { (&*o, &*p) };
    match guard(|| Ok(o.matrix(p))) {
        Ok(Ok((seconds, metres))) => {
            let size = |v: &Vec<usize>| if v.is_empty() { p.coordinates.len() } else { v.len() };
            boxed(TableResponse {
                seconds: p.durations.then_some(seconds),
                metres: p.distances.then_some(metres),
                rows: size(&p.sources),
                columns: size(&p.destinations),
            })
        }
        Ok(Err(e)) => unsafe { fail(error, e.code, &e.message, null_mut()) },
        Err(e) => unsafe { fail(error, "Exception", &e, null_mut()) },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_response_destruct(r: *mut TableResponse) {
    unsafe { close(r) }
}

unsafe fn cell(r: &TableResponse, v: &Option<Vec<f32>>, what: &str, at: (c_ulong, c_ulong), error: Out) -> c_float {
    let (row, column) = (at.0 as usize, at.1 as usize);
    let none = f32::INFINITY;
    unsafe {
        let Some(v) = v else {
            return fail(error, "NoTable", &format!("Table request not configured to return {what}"), none);
        };
        if row >= r.rows || column >= r.columns {
            return fail(error, "Exception", "index out of range", none);
        }
        let x = v[row * r.columns + column];
        if x.is_finite() { x } else { fail(error, "NoRoute", "Impossible route between points", none) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_response_duration(
    r: *mut TableResponse,
    from: c_ulong,
    to: c_ulong,
    error: Out,
) -> c_float {
    unsafe { cell(&*r, &(*r).seconds, "durations", (from, to), error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_table_response_distance(
    r: *mut TableResponse,
    from: c_ulong,
    to: c_ulong,
    error: Out,
) -> c_float {
    unsafe { cell(&*r, &(*r).metres, "distances", (from, to), error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_nearest_set_number_of_results(p: *mut Params, n: c_uint, _error: Out) {
    unsafe { (*p).number = n }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osrmc_match_params_add_timestamp(p: *mut Params, t: c_uint, _error: Out) {
    unsafe { (*p).timestamps.push(t) }
}

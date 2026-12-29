//! C API. `include/mpee.h` says what each function does; [`osrmc`] has the
//! ones of libosrmc.

pub mod osrmc;

use mpee_osrm::params::Params;
use mpee_osrm::{Engine, Limits, Response};
use std::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Copy into memory `mpee_free` can release; a zero byte follows.
fn give(bytes: &[u8]) -> *mut c_char {
    unsafe {
        let p = libc::malloc(bytes.len() + 1) as *mut u8;
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            *p.add(bytes.len()) = 0;
        }
        p as *mut c_char
    }
}

pub(crate) unsafe fn text<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("missing argument (NULL)".into());
    }
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|_| "not UTF-8".into())
}

/// No panic may cross into C.
pub(crate) fn guard<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err("internal error, please report".into()))
}

unsafe fn status(done: Result<(), String>, error: *mut *mut c_char) -> c_int {
    match done {
        Ok(()) => 0,
        Err(e) => {
            if !error.is_null() {
                unsafe { *error = give(e.as_bytes()) };
            }
            -1
        }
    }
}

unsafe fn answer(r: Result<Response, String>, body: *mut *mut c_char, length: *mut usize) -> c_int {
    let r = r.unwrap_or_else(|e| Response { status: 500, ..Response::error(&mpee_osrm::Error::new("InternalError", e)) });
    unsafe {
        if !length.is_null() {
            *length = r.body.len();
        }
        if !body.is_null() {
            *body = give(&r.body);
        }
    }
    r.status as c_int
}

#[repr(C)]
pub struct MpeeLimits {
    viaroute: i64,
    trip: i64,
    table: i64,
    matching: i64,
    nearest: i64,
    alternatives: i64,
    matching_radius: c_double,
    default_radius: c_double,
}

#[unsafe(no_mangle)]
pub extern "C" fn mpee_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_free(p: *mut c_void) {
    unsafe { libc::free(p) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_build(
    pbf: *const c_char,
    profile: *const c_char,
    map: *const c_char,
    error: *mut *mut c_char,
) -> c_int {
    let done = guard(|| {
        let (pbf, map) = unsafe { (text(pbf)?, text(map)?) };
        let profile = if profile.is_null() { "car" } else { unsafe { text(profile)? } };
        let profile = dijeng::osm_profile::ProfileSpec::from_arg(profile)?;
        dijeng::build::extract(pbf.as_ref(), profile, map, false, false, None)?;
        dijeng::build::contract(map, 0).map(|_| ())
    });
    unsafe { status(done, error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_join(
    maps: *const *const c_char,
    n: usize,
    map: *const c_char,
    error: *mut *mut c_char,
) -> c_int {
    let done = guard(|| {
        if maps.is_null() {
            return Err("no maps given".into());
        }
        let maps = unsafe { std::slice::from_raw_parts(maps, n) };
        let maps = maps.iter().map(|&m| Ok(unsafe { text(m)? }.to_owned())).collect::<Result<Vec<_>, String>>()?;
        dijeng::build::join(&maps, unsafe { text(map)? }, false).map(|_| ())
    });
    unsafe { status(done, error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_open(
    map: *const c_char,
    limits: *const MpeeLimits,
    error: *mut *mut c_char,
) -> *mut Engine {
    let limits = unsafe { limits.as_ref() }.map_or_else(Limits::none, |l| Limits {
        viaroute: l.viaroute,
        trip: l.trip,
        table: l.table,
        matching: l.matching,
        nearest: l.nearest,
        alternatives: if l.alternatives < 0 { i64::MAX } else { l.alternatives },
        matching_radius: l.matching_radius,
        default_radius: l.default_radius,
    });
    let opened = guard(|| {
        let map = unsafe { text(map)? };
        Engine::open(map, limits).map_err(|e| format!("{map}: {e}"))
    });
    match opened {
        Ok(e) => Box::into_raw(Box::new(e)),
        Err(e) => {
            unsafe { status(Err(e), error) };
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_close(m: *mut Engine) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m) });
    }
}

unsafe fn engine<'a>(m: *const Engine) -> Result<&'a Engine, String> {
    unsafe { m.as_ref() }.ok_or_else(|| "no map (NULL)".into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_vehicles(
    m: *mut Engine,
    map: *const c_char,
    pbf: *const c_char,
    at_most: usize,
    error: *mut *mut c_char,
) -> c_int {
    let done = guard(|| {
        let m = unsafe { m.as_mut() }.ok_or("no map (NULL)")?;
        m.with_vehicles(unsafe { text(map)? }, unsafe { text(pbf)? }, &[], at_most)
    });
    unsafe { status(done, error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_query(
    m: *const Engine,
    url: *const c_char,
    body: *mut *mut c_char,
    length: *mut usize,
) -> c_int {
    unsafe { answer(guard(|| Ok(engine(m)?.query(text(url)?))), body, length) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_optimize(
    m: *const Engine,
    problem: *const c_char,
    seconds: c_double,
    body: *mut *mut c_char,
    length: *mut usize,
) -> c_int {
    unsafe { answer(guard(|| Ok(engine(m)?.optimize(text(problem)?, Some(seconds)))), body, length) }
}

/// Longitude, latitude pairs to places on the road.
unsafe fn places(m: &Engine, p: *const c_double, n: usize) -> Result<Vec<dijeng::streets::Snap>, String> {
    if p.is_null() {
        return Err("missing places (NULL)".into());
    }
    let list = unsafe { std::slice::from_raw_parts(p, 2 * n) };
    list.chunks(2)
        .enumerate()
        .map(|(i, c)| m.svc.snap(c[1], c[0]).ok_or_else(|| format!("no road near place {i} ({}, {})", c[0], c[1])))
        .collect()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_matrix(
    m: *const Engine,
    from: *const c_double,
    n_from: usize,
    to: *const c_double,
    n_to: usize,
    seconds: *mut c_float,
    metres: *mut c_float,
    error: *mut *mut c_char,
) -> c_int {
    let done = guard(|| unsafe {
        let m = engine(m)?;
        if seconds.is_null() {
            return Err("nowhere to put the seconds (NULL)".into());
        }
        let (from, to) = (places(m, from, n_from)?, places(m, to, n_to)?);
        let table = m.svc.table(&from, &to).ok_or("the map has no hierarchy")?;
        let (secs, dist) = table.compute(!metres.is_null());
        std::ptr::copy_nonoverlapping(secs.as_ptr(), seconds, secs.len());
        if !metres.is_null() {
            std::ptr::copy_nonoverlapping(dist.as_ptr(), metres, dist.len());
        }
        Ok(())
    });
    unsafe { status(done, error) }
}

/// All against all, packed as it is computed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_matrix_pack(
    m: *const Engine,
    at: *const c_double,
    n: usize,
    metres: c_int,
    body: *mut *mut c_char,
    length: *mut usize,
    error: *mut *mut c_char,
) -> c_int {
    use mpee_osrm::packed::{self, Measure};
    let done = guard(|| unsafe {
        let m = engine(m)?;
        let what = if metres != 0 { Measure::Distance } else { Measure::Duration };
        let packed = packed::write(&m.svc, &places(m, at, n)?, what, Vec::new()).map_err(|e| e.to_string())?;
        if body.is_null() || length.is_null() {
            return Err("nowhere to put the matrix (NULL)".into());
        }
        answer(Ok(mpee_osrm::Response { status: 200, content_type: packed::MTZ, body: packed }), body, length);
        Ok(())
    });
    unsafe { status(done, error) }
}

pub struct Packed(std::sync::Mutex<matcodec::MtzReader>);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_packed_open(data: *const c_void, length: usize, error: *mut *mut c_char) -> *mut Packed {
    let opened = guard(|| {
        if data.is_null() {
            return Err("no matrix (NULL)".to_string());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data as *const u8, length) }.to_vec();
        matcodec::MtzReader::open(bytes, 64).map_err(|e| e.to_string())
    });
    match opened {
        Ok(r) => Box::into_raw(Box::new(Packed(std::sync::Mutex::new(r)))),
        Err(e) => {
            unsafe { status(Err(e), error) };
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_packed_close(p: *mut Packed) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_packed_size(p: *const Packed) -> usize {
    guard(|| Ok(unsafe { p.as_ref() }.map_or(0, |p| p.0.lock().unwrap_or_else(|e| e.into_inner()).n()))).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_packed_row(p: *const Packed, i: usize, out: *mut i32, error: *mut *mut c_char) -> c_int {
    let done = guard(|| {
        let p = unsafe { p.as_ref() }.ok_or("no matrix (NULL)")?;
        let mut m = p.0.lock().unwrap_or_else(|e| e.into_inner());
        if out.is_null() || i >= m.n() {
            return Err(if out.is_null() { "nowhere to put the row (NULL)" } else { "no such row" }.to_string());
        }
        let row = m.row(i).map_err(|e| e.to_string())?;
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), out, row.len()) };
        Ok(())
    });
    unsafe { status(done, error) }
}

type OnRows = extern "C" fn(*mut c_void, usize, usize, *const c_float, *const c_float);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_matrix_stream(
    m: *const Engine,
    from: *const c_double,
    n_from: usize,
    to: *const c_double,
    n_to: usize,
    max_bytes: usize,
    on_rows: Option<OnRows>,
    data: *mut c_void,
    error: *mut *mut c_char,
) -> c_int {
    /// The engine calls back one at a time, though not always from one thread.
    struct Data(*mut c_void);
    unsafe impl Send for Data {}
    impl Data {
        fn get(&self) -> *mut c_void {
            self.0
        }
    }
    let data = Data(data);
    let done = guard(|| unsafe {
        let m = engine(m)?;
        let on_rows = on_rows.ok_or("no callback (NULL)")?;
        let (from, to) = (places(m, from, n_from)?, places(m, to, n_to)?);
        let table = m.svc.table(&from, &to).ok_or("the map has no hierarchy")?;
        table.stream(max_bytes, move |first, last, secs, dist| {
            on_rows(data.get(), first, last, secs.as_ptr(), dist.as_ptr())
        });
        Ok(())
    });
    unsafe { status(done, error) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mpee_route(
    m: *const Engine,
    stops: *const c_double,
    n: usize,
    seconds: *mut c_double,
    metres: *mut c_double,
    error: *mut *mut c_char,
) -> c_int {
    let done = guard(|| unsafe {
        let m = engine(m)?;
        if n < 2 {
            return Err("a route takes at least two places".into());
        }
        let legs = m.svc.legs(&places(m, stops, n)?, m.keeps_straight(&Params::default())).ok_or("no route found")?;
        if let Some(s) = seconds.as_mut() {
            *s = legs.iter().map(|l| l.secs as f64).sum();
        }
        if let Some(d) = metres.as_mut() {
            *d = legs.iter().map(|l| l.metres as f64).sum();
        }
        Ok(())
    });
    unsafe { status(done, error) }
}

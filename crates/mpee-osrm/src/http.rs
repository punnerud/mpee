//! The HTTP server: GET requests, answered by [`Engine::query`].

use crate::{Engine, Error, Response};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Duration;

/// Longest request accepted. A table of a few thousand places in one URL is
/// fine; OSRM has no limit to speak of either.
const MAX_REQUEST: u64 = 64 << 20;
const MAX_CONNECTIONS: usize = 4096;
/// As announced to clients, like OSRM does.
const MAX_REQUESTS: u32 = 512;

/// The map being served; may be exchanged while running.
pub type Shared = Arc<RwLock<Arc<Engine>>>;

/// Lets a number of requests be computed at a time. The rest wait here
/// instead of slowing each other down.
struct Gate {
    free: Mutex<usize>,
    more: Condvar,
}

impl Gate {
    fn pass<T>(&self, work: impl FnOnce() -> T) -> T {
        let mut free = self.free.lock().unwrap();
        while *free == 0 {
            free = self.more.wait(free).unwrap();
        }
        *free -= 1;
        drop(free);
        // A request that panics must not take its place with it.
        struct Back<'a>(&'a Gate);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                *self.0.free.lock().unwrap() += 1;
                self.0.more.notify_one();
            }
        }
        let _back = Back(self);
        work()
    }
}

/// Serve until the process ends.
pub fn serve(listener: TcpListener, engine: Shared, threads: usize, keep_alive: Duration) -> std::io::Result<()> {
    let gate = Arc::new(Gate { free: Mutex::new(threads.max(1)), more: Condvar::new() });
    let open = Arc::new(());
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if Arc::strong_count(&open) > MAX_CONNECTIONS {
            continue; // dropped: closed
        }
        let (engine, gate, guard) = (engine.clone(), gate.clone(), open.clone());
        let _ = std::thread::Builder::new().stack_size(1 << 20).spawn(move || {
            let _guard = guard;
            let _ = connection(stream, &engine, &gate, keep_alive);
        });
    }
    Ok(())
}

fn connection(stream: TcpStream, engine: &Shared, gate: &Gate, keep_alive: Duration) -> std::io::Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(keep_alive))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut out = stream.try_clone()?;
    let mut input = BufReader::new(stream);
    for left in (0..MAX_REQUESTS).rev() {
        let mut head = (&mut input).take(MAX_REQUEST);
        let mut line = String::new();
        if head.read_line(&mut line)? == 0 || !line.ends_with('\n') {
            return Ok(());
        }
        let mut words = line.split_whitespace();
        let (method, target, version) = (words.next().unwrap_or(""), words.next().unwrap_or(""), words.next());
        let mut keep = version == Some("HTTP/1.1");
        let (mut gzip, mut length) = (false, 0u64);
        let mut header = String::new();
        loop {
            header.clear();
            if head.read_line(&mut header)? == 0 {
                return Ok(());
            }
            let Some((name, value)) = header.split_once(':') else { break };
            let value = value.trim();
            match name.to_ascii_lowercase().as_str() {
                "connection" if value.eq_ignore_ascii_case("close") => keep = false,
                "connection" if value.eq_ignore_ascii_case("keep-alive") => keep = true,
                "accept-encoding" => gzip = value.contains("gzip"),
                "content-length" => length = value.parse().unwrap_or(0),
                _ => {}
            }
        }
        let mut problem = None;
        // `POST /table/v1/driving` with the rest of the URL as its body, for
        // what doesn't fit in one.
        let mut target = target.to_owned();
        if length > 0 {
            if length > MAX_REQUEST {
                return Ok(());
            }
            let mut body = Vec::new();
            (&mut input).take(length).read_to_end(&mut body)?;
            if method == "POST" && Engine::is_optimize(&target).is_some() {
                problem = Some(String::from_utf8_lossy(&body).into_owned());
            } else if method == "POST" {
                target = format!("{}/{}", target.trim_end_matches('/'), String::from_utf8_lossy(&body).trim());
            }
        }
        keep &= left > 0;
        let answer = gate.pass(|| {
            let engine = engine.read().unwrap().clone();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &problem {
                Some(p) => engine.optimize(p, Engine::is_optimize(&target).flatten()),
                None => engine.query(&target),
            }))
        });
        let answer = answer.unwrap_or_else(|_| Response {
            status: 500,
            ..Response::error(&Error::new("InternalError", "Internal error, please report"))
        });
        send(&mut out, method == "HEAD", answer, gzip, keep, keep_alive)?;
        if !keep {
            return Ok(());
        }
    }
    Ok(())
}

fn send(
    out: &mut TcpStream,
    head_only: bool,
    r: Response,
    gzip: bool,
    keep: bool,
    keep_alive: Duration,
) -> std::io::Result<()> {
    let reason = match r.status {
        200 => "OK",
        400 => "Bad Request",
        _ => "Internal Server Error",
    };
    // Compressing small answers costs more than sending them.
    let gzip = gzip && r.body.len() > 1024;
    let body = if gzip {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(&r.body)?;
        e.finish()?
    } else {
        r.body
    };
    let kind = match r.content_type {
        t if t.contains("json") => "response.json",
        t if t.contains("flatbuffers") => "response.bin",
        _ => "tile.mvt",
    };
    let mut head = format!(
        "HTTP/1.1 {} {reason}\r\n{}Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET\r\n\
         Access-Control-Allow-Headers: X-Requested-With, Content-Type\r\nContent-Type: {}\r\n\
         Content-Disposition: inline; filename=\"{kind}\"\r\nContent-Length: {}\r\n",
        r.status,
        if gzip { "Content-Encoding: gzip\r\n" } else { "" },
        r.content_type,
        body.len(),
    );
    head += &if keep {
        format!("Connection: keep-alive\r\nKeep-Alive: timeout={}, max={MAX_REQUESTS}\r\n\r\n", keep_alive.as_secs())
    } else {
        "Connection: close\r\n\r\n".to_owned()
    };
    // In one go, or the second write waits for the first to be acknowledged.
    let mut all = head.into_bytes();
    if !head_only {
        all.extend_from_slice(&body);
    }
    out.write_all(&all)
}

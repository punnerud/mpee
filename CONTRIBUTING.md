# Contributing

Useful even without writing code: run a benchmark on your machine and open an
issue with the table, above all when MPEE comes out worse; or report a route
that is wrong, with the two coordinates and what is wrong with it.

## Getting started

```bash
cargo test --workspace --exclude mpee-py      # everything in Rust
cargo build --release -p mpee-osrm
python3 crates/mpee-osrm/tests/smoke.py target/release monaco.osm.pbf
```

A map of Monaco from download.geofabrik.de is enough for nearly everything. The
Python package is built with `maturin develop --release` in `crates/mpee-py`.

| Where | What |
|---|---|
| `crates/dijeng` | Reading OpenStreetMap, the hierarchy, routes and N×N |
| `crates/brooom` | The solver |
| `crates/matcodec` | Compressed matrices |
| `crates/mpee-osrm`, `mpee-capi`, `mpee-py`, `mpee-cli` | The ways in |

## Benchmarks

- Against OSRM: `benchmarks/osrm/compare.py`, or the *Benchmark* workflow, which
  you can start in a fork without installing anything.
- Against CP-SAT: `tools/cpsat_bridge/compare.py`.
- Against other route planners: `crates/brooom/benchmarks`.

## Pull requests

One thing at a time, with a test that fails without the change. If it touches
speed or plan quality, say what you measured, before and after.

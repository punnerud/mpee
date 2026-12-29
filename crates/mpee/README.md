# mpee

Offline route calculations and optimization, as one crate:

- [`brooom`](https://docs.rs/brooom): the solver for vehicle routing (capacities, time windows, skills, breaks, your own constraints)
- [`dijeng`](https://docs.rs/dijeng): road routing, distance matrices and geocoding from OpenStreetMap

```bash
cargo add mpee
```

```rust
use mpee::brooom::{io::parse_input, matrix::HaversineMatrix, solver::{solve, SolverConfig}};

let mut problem = parse_input(r#"{
    "vehicles": [{"id": 1, "start": [10.0, 60.0], "end": [10.0, 60.0], "capacity": [10]}],
    "jobs": [
        {"id": 10, "location": [10.1, 60.0], "delivery": [1]},
        {"id": 20, "location": [10.2, 60.0], "delivery": [1]}
    ]
}"#).unwrap();
let solution = solve(&mut problem, Some(&HaversineMatrix::default()), SolverConfig::default()).unwrap();
assert_eq!(solution.routes.len(), 1);
```

Needs Rust 1.88 or newer. The Python package and the `mpee` command are
[on PyPI](https://pypi.org/project/mpee/): `pip install mpee`. Everything else is
in [the repository](https://github.com/punnerud/mpee).

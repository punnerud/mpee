# MPEE instead of OSRM

Same requests, same answers, one engine that also plans the routes. Compared
throughout with osrm-backend 6.0.

## Swapping

**Tools and server.** The commands take OSRM's options and do the same job:

```bash
osrm-extract -p car.lua region.osm.pbf     # also bicycle.lua, foot.lua, or a .profile file
osrm-contract region.osrm
osrm-routed region.osrm                    # port 5000
```

`osrm-partition` and `osrm-customize` work too, so scripts written for MLD run
as they are, and `--algorithm` accepts both; one hierarchy answers for either.
`osrm-datastore` with `osrm-routed --shared-memory` swaps maps while running.
Build with `cargo build --release -p mpee-osrm`, or `pip install mpee` and write
`mpee osrm-extract …`. The files are MPEE's own: maps have to be extracted anew.

**HTTP.** `route`, `table`, `nearest`, `match`, `trip` and `tile`, version `v1`,
with all their options, `.json` and `.flatbuffers`, and OSRM's error codes. What
does not fit in a URL can be sent as the body: `POST /table/v1/driving` with
`lon,lat;lon,lat?annotations=distance`.

**Python.** `from mpee import osrm` instead of `import osrm`: the classes,
parameters and exceptions of OSRM's own bindings.

**C.** [`osrmc.h`](../crates/mpee-capi/include/osrmc.h) has libosrmc's functions.
[`mpee.h`](../crates/mpee-capi/include/mpee.h) is smaller and does more: every
request as over HTTP, matrices straight into your memory or in blocks of rows,
and planning. `cargo build --release -p mpee-capi` makes `libmpee`, shared and
static.

## Beyond OSRM

| | HTTP | Python (`OSRM`) | C |
|---|---|---|---|
| Plan vehicles' routes (VROOM problem in, solution out) | `POST /optimize/v1/driving?time_limit=5` | `Optimize` | `mpee_optimize` |
| Matrix bigger than memory, in blocks | – | `Router` ([mpee](../crates/mpee-py/)) | `mpee_matrix_stream` |
| How far in 5, 10, 15 minutes | `/isochrone/v1/driving/{lon},{lat}?contours=300,600,900` | `Isochrone` | `mpee_query` |
| Address or street → place | `/geocode/v1/driving/{text}?near={lon},{lat}` | `Geocode` | `mpee_query` |
| Place → address | `/reverse/v1/driving/{lon},{lat}` | `Reverse` | `mpee_query` |
| Where two streets cross | `/crossing/v1/driving/{street};{street}` | `Query` | `mpee_query` |
| Learn travel times from vehicles | `/live/v1/report/driving/{lon},{lat},{seconds};…` | – | – |

Learning needs `osrm-routed --live 60`: every 60 seconds, if there is news, a new
hierarchy is made beside the map as built and taken into use. Half of a delay
is forgotten in ten minutes. `/live/v1/status/driving` tells what is known.

Planning has no detour by way of text: the solver gets its travel times from
the N×N engine that answers `table`, block by block.

## Speed

Greater London, car, both servers over HTTP on the same MacBook (Apple M3 Pro),
requests one at a time and the same for both; OSRM with CH. Medians in
milliseconds, and processor time per request. The middle one of three runs, on a
machine busy with other work: take differences below 20 % for a draw.

| Request | OSRM | MPEE | OSRM, CPU | MPEE, CPU |
|---|--:|--:|--:|--:|
| `nearest` | 0.19 | **0.06** | 0.12 | 0.02 |
| `route`, no geometry | 0.61 | 0.60 | 0.58 | 0.42 |
| `route`, default | 1.18 | **0.68** | 0.98 | 0.48 |
| `route`, steps, annotations, full geometry | 2.88 | 2.38 | 2.63 | 2.07 |
| `route`, 3 alternatives | 2.16 | 1.98 | 2.05 | 1.85 |
| `route`, 10 stops | 7.74 | 7.54 | 7.50 | 7.17 |
| `match`, 20 fixes | 0.93 | 0.76 | 0.87 | 0.73 |
| `trip`, 9 places | 13.9 | **6.0** | 13.2 | 5.7 |
| `trip`, 50 places | 20.5 | 18.5 | 20.0 | 16.7 |
| `table` 10 × 10 | 3.67 | **2.35** | 3.30 | 1.83 |
| `table` 100 × 100 | 26.7 | **12.8** | 27.5 | 10.0 |
| `table` 1000 × 1000 | 565 | **77** | 513 | 135 |

A table may use several cores in MPEE; OSRM uses one per request.

Memory of the serving process: 269 MB against 248 MB, not counting mapped files,
of which MPEE keeps more in view (548 against 304 MB resident in all). On disk
the map is larger: about 530 MB, and 235 MB more for each kind of road that
requests may `exclude` (`osrm-contract --exclude ""` leaves those out). OSRM's
files take 256 MB.

## Differences

The roads chosen need not be OSRM's. Both take the fastest way by their own
estimate, and the estimates differ a little.

- **Turns** have no price of their own. Banned turns, signals and U-turns count;
  the angle does not. Durations therefore differ by some percent.
- `--turn-penalty-file` is refused, and so are Lua profiles other than the stock
  ones. Speeds and rules of your own go in a
  [`.profile` file](profiles/), measured speeds in `--segment-speed-file`.
- `weight` is the duration, and `weight_name` says `duration`.
- Directions follow simpler rules, so some steps are split or worded otherwise.
- Conditional restrictions (`:conditional`) are not used.
- `match` can report other `alternatives_count`s and `confidence`s.
- Hints are only good for the map and the program that made them.

What was compared: 60 requests on London covering every service and option, and
the tests of OSRM's own Python bindings, of which 71
of 74 pass. The other three expect MLD data to be refused by CH, a hook inside
OSRM's own extension module, and a tile of an exact number of bytes.

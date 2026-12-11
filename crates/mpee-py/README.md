# MPEE — Offline route calculations and optimization

`pip install mpee`

A self-contained routing + delivery-optimization engine you drive from
Python or a command line. It's built for **one operating area**: download that
area's map **once** (a city, a county, your delivery district), then compute
everything **offline** within it — no API keys, no per-request billing, no
data leaving your machine:

- 🧭 **Point-to-point routes** — driving distance + time between two coordinates.
- 🚚 **Multi-vehicle optimization (VRP)** — best routes for *N* vehicles over your own stops, with capacities.
- 🔎 **Offline geocoding** — address ⇄ coordinate down to the house number (`addr:*` nodes, building centroids, interpolation ways), plus street-crossing lookup, reusing the same cache (no extra index).
- 🗺️ **Bring your own area** — any OpenStreetMap extract sized to where you operate (a city, a region). Not a route-anywhere-on-Earth offline map: one downloaded area, one cache.
- ⚡ **Fast & small** — a Rust engine (CH routing + `brooom` VRP solver) using CPU **and** GPU; the engine itself is under ~50 MB (the map cache scales with the area).

The engine is built from two Rust crates — `dijeng` (contraction-hierarchy
routing) and `brooom` (the VRP solver). Together they solve a
50,000-customer VRP on a laptop **without ever materialising a full
distance matrix**, and in head-to-head tests on a Mac they produced
**shorter routes than [VROOM](https://github.com/VROOM-Project) at equal
runtime**, using less memory.

---

## Install

```bash
pip install mpee
```

Wheels are prebuilt for Linux / macOS / Windows (Python 3.8+). No Rust
toolchain needed to install.

---

## 1. Get a map (once)

```bash
# Download an OpenStreetMap extract from Geofabrik …
mpee download europe/great-britain/england/greater-london

# … and preprocess it into a routable cache (.pp + .ch).
# Seconds for a city, a few minutes for a whole country.
mpee build data/greater-london-latest.osm.pbf          # car (default)
# mpee build data/greater-london-latest.osm.pbf bicycle  # or a profile (car|bicycle|foot)
```

After this you are fully offline. The cache is reusable forever — a re-run of
`mpee build` reuses it instantly (pass `--force` to rebuild, `--quiet` to
hush progress).

> **Download the area you operate in — not the whole world.** The cache scales
> with map area: a city ≈ tens of MB, a whole country ≈ gigabytes (Norway ≈ 3
> GB). Pick the OSM extract that matches your operating area — a Geofabrik
> region, a [BBBike](https://download.bbbike.org/osm/) city box, or
> `osmium extract --bbox …`. `build` deletes the intermediate `.csr` by default
> (`--keep-csr` keeps it for fast rebuilds).

## 2. Route from A to B

```bash
mpee route 51.5080,-0.1281 51.5138,-0.0984 --cache data/greater-london-latest.osm.pbf
```
```
distance: 2.38 km
duration: 4.4 min
from (snapped): (51.50753, -0.12802)
to   (snapped): (51.51328, -0.09844)
```

## 3. Optimize a delivery run over many stops

```bash
# stops.txt: one "lat,lon" per line (or a JSON [[lat,lon], …])
mpee optimize --stops stops.txt --vehicles 5 --capacity 20 \
    --cache data/greater-london-latest.osm.pbf
```
```
stops: 50  vehicles used: 3/5  unassigned: 0
total: 60.0 km, 115 min  (solved in 4.6s)
  vehicle 1: 14 stops, 17.2 km, 33 min
  vehicle 2: 16 stops, 19.3 km, 37 min
  vehicle 4: 20 stops, 23.5 km, 45 min
```

Tune the fleet with `--vehicles` and `--capacity`; bound the search with
`--time SECONDS`; pin the depot with `--depot LAT,LON` (defaults to the
centroid of the stops).

## 4. Geocoding — streets *and* house numbers

`mpee build` writes two small, deletable sidecars next to the cache: `.names`
(street names) and `.addr` (house numbers, from OSM `addr:*` nodes, building
centroids, and interpolation ways). The same area then answers address ⇄
coordinate lookups — offline, with **no separate index**. Reverse reuses the
routing snap; forward scans the area's distinct street names, then the matched
street's numbers.

```bash
# coordinate → nearest full address (house number when available)
mpee reverse 51.5080,-0.1281 --cache data/greater-london.osm.pbf
#  → Baker Street 221B, NW1 London

# "Street number" → coordinate (the number is split off automatically)
mpee geocode "Baker Street 221B" --cache data/greater-london.osm.pbf
#  → Baker Street 221B, NW1 London
#  → 51.5237,-0.1585
# a missing number returns the nearest one on the street, flagged "(approx)".

# street only (no number) → street-level coordinate, as before
mpee geocode "Baker Street" --cache data/greater-london.osm.pbf
#  → 51.522072,-0.157497

# where two streets cross → one LAT,LON per shared node (may be several)
mpee crossing "Oxford Street" "Regent Street" --cache data/greater-london.osm.pbf
#  → Oxford Street × Regent Street: 4 match(es)   (Oxford Circus)
#  → 51.515244,-0.141946
#  → ...
```

From Python, `geocode("Baker Street 221B")` returns
`{"name","housenumber","lat","lon","city","postcode","approximate"}`, or pass
the parts separately with `geocode_address("Baker Street", "221B")`;
`reverse(lat, lon)` returns the numbered address string. A cache without a
`.addr` sidecar still answers street-level queries unchanged.

A crossing is the road node two streets *share* (no polyline maths), so a
junction modelled with several nodes returns several points — pick the one you
want. Street-level only: the name lives on the OSM road, so you get the street
and its coordinate, not a house number. The sidecar is independently deletable
if you only need routing — and conversely, **geocoding needs only `.pp` +
`.names`, not the larger `.ch`**: open `mpee.Router("area.osm.pbf.pp")` with no
`ch_path` (or pass `--pp` to the CLI) for a lightweight geocoding-only service.

> **Multi-city caches:** street names are unique only within a downloaded area.
> On a whole-country cache the same name (e.g. *Munkegata*, *Kongens gate*)
> exists in several towns, so a bare `geocode`/`crossing` returns an arbitrary
> one. Add `--near LAT,LON` to pick the match nearest a reference point, and
> `--radius-km` to a crossing to keep only nearby hits:
> ```bash
> mpee geocode "Munkegata" --near 63.43,10.40 --cache norway.osm.pbf      # Trondheim
> mpee crossing "Prinsens gate" "Kongens gate" --near 63.43,10.40 --radius-km 5 --cache norway.osm.pbf
> ```
> (For a city-sized cache — the example above — names are already unambiguous.)

---

## Use it from Python

> ℹ️ **Coordinate order.** The simple helpers take **`(lat, lon)`**:
> `route(lat, lon, …)`, `optimize([(lat, lon), …])`, `snap(lat, lon)`,
> `table([(lat, lon), …])`. The VROOM-style `solve(problem)` accepts a
> coordinate in any of three forms — to avoid the ordering question entirely,
> use **`{"lat": …, "lon": …}`**:
> ```python
> "location": {"lat": 51.5138, "lon": -0.0984}   # explicit (recommended)
> "location": [-0.0984, 51.5138]                  # or VROOM [lon, lat]
> "location": {"coord": [-0.0984, 51.5138]}       # or the struct form
> ```

```python
import mpee

# The .pp/.ch cache comes from a one-time `mpee download` + `mpee build`
# (see "Get a map" above) — or build it straight from Python:
#   mpee.Router.build("data/greater-london-latest.osm.pbf")   # → .pp + .ch
r = mpee.Router("data/greater-london-latest.osm.pbf.pp",
                "data/greater-london-latest.osm.pbf.ch")

# Distance + time between two points (set geometry=True for the path).
leg = r.route(51.5080, -0.1281, 51.5138, -0.0984)
print(f"{leg['distance_km']:.2f} km, {leg['duration_min']:.1f} min")

# Optimize 50 deliveries across 5 vehicles.
stops = [(51.51, -0.12), (51.49, -0.10), ...]   # your (lat, lon) list
plan = r.optimize(stops, vehicles=5, capacity=20, time_limit_s=5.0)
print(plan["total_distance_km"], "km over", plan["vehicles_used"], "vehicles")
for route in plan["routes"]:
    for stop in route["stops"]:
        print(route["vehicle_id"], stop["order"], stop["lat"], stop["lon"])

# Other helpers:
r.snap(51.50, -0.12)          # nearest routable road node
r.table(stops)                # full N×N duration + distance table
r.bbox()                      # coverage of the loaded map

# Geocoding (offline, if a .names sidecar was built — see CLI section 4):
r.reverse(51.5080, -0.1281)                  # → "Trafalgar Square" (or None)
r.geocode("Baker Street")                    # → {"name": ..., "lat": ..., "lon": ...} (or None)
r.geocode("Munkegata", near=(63.43, 10.40))  # multi-city: nearest match to the point
r.intersection("Oxford Street", "Regent Street")  # → [{"lat": ..., "lon": ...}, ...] crossings
r.intersection("Prinsens gate", "Kongens gate", near=(63.43, 10.40), radius_km=5)
r.has_names()                                # → True if geocoding is available
```

### Ferries, access rules and the 0.5.x API

A custom `.profile` can turn on ferries and OSM access rules
(see [`docs/profiles/taxi.profile`](../../docs/profiles/taxi.profile)); the
builtin `car` profile and profiles without these settings behave exactly as before.

```text
ferry = explicit_or_classified  # off | explicit | explicit_or_classified | include_untagged
ferry_speed = 17            # km/h when a ferry has no duration=*
ferry_wait = 600            # s, fixed cost per crossing, used only to choose the route
access = strict             # read access/vehicle/motor_vehicle/motorcar
access_private = drop       # or: destination (allowed, with destination_factor)
destination_factor = 5      # time factor on destination/delivery/customers roads
psv_taxi = yes              # taxi=yes / psv=yes opens roads closed by motor_vehicle=no
```

Ferry modes: `explicit` takes `route=ferry` ways with `motor_vehicle`/`motorcar` =
yes/permissive/designated. `explicit_or_classified` (0.5.1) also takes ways with no
`motor_vehicle`/`motorcar` tag that carry a car-ferry hint: `ferry=<road class>`,
`hgv=yes|designated`, `motorcycle=yes`, `charge:motor*`/`charge:car*` or
`capacity:cars`/`capacity:motorcar`; an explicit `no` and plain untagged passenger routes stay out.
`include_untagged` takes every ferry that is not tagged `no` (passenger boats too).
A `duration` that implies less than 1 km/h (a short piece of a split ferry way that
carries the whole crossing's duration) is ignored and `ferry_speed` is used instead.

Such a build also writes `.ferry`, `.restrict`, `.spots` and `.meta` next to the cache;
`Router` loads them automatically.

```python
r = mpee.Router("norway.osm.pbf.taxi.pp", "norway.osm.pbf.taxi.ch")
leg = r.route(61.23, 7.10, 61.11, 7.20)
leg["duration_s"]     # true time: driving + crossings (no wait cost, no access factor)
leg["weight_s"]       # what the route choice minimised (includes ferry_wait etc.)
leg["ferry_legs"]     # [{way_id, name, ref, from, to, drive_before_s, crossing_s, distance_m}]
leg["drive_after_s"]  # driving after the last ferry
leg["start_heading_deg"], leg["end_heading_deg"]  # 0.5.1: bearing (0 = north, clockwise) of the
                      # first/last ~30 m; None when start and end snap to the same node

r.route_alternatives(lat1, lon1, lat2, lon2, alts=2, max_stretch=0.25, max_share=0.6)
                      # 0.5.1: best route + up to `alts` alternatives (CH via-node), best first,
                      # same dicts as route(); stretch is on weight_s. May find fewer than asked.

r.route_many([(lat1, lon1, lat2, lon2), ...])   # parallel, GIL released; None where no route
r.table(sources, destinations)                  # sources × destinations (table(points) as before)
r.suggest("karl jo", 5)                         # street-name type-ahead
r.snap_street(lat, lon, "Radarveien", max_m=80) # nearest point on that street: (lat, lon, dist_m) | None
r.distances_from(lat, lon, points, max_m=3000)  # short one-to-many distances: [(m, weight_s, snap_m) | None]
r.ferries(); r.has_ferries(); r.info()          # ferry list, map metadata (.meta), has_spots
```

### Waiting spots for taxis (0.5.2)

Every build now also writes `<map>.spots`: the OSM road class and flags (tunnel, bridge,
closed way, roundabout, parking aisle, driveway, oneway, street parking) for every edge,
plus tagged places — `amenity=taxi`, `highway=turning_circle|turning_loop|mini_roundabout`,
public `amenity=parking` (not private, underground or multi-storey), `parking_entrance`,
bus stops with `bus_bay`, lay-bys, and `loop_road` (a closed residential/service way at
most 400 m around, e.g. a turning loop around an island of houses; one point per ~30 m).
For a map built before 0.5.2, `Router.build_spots(pbf, pp_path, profile)` writes the
sidecar without a rebuild (two fast PBF passes: ~10 s and ~1.9 GB for Norway). Without it
everything works as before; `wait_spot` then reports `highway=None`.

```python
w = r.wait_spot(59.8787, 10.8053, max_loop_s=180)
w["highway"], w["name"], w["speed_kmh"], w["oneway"], w["is_through_road"], w["stop_ok"]
w["loop_s"], w["loop_m"]   # shortest drive out of the spot and back without a U-turn on the spot
                           # (U-turns only at tagged turning circles); None above max_loop_s
w["ring"], w["turning"], w["street_parking"], w["spot"]   # nearest tagged place within 50 m
r.wait_spots([(lat, lon), ...])                 # parallel, GIL released (~1 ms for 10 points)
r.spots_near(lat, lon, radius_m=150, kinds=["taxi", "loop_road"])   # nearest first
mpee.Router.build_spots("norway.osm.pbf", "norway.osm.pbf.taxi.pp", profile="taxi.profile")
```

0.5.3 adds how far a spot is from the through roads (motorway..tertiary with links, or
over 55 km/h) the taxi drives on anyway, computed at query time from the graph and
`.spots` (no new sidecar):

```python
w["access_s"], w["access_m"]   # drive in from the nearest through road + back out (true time, no
                               # access factor); 0 on a through road, None above 300 s each way
w["junction_m"], w["junction"] # driving distance to the nearest junction with a through road
w["through_m"], w["through_highway"], w["through_name"]   # straight line to it (None above 150 m)
w["pull_in"], w["pull_in_kind"]   # can stop right by the through road: taxi | layby | bus_bay |
                                  # parking_entrance (within 25 m) | parking (50 m) | street_parking |
                                  # side_street (first 40 m of a side street)
r.roadside_spots(lat, lon, radius_m=150)   # untagged too: side_street_mouth (~20 m into each side
                                           # street from a junction), parking_mouth, street_parking,
                                           # and tagged places by the road; each a wait_spot dict +
                                           # kind, lat, lon, distance_m, heading_deg, road_heading_deg
```

At Radarveien 15 in Oslo the ring deep in the estate has `access_s` 55 s / 462 m, the
mouths of the side streets off Raschs vei 4.8 s / 40 m; `wait_spots` for 10 points plus
`roadside_spots` takes 1.5 ms (warm, median).

0.5.4 adds pickup points next to junctions *inside* an estate (T-junctions and crossings
between residential streets): easy to find, and the taxi can come from either side and turn
in the junction. Norwegian traffic rules forbid stopping in a junction or within 5 m of the
crossing carriageway, so the point sits `arm_m` out on one arm:

```python
r.junction_spots(lat, lon, radius_m=150, arm_m=10)   # nearest first; each a wait_spot dict for
    # the point + kind="junction", lat, lon, distance_m, heading_deg (out along the arm),
    # junction_point, junction_degree (drivable arms: 3 = T), arm_m, arm_name, streets
```

A junction needs at least 3 drivable arms (no driveways or parking aisles, no roundabout),
at least 2 of them streets (not `service`), and no through road (those already have a
`side_street_mouth` in `roadside_spots`). The arm is the one with the lowest `access_s`,
i.e. toward the through road (a `service` arm must save more than 10 s). The point is never
closer than 8 m to the next junction node, and never in a tunnel or on a bridge. Junctions
within 15 m of each other count as one, and a point within 15 m of a mouth is dropped. Street
names along arms are also better in 0.5.4: driveways no longer make a node a junction, and
at a junction between equal roads the name walk goes straight on (at most 30 degrees off)
instead of taking an arbitrary arm. At Radarveien 30/49/69 the nearest junction point is
13–27 m from the address; `junction_spots` takes 0.2–1.0 ms (warm).

0.5.5 makes the builtin `foot` profile walk where Norwegians actually may walk, and adds
`snap_street`, so walking distance can start on the street of the searched address instead
of the nearest road (which may be a neighbour's, behind their garden):

```python
foot = mpee.Router("norway.osm.pbf.foot.pp", "norway.osm.pbf.foot.ch")   # Router.build(pbf, profile="foot")
lat, lon, d = r.snap_street(59.8790, 10.8040, "Radarveien", max_m=80)   # or None; exact name, any case
lat, lon, d = foot.snap_street(59.8790, 10.8040, "Radarveien")   # projected onto the street's nearest edge
foot.distances_from(lat, lon, candidates, max_m=3000)   # [(metres, weight_s, snap_m) | None], bounded Dijkstra
nlat, nlon, _ = foot.snap_street(59.8790, 10.8040, "Radarveien", node=True)  # the street's node nearest that point
t = foot.table([(nlat, nlon)], candidates)        # same via CH: t["distances_m"] (inf = unreachable), but slower
```

`table()` snaps to the nearest node, so start it from `snap_street(..., node=True)`: the projected point
can be nearer a node on a footpath or the neighbouring street than to the street's own nodes.
`distances_from()` snaps both ends to the two ends of the nearest edge (and of edges at most 10 m farther,
up to 4), adding the hop onto the edge and the stretch along it, plus every node at most 10 m farther than
the network (up to 8, straight hop). So a point on a street with a separately mapped sidewalk (joined only
at crossings) can use either, and a point in the middle of a long street edge can walk both ways. On the Norway foot map it takes ~1–3 ms for 1×40 where
`table()` takes ~80 ms (CH setup over the whole graph).

The foot profile takes footway, path, pedestrian, steps, living_street, residential, service,
unclassified, track, cycleway, bridleway, road and primary–tertiary (sidewalks are rarely
mapped separately); trunk unless `motorroad=yes`; motorway only with `foot=yes`. It drops
`foot=no/private/use_sidepath`, `access=private/no/military` unless `foot=yes/designated/
permissive`, and `area=yes` polygons; walkers ignore `oneway`; untagged driveways
(`service=driveway`) cost 3× in route choice so they are never a shortcut across a plot.
Car, taxi and bicycle are unchanged. The `.names` pool is now padded to 4 bytes; older files
still load (the street-node tables are then copied instead of mapped).

`table()` returns the route-choice weight (like `weight_s`); use `route()` /
`route_many()` when you need the true duration and the ferry legs.
`solve()` also accepts top-level VROOM `shipments` (pickup before delivery in
the same vehicle); stops then carry `type` and `shipment_index`.

`Router.build("map.osm.pbf", profile="car")` builds a cache from Python too
(`profile` is `car` | `bicycle` | `foot`). It **reuses an existing cache** and
returns instantly (`{"cached": True}`) unless you pass `force=True`, and it
prints build progress by default — pass `progress=False` to silence it when
driving the library from code:

```python
info = mpee.Router.build("data/region-latest.osm.pbf", progress=False)
# {'pp_path': ..., 'ch_path': ..., 'nodes': ..., 'build_secs': ..., 'cached': False}
```

(The `mpee build` CLI mirrors this: `--quiet` silences progress, `--force`
rebuilds an existing cache.)

## Real fleets: per-vehicle & per-stop constraints

For mixed fleets and constrained jobs, use `Router.solve(problem)` with a
[VROOM](https://github.com/VROOM-Project)-style problem (JSON). It exposes the
engine's full model — vehicle types, capacities, skills, time windows and
distinct start/end depots, plus per-job `prize` (prize-collecting / optional),
`release` (earliest service), `group` (visit exactly one of a set), per-vehicle
`max_trips` (multi-trip / reloading), and the solve options `max_vehicles`,
`fairness_weight` + `fairness_metric` ("duration"/"load"):

```python
import json, mpee
r = mpee.Router("data/greater-london-latest.osm.pbf.pp", "data/greater-london-latest.osm.pbf.ch")

problem = {
  "vehicles": [
    # A big van and a faster motorcycle from the same depot ([lon, lat]):
    {"id": 1, "start": {"coord": [-0.1278, 51.5074]}, "end": {"coord": [-0.1278, 51.5074]},
     "capacity": [200], "speed_factor": 1.0},
    {"id": 2, "start": {"coord": [-0.1278, 51.5074]}, "end": {"coord": [-0.0984, 51.5138]},  # ends elsewhere
     "capacity": [40], "speed_factor": 1.6, "skills": [7]},          # only this vehicle has skill 7
  ],
  "jobs": [
    {"id": 101, "location": {"coord": [-0.0837, 51.4954]}, "delivery": [5], "skills": [7]},  # → must use the skilled vehicle
    {"id": 102, "location": {"coord": [-0.1196, 51.5098]}, "delivery": [30],                 # a heavy package (weight 30)
     "time_windows": [{"start": 0, "end": 3600}]},                                           # deliver within the first hour
    {"id": 103, "location": {"coord": [-0.0890, 51.5161]}, "delivery": [12], "priority": 100},# keep this one if capacity is tight
    # ... up to tens of thousands of stops ...
  ],
}

plan = r.solve(json.dumps(problem), time_limit_s=5.0)
for route in plan["routes"]:
    print("vehicle", route["vehicle_id"], "→",
          [s["job_id"] for s in route["stops"]], f"{route['distance_km']:.1f} km")
print("unassigned:", plan["unassigned"])   # over-capacity / outside every window / unreachable
```

| Per **vehicle** | Per **stop** |
|---|---|
| `capacity` (multi-dimensional) | `delivery` / `pickup` (multi-dim package sizes / weights) |
| `skills` — which jobs it may serve | `skills` — required vehicle capability |
| `speed_factor` — e.g. a motorcycle at `1.6` | `time_windows` — allowed arrival times |
| `time_window` — the driver's shift | `service` — time spent at the stop |
| `max_travel_time` / `max_distance` / `max_tasks` | `priority` — which jobs to keep when demand > capacity |
| `breaks` — driver rests within a window | `setup` — extra time when arriving from elsewhere |
| distinct `start` / `end` locations (multi-depot) | a pickup-only stop is a `backhaul` (served after linehaul) |

`solve()` serves every job it feasibly can and returns the rest in
`unassigned` (over capacity, outside all time windows, or no road to them) —
it never invents an impossible route.

### Objectives & custom dimensions

Beyond constraints, two solve-level knobs shape *what* "best" means — both
identical to the Rust `SolverConfig` API and the JSON `options` block:

```python
# Lexicographic: strict priority order, not a weighted sum.
# "serve everyone → fewest vehicles → least cost". Levels: unassigned,
# vehicles, cost, makespan, distance.
plan = router.optimize(stops, vehicles=10, objective=["unassigned", "vehicles", "cost"])

# Custom accumulator dimension (OR-Tools-style RoutingDimension): a draining
# fuel tank that must never hit empty, with a per-arc transit (a sandboxed
# expression over distance/duration/cumul).
plan = router.optimize(stops, vehicles=5, dimensions=[
    {"name": "fuel", "transit": "distance / 10", "start": 500,
     "min": 0, "monotonicity": "non_increasing"}])
```

A `non_increasing`+`min` (or `non_decreasing`+`max`) dimension is pruned inside
the insertion probe; `soft_max`/`soft_min` + `soft_weight` turn a bound into a
penalty instead of a hard reject. Both knobs also accept the same shapes inside a
problem's `"options"` for pure-JSON drivers. The default objective is scalar
(single weighted cost), byte-identical to omitting it.

### Custom constraints in code

When the built-ins aren't enough, pass `constraints=[...]` to `solve()`: each is
a callable run on **every completed route**, receiving
`{vehicle_id, job_ids, cost, duration_s, distance_m, service_s, waiting_s}`.
Return `False` to reject the route (hard), a number to add a soft penalty, or
`None`/`True` to allow it.

```python
def keep_vip_off_overtime(route):
    if 999 in route["job_ids"] and route["duration_s"] > 6 * 3600:
        return False                 # VIP job must never sit on an overtime route
    return None

plan = router.solve(problem_json, constraints=[keep_vip_off_overtime])
```

The callable runs under the GIL on the solver's worker threads, so it suits
small/medium instances; registering any constraint also keeps the solve on the
CPU. Same hook is available natively (and faster) in Rust via
`brooom::constraint`.

> **Heads-up on callables:** a callable that raises, or returns something other
> than `bool` / number / `None`, is treated as *allow* (the exception is printed
> to stderr, once per worker thread) — a broken constraint silently stops
> enforcing rather than aborting the solve. For rules you must be able to trust,
> prefer the **DSL string** form below: it's validated up front (a bad string
> raises immediately, before any routing) and can't throw mid-solve.

**Faster: a constraint as a string.** Pass a **string** instead of a callable and
it is compiled once to native code (Python expression syntax) and run with no
per-route GIL callback — and field-only hard bounds are mirrored into the
insertion probe. No I/O or imports; just the route schema + pure builtins.

```python
plan = router.solve(problem_json, constraints=[
    "route.travel_time <= 28800",          # hard bound (mirrored into the probe)
    "250 if route.distance > 50000 else 0",# soft penalty
    "20 not in route.job_ids",             # forbid a job
])
```

Schema (times in **seconds**, distances in **metres**):
`route.{travel_time, service_time, waiting_time, setup_time, start_time,
end_time, distance, cost, duration, stop_count, job_ids}` and
`vehicle.{id, capacity, max_tasks, fixed, per_hour}`; a bool result is
feasible/infeasible, a number `> 0` is a soft penalty. Chained comparisons
(`0 < route.travel_time < 28800`) work. A malformed string raises `RuntimeError`
**before** any routing. Strings and callables can be mixed in the same
`constraints=[...]` list.

> **Three field namespaces, don't mix them up.** A *callable* receives a dict
> `route["job_ids"] / ["duration_s"] / ["distance_m"] / ["cost"] / …`; a *DSL
> string* uses attribute syntax `route.travel_time / .distance / .job_ids`; and
> the **result** of `solve()` is different again — `plan["routes"][i]["stops"][j]["job_id"]`
> for served stops and `plan["unassigned"]` as a plain list of job ids.

## Plan a work week (multi-day, multiple depots)

Model a week by giving each driver **one vehicle per day**, each bound to that
day's shift window; pin a delivery to a weekday with a matching time window.

```python
DAY = lambda k: {"start": k*86400 + 8*3600, "end": k*86400 + 18*3600}   # 08:00–18:00 on day k (Mon=0 … Fri=4)
depots = [[-0.1278, 51.5074], [-0.1300, 51.5230]]                       # two start/end points ([lon, lat])

vehicles = []
for depot in depots:
    for _driver in range(5):       # 5 drivers per depot → 10 drivers
        for k in range(5):         # Mon–Fri → one vehicle per driver per day
            vehicles.append({"id": len(vehicles) + 1,
                             "start": {"coord": depot}, "end": {"coord": depot},
                             "capacity": [1000], "time_window": DAY(k)})

# Each order is scheduled on a weekday by giving it that day's time window.
jobs = [{"id": o["id"], "location": {"coord": o["coord"]}, "delivery": [o["weight"]],
         "time_windows": [DAY(o["day"])]} for o in my_orders]

plan = r.solve(json.dumps({"vehicles": vehicles, "jobs": jobs}), time_limit_s=5.0)
```

Every driver starts and ends at their own depot, deliveries land on their
scheduled day, and each route stays inside the 8-hour shift. Drop a job's
`time_windows` to let the optimizer place it on whatever day is cheapest.

---

## Build from source (development)

`pip install mpee` needs no toolchain. To build the extension from a checkout,
**activate a venv first** — `maturin develop` fails without an active one:

```bash
cd crates/mpee-py
python3 -m venv venv && source venv/bin/activate    # ← activate BEFORE maturin
pip install maturin
maturin develop --release                            # builds + installs `mpee`
```

Cross-platform wheels are built in CI with maturin (see the repo).
`examples/flask_app.py` shows serving the solver over a Flask HTTP API
(`pip install flask && python3 examples/flask_app.py`).

---

## How it works

`pip install mpee` ships a compiled Rust extension (`mpee._mpee`) plus a
thin Python CLI. All routing and optimization run **in-process** — the map
cache is memory-mapped, so opening it is near-instant and peak RAM stays
low. Nothing is sent to a server.

**MPEE** stands for **Morten Punnerud-Engelstad Engine**. MIT licensed.
Source: [github.com/punnerud/mpee](https://github.com/punnerud/mpee).

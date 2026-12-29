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
- 🗺️ **Bring your own area** — any OpenStreetMap extract sized to where you operate: a city, a region, a country, or [several countries joined](#several-countries).
- 🔁 **Drop-in for OSRM** — the same HTTP API, `osrm-*` tools and Python module (`from mpee import osrm`), on the same maps. [Jump to it](#instead-of-osrm).
- ⚡ **Fast & small** — a Rust engine (CH routing + `brooom` VRP solver) on all CPU cores, with optional GPU use (`use_gpu=True`); the engine itself is under ~50 MB (the map cache scales with the area).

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

Only the command line, on a Mac or Linux, with [Homebrew](https://github.com/punnerud/homebrew-mpee) or
[a script](https://github.com/punnerud/mpee/blob/main/install.sh) that puts it in `~/.local`:

```bash
brew install punnerud/mpee/mpee
curl -fsSL https://punnerud.github.io/mpee/install.sh | sh
```

Or with [apt](https://github.com/punnerud/mpee-apt), on Debian 12, Ubuntu 20.04 or newer:

```bash
curl -fsSL https://punnerud.github.io/mpee-apt/key.asc | sudo tee /usr/share/keyrings/mpee.asc > /dev/null
echo "deb [signed-by=/usr/share/keyrings/mpee.asc] https://punnerud.github.io/mpee-apt stable main" | sudo tee /etc/apt/sources.list.d/mpee.list
sudo apt update && sudo apt install mpee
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
hush progress). Caches built by an older version with different routing rules
are rebuilt automatically.

**What a car route respects:** one-ways, `no_*`/`only_*` turn restrictions (via
a node or a way), access tags (private/destination roads are used to reach an
address on them, never to cut through), and barriers such as bollards. It turns
round only at dead ends and closed barriers, not in the middle of a road or at a
stop, unless there is no other way on. Travel times assume 80 % of the
speed limit plus a short wait at signals, like OSRM's car profile. **Ferry
timetables** are not modelled: a crossing takes the `duration` in OSM.

A [`.profile` file](https://github.com/punnerud/mpee/tree/main/docs/profiles) in
place of `car` can say more: height, weight and other measures of a lorry, the
time it drives (`at = Tu 08:00`, for `:conditional` rules), and what turns take
(`turn_delay = 7.5`, as in OSRM's car profile; it makes the map larger).

**Traffic** has to come from
you: MPEE has no source of its own, but takes measured speeds
(`mpee osrm-contract --segment-speed-file`, or while running
`mpee osrm-routed --live 60 --live-speeds now.csv`) and learns from your vehicles'
reported positions (`--live 60`).

> **Download the area you operate in — not the whole world.** The cache scales
> with map area: a city ≈ tens of MB, a whole country ≈ gigabytes (Norway ≈ 3
> GB). Pick the OSM extract that matches your operating area — a Geofabrik
> region, a [BBBike](https://download.bbbike.org/osm/) city box, or
> `osmium extract --bbox …`. `build` deletes the intermediate `.csr` by default
> (`--keep-csr` keeps it for fast rebuilds).

### Several countries

```bash
mpee join nordic norway-latest.osm.pbf sweden-latest.osm.pbf   # both built first
mpee route 59.9110,10.7500 59.3293,18.0686 --cache nordic
```

or `mpee.Router.join([...], "nordic")`. The joined map is used like any other.
Routes cross the border wherever that is faster, while work within one country
leaves the other's part on disk: a 1000 × 1000 table of Norwegian stops takes
about 455 MB of memory with or without Sweden. Building a country needs far more
(about 5.5 GB for Norway).

The larger roads of the whole world also fit in one map (30 GB, made on a laptop
with 36 GB of memory), and joined with a full map of your own country it takes
you anywhere there is a road or a car ferry:
[how](https://github.com/punnerud/mpee#the-whole-world).

## 2. Route from A to B

```bash
mpee route 51.5080,-0.1281 51.5138,-0.0984 --cache data/greater-london-latest.osm.pbf
```
```
distance: 2.48 km
duration: 6.7 min
from (snapped): (51.50753, -0.12801)  [52 m from input]
to   (snapped): (51.51328, -0.09844)  [58 m from input]
```

## 3. Optimize a delivery run over many stops

```bash
# stops.txt: one "lat,lon" per line (or a JSON [[lat,lon], …])
mpee optimize --stops stops.txt --vehicles 5 --capacity 20 \
    --cache data/greater-london-latest.osm.pbf
```
```
stops: 50  vehicles used: 3/5  unassigned: 0
total: 106.8 km, 264 min  (solved in 4.8s)
  vehicle 2: 20 stops, 41.9 km, 103 min
  vehicle 4: 10 stops, 28.5 km, 71 min
  vehicle 5: 20 stops, 36.5 km, 91 min
```

Tune the fleet with `--vehicles` and `--capacity`; bound the search with
`--time SECONDS`; pin the depot with `--depot LAT,LON` (defaults to the
centroid of the stops).

## 4. Geocoding — streets *and* house numbers

`mpee build` writes two small sidecars for this next to the cache, which you can
delete if you only need routes: `.names`
(street names) and `.addr` (house numbers, from OSM `addr:*` nodes, building
centroids, and interpolation ways). The same area then answers address ⇄
coordinate lookups — offline, with **no separate index**. Reverse reuses the
routing snap; forward scans the area's distinct street names, then the matched
street's numbers.

```bash
# coordinate → nearest full address (house number when available)
mpee reverse 51.52376,-0.15847 --cache data/greater-london-latest.osm.pbf
#  → Baker Street 221B, NW1 6XE London

# "Street number" → coordinate (the number is split off automatically)
mpee geocode "Baker Street 221B" --cache data/greater-london-latest.osm.pbf
#  → Baker Street 221B, NW1 6XE London
#  → 51.523762,-0.158474
# a missing number returns the nearest one on the street, flagged "(approx)".

# street only (no number) → street-level coordinate, as before
mpee geocode "Baker Street" --cache data/greater-london-latest.osm.pbf
#  → 51.516361,-0.154911

# where two streets cross → one LAT,LON per shared node (may be several)
mpee crossing "Oxford Street" "Regent Street" --cache data/greater-london-latest.osm.pbf
#  → Oxford Street × Regent Street: 4 match(es)   (Oxford Circus)
#  → 51.515293,-0.142072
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

# Several stops in order. Each leg continues in the direction the last one
# arrived: no U-turn at a stop unless it is at a dead end.
trip = r.route_via([(51.5080, -0.1281), (51.5138, -0.0984), (51.5055, -0.0754)])
print(f"{trip['distance_km']:.2f} km", [leg["duration_min"] for leg in trip["legs"]])

# Optimize 50 deliveries across 5 vehicles.
stops = [(51.51, -0.12), (51.49, -0.10), ...]   # your (lat, lon) list
plan = r.optimize(stops, vehicles=5, capacity=20, time_limit_s=5.0)  # at most: 5 stops take 0.2 s
print(plan["total_distance_km"], "km over", plan["vehicles_used"], "vehicles")
for route in plan["routes"]:
    for stop in route["stops"]:
        print(route["vehicle_id"], stop["order"], stop["lat"], stop["lon"])

# Other helpers:
r.snap(51.50, -0.12)          # nearest routable road node
r.table(stops)                # full N×N duration + distance table
r.bbox()                      # coverage of the loaded map

# table() and optimize() price each leg on its own, so they don't include the
# occasional loop needed to avoid turning round at a stop. Pass a planned
# route's stops to route_via() for the path and time actually driven.

# Geocoding (offline, if a .names sidecar was built — see CLI section 4):
r.reverse(51.5080, -0.1281)                  # → "Trafalgar Square 60-61, WC2N 5DS London" (or None)
r.geocode("Baker Street")                    # → {"name": ..., "lat": ..., "lon": ...} (or None)
r.geocode("Munkegata", near=(63.43, 10.40))  # multi-city: nearest match to the point
r.intersection("Oxford Street", "Regent Street")  # → [{"lat": ..., "lon": ...}, ...] crossings
r.intersection("Prinsens gate", "Kongens gate", near=(63.43, 10.40), radius_km=5)
r.has_names()                                # → True if geocoding is available
```

`Router.build("map.osm.pbf", profile="car")` builds a cache from Python too
(`profile` is `car` | `bicycle` | `foot`, or a path to a `.profile` file). It **reuses an existing cache** and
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

### Lorries and vans in one plan

Vehicles that take other roads get a map of their own, by their `profile`:

```python
van   = mpee.Router("norway.osm.pbf.pp", "norway.osm.pbf.ch")
lorry = mpee.Router("lorry.osrm.pp", "lorry.osrm.ch")
# Made by: mpee osrm-extract -p lorry.profile -o lorry.osrm norway.osm.pbf && mpee osrm-contract lorry.osrm
plan  = van.solve(problem, profiles={"lorry": lorry})      # for {"id": 1, "profile": "lorry", ...}
```

Or let the vehicle be described on the spot, and the map be made the first time it is needed:

```python
from mpee import osrm
engine = osrm.OSRM("norway.osrm", vehicles="norway.osm.pbf", vehicle_names={"lorry": "height:3.8,weight:18,hgv:true"})
engine.Query("/route/v1/driving/10.75,59.91;5.32,60.39?vehicle=lorry,weight:40")
engine.Optimize(problem)
```

What a vehicle can be described by is in [`docs/osrm.md`](https://github.com/punnerud/mpee/blob/main/docs/osrm.md#the-vehicle-in-the-request).

### Travel times from another service

`mpee.solve` plans without a map of your own. The travel times come from Google,
an OSRM server, or a function you write for any other API:

```python
import mpee

problem = {"vehicles": [{"id": 1, "start": [10.75, 59.91], "end": [10.75, 59.91]}],
           "jobs": [{"id": 1, "location": [10.79, 59.93]}, {"id": 2, "location": [10.70, 59.92]}]}

mpee.solve(problem, "osrm", url="http://localhost:5000")
mpee.solve(problem, "google", key=key, departure=monday_at_eight)   # with traffic

def times(origin, destinations):              # places are [lon, lat]
    return [seconds(origin, d) for d in destinations]     # None: no road there
mpee.solve(problem, times)                    # or give back (seconds, metres)
```

The answer is in VROOM's form, and `pairs_asked` tells how many travel times it
took. With more than 32 places only the pairs the solver mostly needs are asked for
and the rest are estimated from them, since such services charge by the pair;
`all_pairs=True` asks for them all, as is always done with OSRM unless told otherwise.
From the shell: `mpee solve problem.json --times google --key-file key.txt`.

Google's terms don't allow travel times to be kept, and `mpee.solve` doesn't. Google
has only been tried against a stand-in that answers the way its documentation says.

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
scheduled day, and each route stays inside the shift. Drop a job's
`time_windows` to let the optimizer place it on whatever day is cheapest.

---

## Instead of OSRM

Have something written for [OSRM](https://project-osrm.org)? It keeps working,
with the same requests and the same form of answers. A cache from `mpee build`
is already a map for it.

```python
from mpee import osrm                              # was: import osrm

engine = osrm.OSRM("data/greater-london-latest.osm.pbf")
A, B = (-0.1281, 51.5080), (-0.0984, 51.5138)      # (lon, lat) here, as in OSRM
engine.Route(osrm.RouteParameters(coordinates=[A, B], steps=True))
engine.Table(osrm.TableParameters(coordinates=[A, B]))
```

`Nearest`, `Match`, `Trip` and `Tile` are there too. So are the server and the
other tools, with OSRM's own options:

```bash
mpee osrm-extract -p car.lua london.osm.pbf && mpee osrm-contract london.osrm
mpee osrm-routed london.osrm                       # http://127.0.0.1:5000
curl 'http://127.0.0.1:5000/route/v1/driving/-0.1281,51.5080;-0.0984,51.5138'
```

Beyond OSRM, on the same engine:

```python
m = engine.Matrix(places)                          # stays compressed in memory
m[0, 1]; m[0]; m.save("seconds.mtz")               # one cell; a row; a file
engine.Isochrone(A, contours=(300, 600))           # GeoJSON: how far in 5 and 10 min
engine.Optimize({"vehicles": [{"id": 1, "start": A, "end": A}],
                 "jobs": [{"id": 1, "location": B}]}, time_limit=1)
```

Large tables are where it gains most: 1000 × 1000 places in London took 58 ms
against 1.1 s for OSRM 6.0. Most other requests are faster too; a few, such as
alternative routes, are a draw. Turns have a price by angle only with
`turn_delay` in a `.profile` file, and Lua profiles other than the stock ones are not supported.
**[Guide, all measurements and differences](https://github.com/punnerud/mpee/blob/main/docs/osrm.md)**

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

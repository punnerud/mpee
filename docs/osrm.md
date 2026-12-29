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
| Vehicle described in the request | `vehicle=height:4,weight:18,hgv:true` on any of them | `OSRM(…, vehicles="map.osm.pbf")` | `mpee_vehicles` |
| Plan vehicles' routes (VROOM problem in, solution out) | `POST /optimize/v1/driving?time_limit=5` | `Optimize` | `mpee_optimize` |
| Matrix that stays compressed, without loss | `/matrix/v1/driving/{coordinates}?annotations=duration` | `Matrix` | `mpee_matrix_pack`, `mpee_packed_row` |
| Matrix bigger than memory, in blocks | – | `Router` ([mpee](../crates/mpee-py/)) | `mpee_matrix_stream` |
| How far in 5, 10, 15 minutes | `/isochrone/v1/driving/{lon},{lat}?contours=300,600,900` | `Isochrone` | `mpee_query` |
| Address or street → place | `/geocode/v1/driving/{text}?near={lon},{lat}` | `Geocode` | `mpee_query` |
| Place → address | `/reverse/v1/driving/{lon},{lat}` | `Reverse` | `mpee_query` |
| Where two streets cross | `/crossing/v1/driving/{street};{street}` | `Query` | `mpee_query` |
| Learn travel times from vehicles | `/live/v1/report/driving/{lon},{lat},{seconds};…` | – | – |

Learning needs `osrm-routed --live 60`: every 60 seconds, if there is news, a new
hierarchy is made beside the map as built and taken into use. Half of a delay
is forgotten in ten minutes. `/live/v1/status/driving` tells what is known.

Speeds measured by others go in a file: `osrm-routed --live 60 --live-speeds now.csv`,
with `from,to,speed` on every line as for `--segment-speed-file` (OSM node ids, km/h,
0 for closed). It is read again when it changes, and holds until it changes again;
what vehicles report comes on top. Fetch it with whatever you like, and put it in
place in one go: `curl -so new.csv "$URL" && mv new.csv now.csv`.

### The vehicle in the request

`osrm-routed map.osrm --vehicles map.osm.pbf` adds `vehicle=` to every service. It takes
what a [`.profile` file](profiles/) does, with `:` for `=` and `,` between:
`height`, `width`, `length`, `weight`, `axleload`, `hgv`, `top_speed`, `at`, `turn_delay`,
`avoid` (an area, spaces as `%20` in a URL: `avoid:10.73 59.91 10.76 59.91 10.75 59.93`), `block track`,
`speed motorway:80` and so on; toll roads and ferries go as in OSRM, with `&exclude=toll`. `--vehicle lorry=lorry.profile` gives a kind a name, and
`vehicle=lorry,height:4.2` changes something about it. What isn't mentioned is as for the
map itself.

- The first request for a kind waits while its map is made beside the first one; the
  rest don't. The map is found again after a restart, and made anew if the
  `.osm.pbf` or the file behind the name changes.
- `--max-vehicles` [8] is how many kinds there may be maps for. The next one gets
  `TooBig`, so nobody can fill the disk by asking.
- In `/optimize`, a vehicle's `profile` is read the same way. `car`, `driving`, `bike`, `foot`
  and the like mean the map itself.
- Live traffic (`--live`) counts on the map itself only, not on these.
- Not with `--shared-memory`.

### Traffic from road authorities

`--live-from` reads what they publish themselves, in DATEX II version 3: travel times
between places, and roads closed right now. It may be given several times, with
addresses or files, packed with gzip or not. The Netherlands, open to everyone:

```bash
osrm-routed --live 60 netherlands.osrm \
  --live-from https://opendata.ndw.nu/reistijden_meetgegevens.xml.gz \
  --live-from https://opendata.ndw.nu/reistijden_configuratie_meetlocaties.xml.gz \
  --live-from https://opendata.ndw.nu/tijdelijke_verkeersmaatregelen_afsluitingen.xml.gz
```

Norway gives out a user name and password
([free](https://www.vegvesen.no/en/fag/technology/open-data/a-selection-of-open-data/what-is-datex/get-access/));
put `datex-server-get-v3-1.atlas.vegvesen.no user password` in a file only you can read:

```bash
osrm-routed --live 60 --live-login logins.txt norway.osrm \
  --live-from https://datex-server-get-v3-1.atlas.vegvesen.no/datexapi/GetSituation/pullsnapshotdata
```

The lines are matched to the map's roads once and remembered. A feed is only fetched
again when it has changed, and where the measuring places are at most once an hour. If
it can't be reached, travel times hold for an hour and closures for as long as they
were to last. Changes under 10 % are let be, so that the map isn't worked out anew for
nothing. `/live/v1/status/driving` tells how much was found.

On the map of Utrecht on an evening in December, 4,900 travel times gave a speed to
55,000 stretches of road, in 7 seconds of processor time the first time. On 1,337 of the
measured stretches MPEE was off by 21 % (median) without and 0.4 % with; that shows they
end up on the right roads, not how well the rest of the map is known.

Left out: lines it can't tell which road they are, closed lanes and carriageways, and
what is closed only to some vehicles. **A road that is closed may therefore still be
used**: of the closures in the Norwegian authority's own example, 88 of 111 found their
road, and the others are counted in the status as `roads_not_found`. Norway's server
itself has not been tried, only its examples. Its travel times
are being [phased out](https://dataut.vegvesen.no/en/dataset/reisetider) through 2027;
closures and roadworks go on.

Planning has no detour by way of text: the solver gets its travel times from
the N×N engine that answers `table`, block by block.

### Compressed matrices

The N×N engine can hand its rows straight to [matcodec](../crates/matcodec/):
the table is packed as it is computed and never exists as a whole. What comes
out is an `.mtz` file, in whole seconds (or metres), that gives any row or cell
back exactly while the rest stays packed. From the command line, for a file of
places with `longitude,latitude` on every line:

```bash
osrm-matrix london.osrm places.txt seconds.mtz     # --distance for metres
brooom --matrix-mtz seconds.mtz -i problem.json    # plan with it, no map needed
```

```python
m = engine.Matrix(places)          # also osrm.CompressedMatrix.open("seconds.mtz")
m[3, 17]; m[3]; m.save("seconds.mtz")
```

Random places in Greater London, seconds, all cores of a busy laptop:

| Places | Time | As 32-bit numbers | `.mtz` | Most memory used |
|--:|--:|--:|--:|--:|
| 1 000 | 0.4 s | 4 MB | 1.1 MB | 153 MB |
| 5 000 | 4.9 s | 100 MB | 14.5 MB | 505 MB |
| 20 000 | 38 s | 1 600 MB | 214 MB | 448 MB |

Metres have less of a pattern: 2.4 to 3.4 times smaller instead of 3.6 to 7.5.

## Speed

Greater London, car, both servers over HTTP on the same MacBook (Apple M3 Pro),
requests one at a time and the same for both; OSRM with CH. Medians in
milliseconds, and processor time per request; the middle one of three runs. The
machine was busy with other work throughout, which upsets the clock more than
the processor time: take differences below 20 % for a draw.

| Request | OSRM | MPEE | OSRM, CPU | MPEE, CPU |
|---|--:|--:|--:|--:|
| `nearest` | 0.13 | **0.06** | 0.09 | 0.02 |
| `route`, no geometry | 0.62 | 0.57 | 0.52 | **0.36** |
| `route`, default | 1.07 | **0.64** | 0.84 | 0.44 |
| `route`, steps, annotations, full geometry | 2.13 | **1.70** | 2.03 | 1.53 |
| `route`, 3 alternatives | 1.68 | 1.88 | 1.50 | 1.55 |
| `route`, 10 stops all over London | 6.76 | 6.87 | 5.83 | 6.17 |
| `route`, 10 stops in one area | 1.96 | **0.93** | 1.80 | 0.80 |
| `match`, 20 fixes | 1.91 | 2.30 | 1.93 | 1.73 |
| `match`, 200 fixes | 15.1 | **5.7** | 14.8 | 8.7 |
| `trip`, 9 places | 9.7 | **6.2** | 10.3 | 5.2 |
| `trip`, 50 places | 19.4 | 19.0 | 18.7 | 16.0 |
| `table` 10 × 10 | 3.59 | **2.33** | 3.03 | 1.50 |
| `table` 100 × 100 | 26.6 | **6.2** | 26.5 | 8.8 |
| `table` 1000 × 1000 | 1135 | **58** | 515 | 128 |

Alternatives, stops far apart and short traces are draws; the rest is faster.

The same comparison on one of GitHub's machines (Linux x86-64, 4 processors,
nothing else running), as anyone can
[repeat](../.github/workflows/benchmark.yml):

| Request | OSRM | MPEE | OSRM, CPU | MPEE, CPU |
|---|--:|--:|--:|--:|
| `nearest` | 0.15 | **0.07** | 0.13 | 0.02 |
| `route`, no geometry | 0.66 | **0.31** | 0.62 | 0.25 |
| `route`, default | 0.79 | **0.35** | 0.73 | 0.28 |
| `route`, steps and full geometry | 2.47 | **1.87** | 1.82 | 1.20 |
| `route`, 3 alternatives | 1.32 | **0.88** | 1.53 | 0.83 |
| `route`, 10 stops far apart | 5.56 | 5.72 | 5.37 | 5.67 |
| `route`, 10 stops near each other | 2.30 | **1.31** | 2.33 | 1.30 |
| `trip`, 9 places | 9.51 | **4.83** | 9.37 | 4.73 |
| `table` 10 × 10 | 2.69 | **1.40** | 2.63 | 1.43 |
| `table` 100 × 100 | 28.50 | **6.39** | 27.17 | 10.17 |

Making the map took 92 s and 873 MB with OSRM, 14 s and 930 MB with MPEE. The
machines differ from run to run; in the one before, stops far apart took MPEE a
fifth longer than OSRM, and the rest came out the same way as here.

About the traces in the first table:
The traces follow real routes, a fix every 25 to 40 m with 5 m of noise. Both
servers matched every one in one piece; the lengths agree within 1 % for 274 of
the 300 short ones, and within 5 % for 296.

Tables and long traces may use several cores in MPEE; OSRM uses one per request.

Memory of the serving process: 269 MB against 248 MB, not counting mapped files,
of which MPEE keeps more in view (548 against 304 MB resident in all). On disk
the map is larger: about 530 MB, and 235 MB more for each kind of road that
requests may `exclude` (`osrm-contract --exclude ""` leaves those out). OSRM's
files take 256 MB.

## Differences

The roads chosen need not be OSRM's. Both take the fastest way by their own
estimate, and the estimates differ a little.

- **Turns** have no price of their own with `car.lua`. Banned turns, signals and
  U-turns count; the angle only with `turn_delay = 7.5` in a `.profile` file.
- `--turn-penalty-file` is refused, and so are Lua profiles other than the stock
  ones. Speeds and rules of your own go in a
  [`.profile` file](profiles/), measured speeds in `--segment-speed-file`.
- `weight` is the duration, and `weight_name` says `duration`.
- Directions follow simpler rules, so some steps are split or worded otherwise.
- Conditional restrictions (`:conditional`) count only with a `.profile` file that
  says when: `at = Tu 08:00`. `--parse-conditional-restrictions` does nothing.
- `match` can report other `alternatives_count`s and `confidence`s.
- Hints are only good for the map and the program that made them.

What was compared: 60 requests on London covering every service and option, and
the tests of OSRM's own Python bindings, of which 71
of 74 pass. The other three expect MLD data to be refused by CH, a hook inside
OSRM's own extension module, and a tile of an exact number of bytes.

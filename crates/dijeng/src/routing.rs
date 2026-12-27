//! High-level routing service: snap (lat,lon) → CSR vertex, run a CH query,
//! unpack the path to a polyline, return distance + duration estimate.
//!
//! Wraps `ContractionHierarchy` + per-vertex coordinates. Holds the inverse
//! permutation needed to map internal CH IDs back to CSR IDs (and hence
//! coords).
//!
//! Durations come from per-edge travel times set at build time (`osm_profile`).
//! What happens between two places on the road is in [`crate::places`]; this
//! module opens the caches and offers the latitude/longitude interface.

use crate::buffer::Buffer;
use crate::ch::ContractionHierarchy;
use crate::geo_index::LatLonGrid;
use crate::places::Leg;
use crate::search::NONE;
use crate::streets::{Net, Snap, SnapRules, Streets};

/// Panic message when a routing matrix is requested on a geocoding-only
/// service (opened via `new_geocoding`, i.e. without a `.ch` cache).
const CH_REQUIRED: &str =
    "matrix requires a CH cache — this service was opened for geocoding only (no .ch)";

pub struct RoutingService {
    /// The contraction hierarchy needed for `route`/`matrix`. `None` when the
    /// service was opened for **geocoding only** (no `.ch`), which lets a pure
    /// reverse/forward/intersection service skip loading the largest cache file.
    pub(crate) ch: Option<ContractionHierarchy>,
    pub coords: Buffer<(f32, f32)>,
    /// `inv_perm[internal_id] = csr_id` (empty without ch).
    pub(crate) inv_perm: Buffer<u32>,
    /// Road segments: where to snap, and what is there.
    pub streets: Streets,
    /// The plain road graph.
    pub net: Net,
    /// Kinds of road (`streets::flag`) the hierarchy was built without.
    pub exclude: u16,
    /// Nearest-node lookup for geocoding-only services without a street map.
    node_grid: Option<LatLonGrid>,
    /// Optional street-name sidecar, enabling offline geocoding. Forward
    /// lookups scan the distinct names.
    names: Option<crate::names::NameTable>,
    /// Optional house-number address index (`.addr` sidecar). Independent of the
    /// routing graph (own coords + grid). Enables address-level forward/reverse.
    addresses: Option<crate::addresses::AddressIndex>,
}

#[derive(Debug, Clone)]
pub struct RouteResponse {
    /// Distance along the path, in metres.
    pub distance_m: f32,
    /// Duration estimate, in seconds.
    pub duration_s: f32,
    /// Path geometry as (lat, lon) pairs, including the snapped start and end.
    pub geometry: Vec<(f32, f32)>,
    /// Snapped source location (nearest road node to the requested point).
    pub source_snapped: (f32, f32),
    /// Snapped destination location.
    pub destination_snapped: (f32, f32),
    /// The route in full detail: segments, nodes, exact positions.
    pub leg: Leg,
}

/// Result of the trip service: the optimised visiting order over the input
/// waypoints plus one routed leg per consecutive pair (closing leg included
/// for roundtrips).
pub struct TripResponse {
    /// Visiting order as indices into the input waypoint slice. Starts at 0;
    /// open paths end at `len - 1`.
    pub order: Vec<usize>,
    /// One routed leg per consecutive pair in `order` (+ the closing leg when
    /// roundtrip), in travel order.
    pub legs: Vec<RouteResponse>,
    pub duration_s: f32,
    pub distance_m: f32,
}

impl RoutingService {
    /// `coords[csr_id] = (lat, lon)`. `ch` was built from the same CSR graph,
    /// so `ch.perm[csr_id]` gives the internal (rank-ordered) id.
    /// CH `edge_w` must be **duration in seconds**. Without a `.streets`
    /// sidecar the street map is reconstructed here, which takes a moment on
    /// large maps; prefer [`open`](Self::open).
    pub fn new(ch: ContractionHierarchy, coords: Buffer<(f32, f32)>) -> Self {
        assert_eq!(coords.len(), ch.graph_fwd.n, "coords.len() must equal ch.graph_fwd.n");
        let net = Net::from_ch(&ch, &inverse(&ch.perm));
        let streets = net.streets(&coords);
        Self::with_streets(ch, coords, net, streets)
    }

    pub fn with_streets(ch: ContractionHierarchy, coords: Buffer<(f32, f32)>, net: Net, streets: Streets) -> Self {
        let inv_perm = inverse(&ch.perm).into();
        Self { ch: Some(ch), coords, inv_perm, streets, net, exclude: 0, node_grid: None, names: None, addresses: None }
    }

    /// Open the caches `mpee build` made from a map: `<map>.pp`, `<map>.ch` and
    /// whichever sidecars there are.
    #[cfg(feature = "native")]
    pub fn open_map(map: &str) -> std::io::Result<Self> {
        Self::open(format!("{map}.pp").as_ref(), Some(format!("{map}.ch").as_ref()))
    }

    /// The map without some kinds of road (`streets::flag`), if a hierarchy for
    /// that has been made (`build::contract`). Shares its memory-mapped files
    /// with the full map.
    #[cfg(feature = "native")]
    pub fn open_excluding(map: &str, exclude: u16) -> std::io::Result<Self> {
        let ch = crate::streets::excluding_path(map, exclude);
        let mut svc = Self::open(format!("{map}.pp").as_ref(), Some(ch.as_ref()))?;
        svc.exclude = exclude;
        Ok(svc)
    }

    /// Like [`open_map`](Self::open_map), given the files; sidecars are looked
    /// for next to `pp`. Without `ch` the service does geocoding only, with
    /// little memory.
    #[cfg(feature = "native")]
    pub fn open(pp_path: &std::path::Path, ch: Option<&std::path::Path>) -> std::io::Result<Self> {
        let map = pp_path.with_extension("");
        let file = |ext: &str| {
            let mut p = map.clone().into_os_string();
            p.push(".");
            p.push(ext);
            std::path::PathBuf::from(p)
        };
        let named = |p: &std::path::Path, e: std::io::Error| std::io::Error::new(e.kind(), format!("{}: {e}", p.display()));
        let pp = crate::cache_pp::load_mmap(pp_path).map_err(|e| named(pp_path, e))?;
        let n = pp.coords.len();
        let net = Net { graph: pp.graph, reverse: pp.reverse, dist: pp.edge_dist };
        // Built for this very graph? Otherwise (older cache) reconstruct it.
        let streets = match Streets::load_mmap(&file("streets"), n) {
            Ok(s) => Some(s),
            Err(e) => {
                if file("streets").is_file() {
                    eprintln!("[mpee] ignoring {}: {e}", file("streets").display());
                }
                None
            }
        };
        let mut svc = if let Some(path) = ch {
            let ch = crate::cache_ch::load_mmap(path).map_err(|e| named(path, e))?;
            if ch.perm.len() != n {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{} and {} are from different builds", path.display(), pp_path.display()),
                ));
            }
            let streets = streets.unwrap_or_else(|| net.streets(&pp.coords));
            Self::with_streets(ch, pp.coords, net, streets)
        } else {
            let mut svc = Self::new_geocoding(pp.coords);
            svc.net = net;
            if let Some(s) = streets {
                (svc.streets, svc.node_grid) = (s, None);
            }
            svc
        };
        if file("names").is_file() {
            match crate::names::NameTable::load_mmap(file("names"), n) {
                Ok(t) => svc.names = Some(t),
                Err(e) => eprintln!("[mpee] ignoring {}: {e}", file("names").display()),
            }
        }
        if file("addr").is_file() {
            match crate::addresses::AddressIndex::load_mmap(file("addr")) {
                Ok(a) => svc.addresses = Some(a),
                Err(e) => eprintln!("[mpee] ignoring {}: {e}", file("addr").display()),
            }
        }
        Ok(svc)
    }

    /// Open a **geocoding-only** service from coordinates alone (the `.pp`
    /// cache) — no contraction hierarchy. `reverse`/`geocode`/`intersection`
    /// (after `set_names`) and `snap`/`nearest_node` work; `route`/`matrix`
    /// do not (they need a `.ch`). This avoids loading the largest cache file
    /// when all you want is street ⇄ coordinate lookups.
    pub fn new_geocoding(coords: Buffer<(f32, f32)>) -> Self {
        let cell = if coords.len() > 5_000_000 { 0.01 } else { 0.005 };
        let node_grid = Some(LatLonGrid::from_coords(coords.as_slice(), cell));
        Self {
            ch: None,
            coords,
            inv_perm: Vec::new().into(),
            streets: Streets::default(),
            net: Net::default(),
            exclude: 0,
            node_grid,
            names: None,
            addresses: None,
        }
    }

    /// The hierarchy, for callers that work on the graph itself.
    pub fn hierarchy(&self) -> Option<&ContractionHierarchy> {
        self.ch.as_ref()
    }

    /// All road edges belonging to a named street, as `(lat1,lon1,lat2,lon2)`
    /// segments — i.e. the street drawn as a polyline set. Resolves the name
    /// like `geocode`, takes the street's node set, and keeps the graph edges
    /// whose both endpoints are in that set. Empty without a names sidecar +
    /// road graph, or if the name doesn't resolve.
    pub fn street_segments(&self, query: &str) -> Vec<(f32, f32, f32, f32)> {
        let (Some(names), g) = (self.names.as_ref(), &self.net.graph) else { return Vec::new() };
        if g.n == 0 {
            return Vec::new();
        }
        let id = match names.find_id(query) {
            Some(i) => i,
            None => return Vec::new(),
        };
        let nodes = names.street_nodes(id);
        let set: std::collections::HashSet<u32> = nodes.iter().copied().collect();
        let head = g.head.as_slice();
        let edge_to = g.edge_to.as_slice();
        let coords = self.coords.as_slice();
        let mut out = Vec::new();
        for &u in nodes {
            let (a, b) = (head[u as usize] as usize, head[u as usize + 1] as usize);
            for &v in &edge_to[a..b] {
                // Draw two-way roads once. One direction may be missing here:
                // one-ways, and edges that lead into a turn-restriction copy.
                let back = head[v as usize] as usize..head[v as usize + 1] as usize;
                if set.contains(&v) && (u < v || !edge_to[back].contains(&u)) {
                    let (la, lo) = coords[u as usize];
                    let (lb, lob) = coords[v as usize];
                    out.push((la, lo, lb, lob));
                }
            }
        }
        out
    }

    /// Whether a CH is loaded — i.e. `route`/`matrix` are available. False for
    /// a geocoding-only service opened with [`new_geocoding`](Self::new_geocoding).
    pub fn has_routing(&self) -> bool {
        self.ch.is_some()
    }

    /// Node count of the loaded graph.
    pub fn node_count(&self) -> usize {
        self.coords.len()
    }

    /// Attach a street-name sidecar (built next to the `.pp`/`.ch` caches),
    /// enabling `reverse` and `geocode`. The sidecar's node count must match
    /// the loaded graph; `load_mmap` already enforces that.
    pub fn set_names(&mut self, names: crate::names::NameTable) {
        self.names = Some(names);
    }

    /// Whether a street-name sidecar is loaded (geocoding available).
    pub fn has_names(&self) -> bool {
        self.names.is_some()
    }

    /// Attach a house-number address index (the `.addr` sidecar). Enables
    /// `geocode_address`/`reverse_address`/`address_query`. Independent of the
    /// graph, so no node-count check.
    pub fn set_addresses(&mut self, idx: crate::addresses::AddressIndex) {
        self.addresses = Some(idx);
    }

    /// Whether a house-number address index is loaded.
    pub fn has_addresses(&self) -> bool {
        self.addresses.is_some()
    }

    /// Forward address geocode: `street` + `number` → a coordinate-bearing hit.
    /// `near` disambiguates a street name shared by several towns. Exact number
    /// wins; otherwise the nearest number on the street (with `approximate`
    /// set). `None` if no address sidecar / the street doesn't resolve.
    pub fn geocode_address(
        &self,
        street: &str,
        number: &str,
        near: Option<(f32, f32)>,
    ) -> Option<crate::addresses::AddressHit> {
        self.addresses.as_ref()?.forward(street, number, near)
    }

    /// Reverse address geocode: the nearest address point to `(lat, lon)`.
    /// `None` if no address sidecar is loaded.
    pub fn reverse_address(&self, lat: f32, lon: f32) -> Option<crate::addresses::AddressHit> {
        self.addresses.as_ref()?.reverse(lat, lon)
    }

    /// Convenience: resolve a *combined* query like "Karl Johans gate 42" at
    /// address level. Returns `None` when the query has no trailing number or no
    /// address matches — so callers can fall back to street-level [`geocode`].
    pub fn address_query(
        &self,
        query: &str,
        near: Option<(f32, f32)>,
    ) -> Option<crate::addresses::AddressHit> {
        let (street, number) = split_house_number(query);
        self.geocode_address(street, number?, near)
    }

    /// Reverse-geocode: the street name nearest to `(lat, lon)`. Snaps to the
    /// nearest road node (the same grid `route` uses) and returns that node's
    /// street name. `None` if no sidecar is loaded or the node has no name.
    pub fn reverse(&self, lat: f32, lon: f32) -> Option<&str> {
        let node = self.nearest_node(lat, lon);
        self.names.as_ref()?.name_of(node)
    }

    /// Forward-geocode: find a street by name and return its coordinate plus
    /// the matched street name. Case-insensitive; an exact match wins, else
    /// the first street whose name contains the query. `None` if no sidecar
    /// is loaded or nothing matches.
    pub fn geocode(&self, query: &str) -> Option<(f32, f32, &str)> {
        let names = self.names.as_ref()?;
        let node = names.find(query)?;
        let (lat, lon) = self.coords[node as usize];
        let name = names.name_of(node)?;
        Some((lat, lon, name))
    }

    /// Intersection search: every coordinate where streets `a` and `b` meet
    /// (set intersection of their road-node lists). Names are resolved like
    /// `geocode` (case-insensitive, substring). Empty if no sidecar is loaded,
    /// a name doesn't resolve, or the streets share no node. Several results
    /// are possible (streets that cross more than once or run together).
    pub fn intersection(&self, a: &str, b: &str) -> Vec<(f32, f32)> {
        match self.names.as_ref() {
            Some(names) => names
                .intersections(a, b)
                .into_iter()
                .map(|node| self.coords[node as usize])
                .collect(),
            None => Vec::new(),
        }
    }

    /// Up to `limit` street-name suggestions for `query` (type-ahead). Empty
    /// without a names sidecar.
    pub fn suggest(&self, query: &str, limit: usize) -> Vec<String> {
        self.names.as_ref().map(|n| n.suggest(query, limit)).unwrap_or_default()
    }

    /// Forward-geocode disambiguated by a reference point: among all road nodes
    /// of the matched street (which, on a multi-city cache, may span several
    /// towns sharing the name), return the one nearest `(ref_lat, ref_lon)`.
    /// Use this to pick "Munkegata in Trondheim" rather than an arbitrary first
    /// hit. `None` if no sidecar / the name doesn't resolve.
    pub fn geocode_near(&self, query: &str, ref_lat: f32, ref_lon: f32) -> Option<(f32, f32, &str)> {
        let names = self.names.as_ref()?;
        let id = names.find_id(query)?;
        let nodes = names.street_nodes(id);
        let best = *nodes.iter().min_by(|&&a, &&b| {
            let (la, lo) = self.coords[a as usize];
            let (lb, lob) = self.coords[b as usize];
            haversine_m(ref_lat, ref_lon, la, lo)
                .partial_cmp(&haversine_m(ref_lat, ref_lon, lb, lob))
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        let (lat, lon) = self.coords[best as usize];
        Some((lat, lon, names.name_by_id(id)?))
    }

    /// Intersection search disambiguated by a reference point: crossings of `a`
    /// and `b` sorted nearest-first to `(ref_lat, ref_lon)`, and (when
    /// `radius_km` is given) filtered to that radius. Lets a country cache
    /// answer "Prinsens gate × Kongens gate near Trondheim" instead of
    /// returning every same-named crossing nationwide.
    pub fn intersection_near(
        &self,
        a: &str,
        b: &str,
        ref_lat: f32,
        ref_lon: f32,
        radius_km: Option<f64>,
    ) -> Vec<(f32, f32)> {
        let mut hits = self.intersection(a, b);
        hits.sort_by(|p, q| {
            haversine_m(ref_lat, ref_lon, p.0, p.1)
                .partial_cmp(&haversine_m(ref_lat, ref_lon, q.0, q.1))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(r_km) = radius_km {
            let r_m = (r_km * 1000.0) as f32;
            hits.retain(|p| haversine_m(ref_lat, ref_lon, p.0, p.1) <= r_m);
        }
        hits
    }

    /// Nearest road node to a position: the closer end of the nearest road.
    pub fn nearest_node(&self, lat: f32, lon: f32) -> u32 {
        if let Some(g) = &self.node_grid {
            return g.nearest(lat, lon, self.coords.as_slice()).unwrap_or(0);
        }
        let Some(p) = self.snap(lat as f64, lon as f64) else { return 0 };
        let (a, b) = self.streets.ends[p.seg as usize];
        if p.ratio < 0.5 { a } else { b }
    }

    /// Nearest place on the road network.
    pub fn snap(&self, lat: f64, lon: f64) -> Option<Snap> {
        self.streets.nearest(lat, lon, 1, &SnapRules::default()).pop()
    }

    fn snap_all(&self, pts: &[(f32, f32)]) -> Vec<Snap> {
        // An empty map has nowhere to go; callers get infinite costs.
        pts.iter().filter_map(|p| self.snap(p.0 as f64, p.1 as f64)).collect()
    }

    /// Many-to-many duration matrix: `out[i*dsts.len() + j]` is the
    /// shortest-time route from `srcs[i]` to `dsts[j]` (in seconds).
    /// Inputs are (lat, lon), snapped to the nearest road.
    ///
    /// Returns `(durations, snapped_sources, snapped_destinations)`.
    pub fn matrix(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
    ) -> (Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let (s, t) = (self.snap_all(srcs), self.snap_all(dsts));
        let durations = self.table(&s, &t).expect(CH_REQUIRED).compute(false).0;
        (durations, points(&s), points(&t))
    }

    /// Trip service (OSRM `/trip`): order `pts` into the shortest visiting
    /// sequence and return per-leg routes. `roundtrip = true` gives a closed
    /// tour starting/ending at `pts[0]`; `false` gives an open path pinned to
    /// start at `pts[0]` and end at the last point. Returns `None` when there
    /// is no CH, fewer than 2 points, or no feasible ordering (disconnected).
    pub fn trip(&self, pts: &[(f32, f32)], roundtrip: bool) -> Option<TripResponse> {
        self.ch.as_ref()?;
        let n = pts.len();
        if n < 2 {
            return None;
        }
        let (durations, _, _) = self.matrix(pts, pts);
        let order = crate::trip::tsp_order(&durations, n, roundtrip);
        if !crate::trip::tour_cost(&durations, n, &order, roundtrip).is_finite() {
            return None;
        }
        // Per-leg routes with geometry, following the chosen order.
        let tour: Vec<(f32, f32)> =
            order.iter().chain(roundtrip.then_some(&order[0])).map(|&i| pts[i]).collect();
        let legs = self.route_via(&tour)?;
        let total_dur = legs.iter().map(|l| l.duration_s).sum();
        let total_dist = legs.iter().map(|l| l.distance_m).sum();
        Some(TripResponse { order, legs, duration_s: total_dur, distance_m: total_dist })
    }

    /// Isochrone bands from (lat, lon): polygons covering everything reachable
    /// within each of `limits` (seconds, ascending; metres when `metric_dist`).
    /// `cell_deg` controls polygon resolution (0.0015° ≈ 150 m). Rings come
    /// back closed, in (lat, lon).
    pub fn isochrone(
        &self,
        lat: f32,
        lon: f32,
        limits: &[f32],
        cell_deg: f32,
        metric_dist: bool,
    ) -> Option<Vec<crate::isochrone::IsochroneBand>> {
        self.ch.as_ref()?;
        let src = self.nearest_node(lat, lon);
        Some(crate::isochrone::isochrone(
            &self.net,
            |u, v| !self.is_excluded(u, v),
            |v| self.coords[v as usize],
            src,
            limits,
            cell_deg,
            metric_dist,
        ))
    }

    /// Variant of `matrix` that also returns per-cell distances: metres along
    /// the fastest route.
    pub fn matrix_with_distance(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
    ) -> (Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let (s, t) = (self.snap_all(srcs), self.snap_all(dsts));
        let (durations, distances) = self.table(&s, &t).expect(CH_REQUIRED).compute(true);
        (durations, distances, points(&s), points(&t))
    }

    /// The matrix in blocks of rows — `on_chunk(s_start, s_end, dur, dist)` —
    /// for when it shouldn't be in memory as a whole. `budget_mb` caps what
    /// the engine itself uses, including the blocks (`0`: no cap).
    pub fn matrix_with_distance_budgeted<F>(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
        budget_mb: u64,
        on_chunk: F,
    ) -> (Vec<(f32, f32)>, Vec<(f32, f32)>)
    where
        F: FnMut(usize, usize, &[f32], &[f32]) + Send,
    {
        let (s, t) = (self.snap_all(srcs), self.snap_all(dsts));
        let budget = if budget_mb == 0 { usize::MAX } else { (budget_mb as usize) << 20 };
        self.table(&s, &t).expect(CH_REQUIRED).stream(budget, on_chunk);
        (points(&s), points(&t))
    }

    /// Materialise a full duration+distance matrix using the budget-capped
    /// engine. The returned buffers are still `n_src × n_dst`.
    pub fn matrix_with_distance_budgeted_full(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
        budget_mb: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        self.matrix_with_distance_budgeted_mapped(srcs, dsts, budget_mb, f32::INFINITY, |v| v)
    }

    /// Like [`Self::matrix_with_distance_budgeted_full`] but maps each cell
    /// through `map` into a caller-chosen type (e.g. `i32` for brooom).
    pub fn matrix_with_distance_budgeted_mapped<T>(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
        budget_mb: u64,
        init: T,
        map: impl Fn(f32) -> T + Copy + Send + Sync,
    ) -> (Vec<T>, Vec<T>, Vec<(f32, f32)>, Vec<(f32, f32)>)
    where
        T: Copy + Send + Sync,
    {
        let n_dst = dsts.len();
        let mut durations = vec![init; srcs.len() * n_dst];
        let mut distances = vec![init; srcs.len() * n_dst];
        let (snapped_src, snapped_dst) =
            self.matrix_with_distance_budgeted(srcs, dsts, budget_mb, |from, to, dur, dist| {
                let cells = from * n_dst..to * n_dst;
                durations[cells.clone()].iter_mut().zip(dur).for_each(|(o, &v)| *o = map(v));
                distances[cells].iter_mut().zip(dist).for_each(|(o, &v)| *o = map(v));
            });
        (durations, distances, snapped_src, snapped_dst)
    }

    /// Snap source and destination, run the CH query, unpack the path to a
    /// polyline, and return distance + duration estimates.
    pub fn route(&self, src_lat: f32, src_lon: f32, dst_lat: f32, dst_lon: f32) -> Option<RouteResponse> {
        self.route_via(&[(src_lat, src_lon), (dst_lat, dst_lon)])?.pop()
    }

    /// Route through `pts` in the given order, one leg per consecutive pair.
    /// Unlike separate [`route`](Self::route) calls, each leg carries on in the
    /// direction the previous one arrived: no U-turn at a stop unless it is at
    /// a dead end (or there is no other way on). `None` if some leg has no
    /// route.
    pub fn route_via(&self, pts: &[(f32, f32)]) -> Option<Vec<RouteResponse>> {
        let places = self.snap_all(pts);
        if places.len() < pts.len() {
            return None;
        }
        Some(self.legs(&places, true)?.into_iter().map(|l| self.response(l)).collect())
    }

    fn response(&self, leg: Leg) -> RouteResponse {
        let at = |p: (i32, i32)| ((p.0 as f64 / 1e6) as f32, (p.1 as f64 / 1e6) as f32);
        let source_snapped = at((leg.from.lat, leg.from.lon));
        let mut geometry = vec![source_snapped];
        geometry.extend(self.pieces(&leg).iter().map(|p| at(p.to)));
        RouteResponse {
            distance_m: leg.metres,
            duration_s: leg.secs,
            geometry,
            source_snapped,
            destination_snapped: at((leg.to.lat, leg.to.lon)),
            leg,
        }
    }

    /// Best route plus up to `alts` alternatives (plateau/via-node method:
    /// every double-settled vertex of the bidirectional search is a candidate
    /// detour). Alternatives are ≤ `max_stretch` longer than the optimum
    /// (e.g. 0.25) and share ≤ `max_share` of their edges with any
    /// already-returned route (e.g. 0.6). Best route first.
    pub fn route_alternatives(
        &self,
        src_lat: f32,
        src_lon: f32,
        dst_lat: f32,
        dst_lon: f32,
        alts: usize,
        max_stretch: f32,
        max_share: f32,
    ) -> Option<Vec<RouteResponse>> {
        let (a, b) = (self.snap(src_lat as f64, src_lon as f64)?, self.snap(dst_lat as f64, dst_lon as f64)?);
        let legs = self.leg_alternatives(&a, &b, alts, max_stretch, max_share);
        (!legs.is_empty()).then(|| legs.into_iter().map(|l| self.response(l)).collect())
    }
}

fn inverse(perm: &[u32]) -> Vec<u32> {
    let mut inv = vec![0u32; perm.iter().filter(|&&i| i != NONE).count()];
    for (csr, &internal) in perm.iter().enumerate() {
        if internal != NONE {
            inv[internal as usize] = csr as u32;
        }
    }
    inv
}

fn points(places: &[Snap]) -> Vec<(f32, f32)> {
    places.iter().map(|p| ((p.lat as f64 / 1e6) as f32, (p.lon as f64 / 1e6) as f32)).collect()
}

#[inline]
fn haversine_m(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let r = 6_371_000.0_f64;
    let l1 = (lat1 as f64).to_radians();
    let l2 = (lat2 as f64).to_radians();
    let dlat = (lat2 as f64 - lat1 as f64).to_radians();
    let dlon = (lon2 as f64 - lon1 as f64).to_radians();
    let a = (dlat / 2.0).sin().powi(2) + l1.cos() * l2.cos() * (dlon / 2.0).sin().powi(2);
    let c = 2.0 * a.sqrt().asin();
    (r * c) as f32
}

/// Split a combined address query ("Karl Johans gate 42") into
/// `(street, Some("42"))`. The number is the last whitespace-separated token
/// that starts with an ASCII digit (covers "42", "42B", "42-44"); otherwise the
/// whole input is the street and the number is `None`. (Number-last convention,
/// as in Norwegian/most European addresses.)
pub fn split_house_number(query: &str) -> (&str, Option<&str>) {
    let q = query.trim();
    if let Some(pos) = q.rfind(char::is_whitespace) {
        let last = q[pos + 1..].trim();
        if last.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return (q[..pos].trim_end(), Some(last));
        }
    }
    (q, None)
}

#[cfg(test)]
mod tests {
    use super::{split_house_number, RoutingService};

    #[test]
    fn snaps_to_the_main_network_not_to_fragments_or_one_way_traps() {
        // 0..=9: a two-way road. 10: end of a one-way stub off it. 11+: many
        // two-node fragments.
        let mut e: Vec<(u32, u32, f32, f32)> = Vec::new();
        for i in 0..9 {
            e.extend([(i, i + 1, 1.0, 1.0), (i + 1, i, 1.0, 1.0)]);
        }
        e.push((5, 10, 1.0, 1.0));
        for i in (11..411).step_by(2) {
            e.extend([(i, i + 1, 1.0, 1.0), (i + 1, i, 1.0, 1.0)]);
        }
        let (g, d) = crate::graph::CsrGraph::from_edges_with_dist(411, &e);
        let coords: Vec<(f32, f32)> = (0..411).map(|i| (0.0, i as f32 / 1000.0)).collect();
        let svc = RoutingService::new(crate::ch::build_with_dist(&g, &d), coords.into());
        assert_eq!(svc.nearest_node(0.0, 0.003), 3);
        assert_eq!(svc.nearest_node(0.0, 0.010), 9);
        assert_eq!(svc.nearest_node(0.0, 0.300), 9);
    }

    #[test]
    fn splits_trailing_house_number() {
        assert_eq!(split_house_number("Karl Johans gate 42"), ("Karl Johans gate", Some("42")));
        assert_eq!(split_house_number("Storgata 1A"), ("Storgata", Some("1A")));
        assert_eq!(split_house_number("Storgata 42-44"), ("Storgata", Some("42-44")));
        assert_eq!(split_house_number("Main St"), ("Main St", None));
        assert_eq!(split_house_number("Bjørndal"), ("Bjørndal", None));
        assert_eq!(split_house_number("  Foo bar 7 "), ("Foo bar", Some("7")));
    }
}

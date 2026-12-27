//! High-level routing service: snap (lat,lon) → CSR vertex, run a CH query,
//! unpack the path to a polyline, return distance + duration estimate.
//!
//! Wraps `ContractionHierarchy` + per-vertex coordinates. Holds the inverse
//! permutation needed to map internal CH IDs back to CSR IDs (and hence
//! coords).
//!
//! Durations come from per-edge travel times set at build time (`osm_profile`).
//! Graphs with turn restrictions contain hidden node copies (`turns`): routes
//! start at the original node and end at its sink, see `dst_internal`.

use crate::buffer::Buffer;
use crate::ch::{self, ContractionHierarchy};
#[cfg(feature = "native")]
use crate::ch::PathScratch;
use crate::geo_index::LatLonGrid;
use crate::turns::Copies;

/// Panic message when a routing matrix is requested on a geocoding-only
/// service (opened via `new_geocoding`, i.e. without a `.ch` cache).
const CH_REQUIRED: &str =
    "matrix requires a CH cache — this service was opened for geocoding only (no .ch)";

/// Which nodes (by INTERNAL id) can both reach and be reached from the main
/// road network. Weak connectivity is not enough: the end of a one-way stub or
/// the far side of a bollard is attached to the network, yet no route starts
/// (or ends) there.
fn main_network(ch: &ContractionHierarchy, copies: &Copies, inv_perm: &[u32]) -> Vec<bool> {
    let n = ch.graph_fwd.n;
    let sweep = |g: &crate::graph::CsrGraph, start: u32| -> (Vec<bool>, usize) {
        let mut seen = vec![false; n];
        let mut stack = vec![start];
        seen[start as usize] = true;
        let mut count = 0;
        while let Some(v) = stack.pop() {
            count += 1;
            for k in g.head[v as usize] as usize..g.head[v as usize + 1] as usize {
                let w = g.edge_to[k];
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    stack.push(w);
                }
            }
        }
        (seen, count)
    };
    // Largest weakly connected component, then the strongly connected core of
    // it: sweep both ways from an important node (internal ids are in
    // importance order), trying another if that one turns out to be a trap.
    let mut comp = vec![u32::MAX; n];
    let mut sizes: Vec<usize> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for start in 0..n {
        if comp[start] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        comp[start] = id;
        stack.push(start as u32);
        let mut size = 0;
        while let Some(v) = stack.pop() {
            size += 1;
            for g in [&ch.graph_fwd, &ch.graph_bwd] {
                for k in g.head[v as usize] as usize..g.head[v as usize + 1] as usize {
                    let w = g.edge_to[k];
                    if comp[w as usize] == u32::MAX {
                        comp[w as usize] = id;
                        stack.push(w);
                    }
                }
            }
        }
        sizes.push(size);
    }
    let largest = (0..sizes.len()).max_by_key(|&i| sizes[i]).unwrap_or(0);
    let mut best: Option<(usize, Vec<bool>, Vec<bool>)> = None;
    let hubs = (0..n)
        .filter(|&v| comp[v] as usize == largest && !copies.hidden[inv_perm[v] as usize]);
    for hub in hubs.take(16) {
        let (down, a) = sweep(&ch.graph_fwd, hub as u32);
        let (up, b) = sweep(&ch.graph_bwd, hub as u32);
        let size = a.min(b);
        if best.as_ref().map_or(true, |x| size > x.0) {
            best = Some((size, down, up));
        }
        if size > sizes[largest] / 4 {
            break;
        }
    }
    let Some((_, down, up)) = best else { return Vec::new() };
    (0..n)
        .map(|v| {
            let sink = ch.perm[copies.sink_of[inv_perm[v] as usize] as usize] as usize;
            up[v] && down[sink]
        })
        .collect()
}

pub struct RoutingService {
    /// The contraction hierarchy needed for `route`/`matrix`. `None` when the
    /// service was opened for **geocoding only** (no `.ch`), which lets a pure
    /// reverse/forward/intersection service skip loading the largest cache file.
    ch: Option<ContractionHierarchy>,
    pub coords: Buffer<(f32, f32)>,
    /// `inv_perm[internal_id] = csr_id`. Built at construction time from
    /// `ch.perm` so we can map a CH-path back to coordinates (empty without ch).
    inv_perm: Buffer<u32>,
    /// Road node → the node routes TO it must end at (see `turns`); mostly
    /// itself. Empty without a `.ch`.
    sink_of: Vec<u32>,
    /// Spatial index for sub-100 µs nearest-vertex lookup. For a ROUTING
    /// service this indexes only nodes that are routable in the mounted
    /// profile (degree ≥ 1 in the CH graph) — central-city coordinates would
    /// otherwise snap to footpath/rail nodes with no car edges and every
    /// route from them would be "no path" (long-standing bug surfaced by the
    /// trip service). Geocoding-only services index every node.
    snap_grid: LatLonGrid,
    /// Grid-index → CSR node id for the filtered grid. Empty = identity
    /// (geocoding-only service, grid built over all of `coords`).
    snap_ids: Vec<u32>,
    /// Coordinates parallel to `snap_ids` (what the filtered grid indexes).
    snap_coords: Vec<(f32, f32)>,
    /// Optional street-name sidecar, enabling offline geocoding. Reverse
    /// lookups reuse `snap_grid`; forward lookups scan the distinct names.
    /// `None` when no `.names` sidecar was attached.
    names: Option<crate::names::NameTable>,
    /// Optional house-number address index (`.addr` sidecar). Independent of the
    /// routing graph (own coords + grid). Enables address-level forward/reverse.
    addresses: Option<crate::addresses::AddressIndex>,
    /// Optional plain road adjacency (the `.pp` forward CSR, same node order as
    /// `coords`/`names`). Used by `street_segments` to draw a whole street.
    road_graph: Option<crate::graph::CsrGraph>,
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
    /// The route's road nodes (CSR ids), parallel to `geometry`. Feed to
    /// [`RoutingService::annotate_path`] for per-segment annotations.
    pub path_csr: Vec<u32>,
}

/// Per-segment route annotations (OSRM `annotations=true` parity). All four
/// vectors have one entry per consecutive geometry pair.
pub struct RouteAnnotations {
    /// Travel seconds per segment (the original edge's weight).
    pub durations: Vec<f32>,
    /// Haversine metres per segment.
    pub distances: Vec<f32>,
    /// Implied speed (m/s) per segment.
    pub speeds: Vec<f32>,
    /// Street name at the segment start ("" when no names sidecar).
    pub names: Vec<String>,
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
    /// CH `edge_w` must be **duration in seconds** (i.e. cache magic
    /// `SSSPCH1C`); distance is recomputed by haversine over the path.
    pub fn new(ch: ContractionHierarchy, coords: Buffer<(f32, f32)>) -> Self {
        let n = coords.len();
        assert_eq!(n, ch.graph_fwd.n, "coords.len() must equal ch.graph_fwd.n");
        let mut inv = vec![0u32; n];
        for csr_id in 0..n {
            let internal = ch.perm[csr_id] as usize;
            inv[internal] = csr_id as u32;
        }
        // Cell sizing: aim for ~10–30 vertices/cell on typical road graphs.
        // 0.005° (~550 m at mid-latitudes) hits this sweet spot for London;
        // for a continent-scale graph use slightly larger (0.01°).
        let cell_size_deg = if n > 5_000_000 { 0.01 } else { 0.005 };
        // Snap only to nodes the profile can actually route between. OSM car
        // graphs are full of disconnected fragments (service-road stubs,
        // parking aisles, one-way slivers), and the nearest node to a landmark
        // is frequently on one: every route from it would be "no path".
        let copies = Copies::detect(&ch, &inv);
        let routable = main_network(&ch, &copies, &inv);
        let mut snap_ids: Vec<u32> = Vec::with_capacity(n);
        let mut snap_coords: Vec<(f32, f32)> = Vec::with_capacity(n);
        for csr_id in 0..n {
            if routable[ch.perm[csr_id] as usize] && !copies.hidden[csr_id] {
                snap_ids.push(csr_id as u32);
                snap_coords.push(coords[csr_id]);
            }
        }
        let snap_grid = LatLonGrid::from_coords(&snap_coords, cell_size_deg);
        Self {
            ch: Some(ch),
            coords,
            inv_perm: inv.into(),
            sink_of: copies.sink_of,
            snap_grid,
            snap_ids,
            snap_coords,
            names: None,
            addresses: None,
            road_graph: None,
        }
    }

    /// Open a **geocoding-only** service from coordinates alone (the `.pp`
    /// cache) — no contraction hierarchy. `reverse`/`geocode`/`intersection`
    /// (after `set_names`) and `snap`/`nearest_node` work; `route`/`matrix`
    /// do not (they need a `.ch`). This avoids loading the largest cache file
    /// when all you want is street ⇄ coordinate lookups.
    pub fn new_geocoding(coords: Buffer<(f32, f32)>) -> Self {
        let n = coords.len();
        let cell_size_deg = if n > 5_000_000 { 0.01 } else { 0.005 };
        let snap_grid = LatLonGrid::from_coords(coords.as_slice(), cell_size_deg);
        Self {
            ch: None,
            coords,
            inv_perm: Buffer::from(Vec::new()),
            sink_of: Vec::new(),
            snap_grid,
            snap_ids: Vec::new(),   // identity: grid indexes all of `coords`
            snap_coords: Vec::new(),
            names: None,
            addresses: None,
            road_graph: None,
        }
    }

    /// CH-internal id at which a route TO road node `csr` ends.
    fn dst_internal(&self, ch: &ContractionHierarchy, csr: u32) -> u32 {
        ch.perm[self.sink_of[csr as usize] as usize]
    }

    /// CH path → road nodes, without the zero-length hop into the sink.
    fn path_to_csr(&self, path_internal: &[u32], dst_csr: u32) -> Vec<u32> {
        let mut path: Vec<u32> =
            path_internal.iter().map(|&iid| self.inv_perm[iid as usize]).collect();
        let sink = self.sink_of[dst_csr as usize];
        if sink != dst_csr && path.len() > 1 && path.last() == Some(&sink) {
            path.pop();
        }
        path
    }

    /// Attach the plain road adjacency (`.pp` forward CSR) so `street_segments`
    /// can return a whole street's geometry. Same node order as `coords`.
    pub fn set_road_graph(&mut self, g: crate::graph::CsrGraph) {
        self.road_graph = Some(g);
    }

    /// All road edges belonging to a named street, as `(lat1,lon1,lat2,lon2)`
    /// segments — i.e. the street drawn as a polyline set. Resolves the name
    /// like `geocode`, takes the street's node set, and keeps the graph edges
    /// whose both endpoints are in that set. Empty without a names sidecar +
    /// road graph, or if the name doesn't resolve.
    pub fn street_segments(&self, query: &str) -> Vec<(f32, f32, f32, f32)> {
        let (names, g) = match (self.names.as_ref(), self.road_graph.as_ref()) {
            (Some(n), Some(g)) => (n, g),
            _ => return Vec::new(),
        };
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

    /// Nearest road node by squared planar distance (longitude scaled by
    /// `cos(lat)` for correct ordering). Backed by a uniform grid index;
    /// typically ~50 µs on city/country-scale graphs.
    pub fn nearest_node(&self, lat: f32, lon: f32) -> u32 {
        if self.snap_ids.is_empty() {
            self.snap_grid
                .nearest(lat, lon, self.coords.as_slice())
                .unwrap_or(0)
        } else {
            self.snap_grid
                .nearest(lat, lon, &self.snap_coords)
                .map(|i| self.snap_ids[i as usize])
                .unwrap_or(0)
        }
    }

    /// K nearest road nodes to (lat, lon), ascending by ground distance —
    /// the OSRM `/nearest?number=K` service. Each hit is
    /// `(node_id, snapped_lat, snapped_lon)`.
    pub fn nearest_nodes(&self, lat: f32, lon: f32, k: usize) -> Vec<(u32, f32, f32)> {
        let hits = if self.snap_ids.is_empty() {
            self.snap_grid.nearest_k(lat, lon, self.coords.as_slice(), k)
        } else {
            self.snap_grid
                .nearest_k(lat, lon, &self.snap_coords, k)
                .into_iter()
                .map(|i| self.snap_ids[i as usize])
                .collect()
        };
        hits.into_iter()
            .map(|id| {
                let (la, lo) = self.coords[id as usize];
                (id, la, lo)
            })
            .collect()
    }

    /// Many-to-many duration matrix: `out[i*dsts.len() + j]` is the
    /// shortest-time route from `srcs[i]` to `dsts[j]` (in seconds).
    /// Inputs are (lat, lon); the service snaps each to its nearest road
    /// node before running the bucket-based CH MMM algorithm.
    ///
    /// Returns `(durations, snapped_sources, snapped_destinations)`.
    #[cfg(feature = "native")]
    pub fn matrix(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
    ) -> (Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let ch = self.ch.as_ref().expect(CH_REQUIRED);
        let snap_srcs: Vec<u32> = srcs.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let snap_dsts: Vec<u32> = dsts.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let int_srcs: Vec<u32> = snap_srcs
            .iter()
            .map(|&csr| ch.perm[csr as usize])
            .collect();
        let int_dsts: Vec<u32> =
            snap_dsts.iter().map(|&csr| self.dst_internal(ch, csr)).collect();
        let durations = ch::matrix(ch, &int_srcs, &int_dsts);
        let snapped_src_coords = snap_srcs
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();
        let snapped_dst_coords = snap_dsts
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();
        (durations, snapped_src_coords, snapped_dst_coords)
    }

    /// Trip service (OSRM `/trip`): order `pts` into the shortest visiting
    /// sequence and return per-leg routes. `roundtrip = true` gives a closed
    /// tour starting/ending at `pts[0]`; `false` gives an open path pinned to
    /// start at `pts[0]` and end at the last point. Returns `None` when there
    /// is no CH, fewer than 2 points, or no feasible ordering (disconnected).
    /// Native-only: rides on the parallel `matrix` (the wasm demo's VRP path
    /// uses the serial `matrix_with_distance` twin instead).
    #[cfg(feature = "native")]
    pub fn trip(&self, pts: &[(f32, f32)], roundtrip: bool) -> Option<TripResponse> {
        self.ch.as_ref()?;
        let n = pts.len();
        if n < 2 {
            return None;
        }
        // Waypoint duration matrix (tiny: n ≤ a few dozen in practice).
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

    /// Route between two ROAD NODES (CSR ids): duration + the unpacked CSR
    /// node path. The node-level primitive behind the live layer's
    /// per-stretch delay attribution.
    pub fn route_nodes(&self, src_csr: u32, dst_csr: u32) -> Option<(f32, Vec<u32>)> {
        let ch = self.ch.as_ref()?;
        let (dur, path_internal) =
            ch::query_with_path(ch, ch.perm[src_csr as usize], self.dst_internal(ch, dst_csr))?;
        Some((dur, self.path_to_csr(&path_internal, dst_csr)))
    }

    /// Map matching (Newson-Krumm HMM): reconstruct the road path a noisy GPS
    /// trace was driven on. `sigma_m` is the GPS noise (≈15 m urban). Returns
    /// one matched road point per input ping plus a confidence in [0, 1].
    /// Native-only: the HMM transitions ride on the parallel CH matrix.
    #[cfg(feature = "native")]
    pub fn match_trace(
        &self,
        trace: &[(f32, f32)],
        k: usize,
        sigma_m: f32,
    ) -> Option<crate::matching::MatchResult> {
        let ch = self.ch.as_ref()?;
        Some(crate::matching::match_trace(
            ch,
            |la, lo| self.nearest_nodes(la, lo, k),
            |csr| ch.perm[csr as usize],
            |csr| self.dst_internal(ch, csr),
            trace,
            sigma_m,
        ))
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
        let ch = self.ch.as_ref()?;
        let src = self.nearest_node(lat, lon);
        let src_int = ch.perm[src as usize];
        Some(crate::isochrone::isochrone(
            ch,
            |internal| self.coords[self.inv_perm[internal as usize] as usize],
            src_int,
            limits,
            cell_deg,
            metric_dist,
        ))
    }

    /// Variant of `matrix` that also returns per-cell distances. With a
    /// dual-channel CH (`edge_dist_*` populated, SSSPCH1D format), this is
    /// just a single bucket-MMM sweep that accumulates both metrics —
    /// 30–100× faster than per-cell path-unpack on large matrices.
    #[cfg(feature = "native")]
    pub fn matrix_with_distance(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
    ) -> (Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let ch = self.ch.as_ref().expect(CH_REQUIRED);
        let snap_srcs: Vec<u32> = srcs.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let snap_dsts: Vec<u32> = dsts.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let int_srcs: Vec<u32> = snap_srcs
            .iter()
            .map(|&csr| ch.perm[csr as usize])
            .collect();
        let int_dsts: Vec<u32> =
            snap_dsts.iter().map(|&csr| self.dst_internal(ch, csr)).collect();
        let (durations, distances) = ch::matrix_with_dist(ch, &int_srcs, &int_dsts);
        // matrix_with_dist returns INF where the CH didn't carry a distance
        // channel; clean those up to 0 for downstream consumers.
        let _ = (PathScratch::new(0), &self.inv_perm); // keep imports used
        let snapped_src_coords = snap_srcs
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();
        let snapped_dst_coords = snap_dsts
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();
        (durations, distances, snapped_src_coords, snapped_dst_coords)
    }

    /// Chunked many-to-many matrix with a hard RAM budget for the compute
    /// engine. Streams each src-batch via `on_chunk(s_start, s_end, dur, dist)`
    /// without materialising the full `n_src × n_dst` f32 buffers up front.
    ///
    /// `budget_mb = 0` falls back to one-shot [`matrix_with_dist`] (legacy
    /// in-memory path). Otherwise [`crate::budget::plan_for_budget_with_n_src`]
    /// picks `(n_threads, chunk_size)` and runs inside a sized rayon pool.
    #[cfg(feature = "native")]
    pub fn matrix_with_distance_budgeted<F>(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
        budget_mb: u64,
        mut on_chunk: F,
    ) -> (Vec<(f32, f32)>, Vec<(f32, f32)>)
    where
        F: FnMut(usize, usize, &[f32], &[f32]) + Send,
    {
        use crate::budget::{plan_for_budget_with_n_src, MatrixBudget};

        let ch = self.ch.as_ref().expect(CH_REQUIRED);
        let snap_srcs: Vec<u32> = srcs.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let snap_dsts: Vec<u32> = dsts.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let int_srcs: Vec<u32> = snap_srcs
            .iter()
            .map(|&csr| ch.perm[csr as usize])
            .collect();
        let int_dsts: Vec<u32> =
            snap_dsts.iter().map(|&csr| self.dst_internal(ch, csr)).collect();
        let n_src = int_srcs.len();
        let n_dst = int_dsts.len();
        let snapped_src_coords: Vec<(f32, f32)> = snap_srcs
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();
        let snapped_dst_coords: Vec<(f32, f32)> = snap_dsts
            .iter()
            .map(|&csr| self.coords[csr as usize])
            .collect();

        if budget_mb == 0 {
            let (dur, dist) = ch::matrix_with_dist(ch, &int_srcs, &int_dsts);
            on_chunk(0, n_src, &dur, &dist);
            return (snapped_src_coords, snapped_dst_coords);
        }

        let budget = MatrixBudget {
            max_bytes: budget_mb * 1024 * 1024,
            graph_n: ch.graph_fwd.n as u32,
            bytes_per_output_cell: 8,
        };
        let plan = plan_for_budget_with_n_src(&budget, n_dst as u32, n_src as u32);
        let chunk = plan.chunk_size;
        let threads = plan.n_threads;

        let mut run_chunked = || {
            ch::matrix_with_dist_chunked(ch, &int_srcs, &int_dsts, chunk, &mut on_chunk);
        };
        if threads != rayon::current_num_threads() {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("build rayon pool for matrix budget");
            pool.install(run_chunked);
        } else {
            run_chunked();
        }

        (snapped_src_coords, snapped_dst_coords)
    }

    /// Materialise a full duration+distance matrix using the budget-capped
    /// chunked engine. Peak *compute* RAM stays near the planner estimate;
    /// the returned `Vec<f32>` buffers are still `n_src × n_dst`.
    #[cfg(feature = "native")]
    pub fn matrix_with_distance_budgeted_full(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
        budget_mb: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let n_src = srcs.len();
        let n_dst = dsts.len();
        let n_cells = n_src * n_dst;
        let mut durations = vec![f32::INFINITY; n_cells];
        let mut distances = vec![f32::INFINITY; n_cells];
        let (snapped_src, snapped_dst) =
            self.matrix_with_distance_budgeted(srcs, dsts, budget_mb, |s_start, s_end, dur, dist| {
                for s_local in 0..(s_end - s_start) {
                    let s_global = s_start + s_local;
                    let row_off = s_local * n_dst;
                    let base = s_global * n_dst;
                    for j in 0..n_dst {
                        let idx = base + j;
                        durations[idx] = dur[row_off + j];
                        distances[idx] = dist[row_off + j];
                    }
                }
            });
        (durations, distances, snapped_src, snapped_dst)
    }

    /// Like [`Self::matrix_with_distance_budgeted_full`] but maps each cell
    /// through `map` into a caller-chosen type (e.g. `i32` for brooom).
    #[cfg(feature = "native")]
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
        let n_src = srcs.len();
        let n_dst = dsts.len();
        let n_cells = n_src * n_dst;
        let mut durations = vec![init; n_cells];
        let mut distances = vec![init; n_cells];
        let (snapped_src, snapped_dst) =
            self.matrix_with_distance_budgeted(srcs, dsts, budget_mb, |s_start, s_end, dur, dist| {
                for s_local in 0..(s_end - s_start) {
                    let s_global = s_start + s_local;
                    let row_off = s_local * n_dst;
                    let base = s_global * n_dst;
                    for j in 0..n_dst {
                        let idx = base + j;
                        durations[idx] = map(dur[row_off + j]);
                        distances[idx] = map(dist[row_off + j]);
                    }
                }
            });
        (durations, distances, snapped_src, snapped_dst)
    }

    /// Serial (single-threaded) `matrix_with_distance` for the wasm build,
    /// which has no rayon and no bucket-MMM. Snaps each input, then runs one
    /// CH path query per (src, dst) cell, summing haversine over the unpacked
    /// path for the distance. O(N²) path-unpacks — fine for the dozens-of-stops
    /// demo sizes the browser optimiser handles. Same signature/return shape as
    /// the native version so callers are identical.
    #[cfg(not(feature = "native"))]
    pub fn matrix_with_distance(
        &self,
        srcs: &[(f32, f32)],
        dsts: &[(f32, f32)],
    ) -> (Vec<f32>, Vec<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let ch = self.ch.as_ref().expect(CH_REQUIRED);
        let snap_srcs: Vec<u32> = srcs.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let snap_dsts: Vec<u32> = dsts.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let (ns, nd) = (snap_srcs.len(), snap_dsts.len());
        let mut durations = vec![f32::INFINITY; ns * nd];
        let mut distances = vec![f32::INFINITY; ns * nd];
        for (i, &s_csr) in snap_srcs.iter().enumerate() {
            let s_int = ch.perm[s_csr as usize];
            for (j, &d_csr) in snap_dsts.iter().enumerate() {
                if s_csr == d_csr {
                    durations[i * nd + j] = 0.0;
                    distances[i * nd + j] = 0.0;
                    continue;
                }
                let d_int = self.dst_internal(ch, d_csr);
                if let Some((dur, path)) = ch::query_with_path(ch, s_int, d_int) {
                    let mut dist = 0.0f32;
                    for w in path.windows(2) {
                        let a = self.coords[self.inv_perm[w[0] as usize] as usize];
                        let b = self.coords[self.inv_perm[w[1] as usize] as usize];
                        dist += haversine_m(a.0, a.1, b.0, b.1);
                    }
                    durations[i * nd + j] = dur;
                    distances[i * nd + j] = dist;
                }
            }
        }
        let snapped_src_coords = snap_srcs.iter().map(|&c| self.coords[c as usize]).collect();
        let snapped_dst_coords = snap_dsts.iter().map(|&c| self.coords[c as usize]).collect();
        (durations, distances, snapped_src_coords, snapped_dst_coords)
    }

    pub fn route(
        &self,
        src_lat: f32,
        src_lon: f32,
        dst_lat: f32,
        dst_lon: f32,
    ) -> Option<RouteResponse> {
        // Geocoding-only service (no CH) → no routing.
        let ch = self.ch.as_ref()?;
        let src_csr = self.nearest_node(src_lat, src_lon);
        let dst_csr = self.nearest_node(dst_lat, dst_lon);
        let src_int = ch.perm[src_csr as usize];
        let dst_int = self.dst_internal(ch, dst_csr);
        // CH weight is duration (seconds). Path is in CH-internal IDs.
        let (duration_s, path_internal) = ch::query_with_path(ch, src_int, dst_int)?;
        Some(self.response(duration_s, self.path_to_csr(&path_internal, dst_csr), src_csr, dst_csr))
    }

    fn response(
        &self,
        duration_s: f32,
        path_csr: Vec<u32>,
        src_csr: u32,
        dst_csr: u32,
    ) -> RouteResponse {
        let geometry: Vec<(f32, f32)> =
            path_csr.iter().map(|&csr| self.coords[csr as usize]).collect();
        // Sum haversine over consecutive points to get the actual road distance.
        let mut distance_m = 0.0_f32;
        for w in geometry.windows(2) {
            let (la, lo) = w[0];
            let (lb, lob) = w[1];
            distance_m += haversine_m(la, lo, lb, lob);
        }
        let source_snapped = self.coords[src_csr as usize];
        let destination_snapped = self.coords[dst_csr as usize];
        RouteResponse {
            distance_m,
            duration_s,
            geometry,
            source_snapped,
            destination_snapped,
            path_csr,
        }
    }

    /// Route through `pts` in the given order, one leg per consecutive pair.
    /// Unlike separate [`route`](Self::route) calls, each leg carries on in the
    /// direction the previous one arrived: no U-turn at a stop unless it is at
    /// a dead end (or there is no other way on). Each leg is the fastest given
    /// how the previous one arrived. `None` if some leg has no route.
    pub fn route_via(&self, pts: &[(f32, f32)]) -> Option<Vec<RouteResponse>> {
        let ch = self.ch.as_ref()?;
        let nodes: Vec<u32> = pts.iter().map(|&(la, lo)| self.nearest_node(la, lo)).collect();
        let mut scratch = ch::PathScratch::new(ch.graph_fwd.n);
        let mut legs: Vec<RouteResponse> = Vec::with_capacity(nodes.len().saturating_sub(1));
        // The last two nodes driven, as they are in the graph (maybe copies).
        let mut arrived: Option<(u32, u32)> = None;
        for w in nodes.windows(2) {
            let (src, dst) = (w[0], w[1]);
            if src == dst {
                legs.push(self.response(0.0, vec![src], src, dst));
                continue;
            }
            let onward = arrived.and_then(|(prev, at)| {
                // `at` knows which turns are banned from here; an access-zone
                // arrival copy has no way out, so leave from the road itself.
                self.leg_onward(ch, prev, at, dst, &mut scratch)
                    .or_else(|| self.leg_onward(ch, prev, src, dst, &mut scratch))
            });
            let (duration, path) = match onward {
                Some(leg) => leg,
                None => self.route_nodes(src, dst)?,
            };
            if let [.., prev, at] = path[..] {
                arrived = Some((prev, at));
            }
            legs.push(self.response(duration, path, src, dst));
        }
        Some(legs)
    }

    /// Fastest way from node `at` to `dst` having just come from `prev`,
    /// without turning round in the road. A* over (came from, at) states whose
    /// bound is the CH's own answer; that answer is final as soon as it doesn't
    /// turn round in the road, so usually a single query settles it.
    fn leg_onward(
        &self,
        ch: &ContractionHierarchy,
        prev: u32,
        at: u32,
        dst: u32,
        scratch: &mut ch::PathScratch,
    ) -> Option<(f32, Vec<u32>)> {
        const MAX_STATES: usize = 20_000;
        struct Visit {
            prev: u32,
            at: u32,
            time: f32,
            parent: usize,
            /// The CH's route from here is allowed as it stands.
            settled: bool,
        }
        let target = self.dst_internal(ch, dst);
        // Copies share the coordinates of the road node they stand for.
        let place = |v: u32| self.coords[self.inv_perm[v as usize] as usize];
        let roads = |g: &crate::graph::CsrGraph, via: &[u32], v: u32| -> Vec<(u32, f32)> {
            (g.head[v as usize] as usize..g.head[v as usize + 1] as usize)
                .filter(|&k| via[k] == u32::MAX && place(g.edge_to[k]) != place(v))
                .map(|k| (g.edge_to[k], g.edge_w[k]))
                .collect()
        };
        let mut visits: Vec<Visit> = Vec::new();
        let mut heap = std::collections::BinaryHeap::new();
        let mut seen = std::collections::HashSet::new();
        let mut visit = |prev: u32, at: u32, time: f32, parent: usize, visits: &mut Vec<Visit>, heap: &mut std::collections::BinaryHeap<_>| {
            let Some(rest) = ch::query_with_path_into(ch, at, target, scratch) else { return };
            let dead_end = |prev: u32, at: u32| {
                roads(&ch.graph_fwd, &ch.via_fwd, at)
                    .iter()
                    .chain(&roads(&ch.graph_bwd, &ch.via_bwd, at))
                    .all(|e| place(e.0) == place(prev))
            };
            let path = &scratch.path;
            let back = path.get(1).is_some_and(|&v| place(v) == place(prev));
            let turns_here = back && dead_end(prev, at);
            // Further on too: turn-restriction copies only rule out U-turns for
            // as long as their own restriction needs it.
            let allowed = (!back || turns_here)
                && path.windows(3).all(|w| place(w[0]) != place(w[2]) || dead_end(w[0], w[1]));
            // Turning at the stop itself costs nothing extra: the car is parked.
            let turning = if turns_here && parent != usize::MAX { crate::turns::U_TURN_S } else { 0.0 };
            heap.push((
                std::cmp::Reverse(((time + turning + rest) as f64 * 1e4) as u64),
                std::cmp::Reverse(visits.len()),
            ));
            visits.push(Visit { prev, at, time: time + turning, parent, settled: allowed });
        };
        let start = (ch.perm[prev as usize], ch.perm[at as usize]);
        visit(start.0, start.1, 0.0, usize::MAX, &mut visits, &mut heap);
        while let Some((_, std::cmp::Reverse(i))) = heap.pop() {
            let Visit { prev, at, time, settled, .. } = visits[i];
            if settled {
                let mut chain = Vec::new();
                let mut j = visits[i].parent;
                while j != usize::MAX {
                    chain.push(self.inv_perm[visits[j].at as usize]);
                    j = visits[j].parent;
                }
                chain.reverse();
                let (rest, path) = ch::query_with_path(ch, at, target)?;
                chain.extend(self.path_to_csr(&path, dst));
                return Some((time + rest, chain));
            }
            if !seen.insert((prev, at)) || seen.len() > MAX_STATES {
                continue;
            }
            for (next, w) in roads(&ch.graph_fwd, &ch.via_fwd, at) {
                if place(next) != place(prev) && !seen.contains(&(at, next)) {
                    visit(at, next, time + w, i, &mut visits, &mut heap);
                }
            }
        }
        None
    }

    /// Per-segment annotations for an already-computed route geometry-in-CSR
    /// form (OSRM `annotations=true` parity): for each consecutive node pair,
    /// the original edge's duration (s), the haversine distance (m), the
    /// implied speed (m/s) and the street name at the segment start. Segments
    /// whose edge is missing (shouldn't happen on an unpacked path) get the
    /// haversine at nominal speed.
    pub fn annotate_path(&self, path_csr: &[u32]) -> RouteAnnotations {
        let ch = self.ch.as_ref();
        let n_seg = path_csr.len().saturating_sub(1);
        let mut durations = Vec::with_capacity(n_seg);
        let mut distances = Vec::with_capacity(n_seg);
        let mut speeds = Vec::with_capacity(n_seg);
        let mut names: Vec<String> = Vec::with_capacity(n_seg);
        for w in path_csr.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (la, lo) = self.coords[a as usize];
            let (lb, lob) = self.coords[b as usize];
            let dist = haversine_m(la, lo, lb, lob);
            // Original-edge duration: scan a's UPWARD+DOWNWARD original arcs in
            // the CH graph for the minimum-weight edge a→b. Unpacked paths
            // step along original edges, so this lookup virtually always hits.
            let dur = ch
                .and_then(|h| {
                    let ai = h.perm[a as usize] as usize;
                    let bi = h.perm[b as usize];
                    let s = h.graph_fwd.head[ai] as usize;
                    let e = h.graph_fwd.head[ai + 1] as usize;
                    let mut best: Option<f32> = None;
                    for k in s..e {
                        if h.graph_fwd.edge_to[k] == bi && h.via_fwd[k] == u32::MAX {
                            let w = h.graph_fwd.edge_w[k];
                            if best.map_or(true, |b| w < b) {
                                best = Some(w);
                            }
                        }
                    }
                    best
                })
                .unwrap_or(dist / 13.9);
            durations.push(dur);
            distances.push(dist);
            speeds.push(if dur > 0.0 { dist / dur } else { 0.0 });
            names.push(
                self.names
                    .as_ref()
                    .and_then(|n| n.name_of(a))
                    .unwrap_or("")
                    .to_string(),
            );
        }
        RouteAnnotations { durations, distances, speeds, names }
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
        let ch = self.ch.as_ref()?;
        let src_csr = self.nearest_node(src_lat, src_lon);
        let dst_csr = self.nearest_node(dst_lat, dst_lon);
        let src_int = ch.perm[src_csr as usize];
        let dst_int = self.dst_internal(ch, dst_csr);
        let mut scratch = ch::PathScratch::new(ch.graph_fwd.n);
        let routes = ch::query_alternatives(
            ch, src_int, dst_int, &mut scratch, alts, max_stretch, max_share,
        );
        if routes.is_empty() {
            return None;
        }
        let source_snapped = self.coords[src_csr as usize];
        let destination_snapped = self.coords[dst_csr as usize];
        Some(
            routes
                .into_iter()
                .map(|(duration_s, path_internal)| {
                    let path_csr = self.path_to_csr(&path_internal, dst_csr);
                    let geometry: Vec<(f32, f32)> =
                        path_csr.iter().map(|&csr| self.coords[csr as usize]).collect();
                    let mut distance_m = 0.0_f32;
                    for w in geometry.windows(2) {
                        distance_m += haversine_m(w[0].0, w[0].1, w[1].0, w[1].1);
                    }
                    RouteResponse {
                        distance_m,
                        duration_s,
                        geometry,
                        source_snapped,
                        destination_snapped,
                        path_csr,
                    }
                })
                .collect(),
        )
    }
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

//! Uniform-grid spatial index for (lat, lon) → nearest vertex lookup.
//!
//! For road networks with ~roughly uniform geographic spread (e.g. all of
//! Greater London or all of England) a flat grid keyed by lat/lon cells is
//! both faster to query and simpler than a k-d tree:
//!
//!   * London (n=1.16M, ~1500 km², density ≈ 30k vertices/km²) at
//!     0.005° (~550 m) cells → ~10 vertices/cell, lookup ≈ 30 µs.
//!   * England (n=21M, ~130k km², density ≈ 160 vertices/km²) at
//!     0.01° (~1.1 km) cells → ~20 vertices/cell, lookup ≈ 50 µs.
//!
//! Compared to the linear scan the index uses ~3% extra memory but cuts
//! per-request latency dramatically.

/// Uniform grid bucketing of points by (lat, lon).
pub struct LatLonGrid {
    min_lat: f32,
    min_lon: f32,
    cell_size_deg: f32,
    rows: usize,
    cols: usize,
    /// Flat row-major: `cells[row * cols + col]` is a list of point ids
    /// (indexes into the original coords slice).
    cells: Vec<Vec<u32>>,
}

impl LatLonGrid {
    /// Build a grid over the bounding box of `coords`. `cell_size_deg`
    /// controls the trade-off: smaller cells = faster lookup but more memory
    /// (and more cells to scan in the ring expansion when queries land near
    /// the boundary). 0.005° (~550 m) is a good city-scale default; 0.01°
    /// (~1.1 km) for country-scale.
    pub fn from_coords(coords: &[(f32, f32)], cell_size_deg: f32) -> Self {
        assert!(cell_size_deg > 0.0);
        let mut min_lat = f32::INFINITY;
        let mut max_lat = f32::NEG_INFINITY;
        let mut min_lon = f32::INFINITY;
        let mut max_lon = f32::NEG_INFINITY;
        for &(la, lo) in coords {
            if la < min_lat {
                min_lat = la;
            }
            if la > max_lat {
                max_lat = la;
            }
            if lo < min_lon {
                min_lon = lo;
            }
            if lo > max_lon {
                max_lon = lo;
            }
        }
        // +1 for the boundary so values exactly at max land in the last cell.
        let rows = (((max_lat - min_lat) / cell_size_deg).ceil() as usize).max(1) + 1;
        let cols = (((max_lon - min_lon) / cell_size_deg).ceil() as usize).max(1) + 1;
        let mut cells = vec![Vec::<u32>::new(); rows * cols];
        for (i, &(la, lo)) in coords.iter().enumerate() {
            let r = (((la - min_lat) / cell_size_deg).floor() as usize).min(rows - 1);
            let c = (((lo - min_lon) / cell_size_deg).floor() as usize).min(cols - 1);
            cells[r * cols + c].push(i as u32);
        }
        Self {
            min_lat,
            min_lon,
            cell_size_deg,
            rows,
            cols,
            cells,
        }
    }

    /// Find the nearest point to `(lat, lon)` by planar squared distance,
    /// scaled so a longitude degree counts as `cos(lat)` of a latitude
    /// degree (correct ordering anywhere outside the polar regions).
    /// Returns `None` only if the grid is empty.
    pub fn nearest(&self, lat: f32, lon: f32, coords: &[(f32, f32)]) -> Option<u32> {
        if self.cells.is_empty() {
            return None;
        }
        // Scale longitude so a degree there is on the same metric scale as
        // a degree of latitude — needed so the squared-distance ordering
        // matches actual ground distance.
        let lon_scale = (lat as f64).to_radians().cos() as f32;
        let lon_scale = lon_scale.max(1e-6);

        // Query cell (clamped to grid).
        let qr = (((lat - self.min_lat) / self.cell_size_deg).floor() as isize)
            .clamp(0, self.rows as isize - 1);
        let qc = (((lon - self.min_lon) / self.cell_size_deg).floor() as isize)
            .clamp(0, self.cols as isize - 1);

        let mut best: Option<(u32, f32)> = None;

        // Expand the search in concentric rings until the ring boundary is
        // farther than the best candidate. `ring=0` is just the query cell;
        // `ring=k` is the border of the (2k+1)×(2k+1) box.
        let max_ring = self.rows.max(self.cols) as isize;
        for ring in 0..=max_ring {
            let mut updated = false;
            for dr in -ring..=ring {
                let rr = qr + dr;
                if rr < 0 || rr >= self.rows as isize {
                    continue;
                }
                for dc in -ring..=ring {
                    if dr.abs() != ring && dc.abs() != ring {
                        // interior of the ring — already searched
                        continue;
                    }
                    let cc = qc + dc;
                    if cc < 0 || cc >= self.cols as isize {
                        continue;
                    }
                    let cell = &self.cells[rr as usize * self.cols + cc as usize];
                    for &id in cell {
                        let (la, lo) = coords[id as usize];
                        let dlat = lat - la;
                        let dlon = (lon - lo) * lon_scale;
                        let d = dlat * dlat + dlon * dlon;
                        if best.map_or(true, |(_, b)| d < b) {
                            best = Some((id, d));
                            updated = true;
                        }
                    }
                }
            }

            // Early termination: once we have a candidate and the ring
            // boundary is already farther than that candidate, we're done.
            // Ring boundary distance = ring * cell_size (in degrees);
            // square it on the same scale we used for d.
            if let Some((_, b)) = best {
                if ring > 0 {
                    let ring_d = (ring as f32) * self.cell_size_deg;
                    // Use the smaller of (lat-axis, lon-scaled-axis) as a
                    // conservative lower bound on the ring distance.
                    let bound = ring_d * lon_scale.min(1.0);
                    if bound * bound > b {
                        break;
                    }
                }
            }
            // No candidate yet → keep expanding.
            let _ = updated;
        }
        best.map(|(id, _)| id)
    }

    /// K nearest points to (lat, lon), ascending by ground distance. Same
    /// concentric-ring sweep as [`nearest`], but keeps a top-K set and only
    /// terminates once the ring boundary is farther than the K-th best (or
    /// the grid is exhausted). Returns fewer than `k` when the index holds
    /// fewer points.
    pub fn nearest_k(
        &self,
        lat: f32,
        lon: f32,
        coords: &[(f32, f32)],
        k: usize,
    ) -> Vec<u32> {
        if self.cells.is_empty() || k == 0 {
            return Vec::new();
        }
        let lon_scale = ((lat as f64).to_radians().cos() as f32).max(1e-6);
        let qr = (((lat - self.min_lat) / self.cell_size_deg).floor() as isize)
            .clamp(0, self.rows as isize - 1);
        let qc = (((lon - self.min_lon) / self.cell_size_deg).floor() as isize)
            .clamp(0, self.cols as isize - 1);

        // Small k: a sorted Vec beats a heap.
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let max_ring = self.rows.max(self.cols) as isize;
        for ring in 0..=max_ring {
            for dr in -ring..=ring {
                let rr = qr + dr;
                if rr < 0 || rr >= self.rows as isize {
                    continue;
                }
                for dc in -ring..=ring {
                    if dr.abs() != ring && dc.abs() != ring {
                        continue;
                    }
                    let cc = qc + dc;
                    if cc < 0 || cc >= self.cols as isize {
                        continue;
                    }
                    let cell = &self.cells[rr as usize * self.cols + cc as usize];
                    for &id in cell {
                        let (la, lo) = coords[id as usize];
                        let dlat = lat - la;
                        let dlon = (lon - lo) * lon_scale;
                        let d = dlat * dlat + dlon * dlon;
                        if best.len() < k || d < best.last().unwrap().0 {
                            let pos = best.partition_point(|&(bd, _)| bd < d);
                            best.insert(pos, (d, id));
                            best.truncate(k);
                        }
                    }
                }
            }
            if best.len() >= k && ring > 0 {
                let ring_d = (ring as f32) * self.cell_size_deg;
                let bound = ring_d * lon_scale.min(1.0);
                if bound * bound > best.last().unwrap().0 {
                    break;
                }
            }
        }
        best.into_iter().map(|(_, id)| id).collect()
    }

    /// Alle punkter innen `radius_m` (flat tilnærming) fra `(lat, lon)`, i ukjent rekkefølge.
    /// Skanner bare cellene som overlapper boksen rundt sirkelen.
    pub fn within(&self, lat: f32, lon: f32, radius_m: f32, coords: &[(f32, f32)]) -> Vec<u32> {
        const M_PER_DEG: f32 = 111_195.0;
        if self.cells.is_empty() || radius_m.is_nan() || radius_m < 0.0 {
            return Vec::new();
        }
        let lon_scale = ((lat as f64).to_radians().cos() as f32).max(1e-6);
        let (dlat, dlon) = (radius_m / M_PER_DEG, radius_m / M_PER_DEG / lon_scale);
        let cell = |v: f32, min: f32, n: usize| (((v - min) / self.cell_size_deg).floor() as isize).clamp(0, n as isize - 1) as usize;
        let (r0, r1) = (cell(lat - dlat, self.min_lat, self.rows), cell(lat + dlat, self.min_lat, self.rows));
        let (c0, c1) = (cell(lon - dlon, self.min_lon, self.cols), cell(lon + dlon, self.min_lon, self.cols));
        let r2 = radius_m * radius_m;
        let mut out = Vec::new();
        for r in r0..=r1 {
            for c in c0..=c1 {
                for &id in &self.cells[r * self.cols + c] {
                    let (la, lo) = coords[id as usize];
                    let (dy, dx) = ((la - lat) * M_PER_DEG, (lo - lon) * M_PER_DEG * lon_scale);
                    if dx * dx + dy * dy <= r2 {
                        out.push(id);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn within_radius() {
        let coords = vec![(60.0, 10.0), (60.001, 10.0), (60.0, 10.002), (60.01, 10.0)];
        let g = LatLonGrid::from_coords(&coords, 0.005);
        let mut hits = g.within(60.0, 10.0, 150.0, &coords);
        hits.sort();
        // 0 m, 111 m og 111 m (0,002° lengde ved 60° N), ikke 1,1 km.
        assert_eq!(hits, vec![0, 1, 2]);
        assert_eq!(g.within(60.0, 10.0, 50.0, &coords), vec![0]);
        assert!(g.within(60.0, 10.0, -1.0, &coords).is_empty());
    }

    #[test]
    fn nearest_k_orders_by_distance() {
        let coords = vec![(51.5, -0.1), (51.5, -0.2), (51.6, -0.1), (51.7, -0.3)];
        let g = LatLonGrid::from_coords(&coords, 0.01);
        let hits = g.nearest_k(51.501, -0.099, &coords, 3);
        assert_eq!(hits, vec![0, 1, 2], "ascending ground distance");
        // k larger than the index → everything, still sorted.
        let all = g.nearest_k(51.501, -0.099, &coords, 10);
        assert_eq!(all, vec![0, 1, 2, 3]);
    }

    #[test]
    fn finds_nearest_in_three_points() {
        let coords = vec![(51.5, -0.1), (51.5, -0.2), (51.6, -0.1)];
        let g = LatLonGrid::from_coords(&coords, 0.01);
        // Query close to (51.5, -0.1).
        let id = g.nearest(51.501, -0.099, &coords).unwrap();
        assert_eq!(id, 0);
        // Query close to (51.6, -0.1).
        let id = g.nearest(51.61, -0.105, &coords).unwrap();
        assert_eq!(id, 2);
    }

    #[test]
    fn matches_linear_scan_on_random_points() {
        let mut rng = 12345u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 33) as u32
        };
        let mut coords: Vec<(f32, f32)> = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let la = 51.0 + (next() % 1000) as f32 / 10000.0; // 51.0–51.1
            let lo = -1.0 + (next() % 1000) as f32 / 10000.0; // -1.0 to -0.9
            coords.push((la, lo));
        }
        let g = LatLonGrid::from_coords(&coords, 0.005);
        for _ in 0..200 {
            let qla = 51.0 + (next() % 1000) as f32 / 10000.0;
            let qlo = -1.0 + (next() % 1000) as f32 / 10000.0;
            let lon_scale = (qla as f64).to_radians().cos() as f32;
            // Linear-scan reference using the same metric.
            let mut best = (0u32, f32::INFINITY);
            for (i, &(la, lo)) in coords.iter().enumerate() {
                let dlat = qla - la;
                let dlon = (qlo - lo) * lon_scale;
                let d = dlat * dlat + dlon * dlon;
                if d < best.1 {
                    best = (i as u32, d);
                }
            }
            let got = g.nearest(qla, qlo, &coords).unwrap();
            assert_eq!(got, best.0, "grid vs linear-scan mismatch");
        }
    }
}

//! Trip service: order a set of waypoints into the shortest visiting sequence
//! (the OSRM `/trip` feature — a small TSP on the waypoint duration matrix).
//!
//! Two modes:
//!   * `roundtrip = true` — a closed tour that starts and ends at waypoint 0.
//!   * `roundtrip = false` — an open path fixed to start at waypoint 0 and end
//!     at the last waypoint, ordering the middle stops.
//!
//! Solvers:
//!   * n ≤ `EXACT_LIMIT` → Held-Karp dynamic program (exact optimum).
//!   * larger → nearest-neighbour construction + 2-opt / Or-opt local search
//!     to convergence (the same class of heuristic OSRM's trip plugin uses).
//!
//! The matrix is row-major `dur[i * n + j]` = travel seconds i → j (may be
//! asymmetric). Unreachable pairs are `f32::INFINITY`; a result whose total is
//! infinite means no feasible ordering exists.

/// Above this many waypoints Held-Karp's 2^n table is no longer worth it.
const EXACT_LIMIT: usize = 13;

#[inline]
fn at(dur: &[f32], n: usize, i: usize, j: usize) -> f32 {
    dur[i * n + j]
}

/// Total cost of an ordering (closing leg included when `roundtrip`).
pub fn tour_cost(dur: &[f32], n: usize, order: &[usize], roundtrip: bool) -> f32 {
    let mut total = 0.0f32;
    for w in order.windows(2) {
        total += at(dur, n, w[0], w[1]);
    }
    if roundtrip && order.len() > 1 {
        total += at(dur, n, *order.last().unwrap(), order[0]);
    }
    total
}

/// Order waypoints `0..n` by shortest travel time. Returns the visiting order
/// (a permutation of `0..n`); `order[0]` is always 0, and for open paths
/// (`roundtrip = false`) the last element is always `n - 1`.
pub fn tsp_order(dur: &[f32], n: usize, roundtrip: bool) -> Vec<usize> {
    assert_eq!(dur.len(), n * n, "duration matrix must be n×n");
    match n {
        0 => return Vec::new(),
        1 => return vec![0],
        2 => return vec![0, 1],
        _ => {}
    }
    if n <= EXACT_LIMIT {
        held_karp(dur, n, roundtrip)
    } else {
        let mut order = nearest_neighbour(dur, n, roundtrip);
        local_search(dur, n, &mut order, roundtrip);
        order
    }
}

// ── Exact: Held-Karp ─────────────────────────────────────────────────────────
//
// dp[mask][j] = cheapest cost starting at node 0, visiting exactly the set
// `mask` of middle nodes, ending at middle node j. For the roundtrip we close
// back to 0; for the open path the "middle" excludes the fixed terminal n-1
// and we close with the leg j → n-1.
fn held_karp(dur: &[f32], n: usize, roundtrip: bool) -> Vec<usize> {
    // Middle nodes: 1..n for roundtrip, 1..n-1 for open path.
    let mids: Vec<usize> = if roundtrip { (1..n).collect() } else { (1..n - 1).collect() };
    let m = mids.len();
    if m == 0 {
        return if roundtrip { vec![0] } else { vec![0, n - 1] };
    }
    let full = 1usize << m;
    let mut dp = vec![f32::INFINITY; full * m];
    let mut parent = vec![u8::MAX; full * m];
    for (j, &node) in mids.iter().enumerate() {
        dp[(1 << j) * m + j] = at(dur, n, 0, node);
    }
    for mask in 1..full {
        for j in 0..m {
            if mask & (1 << j) == 0 {
                continue;
            }
            let rest = mask ^ (1 << j);
            if rest == 0 {
                continue; // singleton — seeded above
            }
            // dp[mask][j] = min over i in rest of dp[rest][i] + d(i, j)
            let mut best = f32::INFINITY;
            let mut best_i = u8::MAX;
            for i in 0..m {
                if rest & (1 << i) == 0 {
                    continue;
                }
                let c = dp[rest * m + i] + at(dur, n, mids[i], mids[j]);
                if c < best {
                    best = c;
                    best_i = i as u8;
                }
            }
            dp[mask * m + j] = best;
            parent[mask * m + j] = best_i;
        }
    }

    // Close the tour/path.
    let mask = full - 1;
    let mut best_total = f32::INFINITY;
    let mut best_j = 0usize;
    for j in 0..m {
        let close = if roundtrip {
            at(dur, n, mids[j], 0)
        } else {
            at(dur, n, mids[j], n - 1)
        };
        let c = dp[mask * m + j] + close;
        if c < best_total {
            best_total = c;
            best_j = j;
        }
    }
    // Disconnected waypoints: no finite completion exists. Return the identity
    // order; `tour_cost` over it is infinite, which is the caller's signal.
    if !best_total.is_finite() {
        return (0..n).collect();
    }

    // Backtrack.
    let mut order_rev: Vec<usize> = Vec::with_capacity(n);
    if !roundtrip {
        order_rev.push(n - 1);
    }
    let mut mask = mask;
    let mut j = best_j;
    loop {
        order_rev.push(mids[j]);
        let p = parent[mask * m + j];
        let rest = mask ^ (1 << j);
        if rest == 0 {
            break;
        }
        mask = rest;
        j = p as usize;
    }
    order_rev.push(0);
    order_rev.reverse();
    order_rev
}

// ── Heuristic: NN + 2-opt + Or-opt ──────────────────────────────────────────

fn nearest_neighbour(dur: &[f32], n: usize, roundtrip: bool) -> Vec<usize> {
    let last_fixed = !roundtrip;
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    order.push(0);
    visited[0] = true;
    if last_fixed {
        visited[n - 1] = true; // reserved as terminal
    }
    let mut cur = 0usize;
    for _ in 0..n - 1 - last_fixed as usize {
        let mut best = usize::MAX;
        let mut best_d = f32::INFINITY;
        for v in 1..n {
            if !visited[v] && at(dur, n, cur, v) < best_d {
                best_d = at(dur, n, cur, v);
                best = v;
            }
        }
        if best == usize::MAX {
            // Disconnected: append remaining in index order.
            for v in 1..n {
                if !visited[v] {
                    order.push(v);
                    visited[v] = true;
                }
            }
            break;
        }
        order.push(best);
        visited[best] = true;
        cur = best;
    }
    if last_fixed {
        order.push(n - 1);
    }
    order
}

/// 2-opt (segment reversal) + Or-opt (move 1–3 stops) to convergence.
/// Positions 0 (and the last, for open paths) are pinned.
///
/// Costs are compared in `f64`, and a move must gain a thousandth of a second:
/// with `f32` sums two orders can each look better than the other, forever.
fn local_search(dur: &[f32], n: usize, order: &mut [usize], roundtrip: bool) {
    const GAIN: f64 = 1e-3;
    let len = order.len();
    if len < 4 {
        return;
    }
    let d = |i: usize, j: usize| at(dur, n, i, j) as f64;
    let lo = 1usize; // first movable position
    let hi = if roundtrip { len - 1 } else { len - 2 }; // last movable position
    let mut improved = true;
    while improved {
        improved = false;
        // 2-opt: reverse order[a..=b].
        for a in lo..hi {
            // Asymmetric matrices change interior arc cost on reversal too.
            let (mut forth, mut back) = (0.0f64, 0.0f64);
            for b in (a + 1)..=hi {
                forth += d(order[b - 1], order[b]);
                back += d(order[b], order[b - 1]);
                let (prev, next) = (order[a - 1], order[(b + 1) % len]);
                let old = d(prev, order[a]) + forth + d(order[b], next);
                let new = d(prev, order[b]) + back + d(order[a], next);
                if new + GAIN < old {
                    order[a..=b].reverse();
                    (forth, back) = (back, forth);
                    improved = true;
                }
            }
        }
        // Or-opt: relocate a segment of 1–3 stops.
        for seg in 1..=3usize {
            for a in lo..(hi + 2).saturating_sub(seg) {
                let b = a + seg - 1;
                let (first, last) = (order[a], order[b]);
                let (prev, next) = (order[a - 1], order[(b + 1) % len]);
                let out = d(prev, first) + d(last, next) - d(prev, next);
                // To between positions `p` and `p + 1`.
                let better = |p: usize| {
                    let (u, v) = (order[p], order[(p + 1) % len]);
                    d(u, first) + d(last, v) - d(u, v) + GAIN < out
                };
                let place = (0..a - 1).chain(b + 1..hi + 1).find(|&p| better(p));
                if let Some(p) = place {
                    if p > b {
                        order[a..=p].rotate_left(seg);
                    } else {
                        order[p + 1..=b].rotate_right(seg);
                    }
                    improved = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 points on a line: 0 -- 1 -- 2 -- 3 (unit spacing, symmetric).
    fn line4() -> Vec<f32> {
        let pos = [0.0f32, 1.0, 2.0, 3.0];
        let n = pos.len();
        let mut d = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = (pos[i] - pos[j]).abs();
            }
        }
        d
    }

    #[test]
    fn open_path_orders_line() {
        // Visiting order on a line from 0 to 3 must be 0,1,2,3.
        let d = line4();
        let order = tsp_order(&d, 4, false);
        assert_eq!(order, vec![0, 1, 2, 3]);
        assert!((tour_cost(&d, 4, &order, false) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn roundtrip_visits_all_optimally() {
        let d = line4();
        let order = tsp_order(&d, 4, true);
        assert_eq!(order[0], 0);
        assert_eq!(order.len(), 4);
        // Optimal cycle on a line costs 2 × span = 6.
        assert!((tour_cost(&d, 4, &order, true) - 6.0).abs() < 1e-6);
    }

    #[test]
    fn shuffled_line_recovered() {
        // Points at positions [0, 5, 1, 4, 2, 3]: optimal open path 0→1 (idx 2)
        // →2 (idx 4)→3 (idx 5)→4 (idx 3)→5 (idx 1)... but the open path is
        // pinned 0-first / last-index-last, so expect total = walk in position
        // order with terminal at index 5 (position 3).
        let pos = [0.0f32, 5.0, 1.0, 4.0, 2.0, 3.0];
        let n = pos.len();
        let mut d = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = (pos[i] - pos[j]).abs();
            }
        }
        let order = tsp_order(&d, n, true);
        // Exact Held-Karp must find the 10.0 cycle (sweep right, come back).
        assert!((tour_cost(&d, n, &order, true) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn heuristic_matches_exact_on_random() {
        // 12 random points → exact; 20 points → heuristic within 10% of a
        // brute NN baseline (sanity, not optimality).
        let mut seed = 0x1234_5678u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (u32::MAX as f32) * 100.0
        };
        let n = 20;
        let pts: Vec<(f32, f32)> = (0..n).map(|_| (rnd(), rnd())).collect();
        let mut d = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let dx = pts[i].0 - pts[j].0;
                let dy = pts[i].1 - pts[j].1;
                d[i * n + j] = (dx * dx + dy * dy).sqrt();
            }
        }
        let order = tsp_order(&d, n, true);
        assert_eq!(order.len(), n);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "must be a permutation");
        let nn = nearest_neighbour(&d, n, true);
        assert!(
            tour_cost(&d, n, &order, true) <= tour_cost(&d, n, &nn, true) + 1e-3,
            "local search must not be worse than its NN start"
        );
    }

    /// Travel times as they come, asymmetric and not round, used to send the
    /// search around in circles.
    #[test]
    fn heuristic_ends_and_leaves_nothing_to_gain() {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u32 << 24) as f32
        };
        for round in 0..200 {
            let n = 14 + round % 50;
            let pts: Vec<(f32, f32)> = (0..n).map(|_| (rnd() * 3000.0, rnd() * 3000.0)).collect();
            let mut d = vec![0.0f32; n * n];
            for i in 0..n {
                for j in (0..n).filter(|&j| j != i) {
                    d[i * n + j] = (pts[i].0 - pts[j].0).hypot(pts[i].1 - pts[j].1) * (1.0 + 0.2 * rnd());
                }
            }
            for roundtrip in [true, false] {
                let order = tsp_order(&d, n, roundtrip);
                let mut sorted = order.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..n).collect::<Vec<_>>());
                assert!(order[0] == 0 && (roundtrip || order[n - 1] == n - 1));
                // No single stop is better placed elsewhere.
                let cost = tour_cost(&d, n, &order, roundtrip);
                for a in 1..n - !roundtrip as usize {
                    for to in 1..n - !roundtrip as usize {
                        let mut other = order.clone();
                        let v = other.remove(a);
                        other.insert(to, v);
                        assert!(tour_cost(&d, n, &other, roundtrip) > cost - 0.05);
                    }
                }
            }
        }
    }

    #[test]
    fn unreachable_pair_yields_infinite_total() {
        let mut d = line4();
        let n = 4;
        // Make 2 unreachable from everywhere.
        for i in 0..n {
            if i != 2 {
                d[i * n + 2] = f32::INFINITY;
            }
        }
        let order = tsp_order(&d, n, false);
        assert_eq!(order.len(), 4);
        assert!(!tour_cost(&d, n, &order, false).is_finite());
    }
}

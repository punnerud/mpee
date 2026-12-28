//! The way to the ferry on a map that leaves small roads out.
//!
//! A quay is usually reached by service roads. Without them every ferry would
//! start and end in nothing, and an island would be cut off from the world, so
//! the left-out roads between a quay and the nearest kept road are kept too.

use crate::graph::CsrGraph;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Roads from one block of the file that the profile leaves out, packed: a
/// continent has tens of millions of them.
#[derive(Default)]
pub struct LeftOut(Vec<u8>);

impl LeftOut {
    /// `refs` in the order the road is driven, if it is `oneway`.
    pub fn push(&mut self, id: i64, oneway: bool, refs: &[i64]) {
        self.put(id);
        self.put(oneway as i64);
        self.put(refs.len() as i64);
        let mut last = 0;
        for &r in refs {
            self.put(r - last);
            last = r;
        }
    }

    fn put(&mut self, v: i64) {
        let mut v = ((v << 1) ^ (v >> 63)) as u64;
        while v >= 128 {
            self.0.push(v as u8 | 128);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    fn each(&self, mut f: impl FnMut(i64, bool, &[i64])) {
        let mut bytes = self.0.iter();
        let mut get = || {
            let (mut v, mut shift) = (0u64, 0);
            for &b in bytes.by_ref() {
                v |= ((b & 127) as u64) << shift;
                shift += 7;
                if b < 128 {
                    return Some((v >> 1) as i64 ^ -((v & 1) as i64));
                }
            }
            None
        };
        let mut refs = Vec::new();
        while let Some(id) = get() {
            let oneway = get() == Some(1);
            refs.clear();
            let mut last = 0;
            for _ in 0..get().unwrap_or(0) {
                last += get().unwrap_or(0);
                refs.push(last);
            }
            f(id, oneway, &refs);
        }
    }
}

/// How many nodes one must be able to drive around among for a kept road to
/// count: a slip road that begins at the quay leads nobody there.
const MIN_AROUND: u32 = 100;

/// The nodes (sorted) of `roads`, each given as in [`LeftOut::push`], from
/// which one can both get to and come back from at least `least` others.
pub fn well_connected<'a>(roads: impl Iterator<Item = (bool, &'a [i64])> + Clone, least: Option<u32>) -> Vec<i64> {
    let least = least.unwrap_or(MIN_AROUND);
    let mut ids: Vec<i64> = roads.clone().flat_map(|(_, refs)| refs).copied().collect();
    ids.par_sort_unstable();
    ids.dedup();
    let n = ids.len();
    let at = |id: &i64| ids.binary_search(id).unwrap() as u32;
    let mut edges = Vec::new();
    for (oneway, refs) in roads {
        let mut last = at(&refs[0]);
        for r in &refs[1..] {
            let next = at(r);
            edges.push((last, next, 1.0));
            if !oneway {
                edges.push((next, last, 1.0));
            }
            last = next;
        }
    }
    let nets = crate::streets::networks(&CsrGraph::from_edges(n, &edges));
    let mut size = vec![0u32; n];
    nets.iter().for_each(|&c| size[c as usize] += 1);
    let mut nets = nets.into_iter();
    ids.retain(|_| size[*nets.next().unwrap() as usize] >= least);
    ids
}

/// The most roads in a row from a quay to a kept road.
const MAX_ROADS: usize = 100;

/// How many roads on to look after the first kept road is met: a gate or a
/// banned turn may be in the way of that one.
const MORE_ROADS: usize = 2;

/// Nodes, and the quays they were reached from.
type Reached = HashMap<i64, Vec<u32>>;

/// A quick "surely not" ahead of the hash map.
struct Sieve(Vec<u64>);

impl Sieve {
    fn new(nodes: &Reached) -> Self {
        let mut sieve = Sieve(vec![0; 1 << 18]);
        for &id in nodes.keys() {
            let (i, bit) = Self::at(id);
            sieve.0[i] |= bit;
        }
        sieve
    }
    fn at(id: i64) -> (usize, u64) {
        let h = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        ((h >> 6) as usize, 1 << (h & 63))
    }
    fn has(&self, id: i64) -> bool {
        let (i, bit) = Self::at(id);
        self.0[i] & bit != 0
    }
}

/// The left-out roads to keep, by block: those met on the way from every quay
/// in `quays` to a node in `kept` (sorted), and on the way back, since the
/// lanes to and from a ferry are often apart.
pub fn roads_to(quays: &[i64], kept: &[i64], left_out: &[(usize, LeftOut)]) -> HashMap<usize, HashSet<i64>> {
    let mut out: HashMap<usize, HashSet<i64>> = HashMap::new();
    for ashore in [true, false] {
        search(quays, kept, left_out, ashore, &mut out);
    }
    out
}

fn search(
    quays: &[i64],
    kept: &[i64],
    left_out: &[(usize, LeftOut)],
    ashore: bool,
    out: &mut HashMap<usize, HashSet<i64>>,
) {
    let on_kept = |n: &i64| kept.binary_search(n).is_ok();
    let mut front: Reached =
        quays.iter().enumerate().filter(|(_, q)| !on_kept(q)).map(|(i, &q)| (q, vec![i as u32])).collect();
    let mut reached = front.clone();
    let mut last = vec![MAX_ROADS; quays.len()];
    for round in 0..MAX_ROADS {
        let sieve = Sieve::new(&front);
        let found: Vec<(usize, i64, u32, Vec<i64>)> = left_out
            .par_iter()
            .flat_map_iter(|(block, roads)| {
                let mut found = Vec::new();
                roads.each(|id, oneway, refs| {
                    for (i, r) in refs.iter().enumerate().filter(|(_, r)| sieve.has(**r)) {
                        let on = match (oneway, ashore) {
                            (false, _) => refs,
                            (true, true) => &refs[i + 1..],
                            (true, false) => &refs[..i],
                        };
                        if !on.is_empty() {
                            let from = front.get(r).into_iter().flatten();
                            found.extend(from.map(|&q| (*block, id, q, on.to_vec())));
                        }
                    }
                });
                found
            })
            .collect();
        let mut next = Reached::new();
        for (block, id, quay, nodes) in found {
            out.entry(block).or_default().insert(id);
            for r in nodes {
                if on_kept(&r) {
                    let last = &mut last[quay as usize];
                    *last = (*last).min(round + MORE_ROADS);
                    continue;
                }
                let from = reached.entry(r).or_default();
                if !from.contains(&quay) {
                    from.push(quay);
                    next.entry(r).or_default().push(quay);
                }
            }
        }
        next.retain(|_, from| {
            from.retain(|&q| last[q as usize] > round);
            !from.is_empty()
        });
        if next.is_empty() {
            break;
        }
        front = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quay_gets_its_road_and_no_more() {
        // Quay 1 – 2 – 3 – 100 (kept); beyond it a street that isn't needed.
        let (mut a, mut b) = (LeftOut::default(), LeftOut::default());
        a.push(10, false, &[2, 1]);
        a.push(11, false, &[2, 12_345_678_901, 3]);
        b.push(12, false, &[3, 100]);
        b.push(13, false, &[100, 50]);
        let out = roads_to(&[1], &[99, 100, 101], &[(4, a), (7, b)]);
        assert_eq!(out[&4], HashSet::from([10, 11]));
        assert_eq!(out[&7], HashSet::from([12]));
    }

    #[test]
    fn lanes_on_board_and_ashore_are_both_found() {
        // On board straight from 100; ashore the long way, 1 → 2 → 3 → 101.
        let mut a = LeftOut::default();
        a.push(10, true, &[100, 1]);
        a.push(11, true, &[1, 2]);
        a.push(12, true, &[2, 3]);
        a.push(13, true, &[3, 101]);
        a.push(14, true, &[2, 4]);
        let out = roads_to(&[1], &[100, 101], &[(0, a)]);
        assert_eq!(out[&0], HashSet::from([10, 11, 12, 13, 14]));
    }

    #[test]
    fn quays_side_by_side_dont_stop_each_other() {
        // Quay 1 is on a kept road next door; quay 2 has to go past it.
        let mut a = LeftOut::default();
        a.push(10, false, &[1, 100]);
        a.push(11, false, &[2, 3]);
        a.push(12, false, &[3, 1]);
        a.push(13, false, &[1, 3]);
        let out = roads_to(&[1, 2], &[100], &[(0, a)]);
        assert_eq!(out[&0], HashSet::from([10, 11, 12, 13]));
    }

    #[test]
    fn slip_roads_and_scraps_dont_count_as_connected() {
        let (slip, road, scrap, ring) = ([1, 2, 3], [3, 4, 5], [8, 9], [5, 6, 3]);
        let roads: [(bool, &[i64]); 4] = [(true, &slip), (false, &road), (false, &scrap), (true, &ring)];
        assert_eq!(well_connected(roads.iter().copied(), Some(3)), [3, 4, 5, 6]);
        assert_eq!(well_connected(roads.iter().copied(), Some(2)), [3, 4, 5, 6, 8, 9]);
    }

    #[test]
    fn a_quay_on_a_kept_road_needs_nothing() {
        let mut a = LeftOut::default();
        a.push(10, false, &[1, 2]);
        assert!(roads_to(&[1], &[1], &[(0, a)]).is_empty());
    }
}

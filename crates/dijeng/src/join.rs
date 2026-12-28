//! Several built maps made into one, joined where they overlap.
//!
//! Country extracts share the roads that cross their borders, with the same
//! OSM ids. Each map is read and worked out on its own, which bounds the
//! memory that takes; here the shared places become one. Of a shared junction
//! the map that knows the most roads there counts, with its turn rules. The
//! result is an ordinary map in which every part keeps to its own stretch of
//! the files (`<map>.regions`), so that work in one part leaves the others'
//! on disk.

use crate::addresses::{self, AddressIndex};
use crate::big::Big;
use crate::build::Names;
use crate::cache_pp::{self, PpFull};
use crate::graph::CsrGraph;
use crate::names::{NameTable, NO_NAME};
use crate::preprocess::Preprocessed;
use crate::search::{IdMap, NONE};
use crate::streets::{flag, Net, Parsed, Streets, Text};
use std::collections::HashMap;

struct Part {
    net: Net,
    coords: crate::buffer::Buffer<(f32, f32)>,
    st: Streets,
    names: Option<NameTable>,
}

/// The same road node in several maps.
struct Shared {
    /// `(map, node)`, the one that counts first.
    at: Vec<(u32, u32)>,
}

impl Shared {
    fn within(&self, map: u32) -> Option<u32> {
        self.at.iter().find(|x| x.0 == map).map(|x| x.1)
    }
}

/// The parts of a joined map, ready to be written.
pub(crate) struct Joined {
    pub graph: Preprocessed,
    pub coords: crate::buffer::Buffer<(f32, f32)>,
    pub names: Names,
    pub streets: Parsed,
    /// The first node of every map.
    pub first: Vec<u32>,
    /// How many places several maps have.
    pub shared: usize,
    /// Roads known at a shared place only by a map that doesn't count there.
    pub extra: usize,
}

/// Read `maps` and put them together. Every map keeps the order it has its
/// nodes in, so what was near stays near.
pub(crate) fn join(maps: &[String]) -> Result<Joined, String> {
    let mut parts = Vec::with_capacity(maps.len());
    let mut delta = f32::INFINITY;
    for m in maps {
        let PpFull { graph, reverse, edge_dist, coords, delta: d, .. } =
            cache_pp::load_mmap(format!("{m}.pp")).map_err(|e| format!("{m}.pp: {e}"))?;
        let n = graph.n;
        let st = Streets::load_mmap(format!("{m}.streets").as_ref(), n).map_err(|e| format!("{m}.streets: {e}"))?;
        let names = NameTable::load_mmap(format!("{m}.names"), n).ok();
        delta = delta.min(d);
        parts.push(Part { net: Net { graph, reverse, dist: edge_dist }, coords, st, names });
    }
    if let Some(p) = parts.iter().find(|p| p.st.profile != parts[0].st.profile) {
        return Err(format!("maps for {} and {} can't be joined", parts[0].st.profile, p.st.profile));
    }

    // Which road nodes are in several maps.
    let mut all: Big<(i64, u32, u32)> = Big::new();
    for (m, p) in parts.iter().enumerate() {
        let road = (0..p.net.graph.n).filter(|&v| p.st.base[v] as usize == v);
        all.extend(road.map(|v| (p.st.osm_id[v], m as u32, v as u32)));
    }
    all.sort_unstable();
    let mut shared: Vec<Shared> = Vec::new();
    let mut find: Vec<IdMap<u32, u32>> = vec![IdMap::default(); parts.len()];
    for same in all.chunk_by(|a, b| a.0 == b.0).filter(|s| s.len() > 1) {
        let at: Vec<(u32, u32)> = same.iter().map(|x| (x.1, x.2)).collect();
        for &(m, v) in &at {
            find[m as usize].insert(v, shared.len() as u32);
        }
        shared.push(Shared { at });
    }
    drop(all);
    // Among maps with as many roads there, the one with most turn rules: its
    // copies of the place are what remembers a junction close by.
    let mut copies: Vec<IdMap<u32, Vec<u32>>> = vec![IdMap::default(); parts.len()];
    for (m, p) in parts.iter().enumerate() {
        for v in 0..p.net.graph.n {
            let b = p.st.base[v];
            if b as usize != v && find[m].contains_key(&b) {
                copies[m].entry(b).or_default().push(v as u32);
            }
        }
    }
    for s in &mut shared {
        s.at.sort_by_key(|&(m, v)| {
            let rules = copies[m as usize].get(&v).map_or(0, Vec::len);
            (std::cmp::Reverse((parts[m as usize].st.at(v).count(), rules)), m)
        });
    }
    let twin = |m: usize, v: u32| find[m].get(&v).map(|&i| &shared[i as usize]);
    // The map whose version of a road node counts, and the node there.
    let owner = |m: usize, v: u32| twin(m, v).map_or((m as u32, v), |s| s.at[0]);

    // New ids: every map's own nodes, with their copies.
    let mut id: Vec<Big<u32>> = Vec::with_capacity(parts.len());
    let (mut coords, mut first) = (Big::new(), Vec::new());
    for (m, p) in parts.iter().enumerate() {
        first.push(coords.len() as u32);
        id.push(
            (0..p.net.graph.n as u32)
                .map(|v| {
                    if owner(m, p.st.base[v as usize]).0 != m as u32 {
                        return NONE;
                    }
                    coords.push(p.coords[v as usize]);
                    coords.len() as u32 - 1
                })
                .collect(),
        );
    }
    let place = |m: usize, v: u32| {
        let (o, w) = owner(m, v);
        id[o as usize][w as usize]
    };

    let n = coords.len();
    // A road between two shared places, as the map `o` has it.
    let known = |m: usize, o: u32, a: u32, b: u32| {
        let (a, b) = (twin(m, a)?.within(o)?, twin(m, b)?.within(o)?);
        let st = &parts[o as usize].st;
        st.between(a, b).or_else(|| st.between(b, a)).map(|_| (a, b))
    };
    // Where the road `x` → `y` of map `o` leads for one who is at `head` in map
    // `m` after it. With a past there (a junction just passed, a restriction
    // half driven), to the copy in `o` that remembers the same.
    let arrive = |m: usize, head: u32, o: u32, x: u32, y: u32| -> Option<u32> {
        let (p, other) = (&parts[m], &parts[o as usize]);
        let plain = other.net.head_of(x, y, &other.st.base)?.0;
        if plain != y || p.st.base[head as usize] == head {
            return Some(plain);
        }
        let exits = |p: &Part, v: u32| -> Vec<i64> {
            let mut to: Vec<i64> = p.net.out(v).filter(|e| e.2 != 0.0).map(|e| p.st.osm_id[p.st.base[e.0 as usize] as usize]).collect();
            to.sort_unstable();
            to.dedup();
            to
        };
        let here = exits(p, head);
        let differ = |v: u32| {
            let there = exits(other, v);
            let common = here.iter().filter(|x| there.binary_search(x).is_ok()).count();
            here.len() + there.len() - 2 * common
        };
        let from = copies[o as usize].get(&x).into_iter().flatten();
        from.flat_map(|&c| other.net.out(c))
            .filter(|e| e.2 != 0.0 && e.0 != y && other.st.base[e.0 as usize] == y)
            .map(|e| e.0)
            .min_by_key(|&v| (differ(v), v))
            .or(Some(plain))
    };
    // Roads from a shared place that the map that counts there doesn't have.
    let mut extra: Vec<(u32, u32, f32, f32)> = Vec::new();
    let mut extra_roads = 0;
    let missing = |m: usize, a: u32, b: u32| {
        let o = owner(m, a).0;
        o != m as u32 && known(m, o, a, b).is_none()
    };
    for (m, p) in parts.iter().enumerate() {
        for (i, &(a, b)) in p.st.ends.iter().enumerate().filter(|(_, e)| missing(m, e.0, e.1)) {
            extra_roads += 1;
            let ((x, y), (ab, ba), d) = ((place(m, a), place(m, b)), p.st.secs[i], p.st.metres[i]);
            if ab.is_finite() {
                extra.push((x, y, ab, d));
            }
            if ba.is_finite() && owner(m, b).0 != m as u32 {
                extra.push((y, x, ba, d));
            }
        }
    }
    extra.sort_by_key(|e| e.0);
    let mut extra = extra.into_iter().peekable();
    let (mut head, mut light) = (Big::new(), Big::new());
    head.push(0u32);
    let (mut to, mut secs, mut metres) = (Big::new(), Big::new(), Big::new());
    let mut edges: Vec<(u32, f32, f32)> = Vec::new();
    let mut st = Parsed { base: Big::filled(0, n), pos: Big::filled((0, 0), n), osm_id: Big::filled(0, n), ..Default::default() };
    let mut node_name = Big::filled(NO_NAME, n);
    let (mut name_pool, mut street_nodes): (Vec<String>, Vec<Vec<u32>>) = (Vec::new(), Vec::new());
    let mut name_ids: HashMap<String, u32> = HashMap::new();
    for (m, p) in parts.iter().enumerate() {
        let s = &p.st;
        for v in 0..p.net.graph.n as u32 {
            let u = id[m][v as usize];
            if u == NONE {
                continue;
            }
            let from = s.base[v as usize];
            st.base[u as usize] = id[m][from as usize];
            st.pos[u as usize] = s.pos[v as usize];
            st.osm_id[u as usize] = s.osm_id[v as usize];
            edges.clear();
            for (head, secs, metres) in p.net.out(v) {
                let there = id[m][head as usize];
                if there != NONE {
                    edges.push((there, secs, metres));
                    continue;
                }
                // Over to another map: arrive as its rules have it.
                let b = s.base[head as usize];
                let o = owner(m, b).0;
                match known(m, o, from, b) {
                    Some((x, y)) => {
                        // The time is this map's: it has the turn before.
                        if let Some(head) = arrive(m, head, o, x, y) {
                            edges.push((id[o as usize][head as usize], secs, metres));
                        }
                    }
                    None => edges.push((place(m, b), secs, metres)),
                }
            }
            while let Some(e) = extra.next_if(|e| e.0 == u) {
                edges.push((e.1, e.2, e.3));
            }
            edges.sort_by_key(|e| e.1 > delta);
            light.push(edges.iter().filter(|e| e.1 <= delta).count() as u32);
            for e in &edges {
                to.push(e.0);
                secs.push(e.1);
                metres.push(e.2);
            }
            head.push(to.len() as u32);
        }
        let first_way = st.way_id.len() as u32;
        for w in 0..s.way_id.len() as u32 {
            let mut text = |t| st.texts.add(s.text(w, t));
            st.way_id.push(s.way_id[w as usize]);
            st.way_flags.push(s.way_flags[w as usize] | if s.left_hand { flag::LEFT_HAND } else { 0 });
            st.way_class.push(s.way_class[w as usize]);
            let text = [
                text(Text::Name),
                text(Text::Ref),
                text(Text::Destinations),
                text(Text::Exits),
                text(Text::Pronunciation),
                text(Text::LanesForward),
                text(Text::LanesBackward),
            ];
            st.way_text.push(text);
        }
        for (i, &(a, b)) in s.ends.iter().enumerate() {
            if owner(m, a).0 != m as u32 && !missing(m, a, b) {
                continue;
            }
            st.ends.push((place(m, a), place(m, b)));
            st.secs.push(s.secs[i]);
            st.metres.push(s.metres[i]);
            st.way.push(first_way + s.way[i]);
        }
        st.data_version = st.data_version.max(s.data_version.clone());
        if let Some(names) = &p.names {
            let new: Vec<u32> = (0..names.len() as u32)
                .map(|k| {
                    let name = names.name_by_id(k).unwrap_or("");
                    let i = *name_ids.entry(name.to_owned()).or_insert_with(|| {
                        name_pool.push(name.to_owned());
                        street_nodes.push(Vec::new());
                        name_pool.len() as u32 - 1
                    });
                    street_nodes[i as usize].extend(names.street_nodes(k).iter().map(|&v| place(m, v)));
                    i
                })
                .collect();
            for (v, &u) in id[m].iter().enumerate().filter(|x| *x.1 != NONE) {
                node_name[u as usize] = names.id_of(v as u32).map_or(NO_NAME, |k| new[k as usize]);
            }
        }
    }

    let shared = shared.len();
    let graph = CsrGraph { n, head: head.into(), edge_to: to.into(), edge_w: secs.into() };
    let graph = Preprocessed {
        graph,
        edge_dist: metres.into(),
        light_count: light.into(),
        new_id: (0..n as u32).collect::<Big<_>>().into(),
        delta_used: delta,
    };
    let names = Names { of_node: node_name.into(), pool: name_pool, nodes: street_nodes };
    Ok(Joined { graph, coords: coords.into(), names, streets: st, first, shared, extra: extra_roads })
}

/// Put the house numbers of `maps` together. Those near a border are in several.
pub(crate) fn addresses(maps: &[String], to: &std::path::Path) -> std::io::Result<usize> {
    // They are read in no order, which is slow from a disk but not from memory.
    for m in maps {
        let _ = std::fs::File::open(format!("{m}.addr")).and_then(|mut f| std::io::copy(&mut f, &mut std::io::sink()));
    }
    let parts: Vec<AddressIndex> = maps.iter().filter_map(|m| AddressIndex::load_mmap(format!("{m}.addr")).ok()).collect();
    let mut first = vec![0];
    first.extend(parts.iter().scan(0, |n, p| {
        *n += p.len();
        Some(*n)
    }));
    addresses::save_views(to, first[parts.len()], |i| {
        let p = first.partition_point(|&f| f <= i) - 1;
        parts[p].view(i - first[p])
    })
}

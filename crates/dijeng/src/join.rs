//! Several built maps made into one, joined where they overlap.
//!
//! Country extracts share the roads that cross their borders, with the same
//! OSM ids. Each map is read and worked out on its own, which bounds the
//! memory that takes; here the shared places become one. Of a shared junction
//! the map that knows the most roads there counts, with its turn rules. The
//! result is an ordinary map in which every part keeps to its own stretch of
//! the files (`<map>.regions`), so that work in one part leaves the others'
//! on disk.

use crate::addresses::{AddrRec, AddressIndex};
use crate::cache_pp::{self, PpFull};
use crate::graph::CsrGraph;
use crate::names::{NameTable, NO_NAME};
use crate::osm::OsmParse;
use crate::search::{IdMap, NONE};
use crate::streets::{flag, Net, Parsed, Streets, Text};
use std::collections::{HashMap, HashSet};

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

/// What joining came to.
#[derive(Debug, Default, Clone, Copy)]
pub struct Joined {
    pub shared: usize,
    /// Roads known at a shared place only by a map that doesn't count there.
    pub extra: usize,
}

/// Read `maps` and put them together; also gives the part of every node.
pub(crate) fn parse(maps: &[String]) -> Result<(OsmParse, Vec<u32>, Joined), String> {
    let mut parts = Vec::with_capacity(maps.len());
    for m in maps {
        let PpFull { graph, reverse, edge_dist, coords, .. } =
            cache_pp::load_mmap(format!("{m}.pp")).map_err(|e| format!("{m}.pp: {e}"))?;
        let n = graph.n;
        let st = Streets::load_mmap(format!("{m}.streets").as_ref(), n).map_err(|e| format!("{m}.streets: {e}"))?;
        let names = NameTable::load_mmap(format!("{m}.names"), n).ok();
        parts.push(Part { net: Net { graph, reverse, dist: edge_dist }, coords, st, names });
    }
    if let Some(p) = parts.iter().find(|p| p.st.profile != parts[0].st.profile) {
        return Err(format!("maps for {} and {} can't be joined", parts[0].st.profile, p.st.profile));
    }

    // Which road nodes are in several maps.
    let mut all: Vec<(i64, u32, u32)> = Vec::new();
    for (m, p) in parts.iter().enumerate() {
        let road = (0..p.net.graph.n).filter(|&v| p.st.base[v] as usize == v);
        all.extend(road.map(|v| (p.st.osm_id[v], m as u32, v as u32)));
    }
    all.sort_unstable();
    let mut shared: Vec<Shared> = Vec::new();
    let mut find: Vec<IdMap<u32, u32>> = vec![IdMap::default(); parts.len()];
    for same in all.chunk_by(|a, b| a.0 == b.0).filter(|s| s.len() > 1) {
        let mut at: Vec<(u32, u32)> = same.iter().map(|x| (x.1, x.2)).collect();
        at.sort_by_key(|&(m, v)| (std::cmp::Reverse(parts[m as usize].st.at(v).count()), m));
        for &(m, v) in &at {
            find[m as usize].insert(v, shared.len() as u32);
        }
        shared.push(Shared { at });
    }
    drop(all);
    let twin = |m: usize, v: u32| find[m].get(&v).map(|&i| &shared[i as usize]);
    // The map whose version of a road node counts, and the node there.
    let owner = |m: usize, v: u32| twin(m, v).map_or((m as u32, v), |s| s.at[0]);

    // New ids: every map's own nodes, with their copies.
    let mut id: Vec<Vec<u32>> = Vec::with_capacity(parts.len());
    let (mut coords, mut region) = (Vec::new(), Vec::new());
    for (m, p) in parts.iter().enumerate() {
        id.push(
            (0..p.net.graph.n as u32)
                .map(|v| {
                    if owner(m, p.st.base[v as usize]).0 != m as u32 {
                        return NONE;
                    }
                    coords.push(p.coords[v as usize]);
                    region.push(m as u32);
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
    let mut edges: Vec<(u32, u32, f32, f32)> = Vec::new();
    let mut st = Parsed { base: vec![0; n], pos: vec![(0, 0); n], osm_id: vec![0; n], ..Default::default() };
    let mut node_name = vec![NO_NAME; n];
    let (mut name_pool, mut street_nodes): (Vec<String>, Vec<Vec<u32>>) = (Vec::new(), Vec::new());
    let mut name_ids: HashMap<String, u32> = HashMap::new();
    let mut joined = Joined { shared: shared.len(), extra: 0 };
    for (m, p) in parts.iter().enumerate() {
        let s = &p.st;
        // A road between two shared places, as the map `o` has it.
        let known = |o: u32, a: u32, b: u32| {
            let (a, b) = (twin(m, a)?.within(o)?, twin(m, b)?.within(o)?);
            parts[o as usize].st.between(a, b).or_else(|| parts[o as usize].st.between(b, a)).map(|_| (a, b))
        };
        for v in 0..p.net.graph.n as u32 {
            let u = id[m][v as usize];
            if u == NONE {
                continue;
            }
            let from = s.base[v as usize];
            st.base[u as usize] = id[m][from as usize];
            st.pos[u as usize] = s.pos[v as usize];
            st.osm_id[u as usize] = s.osm_id[v as usize];
            for (to, secs, metres) in p.net.out(v) {
                let there = id[m][to as usize];
                if there != NONE {
                    edges.push((u, there, secs, metres));
                    continue;
                }
                // Over to another map: arrive as its rules have it.
                let b = s.base[to as usize];
                let o = owner(m, b).0;
                match known(o, from, b) {
                    Some((x, y)) => {
                        let other = &parts[o as usize];
                        if let Some((head, secs)) = other.net.head_of(x, y, &other.st.base) {
                            edges.push((u, id[o as usize][head as usize], secs, metres));
                        }
                    }
                    None => edges.push((u, place(m, b), secs, metres)),
                }
            }
        }
        let first_way = st.way_id.len() as u32;
        for w in 0..s.way_id.len() as u32 {
            let text = |t| Some(s.text(w, t)).filter(|t| !t.is_empty()).map(Box::from);
            st.way_id.push(s.way_id[w as usize]);
            st.way_flags.push(s.way_flags[w as usize] | if s.left_hand { flag::LEFT_HAND } else { 0 });
            st.way_class.push(s.way_class[w as usize]);
            st.way_text.push([
                text(Text::Name),
                text(Text::Ref),
                text(Text::Destinations),
                text(Text::Exits),
                text(Text::Pronunciation),
                text(Text::LanesForward),
                text(Text::LanesBackward),
            ]);
        }
        for (i, &(a, b)) in s.ends.iter().enumerate() {
            let o = owner(m, a).0;
            if o != m as u32 {
                if known(o, a, b).is_some() {
                    continue;
                }
                joined.extra += 1;
                let (x, y) = (place(m, a), place(m, b));
                let (ab, ba) = s.secs[i];
                if ab.is_finite() {
                    edges.push((x, y, ab, s.metres[i]));
                }
                if ba.is_finite() && owner(m, b).0 != m as u32 {
                    edges.push((y, x, ba, s.metres[i]));
                }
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

    // House numbers near a border are in both maps, too.
    let mut addresses: Vec<AddrRec> = Vec::new();
    let mut seen: HashSet<(u32, u32, String)> = HashSet::new();
    for m in maps {
        if let Ok(index) = AddressIndex::load_mmap(format!("{m}.addr")) {
            for a in index.records() {
                if seen.insert((a.lat.to_bits(), a.lon.to_bits(), a.housenumber.clone())) {
                    addresses.push(a);
                }
            }
        }
    }
    drop(seen);
    let (graph, edge_dist) = CsrGraph::from_edges_with_dist(n, &edges);
    let parse = OsmParse { graph, coords, edge_dist, node_name, name_pool, street_nodes, addresses, streets: st };
    Ok((parse, region, joined))
}

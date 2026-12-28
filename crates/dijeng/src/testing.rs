//! Small maps for tests, without an OSM file.

use crate::graph::CsrGraph;
use crate::osm::OsmParse;
use crate::streets::{metres, Parsed};
use std::collections::HashMap;

/// Write `<map>.pp`, `.streets` and `.ch` for straight roads between nodes
/// given by OSM id. `at` is where a node is, in degrees; `road` how fast one
/// drives there (m/s) and whether also back; the `banned` turns are left out
/// where the map lacks a node. `turn_delay` is the profile's.
pub fn write_map(map: &str, roads: &[(i64, i64)], at: impl Fn(i64) -> (f64, f64), road: impl Fn(i64, i64) -> (f32, bool), banned: &[[i64; 3]], turn_delay: Option<f32>) {
    let mut st = Parsed::default();
    let mut ids: HashMap<i64, u32> = HashMap::new();
    let mut coords = Vec::new();
    let mut edges = Vec::new();
    for (i, &(a, b)) in roads.iter().enumerate() {
        let [x, y] = [a, b].map(|id| {
            *ids.entry(id).or_insert_with(|| {
                let (lat, lon) = at(id);
                coords.push((lat as f32, lon as f32));
                st.pos.push(((lat * 1e6).round() as i32, (lon * 1e6).round() as i32));
                st.osm_id.push(id);
                coords.len() as u32 - 1
            })
        });
        let ((speed, back), m) = (road(a, b), metres(st.pos[x as usize], st.pos[y as usize]) as f32);
        edges.push((x, y, m / speed, m));
        if back {
            edges.push((y, x, m / speed, m));
        }
        st.ends.push((x, y));
        st.secs.push((m / speed, if back { m / speed } else { f32::INFINITY }));
        st.metres.push(m);
        st.way.push(i as u32);
        st.way_id.push(i as i64);
        st.way_text.push(Default::default());
        st.way_flags.push(0);
        st.way_class.push(5);
    }
    let banned: Vec<Vec<u32>> =
        banned.iter().filter_map(|t| t.iter().map(|id| ids.get(id).copied()).collect()).collect();
    let delay = turn_delay.map(|most| crate::turns::Delay { most, left_hand: false, pos: &st.pos });
    let expanded = crate::turns::expand(coords.len(), &edges, &vec![false; edges.len()], &Default::default(), &banned, crate::turns::MAX_DETOUR_S, delay.as_ref());
    for &b in &expanded.base[coords.len()..] {
        coords.push(coords[b as usize]);
    }
    st.base = expanded.base.into();
    let (graph, edge_dist) = CsrGraph::from_edges_with_dist(coords.len(), &expanded.edges);
    let n = coords.len();
    let parse = OsmParse {
        graph,
        coords,
        edge_dist,
        node_name: vec![crate::names::NO_NAME; n],
        name_pool: Vec::new(),
        street_nodes: Vec::new(),
        addresses: Vec::new(),
        streets: st,
    };
    crate::build::write_map(parse, map, "car", None, false).unwrap();
    crate::build::contract(map, 0).unwrap();
}

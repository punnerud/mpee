//! Integrasjonstest for gangprofilen (innebygd `foot`) på det syntetiske gangnettet i
//! `tests/fixtures/gangnett.osm` (bygd til `.pbf` med `regen.sh`).
//!
//! Radarveien (lat 60.0000) og Naboveien (lat 60.0006, enveiskjørt østover) ligger 67 m fra
//! hverandre og er bare koblet offentlig i vest (Vestveien) og i øst (Trappa). En privat hagesti,
//! en privat innkjørsel, en motorvei og kanten rundt en plass (`area=yes`) skal aldri bli snarveier.

use dijeng::names::{snap_to_street, NameTable};
use dijeng::osm_profile::{Profile, ProfileSpec};
use dijeng::routing::RoutingService;
use std::path::{Path, PathBuf};

const RADAR: f32 = 60.0000;
const NABO: f32 = 60.0006;
const SIDEWALK: f32 = 59.99993;

struct Net {
    svc: RoutingService,
    pp: dijeng::cache_pp::PpFull,
    names: NameTable,
    dir: PathBuf,
}

impl Drop for Net {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn net(tag: &str) -> Net {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = std::env::temp_dir().join(format!("mpee-foot-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(manifest.join("tests/fixtures/gangnett.osm.pbf"), dir.join("gangnett.osm.pbf")).unwrap();
    let res = dijeng::build::build_cache(&dir.join("gangnett.osm.pbf"), ProfileSpec::Builtin(Profile::Foot), true, true, false)
        .unwrap();
    assert!(res.pp_path.to_string_lossy().ends_with("gangnett.osm.pbf.foot.pp"));
    let pp = dijeng::cache_pp::load_mmap(&res.pp_path).unwrap();
    let ch = dijeng::cache_ch::load_mmap(&res.ch_path).unwrap();
    let mut svc = RoutingService::new(ch, dijeng::buffer::Buffer::from(pp.coords.as_slice().to_vec()));
    svc.attach_edge_sidecars(&res.pp_path).unwrap();
    let names = NameTable::load_mmap(&res.names_path, pp.coords.len()).unwrap();
    Net { svc, pp, names, dir }
}

/// Gangavstand i meter fra `from` til hvert punkt i `to` (1×N-tabell).
fn walk(n: &Net, from: (f32, f32), to: &[(f32, f32)]) -> Vec<f32> {
    let (_, dist, _, _) = n.svc.matrix_with_distance_budgeted_full(&[from], to, 64);
    dist
}

#[test]
fn private_land_motorway_and_areas_are_not_shortcuts() {
    let n = net("privat");
    // Ingen av hagestiens, motorveiens eller plassens egne noder er i grafen. Bare de ti gatenodene, de to
    // fortausnodene og enden av den private innkjørselen (60.0003, 10.001), der stien med foot=yes ender blindt.
    let coords = n.pp.coords.as_slice();
    assert!(coords.iter().all(|&(la, lo)| la == RADAR || la == NABO || la == SIDEWALK || (la, lo) == (60.0003, 10.001)), "{coords:?}");
    assert_eq!(coords.len(), 13);

    // Radarveien 30 (lon 10.003) → rett over i Naboveien: 67 m i luftlinje gjennom hagen,
    // men til fots via Trappa i øst: 55,6 + 66,7 + 55,6 = 178 m (ikke 400 m via Vestveien).
    let d = walk(&n, (RADAR, 10.0030), &[(NABO, 10.0030), (NABO, 10.0010), (RADAR, 10.0010)]);
    assert!((170.0..190.0).contains(&d[0]), "via Trappa: {d:?}");
    // Fra Radarveien 10 (lon 10.001) går den private innkjørselen opp mot Naboveien: til fots via Vestveien.
    let d2 = walk(&n, (RADAR, 10.0010), &[(NABO, 10.0010)]);
    assert!((170.0..190.0).contains(&d2[0]), "via Vestveien: {d2:?}");
    // Langs samme gate er det bare gatelengden.
    assert!((105.0..118.0).contains(&d[2]), "{d:?}");
}

#[test]
fn walkers_ignore_oneway() {
    let n = net("enveis");
    // Naboveien er enveiskjørt østover; vestover til fots er fortsatt 222 m rett fram.
    let d = walk(&n, (NABO, 10.0040), &[(NABO, 10.0000)]);
    assert!((215.0..230.0).contains(&d[0]), "{d:?}");
}

#[test]
fn snap_street_finds_the_searched_street() {
    let n = net("gate");
    let g = &n.pp.graph;
    let coords = n.pp.coords.as_slice();
    // Midt mellom gatene: begge er 33 m unna, og svaret er på gata som er spurt etter.
    let p = (60.0003, 10.0025);
    for (name, lat) in [("Naboveien", NABO), ("radarveien", RADAR)] {
        let (la, lo, d) = snap_to_street(&n.names, g.head.as_slice(), g.edge_to.as_slice(), coords, p.0, p.1, name, 80.0).unwrap();
        assert!((la - lat).abs() < 1e-5 && (lo - 10.0025).abs() < 1e-5 && (d - 33.4).abs() < 1.0, "{name}: {la} {lo} {d}");
    }
    // Vestveien er 139 m unna: utenfor 80 m, innenfor 200 m.
    assert!(snap_to_street(&n.names, g.head.as_slice(), g.edge_to.as_slice(), coords, p.0, p.1, "Vestveien", 80.0).is_none());
    let (_, lo, d) = snap_to_street(&n.names, g.head.as_slice(), g.edge_to.as_slice(), coords, p.0, p.1, "Vestveien", 200.0).unwrap();
    assert!((lo - 10.0).abs() < 1e-5 && (d - 139.0).abs() < 2.0, "{lo} {d}");
    // Plassen (area=yes) er ikke i gangnettet, så den har ingen kanter å snappe til.
    assert!(snap_to_street(&n.names, g.head.as_slice(), g.edge_to.as_slice(), coords, 59.9992, 10.0025, "Plassen", 80.0).is_none());
}

#[test]
fn bounded_search_matches_the_table() {
    let n = net("dijkstra");
    let pts = [(NABO, 10.0030), (NABO, 10.0010), (RADAR, 10.0010), (NABO, 10.0000)];
    let table = walk(&n, (RADAR, 10.0030), &pts);
    let src = n.svc.nearest_node(RADAR, 10.0030);
    let targets: Vec<u32> = pts.iter().map(|p| n.svc.nearest_node(p.0, p.1)).collect();
    let local = dijeng::walk::one_to_many(&n.pp.graph, n.pp.edge_dist.as_slice(), src, &targets, 3000.0);
    for (t, l) in table.iter().zip(&local) {
        assert!((t - l.unwrap().0).abs() < 0.5, "{table:?} {local:?}");
    }
    // Med 150 m grense nås bare Radarveien 10 (111 m); huset bak (178 m via Trappa) er utenfor.
    let short = dijeng::walk::one_to_many(&n.pp.graph, n.pp.edge_dist.as_slice(), src, &targets, 150.0);
    assert!(short[0].is_none() && short[1].is_none() && short[3].is_none(), "{short:?}");
    assert!((short[2].unwrap().0 - 111.2).abs() < 1.0, "{short:?}");
}

#[test]
fn separate_sidewalk_is_not_a_detour() {
    let n = net("fortau");
    // Målet ligger 4 m sør for Radarveien 30, 3 m fra fortauet: nærmeste node er fortausnoden, og fortauet er
    // bare koblet til gata i vest. Med bare nærmeste node blir det 278 m; med flere noder 56 + 4 m.
    let target = (59.99996f32, 10.0030f32);
    let table = walk(&n, (RADAR, 10.0040), &[target]);
    assert!(table[0] > 250.0, "{table:?}");
    let found = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), RADAR, 10.0040, &[target], 3000.0);
    let (m, _, snap_m) = found[0].unwrap();
    assert!((58.0..62.0).contains(&m), "{found:?}");
    assert!((snap_m - 3.3).abs() < 0.5, "{found:?}");
    // Startpunkt utenfor gata: luftlinjen til startnoden regnes med.
    let off = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), RADAR + 0.00005, 10.0040, &[(RADAR, 10.0030)], 3000.0);
    assert!((off[0].unwrap().0 - (55.6 + 5.6)).abs() < 1.0, "{off:?}");
    assert_eq!(dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), RADAR, 10.0040, &[target], 50.0), vec![None]);
}

#[test]
fn start_mid_edge_uses_both_street_nodes() {
    let n = net("kant");
    // Start midt på gatekanten 10.002–10.003 (som snap_street uten node gir): 19,5 m til 10.003, 36,2 m til
    // 10.002. Fortausnoden ved 10.003 (21 m) er nest nærmest, så 10.002 er utenfor slakken på 10 m. Med bare
    // nodene blir veien til Radarveien 10 (lon 10.001) 19,5 + 55,7 + 55,7 = 131 m; langs kanten 36,2 + 55,7 = 92 m.
    let p = (RADAR, 10.00265f32);
    let (ends, perp) = dijeng::walk::edge_ends(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), p.0, p.1).unwrap();
    assert!(perp < 0.5, "{perp}");
    // Gatenodene 10.003 og 10.002 langs kanten; fortauet (7,8 m sør, innenfor slakken) gir sine to i tillegg.
    let coords = n.pp.coords.as_slice();
    let at = |lo: f32, la: f32| ends.iter().find(|e| coords[e.0 as usize] == (la, lo)).map(|e| e.1);
    assert!((at(10.003, RADAR).unwrap() - 19.5).abs() < 1.0 && (at(10.002, RADAR).unwrap() - 36.2).abs() < 1.0, "{ends:?}");
    assert!((at(10.003, SIDEWALK).unwrap() - 27.3).abs() < 1.0 && ends.len() == 4, "{ends:?}");
    let found = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), p.0, p.1, &[(RADAR, 10.0010), (RADAR, 10.0040)], 3000.0);
    assert!((found[0].unwrap().0 - 91.9).abs() < 1.5, "{found:?}");
    assert!((found[1].unwrap().0 - 75.2).abs() < 1.5, "{found:?}");
    // Et mål midt på en kant får også stykket langs kanten, ikke en omvei rundt nærmeste node.
    let back = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), RADAR, 10.0010, &[p], 3000.0);
    assert!((back[0].unwrap().0 - 91.9).abs() < 1.5 && back[0].unwrap().2 < 0.5, "{back:?}");
    // Kantene gir ingen snarvei over hagen: rett over i Naboveien er fortsatt 178 m via Trappa.
    let over = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), RADAR, 10.0030, &[(NABO, 10.0030), (NABO, 10.0025)], 3000.0);
    assert!((170.0..190.0).contains(&over[0].unwrap().0) && (195.0..215.0).contains(&over[1].unwrap().0), "{over:?}");
    // Et mål inne på en tomt 30 m fra Radarveien og 37 m fra Naboveien: bare nærmeste kant (og noder innen 10 m
    // lenger unna enn den, her Trappa 28 m unna), ikke 37 m rett over hagen fra Naboveien.
    let plot = (60.00027f32, 10.0025f32);
    let from_nabo = dijeng::walk::distances_from(&n.svc, &n.pp.graph, n.pp.edge_dist.as_slice(), NABO, 10.0025, &[plot], 3000.0);
    assert!(from_nabo[0].unwrap().0 > 80.0, "{from_nabo:?}");
}

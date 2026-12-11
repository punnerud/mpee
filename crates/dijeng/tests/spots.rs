//! Integrasjonstest for ventesteder (`.spots` og `spots::wait_spot`) på det syntetiske
//! tettstedet i `tests/fixtures/tettsted.osm` (bygd til `.pbf` med `regen.sh`).
//!
//! Kartet: Hovedveien (tertiary, 50) langs lat 60.000 og Ringveien (primary, 60) langs
//! 60.004, koblet i vest og øst (et kvartal på ca. 2 km rundt). Radarveien går nord fra
//! Hovedveien og ender i en lukket ring (snusløyfe), Blindveien går sør og ender i en
//! snuplass, Stikkveien går sør uten snuplass. Tunnelen er motortrafikkvei østover.
//! Steder: taxiholdeplass, offentlig parkering (område), privat parkering og parkering under
//! bakken (skal ikke med), busstopp med busslomme og et vanlig busstopp (skal ikke med). Vest for Vestveien ligger et
//! felt med kryss mellom boliggater (Kryssveien, Tverrveien, Teigen, Smalveien) for `junction_spots`.

use dijeng::osm_profile::ProfileSpec;
use dijeng::routing::RoutingService;
use dijeng::spots::{self, class, flag, kind, Spots, WaitSpot};
use std::path::{Path, PathBuf};

fn manifest() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

struct Town {
    svc: RoutingService,
    pp: dijeng::cache_pp::PpFull,
    spots: Option<Spots>,
    res: dijeng::build::BuildResult,
    dir: PathBuf,
}

impl Drop for Town {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn spec() -> ProfileSpec {
    ProfileSpec::from_arg(manifest().join("../../docs/profiles/taxi.profile").to_str().unwrap()).unwrap()
}

fn town(tag: &str) -> Town {
    // progress = true: StdoutSilencer bytter fd 1 for hele prosessen og er ikke trygg når testene bygger samtidig.
    let dir = std::env::temp_dir().join(format!("mpee-spots-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(manifest().join("tests/fixtures/tettsted.osm.pbf"), dir.join("tettsted.osm.pbf")).unwrap();
    let res = dijeng::build::build_cache(&dir.join("tettsted.osm.pbf"), spec(), true, true, false).unwrap();
    let pp = dijeng::cache_pp::load_mmap(&res.pp_path).unwrap();
    let ch = dijeng::cache_ch::load_mmap(&res.ch_path).unwrap();
    let mut svc = RoutingService::new(ch, dijeng::buffer::Buffer::from(pp.coords.as_slice().to_vec()));
    svc.attach_edge_sidecars(&res.pp_path).unwrap();
    if let Ok(nt) = dijeng::names::NameTable::load_mmap(&res.names_path, pp.coords.len()) {
        svc.set_names(nt);
    }
    let spots = Spots::load_for_pp(&res.pp_path, pp.graph.n, pp.graph.m()).unwrap();
    Town { svc, pp, spots, res, dir }
}

fn ask(t: &Town, lat: f32, lon: f32, max_loop_s: f32) -> WaitSpot {
    spots::wait_spot(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), t.spots.as_ref(), lat, lon, max_loop_s)
        .expect("veistykke")
}

#[test]
fn build_writes_spots_with_classes_and_places() {
    let t = town("build");
    assert!(t.res.spots_path.is_file());
    let s = t.spots.as_ref().expect(".spots");
    // Alle kanter er vanlige veier (ingen ferjer), så alle får klasse.
    assert!(s.class.iter().all(|&c| c != class::UNKNOWN), "{:?}", s.class.as_slice());
    let kinds: Vec<(u8, i64)> = s.spots.iter().filter(|x| x.kind != kind::LOOP_ROAD).map(|x| (x.kind, x.osm_id)).collect();
    // Taxi 700, snuplass 502, parkering 800 (område), busslomme 830. Ikke privat (810),
    // under bakken (820) eller busstopp uten lomme (831).
    let mut want = vec![(kind::TAXI, 700), (kind::TURNING_CIRCLE, 502), (kind::PARKING, 800), (kind::BUS_BAY, 830)];
    want.sort();
    let mut got = kinds.clone();
    got.sort();
    assert_eq!(got, want);
    let p = s.spots.iter().find(|x| x.osm_id == 800).unwrap();
    assert!(p.osm_way && p.capacity == 20 && p.name == "P Sentrum");
    assert!((p.lat - 59.9994).abs() < 1e-4 && (p.lon - 10.0065).abs() < 1e-4, "midtpunkt {p:?}");
    let taxi = s.spots.iter().find(|x| x.kind == kind::TAXI).unwrap();
    assert_eq!((taxi.name.as_str(), taxi.capacity, taxi.node), ("Taxi Sentrum", 4, u32::MAX));
    // Snuplassen ligger på veinoden i enden av Blindveien.
    let tc = s.spots.iter().find(|x| x.kind == kind::TURNING_CIRCLE).unwrap();
    assert_eq!(t.svc.coords[tc.node as usize], (59.9985, 10.002));
    assert!(s.is_turn_node(tc.node));
    // Ringen i enden av Radarveien (ca. 200 m rundt, 8 noder) gir et sted på minst hver 30. meter, alle på veinoder.
    let ring: Vec<_> = s.spots.iter().filter(|x| x.kind == kind::LOOP_ROAD).collect();
    assert!((3..=8).contains(&ring.len()), "{ring:?}");
    assert!(ring.iter().all(|x| x.osm_id == 6 && x.osm_way && x.node != u32::MAX && x.name == "Radarveien"));

    // Samme fil når den lages på nytt for det ferdige kartet (uten nytt CH-bygg).
    let before = std::fs::read(&t.res.spots_path).unwrap();
    let again = spots::build_for_pp(&t.dir.join("tettsted.osm.pbf"), &t.res.pp_path, &spec(), false).unwrap();
    assert_eq!(std::fs::read(&again.path).unwrap(), before);
    assert_eq!((again.edges, again.edges_tagged, again.spots), (s.class.len(), s.class.len(), 4 + ring.len()));
    assert_eq!(again.per_kind[kind::LOOP_ROAD as usize], ring.len());
}

#[test]
fn ring_at_end_of_street_is_a_short_loop() {
    let t = town("ring");
    // Øst på ringen ved Radarveien.
    let w = ask(&t, 60.0018, 10.0056, 180.0);
    assert_eq!(w.class_name(), "residential");
    assert!(w.has(flag::RING) && !w.through && w.stop_ok, "{w:?}");
    assert_eq!(w.name.as_deref(), Some("Radarveien"));
    assert!(w.snap_m < 5.0, "{w:?}");
    let (s, m) = (w.loop_s.unwrap(), w.loop_m.unwrap());
    // Ringen er ca. 200 m rundt.
    assert!(m > 150.0 && m < 260.0 && s < 40.0, "loop {s} s {m} m");
    // Stikkveien inn til ringen har gateparkering merket.
    let stub = ask(&t, 60.0008, 10.0050, 180.0);
    assert!(stub.has(flag::STREET_PARKING) && !stub.has(flag::RING) && !stub.oneway, "{stub:?}");
    // Fra stikkveien går turen inn, rundt ringen og ut igjen.
    assert!(stub.loop_s.unwrap() < 80.0, "{stub:?}");
}

#[test]
fn through_roads_dead_ends_and_tunnels() {
    let t = town("through");
    let main = ask(&t, 60.00002, 10.0075, 60.0);
    assert_eq!(main.class_name(), "tertiary");
    assert!(main.through && main.stop_ok, "{main:?}");
    // Rundt kvartalet er ca. 2 km: lenger enn 60 s.
    assert_eq!(main.loop_s, None);
    assert!(ask(&t, 60.00002, 10.0075, 600.0).loop_s.is_some());

    // Blindvei med snuplass: kjør til enden, snu, kom tilbake.
    let dead = ask(&t, 59.9988, 10.002, 60.0);
    assert_eq!(dead.class_name(), "residential");
    let ls = dead.loop_s.expect("snuplass gir tur");
    assert!(ls < 30.0, "{dead:?}");
    let (d, sp) = dead.spot.as_ref().expect("snuplassen er nær");
    assert!(sp.kind == kind::TURNING_CIRCLE && *d < 40.0);
    // Uten snuplass: ingen kort tur.
    let stikk = ask(&t, 59.9991, 10.008, 60.0);
    assert_eq!(stikk.loop_s, None, "{stikk:?}");
    assert!(stikk.degree <= 2);

    let tunnel = ask(&t, 60.0000, 10.0175, 60.0);
    assert_eq!(tunnel.class, class::TRUNK);
    assert!(tunnel.has(flag::TUNNEL) && tunnel.through && !tunnel.stop_ok, "{tunnel:?}");
}

#[test]
fn spots_near_and_old_map_without_sidecar() {
    let t = town("near");
    let s = t.spots.as_ref().unwrap();
    let near = s.near(60.0, 10.005, 300.0, &[]);
    let ids: Vec<i64> = near.iter().map(|x| x.1.osm_id).collect();
    assert!(ids.contains(&700) && ids.contains(&800) && ids.contains(&830), "{ids:?}");
    assert!(near.windows(2).all(|w| w[0].0 <= w[1].0));
    assert_eq!(s.near(60.0, 10.005, 300.0, &[kind::TAXI]).len(), 1);
    assert!(s.near(60.0, 10.005, 50.0, &[kind::BUS_BAY]).is_empty());
    // Ringen kommer én gang, med punktet nærmest.
    let ring = s.near(60.0011, 10.0050, 300.0, &[kind::LOOP_ROAD]);
    assert_eq!(ring.len(), 1, "{ring:?}");
    assert!(ring[0].0 < 50.0 && ring[0].1.lat < 60.0018, "{ring:?}");

    // Eldre kart uten `.spots`: klassen er ukjent, men turen og farten regnes fortsatt.
    std::fs::remove_file(&t.res.spots_path).unwrap();
    assert!(Spots::load_for_pp(&t.res.pp_path, t.pp.graph.n, t.pp.graph.m()).unwrap().is_none());
    let w = spots::wait_spot(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), None, 60.0018, 10.0056, 180.0)
        .unwrap();
    assert_eq!((w.class, w.flags), (class::UNKNOWN, 0));
    assert!(w.loop_s.unwrap() < 40.0 && w.spot.is_none() && w.stop_ok);
}

fn roadside(t: &Town, lat: f32, lon: f32, radius_m: f32) -> Vec<spots::Roadside> {
    spots::roadside_spots(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), t.spots.as_ref(), lat, lon, radius_m, 120.0)
}

#[test]
fn access_from_through_roads_and_pull_in() {
    let t = town("access");
    // Ringen ligger ca. 170 m inn i Radarveien: lang vei inn og ut, ingen gjennomkjøringsvei innen 150 m.
    let ring = ask(&t, 60.0018, 10.0056, 180.0);
    let (rs, rm) = (ring.access_s.unwrap(), ring.access_m.unwrap());
    assert!(rm > 380.0 && rm < 480.0 && rs > 30.0, "{ring:?}");
    assert!(ring.junction_m.unwrap() > 180.0 && ring.through_m.is_none());
    assert_eq!((ring.junction, ring.pull_in), (Some((60.0, 10.005)), spots::pull::NONE));
    // 20 m inn fra krysset med Hovedveien: kort vei inn og ut, og gateparkering (merket på Radarveien).
    let mouth = ask(&t, 60.0002, 10.005, 180.0);
    assert!((mouth.junction_m.unwrap() - 22.0).abs() < 2.0 && mouth.access_s.unwrap() < 8.0, "{mouth:?}");
    assert!((mouth.through_m.unwrap() - 22.0).abs() < 2.0);
    assert_eq!((mouth.through_class, mouth.through_name.as_deref()), (class::TERTIARY, Some("Hovedveien")));
    assert_eq!((mouth.pull_in, mouth.name.as_deref()), (spots::pull::STREET_PARKING, Some("Radarveien")));
    // Lenger inn (ca. 90 m) er det ikke lenger «rett ved» hovedveien.
    let stub = ask(&t, 60.0008, 10.005, 180.0);
    assert!(stub.junction_m.unwrap() > 80.0 && stub.pull_in == spots::pull::NONE, "{stub:?}");
    // På selve gjennomkjøringsveien: 0, men ingen lomme å stoppe i.
    let main = ask(&t, 60.00002, 10.0075, 180.0);
    assert_eq!((main.access_s, main.access_m, main.junction_m, main.through_m), (Some(0.0), Some(0.0), Some(0.0), Some(0.0)));
    assert_eq!((main.pull_in, main.through_name.as_deref()), (spots::pull::NONE, Some("Hovedveien")));
    // Taxiholdeplassen ved Hovedveien og busslomma ved munningen av Stikkveien.
    assert_eq!(ask(&t, 60.0001, 10.0035, 180.0).pull_in, spots::pull::TAXI);
    assert_eq!(ask(&t, 59.9999, 10.008, 180.0).pull_in, spots::pull::BUS_BAY);
    // En blindvei uten lomme 130 m inn.
    let dead = ask(&t, 59.9988, 10.002, 180.0);
    assert!(dead.junction_m.unwrap() > 120.0 && dead.pull_in == spots::pull::NONE, "{dead:?}");
}

#[test]
fn roadside_spots_are_side_street_mouths_and_places_by_the_main_road() {
    let t = town("roadside");
    let near = roadside(&t, 60.0008, 10.005, 150.0);
    let kinds: Vec<(&str, i32)> = near.iter().map(|r| (r.kind, r.distance_m.round() as i32)).collect();
    // Munningen av Radarveien (20 m inn fra Hovedveien) og taxiholdeplassen; ikke ringen.
    assert_eq!(kinds, vec![("side_street_mouth", 69), ("taxi", 114)], "{near:?}");
    let m = &near[0];
    assert!((m.point.0 - 60.00018).abs() < 1e-5 && (m.point.1 - 10.005).abs() < 1e-6, "{m:?}");
    assert!(m.heading_deg.unwrap() < 1.0 || m.heading_deg.unwrap() > 359.0);
    let rh = m.road_heading_deg.unwrap();
    assert!((rh - 90.0).abs() < 1.0 || (rh - 270.0).abs() < 1.0, "{rh}");
    assert_eq!((m.info.name.as_deref(), m.info.through_name.as_deref()), (Some("Radarveien"), Some("Hovedveien")));
    assert!((m.info.junction_m.unwrap() - 20.0).abs() < 0.5 && m.info.access_s.unwrap() < 8.0);
    assert_eq!(m.info.pull_in, spots::pull::STREET_PARKING);
    // Munningen er mye nærmere hovedveien enn ringen er.
    assert!(m.info.access_s.unwrap() * 5.0 < ask(&t, 60.0018, 10.0056, 180.0).access_s.unwrap());

    let wide = roadside(&t, 60.0, 10.005, 300.0);
    let got: Vec<&str> = wide.iter().map(|r| r.kind).collect();
    assert_eq!(got, vec!["side_street_mouth", "taxi", "bus_bay", "side_street_mouth", "side_street_mouth"], "{wide:?}");
    assert!(wide.windows(2).all(|w| w[0].distance_m <= w[1].distance_m));
    // Blindveien og Stikkveien går sørover fra Hovedveien.
    let south: Vec<_> = wide.iter().filter(|r| r.heading_deg.is_some_and(|h| (h - 180.0).abs() < 1.0)).collect();
    assert_eq!(south.len(), 2);
    let names: Vec<_> = south.iter().map(|r| r.info.name.as_deref().unwrap()).collect();
    assert!(names.contains(&"Blindveien") && names.contains(&"Stikkveien"), "{names:?}");
    // Parkeringsområdet har midtpunktet 67 m fra veien uten vei inn: ikke rett ved. Privat parkering er ikke med.
    assert!(!got.contains(&"parking"));
    // Ringveien har ingen sideveier, og kryssene i hjørnene er bare mellom gjennomkjøringsveier.
    assert!(roadside(&t, 60.004, 10.005, 150.0).is_empty());
}

#[test]
fn roadside_and_access_without_sidecar() {
    let t = town("roadside-old");
    std::fs::remove_file(&t.res.spots_path).unwrap();
    // Uten klassene: ingen munninger, men access_s regnes med fartsgrensen for gjennomkjøring (45 km/t).
    assert!(spots::roadside_spots(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), None, 60.0, 10.005, 300.0, 120.0)
        .is_empty());
    let w = spots::wait_spot(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), None, 60.0002, 10.005, 180.0).unwrap();
    assert!((w.junction_m.unwrap() - 22.0).abs() < 2.0 && w.pull_in == spots::pull::SIDE_STREET, "{w:?}");
    // Uten den omvendte grafen finnes ingen access_s.
    let w = spots::wait_spot(&t.svc, &t.pp.graph, None, t.pp.edge_dist.as_slice(), None, 60.0018, 10.0056, 180.0).unwrap();
    assert_eq!((w.access_s, w.junction_m), (None, None));
}

fn junctions(t: &Town, lat: f32, lon: f32, radius_m: f32, arm_m: f32) -> Vec<spots::Roadside> {
    spots::junction_spots(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), t.spots.as_ref(), lat, lon, radius_m, arm_m, 120.0)
}

#[test]
fn junction_spots_sit_a_few_metres_out_on_the_arm_toward_the_main_road() {
    let t = town("junction");
    // Feltet vest for Vestveien: firevegskrysset Kryssveien/Tverrveien (1001) og T-krysset med Teigen (1002).
    let js = junctions(&t, 60.002, 9.998, 150.0, 10.0);
    let pts: Vec<(f32, f32)> = js.iter().map(|r| r.junction.as_ref().unwrap().point).collect();
    assert_eq!(pts, vec![(60.002, 9.9985), (60.002, 9.997)], "{js:?}");
    assert!(js.iter().all(|r| r.kind == "junction" && r.info.stop_ok && !r.info.through && r.road_heading_deg.is_none()));
    // 10 m ut på armen mot Vestveien (østover), ikke i krysset.
    let (a, ja) = (&js[0], js[0].junction.as_ref().unwrap());
    assert!((a.point.0 - 60.002).abs() < 1e-5 && (a.point.1 - 9.99868).abs() < 2e-5, "{a:?}");
    assert!((ja.arm_m - 10.0).abs() < 0.1 && ja.degree == 4 && (a.heading_deg.unwrap() - 90.0).abs() < 1.0, "{a:?}");
    assert_eq!((a.info.name.as_deref(), ja.streets.clone()), (Some("Kryssveien"), vec!["Kryssveien".to_string(), "Tverrveien".to_string()]));
    // Armen mot gjennomkjøringsveien har kortest kjøring inn og ut; de andre armene ligger dypere.
    let acc = a.info.access_s.unwrap();
    for (la, lo) in [(60.002, 9.99832), (60.00209, 9.9985), (60.00191, 9.9985)] {
        assert!(ask(&t, la, lo, 120.0).access_s.unwrap() > acc + 2.0, "{la} {lo}");
    }
    let (b, jb) = (&js[1], js[1].junction.as_ref().unwrap());
    assert!(jb.degree == 3 && (b.heading_deg.unwrap() - 90.0).abs() < 1.0 && b.info.access_s.unwrap() > acc, "{b:?}");
    assert!(jb.streets.contains(&"Teigen".to_string()) && b.info.name.as_deref() == Some("Kryssveien"), "{b:?}");
    // Ikke med: Smalveien-krysset 10 m nord for Teigen-krysset (samme kryss), krysset med Gårdstunet 20 m inn fra
    // Vestveien (munningen dekker det), krysset bare mellom tjenesteveier nord på Gårdstunet og noden med innkjørselen
    // (bare to armer).
    assert_eq!(roadside(&t, 60.002, 9.998, 150.0).iter().map(|r| r.kind).collect::<Vec<_>>(), vec!["side_street_mouth"]);

    // arm_m styrer avstanden (8–30 m).
    let far = junctions(&t, 60.002, 9.998, 150.0, 20.0);
    let f = far.iter().find(|r| r.junction.as_ref().unwrap().degree == 4).unwrap();
    assert!((f.junction.as_ref().unwrap().arm_m - 20.0).abs() < 0.1 && (f.point.1 - 9.99886).abs() < 2e-5, "{far:?}");
    assert!((junctions(&t, 60.002, 9.998, 150.0, 2.0)[0].junction.as_ref().unwrap().arm_m - 8.0).abs() < 0.1);

    // Ringen i enden av Radarveien: T-krysset der stikkveien møter ringen gir et sted 10 m sør på stikkveien.
    let ring = junctions(&t, 60.0015, 10.005, 100.0, 10.0);
    assert_eq!(ring.len(), 1, "{ring:?}");
    let r = &ring[0];
    assert!((r.point.0 - 60.00141).abs() < 1e-5 && (r.point.1 - 10.005).abs() < 1e-6, "{r:?}");
    assert!((r.heading_deg.unwrap() - 180.0).abs() < 1.0 && r.junction.as_ref().unwrap().degree == 3);
    assert_eq!(r.junction.as_ref().unwrap().streets, vec!["Radarveien".to_string()]);
    assert!(r.info.loop_s.unwrap() < 40.0 && r.info.access_s.unwrap() < ask(&t, 60.0018, 10.0056, 180.0).access_s.unwrap());

    // Kryssene ved gjennomkjøringsveiene er munninger, og uten `.spots` er det ingen.
    assert!(junctions(&t, 60.004, 10.005, 150.0, 10.0).is_empty());
    assert!(junctions(&t, 60.0, 10.005, 150.0, 10.0).is_empty());
    assert!(spots::junction_spots(&t.svc, &t.pp.graph, Some(&t.pp.reverse), t.pp.edge_dist.as_slice(), None, 60.002, 9.998, 150.0, 10.0, 120.0)
        .is_empty());
}

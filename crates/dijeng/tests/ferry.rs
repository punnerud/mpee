//! Integrasjonstest for ferjer og adgangsregler på den syntetiske fjorden i
//! `tests/fixtures/fjord.osm` (bygd til `.pbf` med `regen.sh`).
//!
//! Kartet: nordsiden langs lat 61.060 og sørsiden langs lat 61.000 (lon 7.00–7.30),
//! en lang omkjøring rundt fjorden i vest, ferje A (9001, 00:15), ferje B (9002,
//! uten duration, løs sørende), passasjerferje C (9003, motor_vehicle=no),
//! passasjerbåt D (9004, umerket) til en øy, bilferje E delt i to OSM-veier
//! (9005 + 9006, 00:10 hver) som møtes midt på fjorden, umerket bilferje F (9007,
//! `ferry=secondary` + `charge:motorcar`, 00:08) til Austøya øst for fjorden, en
//! bit av F ut fra Austøya (9008, 540 m med duration=01:00, løs ende), en privat blindvei, en bussvei
//! og en rask snarvei med access=destination.
//!
//! Taxi-profilen bruker `ferry = explicit_or_classified` og `ferry_speed = 17`.

use dijeng::osm_profile::{Profile, ProfileSpec};
use dijeng::routing::{RouteResponse, RoutingService};
use std::path::{Path, PathBuf};

const FERRY_A: i64 = 9001;
const FERRY_B: i64 = 9002;
const FERRY_C: i64 = 9003;
const FERRY_D: i64 = 9004;
const FERRY_E1: i64 = 9005;
const FERRY_E2: i64 = 9006;
const FERRY_F: i64 = 9007;
const FERRY_F_STUB: i64 = 9008;
/// Austøya (bare F) og Holmen (bare passasjerbåten D).
const AUSTOY: (f32, f32) = (61.030, 7.41);
const HOLMEN: (f32, f32) = (61.035, 7.225);
const N: f32 = 61.060;
const S: f32 = 61.000;

fn manifest() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn taxi_text() -> String {
    std::fs::read_to_string(manifest().join("../../docs/profiles/taxi.profile")).expect("taxi.profile")
}

/// Tom arbeidsmappe per test, med en kopi av fiksturen.
fn workdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mpee-ferry-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(manifest().join("tests/fixtures/fjord.osm.pbf"), dir.join("fjord.osm.pbf")).unwrap();
    dir
}

struct Built {
    svc: RoutingService,
    res: dijeng::build::BuildResult,
    dir: PathBuf,
}

impl Drop for Built {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn open(res: dijeng::build::BuildResult, dir: PathBuf) -> Built {
    let pp = dijeng::cache_pp::load_mmap(&res.pp_path).unwrap();
    let ch = dijeng::cache_ch::load_mmap(&res.ch_path).unwrap();
    let coords = dijeng::buffer::Buffer::from(pp.coords.as_slice().to_vec());
    let mut svc = RoutingService::new(ch, coords);
    svc.attach_edge_sidecars(&res.pp_path).unwrap();
    Built { svc, res, dir }
}

/// Bygg kartet med taxi-profilen pluss `extra` (senere linjer overstyrer tidligere).
fn build(tag: &str, extra: &str) -> Built {
    let dir = workdir(tag);
    let prof = dir.join(format!("{tag}.profile"));
    std::fs::write(&prof, format!("{}\n{extra}\nname = {tag}\n", taxi_text())).unwrap();
    let spec = ProfileSpec::from_arg(prof.to_str().unwrap()).unwrap();
    let res = dijeng::build::build_cache(&dir.join("fjord.osm.pbf"), spec, true, true, false).unwrap();
    open(res, dir)
}

fn route(b: &Built, from: (f32, f32), to: (f32, f32)) -> RouteResponse {
    b.svc.route(from.0, from.1, to.0, to.1).expect("rute")
}

fn near(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

/// Kjøretid i sekunder for `m` meter i `kmh`.
fn secs(m: f32, kmh: f32) -> f32 {
    m / (kmh / 3.6)
}

fn hav(a: (f32, f32), b: (f32, f32)) -> f32 {
    let r = 6_371_000.0_f64;
    let (l1, l2) = ((a.0 as f64).to_radians(), (b.0 as f64).to_radians());
    let dlat = (b.0 as f64 - a.0 as f64).to_radians();
    let dlon = (b.1 as f64 - a.1 as f64).to_radians();
    let h = (dlat / 2.0).sin().powi(2) + l1.cos() * l2.cos() * (dlon / 2.0).sin().powi(2);
    (r * 2.0 * h.sqrt().asin()) as f32
}

#[test]
fn ferry_is_chosen_with_correct_leg_and_true_duration() {
    let b = build("t_legs", "");
    let r = route(&b, (N, 7.12), (S, 7.08));
    assert_eq!(r.ferry_legs.len(), 1, "{:?}", r.ferry_legs);
    let leg = &r.ferry_legs[0];
    assert_eq!(leg.way_id, FERRY_A);
    assert_eq!(leg.name, "Nordvik–Sørvik");
    assert_eq!(leg.rref, "A1");
    assert!(near(leg.crossing_s, 900.0, 0.5), "crossing {}", leg.crossing_s);
    assert!(near(leg.from.0, N, 1e-4) && near(leg.from.1, 7.10, 1e-4), "{:?}", leg.from);
    assert!(near(leg.to.0, S, 1e-4) && near(leg.to.1, 7.10, 1e-4), "{:?}", leg.to);
    assert!(near(leg.distance_m, hav((N, 7.10), (S, 7.10)), 5.0), "dist {}", leg.distance_m);
    // 0,02° lengdegrad på 80 km/t på hver side.
    let drive = secs(hav((N, 7.10), (N, 7.12)), 80.0);
    assert!(near(leg.drive_before_s, drive, 1.0), "before {}", leg.drive_before_s);
    assert!(near(r.drive_after_s, drive, 1.0), "after {}", r.drive_after_s);
    // Sann tid = kjøring + 900 s overfart, uten ventekostnad; vekten har 600 s mer.
    assert!(near(r.duration_s, leg.drive_before_s + 900.0 + r.drive_after_s, 0.5), "dur {}", r.duration_s);
    assert!(near(r.weight_s, r.duration_s + 600.0, 1.0), "weight {} dur {}", r.weight_s, r.duration_s);
    // Annotasjonene summerer til sann tid.
    let ann = b.svc.annotate_path(&r.path_csr);
    assert!(near(ann.durations.iter().sum::<f32>(), r.duration_s, 0.5));
}

#[test]
fn ferry_without_duration_uses_speed_and_connector() {
    let b = build("t_speed", "");
    let r = route(&b, (N, 7.28), (S, 7.28));
    assert_eq!(r.ferry_legs.len(), 1, "{:?}", r.ferry_legs);
    let leg = &r.ferry_legs[0];
    assert_eq!(leg.way_id, FERRY_B);
    assert!(near(leg.distance_m, hav((N, 7.28), (61.002, 7.28)), 5.0), "dist {}", leg.distance_m);
    // Profilen: ferry_speed = 17 km/t.
    assert!(near(leg.crossing_s, secs(leg.distance_m, 17.0), 1.0), "crossing {}", leg.crossing_s);
    // Den løse sørenden er koblet til sørsiden med 222 m i 10 km/t.
    assert!(near(leg.to.0, 61.002, 1e-4), "{:?}", leg.to);
    assert!(near(r.drive_after_s, secs(hav((61.002, 7.28), (S, 7.28)), 10.0), 1.0), "after {}", r.drive_after_s);
    assert!(near(r.destination_snapped.0, S, 1e-4));
}

#[test]
fn split_ferry_is_one_leg_with_one_wait() {
    let b = build("t_split", "");
    // Via A ville vekten vært ca. 1960 s; E med én ventekostnad gir 1800 s, men
    // med ventekostnad også i skjøtepunktet (2400 s) ville A blitt valgt.
    let r = route(&b, (N, 7.17), (S, 7.17));
    assert_eq!(r.ferry_legs.len(), 1, "{:?}", r.ferry_legs);
    let leg = &r.ferry_legs[0];
    assert_eq!((leg.way_id, leg.rref.as_str()), (FERRY_E1, "E5"));
    assert!(near(leg.crossing_s, 1200.0, 0.5), "crossing {}", leg.crossing_s);
    assert!(near(leg.from.0, N, 1e-4) && near(leg.to.0, S, 1e-4), "{:?} {:?}", leg.from, leg.to);
    assert!(near(leg.distance_m, hav((N, 7.17), (S, 7.17)), 5.0), "dist {}", leg.distance_m);
    assert!(near(r.duration_s, 1200.0, 0.5), "dur {}", r.duration_s);
    assert!(near(r.weight_s, r.duration_s + 600.0, 0.5), "weight {}", r.weight_s);
    // Samme vei tilbake: også én ventekostnad.
    let back = route(&b, (S, 7.17), (N, 7.17));
    assert_eq!(back.ferry_legs.len(), 1);
    assert_eq!(back.ferry_legs[0].way_id, FERRY_E2);
    assert!(near(back.weight_s, back.duration_s + 600.0, 0.5));
    // Skjøtepunktet midt på fjorden er ingen kai: ingen kobling og ingen snapping.
    let s = b.svc.nearest_node(61.030, 7.17);
    let sla = b.svc.coords[s as usize].0;
    assert!(!(sla > S + 5e-4 && sla < N - 5e-4), "snappet til skjøtepunktet");
}

#[test]
fn passenger_ferries_are_never_used_with_explicit() {
    let b = build("t_pax", "ferry = explicit");
    let ids: Vec<i64> = b.svc.ferries().iter().map(|f| f.way_id).collect();
    assert_eq!(ids, vec![FERRY_A, FERRY_B, FERRY_E1, FERRY_E2]);
    // Den umerkede bilferja F er ikke med: Austøya er en løs bit og får ingen snapping.
    let s = b.svc.nearest_node(AUSTOY.0, AUSTOY.1);
    assert!(b.svc.coords[s as usize].1 < 7.30 + 1e-4, "snappet til Austøya");
    // C (motor_vehicle=no) ville vært raskest her, men A brukes.
    let r = route(&b, (N, 7.05), (S, 7.05));
    assert!(r.ferry_legs.iter().all(|l| l.way_id == FERRY_A), "{:?}", r.ferry_legs);
    assert_eq!(r.ferry_legs.len(), 1);
    // Øya med bare passasjerbåt er ikke med i kartet man kan rute i.
    let s = b.svc.nearest_node(61.035, 7.22);
    assert!(b.svc.coords[s as usize].0 > 61.05, "snappet til øya");
}

#[test]
fn classified_uses_hinted_untagged_ferry_but_not_plain_passenger_boat() {
    let b = build("t_classified", "");
    let ids: Vec<i64> = b.svc.ferries().iter().map(|f| f.way_id).collect();
    assert_eq!(ids, vec![FERRY_A, FERRY_B, FERRY_E1, FERRY_E2, FERRY_F, FERRY_F_STUB]);
    // Kaibiten har hele overfartens duration (under 1 km/t): farten brukes i stedet.
    let stub = b.svc.ferries().iter().find(|f| f.way_id == FERRY_F_STUB).unwrap();
    assert!(near(stub.crossing_s, secs(stub.length_m, 17.0), 1.0), "stub {}", stub.crossing_s);
    // Bilferja med hint (ferry=secondary, charge:motorcar) brukes til Austøya.
    let r = route(&b, (N, 7.28), AUSTOY);
    assert_eq!(r.ferry_legs.iter().map(|l| l.way_id).collect::<Vec<_>>(), vec![FERRY_F]);
    let leg = &r.ferry_legs[0];
    assert_eq!((leg.name.as_str(), leg.rref.as_str()), ("Austøyferja", "F7"));
    assert!(near(leg.crossing_s, 480.0, 0.5), "crossing {}", leg.crossing_s);
    assert!(near(r.destination_snapped.0, AUSTOY.0, 1e-4) && near(r.destination_snapped.1, AUSTOY.1, 1e-4));
    assert!(near(r.weight_s, r.duration_s + 600.0, 1.0));
    // Den umerkede passasjerbåten D (bare foot=yes) er ikke med: Holmen nås ikke,
    // og punktet snapper til fastlandet uten ferjeben.
    let h = route(&b, (N, 7.22), HOLMEN);
    assert!(h.ferry_legs.is_empty(), "{:?}", h.ferry_legs);
    assert!(h.destination_snapped.0 > N - 1e-4, "snappet til Holmen: {:?}", h.destination_snapped);
    // Den raskeste hurtigbåten C (motor_vehicle=no) er fortsatt ute.
    let c = route(&b, (N, 7.05), (S, 7.05));
    assert!(c.ferry_legs.iter().all(|l| l.way_id == FERRY_A), "{:?}", c.ferry_legs);
}

#[test]
fn include_untagged_reaches_the_island_but_not_motor_vehicle_no() {
    let b = build("t_untagged", "ferry = include_untagged");
    let ids: Vec<i64> = b.svc.ferries().iter().map(|f| f.way_id).collect();
    assert_eq!(ids, vec![FERRY_A, FERRY_B, FERRY_D, FERRY_E1, FERRY_E2, FERRY_F, FERRY_F_STUB]);
    assert!(!ids.contains(&FERRY_C));
    let r = route(&b, (N, 7.22), (61.035, 7.225));
    assert_eq!(r.ferry_legs.iter().map(|l| l.way_id).collect::<Vec<_>>(), vec![FERRY_D]);
    assert!(near(r.ferry_legs[0].crossing_s, 600.0, 0.5));
}

#[test]
fn detour_wins_with_ferry_off() {
    let off = build("t_off", "ferry = off");
    assert!(!off.svc.has_ferries());
    let r = route(&off, (N, 7.10), (S, 7.10));
    assert!(r.ferry_legs.is_empty());
    let min_lon = r.geometry.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    assert!(near(min_lon, 6.70, 1e-4), "omkjøringen går til 6.70, fikk {min_lon}");
    assert!(near(r.duration_s, r.weight_s, 0.5));
    // Med ferjer tas ferja.
    let on = build("t_on", "");
    let r2 = route(&on, (N, 7.10), (S, 7.10));
    assert_eq!(r2.ferry_legs.len(), 1);
    assert!(r2.geometry.iter().all(|p| p.1 >= 7.0 - 1e-4));
    assert!(r2.weight_s < r.weight_s);
}

#[test]
fn destination_road_only_used_as_last_stretch() {
    let b = build("t_dest", "");
    // Gjennomkjøring: snarveien (lat 61.065) brukes ikke, selv om den er raskere.
    let through = route(&b, (N, 7.10), (N, 7.20));
    assert!(through.geometry.iter().all(|p| p.0 < 61.062), "kjørte snarveien");
    assert!(near(through.duration_s, through.weight_s, 0.5));
    // Med mål på snarveien brukes den, men bare som siste strekning.
    let r = route(&b, (N, 7.10), (61.065, 7.15));
    let first = r.geometry.iter().position(|p| p.0 > 61.062).expect("når snarveien");
    assert!(r.geometry[first..].iter().all(|p| p.0 > 61.062));
    assert!(r.weight_s > r.duration_s + 10.0, "faktoren skal bare påvirke vekten");
    // Den innebygde bilprofilen ser ikke adgangsmerker: der er snarveien gjennomkjøring.
    let dir = workdir("t_dest_car");
    let res = dijeng::build::build_cache(&dir.join("fjord.osm.pbf"), Profile::Car, true, true, false).unwrap();
    assert!(!res.ferry_path.exists() && !res.restrict_path.exists() && res.meta_path.exists());
    let car = open(res, dir);
    assert!(!car.svc.has_ferries());
    let c = route(&car, (N, 7.10), (N, 7.20));
    assert!(c.geometry.iter().any(|p| p.0 > 61.062), "bil skal bruke snarveien");
    assert_eq!(c.duration_s, c.weight_s);
    assert!(c.ferry_legs.is_empty());
}

#[test]
fn nothing_snaps_into_the_fjord() {
    let b = build("t_snap", "");
    for (la, lo) in [(61.030, 7.10), (61.040, 7.28), (61.003, 7.28), (61.045, 7.10), (61.030, 7.05)] {
        for (_, sla, _) in b.svc.nearest_nodes(la, lo, 8) {
            assert!(!(sla > S + 5e-4 && sla < N - 5e-4), "({la},{lo}) snappet til fjorden: {sla}");
        }
        let s = b.svc.nearest_node(la, lo);
        let sla = b.svc.coords[s as usize].0;
        assert!(!(sla > S + 5e-4 && sla < N - 5e-4));
    }
}

#[test]
fn private_and_psv_rules() {
    let b = build("t_access", "");
    // access=private utelates: blindveien finnes ikke.
    let s = b.svc.nearest_node(60.990, 7.15);
    assert!(b.svc.coords[s as usize].0 > S - 1e-4);
    // Bussveien (motor_vehicle=no + psv=yes) er åpen for taxi.
    let r = route(&b, (S, 7.20), (60.985, 7.27));
    assert!(near(r.destination_snapped.0, 60.985, 1e-4));
    // access_private = destination: blindveien er med, med faktor.
    let p = build("t_private_dest", "access_private = destination");
    let r = route(&p, (S, 7.10), (60.990, 7.15));
    assert!(near(r.destination_snapped.0, 60.990, 1e-4));
    assert!(r.weight_s > r.duration_s + 10.0);
    // psv_taxi = no: grenda bak bussveien kan ikke nås og får ikke snapping.
    let n = build("t_nopsv", "psv_taxi = no");
    let s = n.svc.nearest_node(60.985, 7.27);
    assert!(n.svc.coords[s as usize].0 > 60.99);
}

#[test]
fn two_runs_are_identical() {
    let a = build("t_det_a", "");
    let b = build("t_det_b", "");
    let pairs = [((N, 7.12), (S, 7.08)), ((N, 7.28), (S, 7.28)), ((N, 7.10), (61.065, 7.15)), ((S, 7.20), (60.985, 7.27))];
    for (from, to) in pairs {
        let (ra, rb, ra2) = (route(&a, from, to), route(&b, from, to), route(&a, from, to));
        for r in [&rb, &ra2] {
            assert_eq!(ra.duration_s, r.duration_s);
            assert_eq!(ra.weight_s, r.weight_s);
            assert_eq!(ra.geometry, r.geometry);
            assert_eq!(ra.ferry_legs, r.ferry_legs);
        }
    }
    for ext in ["ferry", "restrict", "pp", "names"] {
        let f = |b: &Built| std::fs::read(dijeng::edge_info::sidecar_path(&b.res.pp_path, ext)).unwrap();
        assert!(f(&a) == f(&b), ".{ext} skal være byte-lik mellom to bygg");
    }
    assert!(a.dir != b.dir);
}

#[test]
fn cache_reuse_requires_matching_meta() {
    let dir = workdir("t_meta");
    let prof = dir.join("taxi.profile");
    std::fs::write(&prof, taxi_text()).unwrap();
    let spec = || ProfileSpec::from_arg(prof.to_str().unwrap()).unwrap();
    let pbf = dir.join("fjord.osm.pbf");
    let first = dijeng::build::build_cache(&pbf, spec(), true, false, false).unwrap();
    assert!(!first.cached && first.ferries == 6);
    let meta = dijeng::edge_info::load_meta(&first.meta_path).unwrap();
    assert_eq!(meta.schema, dijeng::edge_info::SCHEMA_VERSION);
    assert_eq!(meta.profile, "taxi");
    assert_eq!(meta.mpee_version, dijeng::edge_info::MPEE_VERSION);
    assert_eq!(meta.pbf_size, std::fs::metadata(&pbf).unwrap().len());
    let again = dijeng::build::build_cache(&pbf, spec(), true, false, false).unwrap();
    assert!(again.cached && again.ferries == 6);
    // Feil skjemaversjon: kartet bygges på nytt.
    std::fs::write(&first.meta_path, "schema=0\nprofile=taxi\n").unwrap();
    let rebuilt = dijeng::build::build_cache(&pbf, spec(), true, false, false).unwrap();
    assert!(!rebuilt.cached);
    // Mangler .meta helt: et taxi-kart gjenbrukes ikke.
    std::fs::remove_file(&first.meta_path).unwrap();
    assert!(!dijeng::build::build_cache(&pbf, spec(), true, false, false).unwrap().cached);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn route_reports_start_and_end_heading() {
    let b = build("t_heading", "");
    let deg = |h: Option<f32>, want: f32| {
        let d = (h.expect("retning") - want).rem_euclid(360.0);
        d.min(360.0 - d) < 2.0
    };
    // Vestover langs nordsiden til ferja A, sørover over fjorden, vestover til målet.
    let r = route(&b, (N, 7.12), (S, 7.08));
    assert!(deg(r.start_heading_deg, 270.0) && deg(r.end_heading_deg, 270.0), "{:?} {:?}", r.start_heading_deg, r.end_heading_deg);
    // Motsatt vei: østover ut og østover inn.
    let r = route(&b, (S, 7.08), (N, 7.12));
    assert!(deg(r.start_heading_deg, 90.0) && deg(r.end_heading_deg, 90.0), "{:?} {:?}", r.start_heading_deg, r.end_heading_deg);
    // Starter på ferjekaia (B): rett ut på ferja mot sør, og inn mot målet fra nord.
    let r = route(&b, (N, 7.28), (S, 7.28));
    assert!(deg(r.start_heading_deg, 180.0) && deg(r.end_heading_deg, 180.0), "{:?} {:?}", r.start_heading_deg, r.end_heading_deg);
    // Samme punkt: ingen retning.
    let r = route(&b, (N, 7.12), (N, 7.12));
    assert_eq!((r.start_heading_deg, r.end_heading_deg), (None, None));
}

#[test]
fn alternatives_include_a_route_without_the_best_ferry() {
    let b = build("t_alts", "");
    // Midt mellom A og E: beste rute er ferja A, og E er et alternativ som
    // kan brukes når A er stengt. (Via-node-metoden i CH finner ikke alltid
    // alle omveier; fra selve kaia til A gir den her bare én rute.)
    let alts = b.svc.route_alternatives(N, 7.14, S, 7.14, 3, 0.5, 0.6).expect("ruter");
    assert!(alts.len() >= 2, "bare {} rute(r)", alts.len());
    assert_eq!(alts[0].ferry_legs.iter().map(|l| l.way_id).collect::<Vec<_>>(), vec![FERRY_A]);
    assert!(alts.windows(2).all(|w| w[0].weight_s <= w[1].weight_s + 1e-3));
    assert!(alts[1..].iter().any(|r| r.ferry_legs.iter().map(|l| l.way_id).eq([FERRY_E1])), "ingen rute med E");
    let best = route(&b, (N, 7.14), (S, 7.14));
    assert_eq!(best.weight_s, alts[0].weight_s);
    assert!(alts.iter().all(|r| r.start_heading_deg.is_some()));
}

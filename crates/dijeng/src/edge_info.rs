//! Sidefiler for ferjer og adgangsregler: `.ferry`, `.restrict` og `.meta`.
//!
//! Skrives av `build::build_cache` ved siden av `.pp`/`.ch` når profilen har
//! ferjer eller adgangsregler, og leses av `RoutingService::set_edge_info`.
//! Formatene er små, versjonerte og uten serde:
//!
//! * `.ferry`    – binært, magi `MPEEFRY1`: ferjene (way-id, navn, ref, noder i
//!   `.pp`-rekkefølge, overfartstid per segment) og nodene som aldri skal få snapping.
//! * `.restrict` – binært, magi `MPEERST1`: rettede kanter `(a, b, faktor)` der
//!   vekten er ganget med en adgangsfaktor.
//! * `.meta`     – tekst, `nøkkel=verdi` per linje, med skjemaversjon.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Øk når `.pp`/`.ch`/sidefilene endrer betydning, så gamle kart bygges på nytt.
pub const SCHEMA_VERSION: u32 = 1;
/// Versjonen av MPEE som skrev kartet (følger Python-pakken).
pub const MPEE_VERSION: &str = "0.5.2";

const FERRY_MAGIC: &[u8; 8] = b"MPEEFRY1";
const RESTRICT_MAGIC: &[u8; 8] = b"MPEERST1";

/// Én ferjestrekning i grafen.
#[derive(Debug, Clone, PartialEq)]
pub struct FerryWay {
    pub way_id: i64,
    pub name: String,
    pub rref: String,
    /// Nodene langs ferja (samme nummerering som `coords`), i kjøreretning.
    pub nodes: Vec<u32>,
    /// Sann overfartstid per segment (s); summen er `crossing_s`.
    pub seg_s: Vec<f32>,
    pub length_m: f32,
    pub crossing_s: f32,
    /// Bare i retningen `nodes` står i.
    pub oneway: bool,
}

/// Alt `RoutingService` trenger om ferjer og adgangsregler.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdgeInfo {
    pub ferries: Vec<FerryWay>,
    /// Rettede kanter `(a, b, faktor)`; sann tid = vekt / faktor.
    pub restrict: Vec<(u32, u32, f32)>,
    /// Noder som bare ligger på ferjer (ute på fjorden); de får aldri snapping.
    pub no_snap: Vec<u32>,
}

impl EdgeInfo {
    pub fn is_empty(&self) -> bool {
        self.ferries.is_empty() && self.restrict.is_empty() && self.no_snap.is_empty()
    }

    /// Bytt nodenummer (f.eks. `preprocess::new_id`).
    pub fn renumber(&mut self, new_id: &[u32]) {
        for f in &mut self.ferries {
            for n in &mut f.nodes {
                *n = new_id[*n as usize];
            }
        }
        for r in &mut self.restrict {
            r.0 = new_id[r.0 as usize];
            r.1 = new_id[r.1 as usize];
        }
        for n in &mut self.no_snap {
            *n = new_id[*n as usize];
        }
        self.restrict.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        self.no_snap.sort_unstable();
    }
}

/// Metadata om et bygd kart.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Meta {
    pub schema: u32,
    pub profile: String,
    pub pbf_size: u64,
    pub pbf_mtime: u64,
    pub mpee_version: String,
    pub build_date: String,
}

/// Stiene til sidefilene for et `.pp`-kart (`x.osm.pbf.taxi.pp` → `x.osm.pbf.taxi.ferry` osv.).
pub fn sidecar_path(pp_path: &Path, ext: &str) -> PathBuf {
    let s = pp_path.to_string_lossy();
    let base = s.strip_suffix(".pp").unwrap_or(&s);
    PathBuf::from(format!("{base}.{ext}"))
}

fn w_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    w_u32(w, s.len() as u32)?;
    w.write_all(s.as_bytes())
}

struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.0.len() < n {
            return Err(bad("avkortet sidefil"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn str(&mut self) -> io::Result<String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("ugyldig UTF-8"))
    }
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Skriv via en midlertidig fil og bytt navn, så en leser aldri ser en halv fil.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

/// Skriv `.ferry` (ferjer + noder uten snapping).
pub fn save_ferry(path: &Path, info: &EdgeInfo) -> io::Result<()> {
    let mut b: Vec<u8> = Vec::new();
    b.write_all(FERRY_MAGIC)?;
    w_u32(&mut b, info.ferries.len() as u32)?;
    for f in &info.ferries {
        b.write_all(&f.way_id.to_le_bytes())?;
        w_str(&mut b, &f.name)?;
        w_str(&mut b, &f.rref)?;
        w_f32(&mut b, f.length_m)?;
        w_f32(&mut b, f.crossing_s)?;
        w_u32(&mut b, f.oneway as u32)?;
        w_u32(&mut b, f.nodes.len() as u32)?;
        for &n in &f.nodes {
            w_u32(&mut b, n)?;
        }
        for &s in &f.seg_s {
            w_f32(&mut b, s)?;
        }
    }
    w_u32(&mut b, info.no_snap.len() as u32)?;
    for &n in &info.no_snap {
        w_u32(&mut b, n)?;
    }
    write_atomic(path, &b)
}

/// Les `.ferry`. `n` er antall noder i grafen; ugyldige nodenummer gir feil.
pub fn load_ferry(path: &Path, n: usize) -> io::Result<(Vec<FerryWay>, Vec<u32>)> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    let mut c = Cur(&bytes);
    if c.take(8)? != FERRY_MAGIC {
        return Err(bad("ikke en .ferry-fil (feil magi/versjon)"));
    }
    let check = |v: u32| if (v as usize) < n { Ok(v) } else { Err(bad("nodenummer utenfor grafen")) };
    let count = c.u32()? as usize;
    let mut ferries = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count {
        let way_id = c.i64()?;
        let name = c.str()?;
        let rref = c.str()?;
        let length_m = c.f32()?;
        let crossing_s = c.f32()?;
        let oneway = c.u32()? != 0;
        let k = c.u32()? as usize;
        if k < 2 {
            return Err(bad("ferje med færre enn to noder"));
        }
        let nodes = (0..k).map(|_| c.u32().and_then(check)).collect::<io::Result<Vec<u32>>>()?;
        let seg_s = (0..k - 1).map(|_| c.f32()).collect::<io::Result<Vec<f32>>>()?;
        ferries.push(FerryWay { way_id, name, rref, nodes, seg_s, length_m, crossing_s, oneway });
    }
    let k = c.u32()? as usize;
    let no_snap = (0..k).map(|_| c.u32().and_then(check)).collect::<io::Result<Vec<u32>>>()?;
    Ok((ferries, no_snap))
}

/// Skriv `.restrict` (kanter med adgangsfaktor).
pub fn save_restrict(path: &Path, restrict: &[(u32, u32, f32)]) -> io::Result<()> {
    let mut b: Vec<u8> = Vec::with_capacity(12 + 12 * restrict.len());
    b.write_all(RESTRICT_MAGIC)?;
    w_u32(&mut b, restrict.len() as u32)?;
    for &(a, c, f) in restrict {
        w_u32(&mut b, a)?;
        w_u32(&mut b, c)?;
        w_f32(&mut b, f)?;
    }
    write_atomic(path, &b)
}

/// Les `.restrict`.
pub fn load_restrict(path: &Path, n: usize) -> io::Result<Vec<(u32, u32, f32)>> {
    let bytes = std::fs::read(path)?;
    let mut c = Cur(&bytes);
    if c.take(8)? != RESTRICT_MAGIC {
        return Err(bad("ikke en .restrict-fil (feil magi/versjon)"));
    }
    let k = c.u32()? as usize;
    let mut out = Vec::with_capacity(k.min(1 << 24));
    for _ in 0..k {
        let (a, b, f) = (c.u32()?, c.u32()?, c.f32()?);
        if a as usize >= n || b as usize >= n {
            return Err(bad("nodenummer utenfor grafen"));
        }
        out.push((a, b, f));
    }
    Ok(out)
}

/// Skriv `.meta` som `nøkkel=verdi`-linjer.
pub fn save_meta(path: &Path, m: &Meta) -> io::Result<()> {
    let text = format!(
        "schema={}\nprofile={}\npbf_size={}\npbf_mtime={}\nmpee_version={}\nbuild_date={}\n",
        m.schema, m.profile, m.pbf_size, m.pbf_mtime, m.mpee_version, m.build_date
    );
    write_atomic(path, text.as_bytes())
}

/// Les `.meta`. `None` når filen mangler eller ikke kan tolkes.
pub fn load_meta(path: &Path) -> Option<Meta> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut m = Meta::default();
    let mut has_schema = false;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        match k.trim() {
            "schema" => {
                m.schema = v.parse().ok()?;
                has_schema = true;
            }
            "profile" => m.profile = v.to_string(),
            "pbf_size" => m.pbf_size = v.parse().unwrap_or(0),
            "pbf_mtime" => m.pbf_mtime = v.parse().unwrap_or(0),
            "mpee_version" => m.mpee_version = v.to_string(),
            "build_date" => m.build_date = v.to_string(),
            _ => {}
        }
    }
    has_schema.then_some(m)
}

/// Meta for et nytt bygg av `pbf` med profilen `profile`.
pub fn meta_for(pbf: &Path, profile: &str) -> Meta {
    let md = std::fs::metadata(pbf).ok();
    let secs = |t: Option<std::time::SystemTime>| {
        t.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0)
    };
    Meta {
        schema: SCHEMA_VERSION,
        profile: profile.to_string(),
        pbf_size: md.as_ref().map(|m| m.len()).unwrap_or(0),
        pbf_mtime: secs(md.as_ref().and_then(|m| m.modified().ok())),
        mpee_version: MPEE_VERSION.to_string(),
        build_date: iso_utc(secs(Some(std::time::SystemTime::now()))),
    }
}

/// Sekunder siden 1970 som `YYYY-MM-DDTHH:MM:SSZ` (uten avhengigheter).
pub fn iso_utc(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    // Howard Hinnants «civil_from_days».
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Les `.ferry`/`.restrict` ved siden av et `.pp`-kart. `None` når ingen av
/// dem finnes (vanlig bilkart); feil i en fil som finnes, meldes som feil.
pub fn load_for_pp(pp_path: &Path, n: usize) -> io::Result<Option<EdgeInfo>> {
    let fp = sidecar_path(pp_path, "ferry");
    let rp = sidecar_path(pp_path, "restrict");
    if !fp.is_file() && !rp.is_file() {
        return Ok(None);
    }
    let mut info = EdgeInfo::default();
    if fp.is_file() {
        let (f, ns) = load_ferry(&fp, n)?;
        info.ferries = f;
        info.no_snap = ns;
    }
    if rp.is_file() {
        info.restrict = load_restrict(&rp, n)?;
    }
    Ok(Some(info))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("mpee-edgeinfo-{}-{name}", std::process::id()))
    }

    #[test]
    fn ferry_and_restrict_roundtrip() {
        let info = EdgeInfo {
            ferries: vec![FerryWay {
                way_id: 9001,
                name: "Nordvik–Sørvik".into(),
                rref: "A1".into(),
                nodes: vec![3, 7, 9],
                seg_s: vec![450.0, 450.0],
                length_m: 6670.0,
                crossing_s: 900.0,
                oneway: false,
            }],
            restrict: vec![(1, 2, 5.0), (2, 1, 5.0)],
            no_snap: vec![7],
        };
        let (fp, rp) = (tmp("a.ferry"), tmp("a.restrict"));
        save_ferry(&fp, &info).unwrap();
        save_restrict(&rp, &info.restrict).unwrap();
        let (f, ns) = load_ferry(&fp, 10).unwrap();
        assert_eq!(f, info.ferries);
        assert_eq!(ns, info.no_snap);
        assert_eq!(load_restrict(&rp, 10).unwrap(), info.restrict);
        // Nodenummer utenfor grafen avvises.
        assert!(load_ferry(&fp, 5).is_err());
        let _ = (std::fs::remove_file(fp), std::fs::remove_file(rp));
    }

    #[test]
    fn meta_roundtrip_and_date() {
        let p = tmp("a.meta");
        let m = Meta {
            schema: SCHEMA_VERSION,
            profile: "taxi".into(),
            pbf_size: 123,
            pbf_mtime: 456,
            mpee_version: MPEE_VERSION.into(),
            build_date: iso_utc(0),
        };
        save_meta(&p, &m).unwrap();
        assert_eq!(load_meta(&p), Some(m));
        assert_eq!(iso_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_utc(1_796_774_400), "2026-12-09T00:00:00Z");
        let _ = std::fs::remove_file(p);
    }
}

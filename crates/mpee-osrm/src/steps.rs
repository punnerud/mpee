//! Turn-by-turn instructions: which junctions on a leg need telling about,
//! and what to say. OSRM's vocabulary and angles; the rules for when a turn
//! is obvious are a simpler version of its own.

use crate::Mode;
use crate::json::Json;
use crate::params::Geometries;
use crate::route::geometry;
use dijeng::places::Piece;
use dijeng::routing::RoutingService;
use dijeng::streets::{CLASSES, Snap, Text, bearing, flag, metres};

/// A road at a junction.
struct Road {
    seg: u32,
    /// Leaving the junction.
    bearing: f64,
    entry: bool,
}

#[derive(Clone)]
pub struct Intersection {
    pub at: (i32, i32),
    pub bearings: Vec<u16>,
    pub entry: Vec<bool>,
    pub coming: Option<usize>,
    pub going: Option<usize>,
    /// Road classes on the way out, as `streets::flag`s.
    pub classes: u16,
    /// Indications, and whether the lane leads where the route goes.
    pub lanes: Vec<(Vec<&'static str>, bool)>,
}

#[derive(Clone)]
pub struct Step {
    pub kind: &'static str,
    pub modifier: Option<&'static str>,
    pub exit: Option<u32>,
    pub at: (i32, i32),
    pub before: f64,
    pub after: f64,
    /// Range of positions in the leg's line, both ends included.
    pub first: usize,
    pub last: usize,
    pub secs: f64,
    pub metres: f64,
    pub name: String,
    pub reference: String,
    pub pronunciation: String,
    pub destinations: String,
    pub exits: String,
    pub rotary: String,
    pub mode: &'static str,
    pub left_hand: bool,
    pub intersections: Vec<Intersection>,
}

impl Step {
    pub fn write(&self, j: &mut Json, line: &[(i32, i32)], kind: Geometries) {
        j.open('{').key("intersections").open('[');
        for x in &self.intersections {
            j.open('{');
            if let Some(i) = x.going {
                j.key("out").int(i as i64);
            }
            if let Some(i) = x.coming {
                j.key("in").int(i as i64);
            }
            j.key("entry").open('[');
            x.entry.iter().for_each(|&e| { j.bool(e); });
            j.close(']').key("bearings").open('[');
            x.bearings.iter().for_each(|&b| { j.int(b as i64); });
            j.close(']').key("location").at(x.at);
            if x.classes != 0 {
                j.key("classes").open('[');
                CLASSES.iter().filter(|c| c.1 & x.classes != 0).for_each(|c| { j.str(c.0); });
                j.close(']');
            }
            if !x.lanes.is_empty() {
                j.key("lanes").open('[');
                for (marks, valid) in &x.lanes {
                    j.open('{').key("valid").bool(*valid).key("indications").open('[');
                    marks.iter().for_each(|m| { j.str(m); });
                    j.close(']').close('}');
                }
                j.close(']');
            }
            j.close('}');
        }
        j.close(']').key("driving_side").str(if self.left_hand { "left" } else { "right" });
        geometry(j.key("geometry"), &line[self.first..=self.last], kind);
        j.key("mode").str(self.mode);
        j.key("maneuver").open('{');
        let whole = |b: f64| b.round() as i64 % 360;
        j.key("bearing_after").int(whole(self.after)).key("bearing_before").int(whole(self.before));
        j.key("location").at(self.at).key("type").str(self.kind);
        if let Some(m) = self.modifier {
            j.key("modifier").str(m);
        }
        if let Some(e) = self.exit {
            j.key("exit").int(e as i64);
        }
        j.close('}');
        for (key, text) in [
            ("ref", &self.reference),
            ("pronunciation", &self.pronunciation),
            ("destinations", &self.destinations),
            ("exits", &self.exits),
            ("rotary_name", &self.rotary),
        ] {
            if !text.is_empty() {
                j.key(key).str(text);
            }
        }
        j.key("weight").tenth(self.secs).key("duration").tenth(self.secs);
        j.key("name").str(&self.name).key("distance").tenth(self.metres).close('}');
    }
}

/// Signed change of direction: positive to the right, (-180, 180].
fn turn(before: f64, after: f64) -> f64 {
    let d = (after - before).rem_euclid(360.0);
    if d > 180.0 { d - 360.0 } else { d }
}

pub fn modifier(turn: f64) -> &'static str {
    let right = turn > 0.0;
    match turn.abs() {
        a if a <= 20.0 => "straight",
        a if a <= 40.0 => if right { "slight right" } else { "slight left" },
        a if a <= 120.0 => if right { "right" } else { "left" },
        a if a < 179.0 => if right { "sharp right" } else { "sharp left" },
        _ => "uturn",
    }
}

struct Ctx<'a> {
    svc: &'a RoutingService,
    mode: Mode,
}

impl Ctx<'_> {
    fn text(&self, seg: u32, t: Text) -> &str {
        let st = &self.svc.streets;
        st.text(st.way[seg as usize], t)
    }

    fn is(&self, seg: u32, flags: u16) -> bool {
        self.svc.streets.flags(seg) & flags != 0
    }

    fn class(&self, seg: u32) -> u8 {
        let st = &self.svc.streets;
        st.way_class[st.way[seg as usize] as usize]
    }

    /// Direction of a road leaving `node`, judged over its first few metres
    /// so that how the junction was drawn doesn't matter much.
    fn heading(&self, node: u32, seg: u32) -> f64 {
        const LOOK_M: f64 = 12.0;
        let st = &self.svc.streets;
        let start = st.position(node);
        let (mut at, mut seg, mut far) = (st.base[node as usize], seg, 0.0);
        loop {
            let (a, b) = st.ends[seg as usize];
            let next = if a == at { b } else { a };
            far += st.metres[seg as usize] as f64;
            let mut others = st.at(next).filter(|x| x.0 != seg);
            let on = others.next();
            if far >= LOOK_M || on.is_none() || others.next().is_some() {
                let p = st.position(next);
                return if p == start { 0.0 } else { bearing(start, p) };
            }
            (at, seg) = (next, on.unwrap().0);
        }
    }

    /// Roads at a node, clockwise from north. `node` is the graph's own, which
    /// knows the turns that are banned coming from where the route comes from.
    fn roads(&self, node: u32) -> Vec<Road> {
        let st = &self.svc.streets;
        let open: Vec<u32> =
            self.svc.net.out(node).filter(|e| e.2 != 0.0).map(|e| st.base[e.0 as usize]).collect();
        let mut roads: Vec<Road> = st
            .at(node)
            .map(|(seg, to, away)| Road {
                seg,
                bearing: self.heading(node, seg),
                entry: st.travel(seg, away).is_finite() && open.contains(&to),
            })
            .collect();
        roads.sort_by(|a, b| a.bearing.total_cmp(&b.bearing));
        roads
    }

    /// Is it news that the road is now called something else?
    fn renamed(&self, from: u32, to: u32) -> bool {
        let (a, b) = (self.text(from, Text::Name), self.text(to, Text::Name));
        let (ra, rb) = (self.text(from, Text::Ref), self.text(to, Text::Ref));
        if a == b && !a.is_empty() || b.is_empty() && rb.is_empty() {
            return false;
        }
        if a.is_empty() || b.is_empty() {
            return ra != rb || ra.is_empty();
        }
        // "High Street" / "High Street North" is the same road.
        !(a.starts_with(b) || b.starts_with(a) || a.ends_with(b) || b.ends_with(a))
    }

    fn travel_mode(&self, seg: u32) -> &'static str {
        if self.is(seg, flag::FERRY) { "ferry" } else { self.mode.name() }
    }

    /// Lanes painted before the junction, if they say anything.
    fn lanes(&self, p: &Piece, way: &str) -> Vec<(Vec<&'static str>, bool)> {
        let tag = self.text(p.seg, if p.forward { Text::LanesForward } else { Text::LanesBackward });
        if tag.is_empty() {
            return Vec::new();
        }
        let lanes: Vec<Vec<&'static str>> = tag
            .split('|')
            .map(|lane| {
                let marks: Vec<_> = lane
                    .split(';')
                    .filter_map(|m| {
                        Some(match m.trim() {
                            "through" => "straight",
                            "left" => "left",
                            "right" => "right",
                            "slight_left" => "slight left",
                            "slight_right" => "slight right",
                            "sharp_left" => "sharp left",
                            "sharp_right" => "sharp right",
                            "reverse" => "uturn",
                            "merge_to_left" => "merge to left",
                            "merge_to_right" => "merge to right",
                            _ => return None,
                        })
                    })
                    .collect();
                if marks.is_empty() { vec!["none"] } else { marks }
            })
            .collect();
        // Best match first; a lane without marks goes straight on.
        let wanted: &[&str] = match way {
            "straight" => &["straight", "none", "slight left", "slight right"],
            "slight left" => &["slight left", "left", "straight", "none"],
            "slight right" => &["slight right", "right", "straight", "none"],
            "left" => &["left", "slight left", "sharp left"],
            "right" => &["right", "slight right", "sharp right"],
            "sharp left" => &["sharp left", "left"],
            "sharp right" => &["sharp right", "right"],
            _ => &["uturn", "left", "sharp left"],
        };
        match wanted.iter().find(|w| lanes.iter().any(|l| l.contains(w))) {
            Some(w) => lanes.into_iter().map(|l| (l.contains(w), l)).map(|(v, l)| (l, v)).collect(),
            None => Vec::new(),
        }
    }

    /// Length of a roundabout, going round from `seg`.
    fn around(&self, seg: u32, forward: bool) -> f64 {
        let st = &self.svc.streets;
        let (mut s, mut f, mut sum) = (seg, forward, 0.0);
        for _ in 0..200 {
            sum += st.metres[s as usize] as f64;
            let (a, b) = st.ends[s as usize];
            let at = if f { b } else { a };
            let next = st.at(at).find(|&(t, _, away)| {
                t != s && self.is(t, flag::ROUNDABOUT | flag::CIRCULAR) && st.travel(t, away).is_finite()
            });
            match next {
                Some((t, _, away)) if t != seg => (s, f) = (t, away),
                _ => break,
            }
        }
        sum
    }

    /// What to say when going from `a` to `b` at a junction, if anything.
    fn decide(&self, a: u32, b: u32, before: f64, roads: &[Road]) -> Option<(&'static str, &'static str)> {
        let road = roads.iter().find(|r| r.seg == b)?;
        let dev = turn(before, road.bearing);
        let way = modifier(dev);
        if self.travel_mode(a) != self.travel_mode(b) {
            return Some(("notification", way));
        }
        if a == b {
            return Some(("continue", "uturn"));
        }
        let others: Vec<(f64, u32)> = roads
            .iter()
            .filter(|r| r.seg != a && r.seg != b && r.entry)
            .map(|r| (turn(before, r.bearing), r.seg))
            .collect();
        let renamed = self.renamed(a, b);
        let same_name = !renamed && !self.text(b, Text::Name).is_empty();
        let big = |s: u32| self.is(s, flag::MOTORWAY) && !self.is(s, flag::RAMP);
        if !others.is_empty() {
            if self.is(b, flag::RAMP) && !self.is(a, flag::RAMP) {
                let side = if dev.abs() > 20.0 {
                    way
                } else if others.iter().any(|o| o.0 < dev) {
                    "slight right"
                } else {
                    "slight left"
                };
                return Some((if big(a) { "off ramp" } else { "on ramp" }, side));
            }
        }
        if big(b) && self.is(a, flag::RAMP) {
            // Joining from one side or the other.
            let main = roads.iter().find(|r| r.seg != a && r.seg != b && !r.entry);
            let side = match main {
                Some(m) if turn(before + 180.0, m.bearing) < 0.0 => "slight left",
                Some(_) => "slight right",
                None => way,
            };
            return Some(("merge", side));
        }
        // Does the road simply carry on, whatever branches off?
        let mine = self.class(b);
        let obvious = others.iter().all(|&(o, s)| {
            let (d, o) = (dev.abs(), o.abs());
            // Much smaller roads don't compete unless they're straighter.
            let minor = self.class(s) > mine + 2 || self.is(s, flag::RESTRICTED) && !self.is(b, flag::RESTRICTED);
            (minor && d < 60.0 && (d < o + 10.0 || same_name)) || (d < 45.0 && o > d + 25.0 && o > 1.4 * d)
        });
        if obvious {
            return if dev.abs() > 60.0 && (renamed || !others.is_empty()) {
                Some((if same_name { "continue" } else { "turn" }, way))
            } else {
                renamed.then_some(("new name", way))
            };
        }
        let ahead: Vec<f64> = others.iter().map(|o| o.0).filter(|o| o.abs() < 45.0).collect();
        if dev.abs() < 45.0 && !ahead.is_empty() {
            let left = ahead.iter().filter(|&&o| o < dev).count();
            let side = match (left, ahead.len() - left) {
                (0, _) => "slight left",
                (_, 0) => "slight right",
                _ => "straight",
            };
            return Some(("fork", side));
        }
        // The road we came by ends in another one.
        let tee = roads.len() == 3
            && dev.abs() > 60.0
            && roads.iter().filter(|r| r.seg != a && r.seg != b).all(|r| {
                let o = turn(before, r.bearing);
                o.abs() > 60.0 && (o > 0.0) != (dev > 0.0)
            });
        Some((if tee && !same_name { "end of road" } else if same_name && dev.abs() > 20.0 { "continue" } else if same_name { return None } else { "turn" }, way))
    }

    fn step(&self, kind: &'static str, seg: u32, at: (i32, i32), first: usize) -> Step {
        let text = |t| self.text(seg, t).to_owned();
        Step {
            kind,
            modifier: None,
            exit: None,
            at,
            before: 0.0,
            after: 0.0,
            first,
            last: first,
            secs: 0.0,
            metres: 0.0,
            name: text(Text::Name),
            reference: text(Text::Ref),
            pronunciation: text(Text::Pronunciation),
            destinations: text(Text::Destinations),
            exits: text(Text::Exits),
            rotary: String::new(),
            mode: self.travel_mode(seg),
            left_hand: self.svc.streets.left_hand(seg),
            intersections: Vec::new(),
        }
    }
}

/// Which side of the road the place itself is on.
fn side(heading: f64, on_road: (i32, i32), place: Option<(i32, i32)>) -> Option<&'static str> {
    let place = place.filter(|&p| metres(on_road, p) > 3.0)?;
    let t = turn(heading, bearing(on_road, place));
    Some(match t.abs() {
        a if a <= 20.0 => "straight",
        _ if t > 0.0 => "right",
        _ => "left",
    })
}

fn degrees(b: f64) -> u16 {
    (b.round() as i64).rem_euclid(360) as u16
}

const CIRCLE: u16 = flag::ROUNDABOUT | flag::CIRCULAR;

#[allow(clippy::too_many_arguments)]
pub fn steps(
    svc: &RoutingService,
    mode: Mode,
    line: &[(i32, i32)],
    pieces: &[Piece],
    from: &Snap,
    to: &Snap,
    inputs: (Option<(i32, i32)>, Option<(i32, i32)>),
) -> Vec<Step> {
    let c = Ctx { svc, mode };
    let last_seg = pieces.last().map_or(to.seg, |p| p.seg);
    // Look a little ahead (and back) for the directions at the two ends.
    let look = |range: &mut dyn Iterator<Item = usize>, at: usize| {
        let mut b = 0.0;
        for i in range {
            if line[i] != line[at] {
                b = bearing(line[at], line[i]);
                if metres(line[at], line[i]) > 8.0 {
                    break;
                }
            }
        }
        b
    };
    let end = line.len() - 1;
    let after = look(&mut (1..=end), 0);
    let before = (look(&mut (0..end).rev(), end) + 180.0) % 360.0;

    let mut out = Vec::new();
    let mut now = c.step("depart", pieces.first().map_or(from.seg, |p| p.seg), line[0], 0);
    now.after = after;
    now.modifier = side(after, line[0], inputs.0);
    now.intersections.push(Intersection {
        at: line[0],
        bearings: vec![degrees(after)],
        entry: vec![true],
        coming: None,
        going: Some(0),
        classes: classes(svc, pieces.first().map_or(from.seg, |p| p.seg)),
        lanes: Vec::new(),
    });
    // Exits passed since entering a roundabout.
    let mut passed = 0;
    for (i, p) in pieces.iter().enumerate() {
        now.secs += (p.secs + p.wait) as f64;
        now.metres += p.metres as f64;
        now.last = i + 1;
        let (Some(next), Some(node)) = (pieces.get(i + 1), p.node) else { continue };
        let (a, b) = (p.seg, next.seg);
        let ring = (c.is(a, CIRCLE), c.is(b, CIRCLE));
        let same_road = svc.streets.way[a as usize] == svc.streets.way[b as usize];
        // Most nodes are just bends.
        let bend = svc.streets.at(node).nth(2).is_none();
        if bend && a != b && ring.0 == ring.1 && (same_road || !c.renamed(a, b) && c.travel_mode(a) == c.travel_mode(b)) {
            continue;
        }
        let mut roads = c.roads(node);
        let Some(back) = roads.iter().position(|r| r.seg == a) else { continue };
        let before = (roads[back].bearing + 180.0) % 360.0;
        if let Some(r) = roads.iter_mut().find(|r| r.seg == b) {
            r.entry = true;
        }
        let going = roads.iter().position(|r| r.seg == b);
        let after = going.map_or(before, |g| roads[g].bearing);
        let way = if a == b { "uturn" } else { modifier(turn(before, after)) };

        let said = match ring {
            (false, true) => {
                passed = 0;
                let r = c.around(b, next.forward) / std::f64::consts::TAU;
                let named = !c.text(b, Text::Name).is_empty() && c.renamed(a, b);
                let kind = if r <= 15.0 && !c.is(b, flag::CIRCULAR) {
                    "roundabout turn"
                } else if c.is(b, flag::CIRCULAR) || r > 15.0 && named {
                    "rotary"
                } else {
                    "roundabout"
                };
                Some((kind, way))
            }
            (true, _) => {
                passed += roads.iter().filter(|r| r.entry && r.seg != a && !c.is(r.seg, CIRCLE)).count() as u32;
                (!ring.1).then_some((if now.kind == "rotary" { "exit rotary" } else { "exit roundabout" }, way))
            }
            _ => c.decide(a, b, before, &roads),
        };
        let x = Intersection {
            at: line[i + 1],
            bearings: roads.iter().map(|r| degrees(r.bearing)).collect(),
            entry: roads.iter().map(|r| r.entry).collect(),
            coming: Some(back),
            going,
            classes: classes(svc, b),
            lanes: if roads.len() > 2 { c.lanes(p, way) } else { Vec::new() },
        };
        let Some((kind, way)) = said else {
            if roads.len() > 2 {
                now.intersections.push(x);
            }
            continue;
        };
        let mut step = c.step(kind, b, line[i + 1], i + 1);
        (step.before, step.after, step.modifier) = (before, after, Some(way));
        step.intersections.push(x);
        if kind.starts_with("exit ") {
            step.exit = Some(passed);
            if matches!(now.kind, "roundabout" | "rotary" | "roundabout turn") {
                now.exit = Some(passed);
                if now.kind == "rotary" {
                    now.rotary = std::mem::take(&mut now.name);
                }
                // Announce where it leads, not the roundabout itself.
                (now.name, now.reference) = (step.name.clone(), step.reference.clone());
                (now.destinations, now.exits) = (step.destinations.clone(), step.exits.clone());
                now.pronunciation = step.pronunciation.clone();
                if now.kind == "roundabout turn" {
                    // Small enough to be an ordinary junction.
                    (now.after, now.exit) = (after, None);
                    now.modifier = Some(modifier(turn(now.before, after)));
                    now.intersections.push(step.intersections.pop().unwrap());
                    continue;
                }
            }
        }
        out.push(std::mem::replace(&mut now, step));
    }
    out.push(now);
    let mut out = tidy(out);

    let mut arrive = c.step("arrive", last_seg, line[end], end);
    arrive.before = before;
    arrive.modifier = side(before, line[end], inputs.1);
    arrive.first = end;
    arrive.last = end;
    arrive.intersections.push(Intersection {
        at: line[end],
        bearings: vec![degrees(before + 180.0)],
        entry: vec![true],
        coming: Some(0),
        going: None,
        classes: 0,
        lanes: Vec::new(),
    });
    out.push(arrive);
    out
}

fn classes(svc: &RoutingService, seg: u32) -> u16 {
    let all = CLASSES.iter().fold(0, |a, c| a | c.1);
    svc.streets.flags(seg) & all
}

/// `b` turned out to be part of `a`.
fn absorb(a: &mut Step, b: Step) {
    a.last = b.last;
    a.secs += b.secs;
    a.metres += b.metres;
    a.intersections.extend(b.intersections);
}

/// Merge instructions that come too close together to be separate: crossing
/// a dual carriageway is one turn, not two, and a bridge's name in the middle
/// of a street isn't worth mentioning.
fn tidy(steps: Vec<Step>) -> Vec<Step> {
    const ONE_JUNCTION_M: f64 = 25.0;
    const BRIEF_M: f64 = 100.0;
    let plain = |k: &str| matches!(k, "turn" | "continue" | "new name" | "end of road");
    let mut out: Vec<Step> = Vec::new();
    for s in steps {
        let n = out.len();
        if let Some(p) = out.last().filter(|p| n > 1 && plain(p.kind) && plain(s.kind) && p.metres < ONE_JUNCTION_M) {
            let total = turn(p.before, s.after);
            let sharp = turn(p.before, p.after).abs().max(turn(s.before, s.after).abs());
            let same = out[n - 2].name == s.name && out[n - 2].reference == s.reference;
            if sharp > 20.0 {
                if total.abs() <= 25.0 && same {
                    // Straight across.
                    let mut p = out.pop().unwrap();
                    absorb(&mut p, s);
                    absorb(out.last_mut().unwrap(), p);
                    continue;
                }
                let mut p = out.pop().unwrap();
                let mut whole = s.clone();
                whole.kind = if total.abs() <= 25.0 { "new name" } else if same && !s.name.is_empty() { "continue" } else { "turn" };
                whole.modifier = Some(if total.abs() > 160.0 { "uturn" } else { modifier(total) });
                (whole.at, whole.before, whole.first) = (p.at, p.before, p.first);
                absorb(&mut p, s);
                (whole.last, whole.secs, whole.metres) = (p.last, p.secs, p.metres);
                whole.intersections = p.intersections;
                out.push(whole);
                continue;
            }
        }
        if n > 1 && s.kind == "new name" && out[n - 1].kind == "new name" && out[n - 1].metres < BRIEF_M && out[n - 2].name == s.name {
            let p = out.pop().unwrap();
            let last = out.last_mut().unwrap();
            absorb(last, p);
            absorb(last, s);
            continue;
        }
        out.push(s);
    }
    out
}

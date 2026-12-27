//! Map matching: which roads did a noisy GPS trace follow?
//!
//! Hidden Markov model after Newson & Krumm (2009), with OSRM's parameters and
//! rules for splitting a trace, so traces match the same way there and here.
//! Each fix may lie on any road within reach (closer is likelier), and driving
//! between two candidates is likelier the less the road distance differs from
//! the straight line. Road distances come from the N×N engine.

use crate::routing::RoutingService;
use crate::streets::{angle_between, bearing, metres, Snap, SnapRules};
#[cfg(feature = "native")]
use rayon::prelude::*;

/// Standard GPS error assumed when none is given, in metres.
pub const GPS_ERROR_M: f64 = 5.0;
/// Roads are considered up to this many standard errors away.
pub const REACH: f64 = 3.0;
const MAX_BROKEN: usize = 10;
const BETA: f64 = 10.0;
const MAX_DELTA_M: f64 = 2000.0;
const IMPOSSIBLE: f64 = f64::MIN;

/// One position fix.
#[derive(Clone, Copy)]
pub struct Fix {
    pub lat: f64,
    pub lon: f64,
    /// Search radius and snapping rules.
    pub rules: SnapRules,
    /// Standard error of the position, metres.
    pub error: f64,
    /// Seconds; used when every fix has one.
    pub time: Option<u32>,
}

/// A stretch of the trace that could be matched in one piece.
#[derive(Debug, Clone)]
pub struct Matching {
    /// 0–1: how much the result looks like a correctly matched trace.
    pub confidence: f64,
    /// Fixes used (the others are outliers) and where they were on the road.
    pub fixes: Vec<usize>,
    pub places: Vec<Snap>,
    /// Per fix: other roads that would also have been plausible.
    pub alternatives: Vec<u32>,
}

struct Column {
    score: Vec<f64>,
    parent: Vec<(usize, usize)>,
    length: Vec<f64>,
    broken: bool,
}

impl RoutingService {
    /// Match a trace. `split` starts a new matching where there is a long gap
    /// in time; `max_speed` (m/s) bounds how far one can get between fixes.
    /// `Err(true)`: no road near any fix; `Err(false)`: nothing matched.
    pub fn match_trace(&self, trace: &[Fix], split: bool, max_speed: f64) -> Result<Vec<Matching>, bool> {
        let candidates = self.candidates(trace);
        if candidates.iter().all(|c| c.is_empty()) {
            return Err(true);
        }
        let n = trace.len();
        let at = |t: usize| ((trace[t].lat * 1e6).round() as i32, (trace[t].lon * 1e6).round() as i32);
        let timed = n > 1 && trace.iter().all(|f| f.time.is_some());
        let time = |t: usize| trace[t].time.unwrap_or(0);
        let usual = if timed {
            let mut gaps: Vec<u32> = (1..n).map(|t| time(t).saturating_sub(time(t - 1))).collect();
            let mid = gaps.len() / 2;
            (*gaps.select_nth_unstable(mid).1).max(1) as u64
        } else {
            1
        };
        let emission = |t: usize, c: usize| {
            let (d, s) = (candidates[t][c].off, trace[t].error.max(1e-3));
            -0.5 * ((2.0 * std::f64::consts::PI).ln() + (d / s).powi(2)) - s.ln()
        };
        // Road distances from each fix to the next, all at once.
        let roads = |s: usize, t: usize| -> Vec<f32> {
            if candidates[s].is_empty() || candidates[t].is_empty() {
                return Vec::new();
            }
            let pair = [candidates[s].clone(), candidates[t].clone()];
            self.metres_along(&pair).pop().unwrap_or_default()
        };
        const STRETCH: usize = 32;
        // Candidates along a stretch of the trace share nearly all of the
        // hierarchy above them, so one table for all is hardly more work than
        // one for a single step.
        let starts: Vec<usize> = (0..n - 1).step_by(STRETCH).collect();
        let part = |&a: &usize| self.metres_along(&candidates[a..(a + STRETCH + 1).min(n)]);
        #[cfg(feature = "native")]
        let parts: Vec<_> =
            if starts.len() > 1 { starts.par_iter().map(part).collect() } else { starts.iter().map(part).collect() };
        #[cfg(not(feature = "native"))]
        let parts: Vec<_> = starts.iter().map(part).collect();
        let next: Vec<Vec<f32>> = parts.into_iter().flatten().collect();

        let blank = |t: usize| {
            let k = candidates[t].len();
            Column { score: vec![IMPOSSIBLE; k], parent: vec![(t, 0); k], length: vec![0.0; k], broken: true }
        };
        let mut cols: Vec<Column> = (0..n).map(blank).collect();
        let begin = |from: usize, cols: &mut Vec<Column>| -> Option<usize> {
            let t = (from..n).find(|&t| !candidates[t].is_empty())?;
            for c in 0..candidates[t].len() {
                cols[t].score[c] = emission(t, c);
                cols[t].parent[c] = (t, c);
            }
            cols[t].broken = false;
            Some(t)
        };
        let Some(first) = begin(0, &mut cols) else { return Err(true) };
        let mut good = vec![first];
        let mut break_from: Option<usize> = None;
        let mut ends: Vec<usize> = Vec::new();
        let mut t = first + 1;
        while t < n {
            let prev = *good.last().unwrap();
            let step = time(t).saturating_sub(time(prev)) as u64;
            let gap = if timed && split { step > usual * MAX_BROKEN as u64 } else { t - prev > MAX_BROKEN };
            if !gap {
                let limit = if timed { step as f64 * max_speed } else { MAX_DELTA_M };
                let line = metres(at(prev), at(t));
                let far;
                let dist = if prev + 1 == t {
                    &next[prev]
                } else {
                    far = roads(prev, t);
                    &far
                };
                let k = candidates[t].len();
                for s in 0..candidates[prev].len() {
                    let from = cols[prev].score[s];
                    if from == IMPOSSIBLE {
                        continue;
                    }
                    for c in 0..k {
                        let road = dist[s * k + c] as f64;
                        let delta = (road - line).abs();
                        if !(delta < limit) {
                            continue;
                        }
                        let score = from + emission(t, c) - BETA.ln() - delta / BETA;
                        if score > cols[t].score[c] {
                            cols[t].score[c] = score;
                            cols[t].parent[c] = (prev, s);
                            cols[t].length[c] = road;
                            cols[t].broken = false;
                        }
                    }
                }
                if cols[t].broken {
                    // Neither end of the gap can be trusted.
                    break_from.get_or_insert(t);
                    good.pop();
                } else {
                    good.push(t);
                }
            }
            if good.is_empty() || gap {
                let cut = break_from.take().unwrap_or(t);
                ends.push(cut);
                for (u, col) in cols.iter_mut().enumerate().skip(cut) {
                    *col = blank(u);
                }
                match begin(cut, &mut cols) {
                    Some(start) => {
                        good = vec![start];
                        t = start;
                    }
                    None => {
                        good.clear();
                        break;
                    }
                }
            }
            t += 1;
        }
        if let Some(&last) = good.last() {
            ends.push(last + 1);
        }

        let mut out = Vec::new();
        let mut start = first;
        for end in ends {
            while start < end && cols[start].broken {
                start += 1;
            }
            if let Some(last) = (start..end).rev().find(|&t| !cols[t].broken) {
                if last > start {
                    out.extend(trace_back(&cols, &candidates, start, last, &at));
                }
            }
            start = end;
        }
        if out.is_empty() { Err(false) } else { Ok(out) }
    }

    /// Possible positions per fix, closest first. The two directions of a road
    /// are separate candidates, except where the trace itself turns round.
    fn candidates(&self, trace: &[Fix]) -> Vec<Vec<Snap>> {
        const MOST: usize = 32;
        let at = |f: &Fix| ((f.lat * 1e6).round() as i32, (f.lon * 1e6).round() as i32);
        (0..trace.len())
            .map(|i| {
                let f = &trace[i];
                let mut list = self.streets.nearest(f.lat, f.lon, MOST, &f.rules);
                let turns = i > 0 && i + 1 < trace.len() && {
                    let (a, b, c) = (at(&trace[i - 1]), at(f), at(&trace[i + 1]));
                    a != b && b != c && angle_between(bearing(b, a), bearing(b, c)) <= 45.0
                };
                for s in &mut list {
                    s.node = None;
                }
                if !turns {
                    let both: Vec<Snap> = list.iter().filter(|s| s.to_a && s.to_b).copied().collect();
                    list.iter_mut().filter(|s| s.to_a && s.to_b).for_each(|s| s.to_a = false);
                    list.extend(both.into_iter().map(|s| Snap { to_b: false, ..s }));
                    list.sort_by(|a, b| a.off.total_cmp(&b.off));
                }
                list
            })
            .collect()
    }
}

fn trace_back(
    cols: &[Column],
    candidates: &[Vec<Snap>],
    start: usize,
    last: usize,
    at: &dyn Fn(usize) -> (i32, i32),
) -> Option<Matching> {
    let mut reached: Vec<Vec<bool>> = cols[start..=last].iter().map(|c| vec![false; c.score.len()]).collect();
    let mut follow = |mut t: usize, mut c: usize| {
        let mut path = vec![(t, c)];
        while !std::mem::replace(&mut reached[t - start][c], true) && t > start {
            let p = cols[t].parent[c];
            if p.0 >= t {
                break;
            }
            (t, c) = p;
            path.push(p);
        }
        path
    };
    let best = (0..cols[last].score.len()).max_by(|&a, &b| cols[last].score[a].total_cmp(&cols[last].score[b]))?;
    let mut path = follow(last, best);
    path.reverse();
    if path.len() < 2 {
        return None;
    }
    for c in 0..cols[last].score.len() {
        if cols[last].score[c] != IMPOSSIBLE {
            follow(last, c);
        }
    }
    let driven: f64 = path.iter().map(|&(t, c)| cols[t].length[c]).sum();
    let line: f64 = path.windows(2).map(|w| metres(at(w[0].0), at(w[1].0))).sum();
    Some(Matching {
        confidence: confidence(line, driven),
        fixes: path.iter().map(|p| p.0).collect(),
        places: path.iter().map(|&(t, c)| candidates[t][c]).collect(),
        alternatives: path
            .iter()
            .map(|p| reached[p.0 - start].iter().filter(|&&r| r).count() as u32 - 1)
            .collect(),
    })
}

/// OSRM's classifier, fitted to manually labelled traces: compares how much
/// longer the matched path is than the trace with good and bad examples.
fn confidence(line: f64, driven: f64) -> f64 {
    let x = driven.ln() - line.ln();
    if !x.is_finite() {
        return 0.0;
    }
    let laplace = |mean: f64, scale: f64| (-(x - mean).abs() / scale).exp() / (2.0 * scale);
    let (good, bad) = (0.696774 * laplace(0.005986, 0.016646), 0.303226 * laplace(0.054385, 0.458432));
    good / (good + bad)
}

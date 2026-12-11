//! Korte avstander fra ett punkt til mange: avgrenset Dijkstra i `.pp`-grafen.
//!
//! Til gangavstander (hentepunkter, stoppesteder) er avstandene noen hundre meter. Et CH-tabellkall
//! (`matrix_with_distance_budgeted_full`) koster da mest i oppsett over hele grafen (ca. 80 ms 1×40 på
//! gangkartet for Norge), mens et lokalt søk bare rører nodene innen `max_m` og stopper når alle målene
//! er funnet. Kantvekten (sekunder, med adgangsfaktor) bestemmer veien; meterne summeres langs den.
//!
//! [`distances_from`] snapper start og mål til *flere* noder (nærmeste node pluss alle innen
//! [`SNAP_SLACK_M`] meter lenger unna), med luftlinjen fram til noden lagt til. Et punkt på en gate
//! med fortau kartlagt som egen vei har da både gatenoden og fortausnoden å velge mellom; med bare
//! nærmeste node kunne svaret bli en omvei til nærmeste fotgjengerovergang (målt 235 m for 12 m).
//! I tillegg brukes begge endenodene til nærmeste kant ([`edge_ends`]), med stykket langs kanten: et
//! punkt midt på en lang gatekant starter da fra begge gatenodene, ikke bare fra den nærmeste.

use crate::graph::CsrGraph;
use ordered_float::OrderedFloat;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// `(meter, vekt_s)` fra `src` til hver node i `targets`, eller `None` når noden ikke nås innen `max_m`
/// meter langs veien. `dist[k]` er meterne til kant `k` i `g` (`.pp`: `edge_dist`). Veier som ville
/// gått over `max_m`, beskjæres, så et mål like innenfor grensen kan i sjeldne tilfeller nås via en
/// litt tyngre vei enn den aller letteste.
pub fn one_to_many(g: &CsrGraph, dist: &[f32], src: u32, targets: &[u32], max_m: f32) -> Vec<Option<(f32, f32)>> {
    if (src as usize) >= g.n {
        return vec![None; targets.len()];
    }
    search(g, dist, &[(src, 0.0, 0.0)], targets, max_m)
}

/// Hvor mye lenger unna enn nærmeste node en node kan ligge og fortsatt brukes som start eller mål.
pub const SNAP_SLACK_M: f32 = 10.0;
/// Høyst så mange noder per punkt.
pub const SNAP_MAX_NODES: usize = 8;

/// Noder et punkt kan starte eller ende i: `(node, meter_fra_punktet)`, nærmeste først. Nærmeste node
/// (som `nearest_node`) og alle innen [`SNAP_SLACK_M`] lenger unna, høyst [`SNAP_MAX_NODES`].
pub fn snap_nodes(svc: &crate::routing::RoutingService, lat: f32, lon: f32) -> Vec<(u32, f32)> {
    snap_nodes_near(svc, lat, lon, f32::INFINITY)
}

/// Som [`snap_nodes`], men slakken regnes fra `base_m` når den er mindre enn avstanden til nærmeste node
/// (avstanden til nærmeste kant): ligger punktet på en kant, er bare noder innen [`SNAP_SLACK_M`] med i
/// luftlinje, ikke noder bak et gjerde like langt unna som kantens endenoder.
fn snap_nodes_near(svc: &crate::routing::RoutingService, lat: f32, lon: f32, base_m: f32) -> Vec<(u32, f32)> {
    let first = svc.nearest_node(lat, lon);
    let (fl, fo) = svc.coords[first as usize];
    let d0 = crate::spots::haversine_m(lat, lon, fl, fo);
    let reach = d0.min(base_m) + SNAP_SLACK_M;
    let mut out: Vec<(u32, f32)> = svc
        .nodes_within(lat, lon, reach)
        .into_iter()
        .map(|n| {
            let (la, lo) = svc.coords[n as usize];
            (n, crate::spots::haversine_m(lat, lon, la, lo))
        })
        .filter(|&(_, m)| m <= reach)
        .collect();
    if d0 <= reach && !out.iter().any(|&(n, _)| n == first) {
        out.push((first, d0));
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    out.truncate(SNAP_MAX_NODES);
    out
}

/// Hvor langt unna (utover nærmeste node) kantene til [`edge_ends`] letes etter: endenodene til en lang kant
/// kan ligge et stykke unna selv når kanten går tett forbi punktet.
pub const EDGE_SEARCH_M: f32 = 100.0;

/// Endenodene til kanten nærmest punktet (og andre kanter høyst [`SNAP_SLACK_M`] fra punktet, høyst
/// [`EDGE_MAX`]), med meter fra punktet *langs kanten*: vinkelrett inn på kanten pluss stykket langs den
/// til hver ende. `(endene, avstand_til_nærmeste_kant)`, eller `None` uten kant i nærheten.
///
/// Et punkt midt på en lang gatekant (f.eks. fra `snap_street` uten `node`) har da begge gatenodene å
/// starte fra, også når nærmeste node er en fortausnode og den andre gatenoden ligger mer enn
/// [`SNAP_SLACK_M`] lenger unna enn den. Kanten projiseres som en rett linje mellom endenodene, så kanter
/// som er mye lengre enn luftlinjen mellom endene (komprimert geometri med svinger), hoppes over.
pub fn edge_ends(svc: &crate::routing::RoutingService, g: &CsrGraph, dist: &[f32], lat: f32, lon: f32) -> Option<(Vec<(u32, f32)>, f32)> {
    const M_PER_DEG: f64 = 6_371_000.0 * std::f64::consts::PI / 180.0;
    let first = svc.nearest_node(lat, lon);
    if (first as usize) >= g.n {
        return None;
    }
    let (fl, fo) = svc.coords[first as usize];
    let d0 = crate::spots::haversine_m(lat, lon, fl, fo);
    let (lat0, lon0) = (lat as f64, lon as f64);
    let kx = M_PER_DEG * lat0.to_radians().cos();
    let xy = |(la, lo): (f32, f32)| ((lo as f64 - lon0) * kx, (la as f64 - lat0) * M_PER_DEG);
    let head = g.head.as_slice();
    let edge_to = g.edge_to.as_slice();
    let mut hits: Vec<(f32, f32, u32, u32, f32)> = Vec::new(); // (avstand til kanten, t, u, v, meter langs kanten)
    let mut near = svc.nodes_within(lat, lon, d0 + EDGE_SEARCH_M);
    if !near.contains(&first) {
        near.push(first);
    }
    for u in near {
        if (u as usize) >= g.n {
            continue;
        }
        let (ax, ay) = xy(svc.coords[u as usize]);
        for k in head[u as usize] as usize..head[u as usize + 1] as usize {
            let v = edge_to[k];
            if v == u || (v as usize) >= g.n || (v as usize) >= svc.coords.len() {
                continue;
            }
            let (bx, by) = xy(svc.coords[v as usize]);
            let (dx, dy) = (bx - ax, by - ay);
            let len2 = dx * dx + dy * dy;
            let along = dist.get(k).copied().unwrap_or(0.0);
            if len2 <= 0.01 || (along as f64) > 1.1 * len2.sqrt() + 2.0 {
                continue;
            }
            let t = (-(ax * dx + ay * dy) / len2).clamp(0.0, 1.0);
            let (px, py) = (ax + t * dx, ay + t * dy);
            // Begge retninger av en kant gir samme treff; lagret med minste node først, så de slås sammen under.
            let (d, t) = ((px * px + py * py).sqrt() as f32, t as f32);
            hits.push(if u < v { (d, t, u, v, along) } else { (d, 1.0 - t, v, u, along) });
        }
    }
    let perp = hits.iter().map(|h| h.0).reduce(f32::min)?;
    // Flere kanter bare tett ved punktet (gata og fortauet ved siden av): et punkt inne på en tomt skal ikke få
    // en ekstra kant bak tomta (luftlinjen dit kan gå over naboens hage).
    hits.retain(|h| h.0 <= perp || h.0 <= (perp + SNAP_SLACK_M).min(SNAP_SLACK_M));
    hits.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
    hits.dedup_by(|a, b| (a.2, a.3) == (b.2, b.3));
    hits.truncate(EDGE_MAX);
    let mut ends: Vec<(u32, f32)> = Vec::with_capacity(2 * hits.len());
    for (d, t, u, v, along) in hits {
        for (n, m) in [(u, d + t * along), (v, d + (1.0 - t) * along)] {
            match ends.iter_mut().find(|e| e.0 == n) {
                Some(e) => e.1 = e.1.min(m),
                None => ends.push((n, m)),
            }
        }
    }
    Some((ends, perp))
}

/// Høyst så mange kanter i [`edge_ends`] (nærmeste kant og andre innen [`SNAP_SLACK_M`] fra punktet, f.eks.
/// gata og et fortau som er kartlagt for seg).
pub const EDGE_MAX: usize = 4;

/// Endenodene til nærmeste kanter ([`edge_ends`]) pluss nodene innen [`SNAP_SLACK_M`] lenger unna enn
/// grafen ([`snap_nodes_near`]), hver node én gang med korteste avstand; og avstanden fra punktet til
/// grafen (nærmeste node eller kant).
fn snap_ends(svc: &crate::routing::RoutingService, g: &CsrGraph, dist: &[f32], lat: f32, lon: f32) -> (Vec<(u32, f32)>, f32) {
    let edge = edge_ends(svc, g, dist, lat, lon);
    let mut out = snap_nodes_near(svc, lat, lon, edge.as_ref().map_or(f32::INFINITY, |e| e.1));
    let mut snap_m = out.first().map_or(f32::INFINITY, |c| c.1);
    if let Some((ends, perp)) = edge {
        snap_m = snap_m.min(perp);
        for (n, m) in ends {
            match out.iter_mut().find(|c| c.0 == n) {
                Some(c) => c.1 = c.1.min(m),
                None => out.push((n, m)),
            }
        }
    }
    (out, snap_m)
}

/// Vekt per meter på den billigste kanten ut fra noden (for luftlinjen fram til den), ellers `fallback`.
fn weight_per_m(g: &CsrGraph, dist: &[f32], node: u32, fallback: f32) -> f32 {
    let head = g.head.as_slice();
    (head[node as usize] as usize..head[node as usize + 1] as usize)
        .filter_map(|k| {
            let d = dist.get(k).copied().unwrap_or(0.0);
            (d > 0.01).then(|| g.edge_w[k] / d)
        })
        .reduce(f32::min)
        .unwrap_or(fallback)
}

/// Kortest avstand fra punktet `(lat, lon)` til hvert punkt i `points`: `(meter, vekt_s, snap_m)` eller
/// `None` når det ikke nås innen `max_m` meter langs grafen. Start og mål snappes med [`snap_nodes`] og
/// endenodene til nærmeste kant ([`edge_ends`]); meterne er stykket fram til startnoden (luftlinje, eller
/// inn på kanten og langs den) + veien + stykket fra målnoden, og veien velges på samlet vekt (stykket
/// utenfor grafen regnes med vekten per meter på nodens billigste kant). `snap_m` er målets avstand til
/// grafen (nærmeste node eller kant), så kalleren kan avvise punkter langt fra grafen.
pub fn distances_from(
    svc: &crate::routing::RoutingService,
    g: &CsrGraph,
    dist: &[f32],
    lat: f32,
    lon: f32,
    points: &[(f32, f32)],
    max_m: f32,
) -> Vec<Option<(f32, f32, f32)>> {
    let fallback = 3.6 / 5.0; // 5 km/t
    let seeds: Vec<(u32, f32, f32)> = snap_ends(svc, g, dist, lat, lon)
        .0
        .into_iter()
        .map(|(n, m)| (n, m, m * weight_per_m(g, dist, n, fallback)))
        .collect();
    let ends: Vec<(Vec<(u32, f32)>, f32)> = points.iter().map(|&(la, lo)| snap_ends(svc, g, dist, la, lo)).collect();
    let flat: Vec<u32> = ends.iter().flat_map(|(c, _)| c.iter().map(|&(n, _)| n)).collect();
    let reached = search(g, dist, &seeds, &flat, max_m);
    let mut i = 0;
    ends.iter()
        .map(|(cands, snap_m)| {
            let mut best: Option<(f32, f32)> = None;
            for &(n, gap) in cands {
                if let Some((m, w)) = reached[i] {
                    let (tm, tw) = (m + gap, w + gap * weight_per_m(g, dist, n, fallback));
                    if tm <= max_m && best.map_or(true, |(_, bw)| tw < bw) {
                        best = Some((tm, tw));
                    }
                }
                i += 1;
            }
            best.map(|(m, w)| (m, w, *snap_m))
        })
        .collect()
}

/// Dijkstra fra flere startnoder `(node, meter, vekt)` til målnodene; `(meter, vekt)` per mål.
fn search(g: &CsrGraph, dist: &[f32], seeds: &[(u32, f32, f32)], targets: &[u32], max_m: f32) -> Vec<Option<(f32, f32)>> {
    let mut out: Vec<Option<(f32, f32)>> = vec![None; targets.len()];
    let mut want: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &t) in targets.iter().enumerate() {
        if (t as usize) < g.n {
            want.entry(t).or_default().push(i);
        }
    }
    let mut left = want.len();
    let head = g.head.as_slice();
    let edge_to = g.edge_to.as_slice();
    let edge_w = g.edge_w.as_slice();
    // node -> (vekt, meter, ferdig)
    let mut seen: HashMap<u32, (f32, f32, bool)> = HashMap::new();
    let mut heap = BinaryHeap::new();
    for &(s, m, w) in seeds {
        if (s as usize) < g.n && m <= max_m && seen.get(&s).map_or(true, |&(bw, _, _)| w < bw) {
            seen.insert(s, (w, m, false));
            heap.push(Reverse((OrderedFloat(w), s)));
        }
    }
    while let Some(Reverse((OrderedFloat(w), u))) = heap.pop() {
        let (best_w, m, done) = seen[&u];
        if done || w > best_w {
            continue;
        }
        seen.insert(u, (best_w, m, true));
        if let Some(slots) = want.get(&u) {
            for &i in slots {
                out[i] = Some((m, w));
            }
            left -= 1;
            if left == 0 {
                break;
            }
        }
        for k in head[u as usize] as usize..head[u as usize + 1] as usize {
            let v = edge_to[k];
            let (nw, nm) = (w + edge_w[k], m + dist.get(k).copied().unwrap_or(0.0));
            if nm > max_m {
                continue;
            }
            match seen.get(&v) {
                Some(&(vw, _, d)) if d || vw <= nw => {}
                _ => {
                    seen.insert(v, (nw, nm, false));
                    heap.push(Reverse((OrderedFloat(nw), v)));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Buffer;

    /// 0 -1- 1 -1- 2, og en tung snarvei 0 -> 2 (vekt 5, men bare 1 m).
    fn graph() -> (CsrGraph, Vec<f32>) {
        let adj: Vec<Vec<(u32, f32, f32)>> =
            vec![vec![(1, 1.0, 10.0), (2, 5.0, 1.0)], vec![(0, 1.0, 10.0), (2, 1.0, 10.0)], vec![(1, 1.0, 10.0), (0, 5.0, 1.0)], vec![]];
        let (mut head, mut to, mut w, mut d) = (vec![0u32], vec![], vec![], vec![]);
        for list in &adj {
            for &(v, ww, dd) in list {
                to.push(v);
                w.push(ww);
                d.push(dd);
            }
            head.push(to.len() as u32);
        }
        (CsrGraph { n: 4, head: Buffer::from(head), edge_to: Buffer::from(to), edge_w: Buffer::from(w) }, d)
    }

    #[test]
    fn lightest_path_metres_and_bounds() {
        let (g, d) = graph();
        // Til 2 velges den lette veien via 1 (vekt 2, 20 m), ikke snarveien (vekt 5, 1 m).
        assert_eq!(one_to_many(&g, &d, 0, &[2, 1, 0, 3, 2], 100.0), vec![Some((20.0, 2.0)), Some((10.0, 1.0)), Some((0.0, 0.0)), None, Some((20.0, 2.0))]);
        // Med 15 m grense beskjæres veien via 1, og snarveien er det som nås.
        assert_eq!(one_to_many(&g, &d, 0, &[2, 1], 15.0), vec![Some((1.0, 5.0)), Some((10.0, 1.0))]);
        assert_eq!(one_to_many(&g, &d, 0, &[1], 5.0), vec![None]);
        assert_eq!(one_to_many(&g, &d, 9, &[1], 100.0), vec![None]);
        assert_eq!(one_to_many(&g, &d, 0, &[], 100.0), Vec::<Option<(f32, f32)>>::new());
    }
}

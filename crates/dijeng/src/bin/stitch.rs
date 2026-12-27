//! Join two maps where they meet, one region each under a shared top, and
//! measure what a matrix inside the first gains and reads.
//!
//!   stitch <map> <map> [places]

use dijeng::{bidir, cache_ch, cache_pp, ch, graph::CsrGraph, junctions::Junctions, mmm, streets::Streets};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const TOWNS: [(&str, f32, f32); 5] = [
    ("Oslo", 59.9110, 10.7500),
    ("Trondheim", 63.4305, 10.3951),
    ("Narvik", 68.4385, 17.4273),
    ("Tromsø", 69.6492, 18.9553),
    ("Kirkenes", 69.7271, 30.0450),
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let places: usize = args.get(2).map_or(2000, |v| v.parse().unwrap());
    let t = Instant::now();
    let maps: Vec<_> = args[..2]
        .iter()
        .map(|m| {
            let pp = cache_pp::load_mmap(format!("{m}.pp")).unwrap();
            let st = Streets::load_mmap(format!("{m}.streets").as_ref(), pp.graph.n).unwrap();
            (pp, st)
        })
        .collect();
    // Road nodes in both maps are one; copies made for banned turns stay apart.
    let (a, b) = (&maps[0], &maps[1]);
    let first = a.0.graph.n;
    let plain = |s: &Streets, v: usize| s.base[v] as usize == v;
    let second: HashMap<i64, u32> = (0..b.0.graph.n).filter(|&v| plain(&b.1, v)).map(|v| (b.1.osm_id[v], v as u32)).collect();
    let mut to_first = HashMap::new();
    for v in (0..first).filter(|&v| plain(&a.1, v)) {
        if let Some(&w) = second.get(&a.1.osm_id[v]) {
            to_first.insert(w, v as u32);
        }
    }
    drop(second);
    let global = |v: u32| to_first.get(&v).copied().unwrap_or(first as u32 + v);
    let n = first + b.0.graph.n;
    let mut rows: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); n];
    for (which, (pp, _)) in maps.iter().enumerate() {
        let g = &pp.graph;
        for u in 0..g.n as u32 {
            for k in g.head[u as usize] as usize..g.head[u as usize + 1] as usize {
                let (from, to) = if which == 0 { (u, g.edge_to[k]) } else { (global(u), global(g.edge_to[k])) };
                let row = &mut rows[from as usize];
                let road = (to, g.edge_w[k], pp.edge_dist[k]);
                match row.iter_mut().find(|e| e.0 == to) {
                    Some(e) if road.1 < e.1 => *e = road,
                    Some(_) => {}
                    None => row.push(road),
                }
            }
        }
    }
    let (mut head, mut to, mut w, mut d) = (vec![0u32], vec![], vec![], vec![]);
    for r in &rows {
        for e in r {
            to.push(e.0);
            w.push(e.1);
            d.push(e.2);
        }
        head.push(to.len() as u32);
    }
    drop(rows);
    let both = CsrGraph { n, head: head.into(), edge_to: to.into(), edge_w: w.into() };
    let (rev, _) = bidir::transpose_with_dist(&both, &d);
    println!("joined at {} shared nodes, {:.1} s", to_first.len(), t.elapsed().as_secs_f64());
    let j = Junctions::new(&both, &rev, &d);
    let region: Vec<u32> = j.kept.iter().map(|&v| (v as usize >= first) as u32).collect();
    println!("junctions: {} + {}", region.iter().filter(|&&r| r == 0).count(), region.iter().filter(|&&r| r == 1).count());
    let t = Instant::now();
    let (h, top) = ch::build_in_regions(&j.graph, &j.dist, &region);
    println!("hierarchy in {:.1} s, top {top} nodes ({:.2} %)", t.elapsed().as_secs_f64(), 100.0 * top as f64 / j.kept.len() as f64);
    let whole = ch::build_with_dist(&j.graph, &j.dist);
    let alone = cache_ch::load_mmap(format!("{}.ch", args[0])).unwrap();

    let table = |h: &ch::ContractionHierarchy, from: &[u32], to: &[u32]| {
        let t = Instant::now();
        let (s, e) = (mmm::Ends::nodes(from), mmm::Ends::nodes(to));
        let (mut secs, mut metres) = (vec![0f32; from.len() * to.len()], vec![0f32; from.len() * to.len()]);
        mmm::Plan::new(h, &s, &e).fill(0, &mut secs, &mut metres);
        (secs, metres, t.elapsed().as_secs_f64())
    };
    // Stops in the first map only, on junctions that the joined graph kept.
    let own: Vec<u32> = j.kept.iter().copied().filter(|&v| (v as usize) < first && plain(&a.1, v as usize)).collect();
    let mut x = 88172645463325252u64;
    let mut draw = |from: &[u32], count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                from[(x % from.len() as u64) as usize]
            })
            .collect()
    };
    let picks = draw(&own, places);
    let in_alone = |v: &[u32]| v.iter().map(|&v| alone.perm[v as usize]).collect::<Vec<_>>();
    let in_joined = |h: &ch::ContractionHierarchy, v: &[u32]| v.iter().map(|&v| h.perm[j.id[v as usize] as usize]).collect::<Vec<_>>();
    let mut best = [f64::INFINITY; 2];
    let (mut one, mut two) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        let r = table(&alone, &in_alone(&picks), &in_alone(&picks));
        best[0] = best[0].min(r.2);
        one = r.0;
        let ids = in_joined(&h, &picks);
        let r = table(&h, &ids, &ids);
        best[1] = best[1].min(r.2);
        two = r.0;
    }
    let ids = in_joined(&whole, &picks);
    let three = table(&whole, &ids, &ids).0;
    let worst = two.iter().zip(&three).map(|(p, q)| if p.is_finite() == q.is_finite() { if p.is_finite() { (p - q).abs() } else { 0.0 } } else { f32::INFINITY }).fold(0.0, f32::max);
    println!("against the joined map in one piece: largest difference {worst} s");
    let (mut reach, mut faster, mut slower, mut opened, mut lost, mut most) = (0, 0, 0, 0, 0, 0f32);
    for (p, q) in one.iter().zip(&two) {
        match (p.is_finite(), q.is_finite()) {
            (true, true) => {
                reach += 1;
                faster += (p - q > 60.0) as usize;
                slower += (q - p > 1.0) as usize;
                most = most.max(p - q);
            }
            (false, true) => opened += 1,
            (true, false) => lost += 1,
            _ => {}
        }
    }
    let slow: Vec<usize> = (0..one.len()).filter(|&i| two[i] - one[i] > 1.0 && two[i].is_finite()).collect();
    if !slow.is_empty() {
        let count = |f: &dyn Fn(usize) -> usize| {
            let mut c = HashMap::new();
            slow.iter().for_each(|&i| *c.entry(f(i)).or_insert(0) += 1);
            let mut c: Vec<_> = c.into_iter().collect();
            c.sort_by_key(|e| std::cmp::Reverse(e.1));
            c.truncate(4);
            c
        };
        for (what, top) in [("from", count(&|i| i / places)), ("to", count(&|i| i % places))] {
            for (p, times) in top {
                let v = picks[p] as usize;
                println!("  slower {what} {:?} osm {} x{times}", a.0.coords[v], a.1.osm_id[v]);
            }
        }
        let most = slow.iter().map(|&i| two[i] - one[i]).fold(0.0, f32::max);
        println!("  slower by at most {most} s");
    }
    println!("{places}x{places} in the first map: alone {:.3} s, joined {:.3} s", best[0], best[1]);
    println!("  of {reach} cells {faster} are over a minute faster through the second map (at most {:.0} min), {slower} slower, {opened} only reachable that way, {lost} lost", most / 60.0);

    let mut of = vec![0u32; j.kept.len()];
    for (i, &r) in region.iter().enumerate() {
        of[h.perm[i] as usize] = r;
    }
    let mut stack = in_joined(&h, &picks);
    let mut seen: HashSet<u32> = stack.iter().copied().collect();
    while let Some(v) = stack.pop() {
        for (g, up) in [(&h.graph_fwd, &h.up_count_fwd), (&h.graph_bwd, &h.up_count_bwd)] {
            let s = g.head[v as usize] as usize;
            for &x in &g.edge_to[s..s + up[v as usize] as usize] {
                if seen.insert(x) {
                    stack.push(x);
                }
            }
        }
    }
    println!(
        "  reads {} nodes: {} in the top, {} inside the second map",
        seen.len(),
        seen.iter().filter(|&&v| (v as usize) < top).count(),
        seen.iter().filter(|&&v| v as usize >= top && of[v as usize] == 1).count()
    );

    // Between towns: the nearest junction that most others can be reached from.
    let probe = in_alone(&picks[..200]);
    let towns: Vec<u32> = TOWNS
        .iter()
        .map(|&(_, lat, lon)| {
            let mut near = own.clone();
            let off = |v: u32| {
                let (la, lo) = a.0.coords[v as usize];
                (la - lat).powi(2) + ((lo - lon) * lat.to_radians().cos()).powi(2)
            };
            near.select_nth_unstable_by(30, |&p, &q| off(p).total_cmp(&off(q)));
            near.truncate(30);
            near.sort_unstable_by(|&p, &q| off(p).total_cmp(&off(q)));
            let c = in_alone(&near);
            let (go, come) = (table(&alone, &c, &probe).0, table(&alone, &probe, &c).0);
            let good = |i: usize| (0..200).filter(|&k| go[i * 200 + k].is_finite() && come[k * 30 + i].is_finite()).count();
            let most = (0..30).map(good).max().unwrap();
            near[(0..30).find(|&i| good(i) == most).unwrap()]
        })
        .collect();
    let (p, q) = (table(&alone, &in_alone(&towns), &in_alone(&towns)), table(&h, &in_joined(&h, &towns), &in_joined(&h, &towns)));
    for i in 0..TOWNS.len() {
        for k in i + 1..TOWNS.len() {
            let c = i * TOWNS.len() + k;
            println!("  {:9} -> {:9}  first map only {:5.1} h {:5.0} km   joined {:5.1} h {:5.0} km", TOWNS[i].0, TOWNS[k].0, p.0[c] / 3600.0, p.1[c] / 1000.0, q.0[c] / 3600.0, q.1[c] / 1000.0);
        }
    }
    let alone2 = cache_ch::load_mmap(format!("{}.ch", args[1])).unwrap();
    let there: Vec<(&str, u32)> = [("Kiruna", 67.8558f32, 20.2253f32), ("Östersund", 63.1792, 14.6357), ("Stockholm", 59.3293, 18.0686), ("Riksgränsen", 68.4260, 18.1290)]
        .iter()
        .map(|&(name, lat, lon)| {
            let off = |v: usize| {
                let (la, lo) = b.0.coords[v];
                (la - lat).powi(2) + ((lo - lon) * lat.to_radians().cos()).powi(2)
            };
            let main = |v: usize| plain(&b.1, v) && j.id[global(v as u32) as usize] != u32::MAX && b.1.at(v as u32).any(|(s, _, _)| b.1.way_class[b.1.way[s as usize] as usize] <= 4);
            (name, (0..b.0.graph.n).filter(|&v| main(v)).min_by(|&p, &q| off(p).total_cmp(&off(q))).unwrap() as u32)
        })
        .collect();
    let ids: Vec<u32> = there.iter().map(|t| h.perm[j.id[global(t.1) as usize] as usize]).collect();
    let own2: Vec<u32> = there.iter().map(|t| alone2.perm[t.1 as usize]).collect();
    let inner = (table(&alone2, &own2, &own2), table(&h, &ids, &ids));
    for i in 0..there.len() {
        for k in i + 1..there.len() {
            let c = i * there.len() + k;
            println!("  {:11} -> {:11}  second map only {:5.1} h {:5.0} km   joined {:5.1} h {:5.0} km", there[i].0, there[k].0, inner.0.0[c] / 3600.0, inner.0.1[c] / 1000.0, inner.1.0[c] / 3600.0, inner.1.1[c] / 1000.0);
        }
    }
    let t1 = in_joined(&h, &towns);
    let (go, come) = (table(&h, &t1, &ids), table(&h, &ids, &t1));
    for i in 0..TOWNS.len() {
        for k in 0..there.len() {
            println!("  {:9} -> {:11} {:5.1} h {:5.0} km   back {:5.1} h", TOWNS[i].0, there[k].0, go.0[i * there.len() + k] / 3600.0, go.1[i * there.len() + k] / 1000.0, come.0[k * TOWNS.len() + i] / 3600.0);
        }
    }
}

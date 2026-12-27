//! Measure a hierarchy of junctions only against the one with every shape
//! point of the roads in it: size, build time, N×N speed, and the answers.
//!
//!   junctions <map> [places]      (reads <map>.pp and <map>.ch)

use dijeng::{cache_ch, cache_pp, ch, graph::CsrGraph, mmm};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let map = args.next().expect("map");
    let places: usize = args.next().map_or(3000, |v| v.parse().unwrap());
    let pp = cache_pp::load_mmap(format!("{map}.pp")).unwrap();
    let (g, rev) = (&pp.graph, &pp.reverse);
    let n = g.n;
    let out = |v: u32| g.head[v as usize] as usize..g.head[v as usize + 1] as usize;
    let into = |v: u32| rev.head[v as usize] as usize..rev.head[v as usize + 1] as usize;

    // A shape point only passes traffic on: from one neighbour to one other,
    // in one direction or both. Zero-length edges belong to turn copies.
    let t = Instant::now();
    let mut keep = vec![true; n];
    for v in 0..n as u32 {
        let (o, i) = (out(v), into(v));
        if o.len() != i.len() || !(1..=2).contains(&o.len()) || o.clone().any(|k| pp.edge_dist[k] == 0.0) {
            continue;
        }
        let mut a = g.edge_to[o].to_vec();
        let mut b = rev.edge_to[i].to_vec();
        a.sort_unstable();
        b.sort_unstable();
        let through = if a.len() == 1 { a[0] != b[0] } else { a == b && a[0] != a[1] };
        keep[v as usize] = !(through && a.iter().chain(&b).all(|&x| x != v));
    }
    let mut id = vec![u32::MAX; n];
    let mut kept = Vec::new();
    for v in 0..n {
        if keep[v] {
            id[v] = kept.len() as u32;
            kept.push(v as u32);
        }
    }
    let (mut head, mut to, mut w, mut d) = (vec![0u32], vec![], vec![], vec![]);
    for &u in &kept {
        for k in out(u) {
            let (mut prev, mut at) = (u, g.edge_to[k]);
            let (mut secs, mut metres) = (g.edge_w[k] as f64, pp.edge_dist[k] as f64);
            while !keep[at as usize] {
                let next = out(at).find(|&k| g.edge_to[k] != prev).unwrap();
                secs += g.edge_w[next] as f64;
                metres += pp.edge_dist[next] as f64;
                (prev, at) = (at, g.edge_to[next]);
            }
            if at != u {
                to.push(id[at as usize]);
                w.push(secs as f32);
                d.push(metres as f32);
            }
        }
        head.push(to.len() as u32);
    }
    let m = to.len();
    println!("nodes {n} -> {} ({:.1} %), edges {} -> {m}, {:.1} s", kept.len(), 100.0 * kept.len() as f64 / n as f64, g.m(), t.elapsed().as_secs_f64());
    let small = CsrGraph { n: kept.len(), head: head.into(), edge_to: to.into(), edge_w: w.into() };
    let t = Instant::now();
    let new = ch::build_with_dist(&small, &d);
    println!("contracted in {:.1} s", t.elapsed().as_secs_f64());
    let path = format!("{map}.junctions.ch");
    cache_ch::save(&path, &new).unwrap();
    let size = |p: &str| std::fs::metadata(p).unwrap().len() as f64 / 1e6;
    println!("hierarchy {:.0} MB -> {:.0} MB", size(&format!("{map}.ch")), size(&path));
    let old = cache_ch::load_mmap(format!("{map}.ch")).unwrap();
    let new = cache_ch::load_mmap(&path).unwrap();

    let mut x = 88172645463325252u64;
    let picks: Vec<u32> = (0..places)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            kept[(x % kept.len() as u64) as usize]
        })
        .collect();
    let run = |h: &ch::ContractionHierarchy, nodes: Vec<u32>| {
        let ends = mmm::Ends::nodes(&nodes);
        let t = Instant::now();
        let plan = mmm::Plan::new(h, &ends, &ends);
        let ready = t.elapsed().as_secs_f64();
        let (mut a, mut b) = (vec![0f32; places * places], vec![0f32; places * places]);
        plan.fill(0, &mut a, &mut b);
        (a, b, ready, t.elapsed().as_secs_f64(), plan.memory())
    };
    let ids_old: Vec<u32> = picks.iter().map(|&v| old.perm[v as usize]).collect();
    let ids_new: Vec<u32> = picks.iter().map(|&v| new.perm[id[v as usize] as usize]).collect();
    let mut best = [f64::INFINITY; 2];
    let mut keep_ab = None;
    for _ in 0..5 {
        let a = run(&old, ids_old.clone());
        let b = run(&new, ids_new.clone());
        best = [best[0].min(a.3), best[1].min(b.3)];
        keep_ab = Some((a, b));
    }
    let (a, b) = keep_ab.unwrap();
    println!("{places}x{places}: old {:.3} s, junctions {:.3} s (best of 5, taking turns)", best[0], best[1]);
    println!("plan memory (shared, per thread): old {:?}, junctions {:?}", a.4, b.4);
    let (mut worst, mut reach, mut differ) = (0f32, 0usize, 0usize);
    for (p, q) in a.0.iter().zip(&b.0) {
        reach += p.is_finite() as usize;
        if p.is_finite() != q.is_finite() {
            differ += 1;
        } else if p.is_finite() {
            worst = worst.max((p - q).abs());
        }
    }
    println!("cells {}, reachable {reach}, reachable in only one {differ}, largest difference {worst} s", a.0.len());

    // Is the difference more than rounding? Add up the roads themselves, in
    // f64, along both routes for the cells that differ most.
    let mut cells: Vec<usize> = (0..a.0.len()).filter(|&i| a.0[i].is_finite() && b.0[i].is_finite()).collect();
    cells.sort_unstable_by(|&i, &j| (a.0[j] - b.0[j]).abs().total_cmp(&(a.0[i] - b.0[i]).abs()));
    let along = |h: &ch::ContractionHierarchy, g: &CsrGraph, s: u32, t: u32| {
        let mut back = vec![0u32; g.n];
        for (v, &i) in h.perm.iter().enumerate() {
            back[i as usize] = v as u32;
        }
        let path = ch::query_with_path(h, s, t).unwrap().1;
        path.windows(2)
            .map(|p| {
                let (u, v) = (back[p[0] as usize] as usize, back[p[1] as usize]);
                (g.head[u] as usize..g.head[u + 1] as usize).filter(|&k| g.edge_to[k] == v).map(|k| g.edge_w[k] as f64).fold(f64::INFINITY, f64::min)
            })
            .sum::<f64>()
    };
    let (mut off, mut longest) = (0f64, 0f32);
    for &i in cells.iter().take(40) {
        let (s, t) = (i / places, i % places);
        off = off.max((along(&old, g, ids_old[s], ids_old[t]) - along(&new, &small, ids_new[s], ids_new[t])).abs());
        longest = longest.max(a.0[i]);
    }
    println!("the 40 worst cells (up to {longest} s): routes differ by at most {off:.6} s when added up exactly");

    // The same in regions with a shared top: bands with as many junctions each.
    const REGIONS: usize = 6;
    let mut lats: Vec<f32> = kept.iter().map(|&v| pp.coords[v as usize].0).collect();
    lats.sort_unstable_by(f32::total_cmp);
    let cuts: Vec<f32> = (1..REGIONS).map(|i| lats[lats.len() * i / REGIONS]).collect();
    let region: Vec<u32> = kept.iter().map(|&v| cuts.partition_point(|&c| c <= pp.coords[v as usize].0) as u32).collect();
    let t = Instant::now();
    let (parts, top) = ch::build_in_regions(&small, &d, &region);
    let ups = |v: usize| parts.up_count_fwd[v] as usize + parts.up_count_bwd[v] as usize;
    let top_edges: usize = (0..top).map(ups).sum();
    let all_edges: usize = (0..parts.graph_fwd.n).map(ups).sum();
    println!("in {REGIONS} regions: {:.1} s, top {top} nodes ({:.2} %), {top_edges} of {all_edges} upward edges", t.elapsed().as_secs_f64(), 100.0 * top as f64 / kept.len() as f64);
    let ids: Vec<u32> = picks.iter().map(|&v| parts.perm[id[v as usize] as usize]).collect();
    let mut secs = [f64::INFINITY; 2];
    let mut last = None;
    for _ in 0..5 {
        secs[0] = secs[0].min(run(&new, ids_new.clone()).3);
        let c = run(&parts, ids.clone());
        secs[1] = secs[1].min(c.3);
        last = Some(c);
    }
    let c = last.unwrap();
    let (mut worst, mut differ) = (0f32, 0usize);
    for (p, q) in b.0.iter().zip(&c.0) {
        differ += (p.is_finite() != q.is_finite()) as usize;
        if p.is_finite() && q.is_finite() {
            worst = worst.max((p - q).abs());
        }
    }
    println!("{places}x{places}: whole {:.3} s, regions {:.3} s; reachable in only one {differ}, largest difference {worst} s", secs[0], secs[1]);
    // What a matrix inside each region reads.
    let mut of = vec![0u32; kept.len()];
    for (i, &r) in region.iter().enumerate() {
        of[parts.perm[i] as usize] = r;
    }
    for r in 0..REGIONS as u32 {
        let mut seen = std::collections::HashSet::new();
        let mut stack: Vec<u32> = ids.iter().copied().filter(|&v| of[v as usize] == r).collect();
        seen.extend(stack.iter().copied());
        while let Some(v) = stack.pop() {
            for (g, up) in [(&parts.graph_fwd, &parts.up_count_fwd), (&parts.graph_bwd, &parts.up_count_bwd)] {
                let s = g.head[v as usize] as usize;
                for &x in &g.edge_to[s..s + up[v as usize] as usize] {
                    if seen.insert(x) {
                        stack.push(x);
                    }
                }
            }
        }
        let in_top = seen.iter().filter(|&&v| (v as usize) < top).count();
        let other = seen.iter().filter(|&&v| v as usize >= top && of[v as usize] != r).count();
        println!("  region {r}: reads {} nodes, {in_top} in the top, {other} in other regions", seen.len());
    }
}

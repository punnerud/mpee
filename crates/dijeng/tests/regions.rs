//! A hierarchy built region by region gives the same answers as a whole one,
//! and searches from a region stay in that region and the shared top.

use dijeng::{ch, graph::CsrGraph, mmm};

/// A grid of `side`² junctions with roads of uneven speed; some one-way.
fn town(side: usize) -> CsrGraph {
    let mut x = 88172645463325252u64;
    let mut draw = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut roads = vec![Vec::new(); side * side];
    for v in 0..side * side {
        for (there, to) in [(v % side + 1 < side, v + 1), (v + side < side * side, v + side)] {
            if there {
                let secs = (1 + draw() % 100) as f32;
                roads[v].push((to as u32, secs));
                if draw() % 8 != 0 {
                    roads[to].push((v as u32, secs));
                }
            }
        }
    }
    let (mut head, mut to, mut w) = (vec![0u32], vec![], vec![]);
    for r in &roads {
        to.extend(r.iter().map(|e| e.0));
        w.extend(r.iter().map(|e| e.1));
        head.push(to.len() as u32);
    }
    CsrGraph { n: side * side, head: head.into(), edge_to: to.into(), edge_w: w.into() }
}

#[test]
fn regions_share_a_top_and_change_no_answer() {
    const SIDE: usize = 40;
    let g = town(SIDE);
    let region: Vec<u32> = (0..g.n).map(|v| (v % SIDE * 4 / SIDE) as u32).collect();
    let whole = ch::build(&g);
    let (parts, top) = ch::build_in_regions(&g, &[], &region);
    // A dense grid leaves much for the top; road maps leave a few percent.
    assert!(top > 0 && top < g.n, "top of {top}");

    let mut of = vec![0; g.n];
    for v in 0..g.n {
        of[parts.perm[v] as usize] = region[v];
    }
    for (g, up) in [(&parts.graph_fwd, &parts.up_count_fwd), (&parts.graph_bwd, &parts.up_count_bwd)] {
        for v in top..g.n {
            let s = g.head[v] as usize;
            for &x in &g.edge_to[s..s + up[v] as usize] {
                assert!((x as usize) < top || of[x as usize] == of[v], "{v} leads into another region");
            }
        }
    }

    let table = |h: &ch::ContractionHierarchy| {
        let ends = mmm::Ends::nodes(&(0..g.n).step_by(7).map(|v| h.perm[v]).collect::<Vec<_>>());
        let n = ends.len();
        let (mut secs, mut metres) = (vec![0f32; n * n], vec![0f32; n * n]);
        mmm::Plan::new(h, &ends, &ends).fill(0, &mut secs, &mut metres);
        secs
    };
    // Whole seconds, so sums are exact.
    assert_eq!(table(&whole), table(&parts));

    // One region gets other speeds: the rest is taken from before.
    let kept = std::env::temp_dir().join(format!("mpee-kept-{}", std::process::id()));
    let _ = std::fs::remove_file(&kept);
    let (first, _) = ch::build_in_regions_kept(&g, &[], &region, Some(&kept));
    assert_eq!(table(&whole), table(&first));
    let mut slow = town(SIDE);
    let mut w = slow.edge_w.to_vec();
    for u in (0..g.n).filter(|&u| region[u] == 2) {
        w[slow.head[u] as usize..slow.head[u + 1] as usize].iter_mut().for_each(|w| *w *= 3.0);
    }
    slow.edge_w = w.into();
    for _ in 0..2 {
        let (new, _) = ch::build_in_regions_kept(&slow, &[], &region, Some(&kept));
        assert_eq!(table(&ch::build(&slow)), table(&new));
    }
    assert_ne!(table(&whole), table(&ch::build(&slow)));
    // A file cut short is no use, and no harm.
    let half = std::fs::read(&kept).unwrap();
    std::fs::write(&kept, &half[..half.len() / 2]).unwrap();
    let (new, _) = ch::build_in_regions_kept(&g, &[], &region, Some(&kept));
    assert_eq!(table(&whole), table(&new));
    std::fs::remove_file(&kept).unwrap();
}

#[test]
fn areas_of_regions_change_no_answer() {
    const SIDE: usize = 60;
    let mut g = town(SIDE);
    let region: Vec<u32> = (0..g.n).map(|v| (v / SIDE * 5 / SIDE * 4 + v % SIDE * 4 / SIDE) as u32).collect();
    let table = |h: &ch::ContractionHierarchy| {
        let ends = mmm::Ends::nodes(&(0..h.perm.len()).step_by(11).map(|v| h.perm[v]).collect::<Vec<_>>());
        let n = ends.len();
        let (mut secs, mut metres) = (vec![0f32; n * n], vec![0f32; n * n]);
        mmm::Plan::new(h, &ends, &ends).fill(0, &mut secs, &mut metres);
        secs
    };
    let kept = std::env::temp_dir().join(format!("mpee-areas-{}", std::process::id()));
    // One left by another version is replaced.
    std::fs::write(&kept, [7u8; 100]).unwrap();
    for round in 0..3 {
        let (parts, top) = ch::build_in_regions_kept(&g, &[], &region, Some(&kept));
        assert!(top > 0 && top < g.n / 4, "top of {top}");
        assert_eq!(table(&ch::build(&g)), table(&parts), "round {round}");
        assert!(std::fs::metadata(&kept).unwrap().len() > 1000);
        let mut w = g.edge_w.to_vec();
        for u in (0..g.n).filter(|&u| region[u] == 9) {
            w[g.head[u] as usize..g.head[u + 1] as usize].iter_mut().for_each(|w| *w *= 2.0);
        }
        g.edge_w = w.into();
    }
    std::fs::remove_file(&kept).unwrap();
}

use super::*;
use crate::stent::*;
use crate::stent_struts::{StentTexture, StrutPattern};
use crate::{mesh_boolean, BooleanOp, EndContinuity};

/// A vessel along `axis(s)` for s in 0..`len` with radius `radius(s)`: the open tube and its
/// centerline.
fn vessel(axis: impl Fn(f64) -> DVec3, radius: impl Fn(f64) -> f64, len: f64, slices: usize) -> (Mesh, VesselPath) {
    let n = (len / 0.25).round() as usize;
    let points: Vec<DVec3> = (0..=n).map(|k| axis(len * k as f64 / n as f64)).collect();
    let radii: Vec<f64> = (0..=n).map(|k| radius(len * k as f64 / n as f64)).collect();
    (primitives::tube_along(&points, &radii, slices), VesselPath { points, radii })
}

/// Pairs of triangles cutting through each other (neighbours sharing a vertex aside).
fn crossings(m: &Mesh) -> usize {
    let bvh = mm_core::Bvh::build(m);
    let mut n = 0;
    for t in m.triangle_ids() {
        let (tv, tp) = (m.triangle(t), m.tri_positions(t));
        bvh.query_aabb(&mm_core::Aabb::from_points(tp), |o| {
            if o > t && !m.triangle(o).iter().any(|v| tv.contains(v)) && mm_core::intersect::triangles_intersect(tp, m.tri_positions(o)) {
                n += 1;
            }
        });
    }
    n
}

fn straight(z: f64) -> DVec3 {
    DVec3::new(0.0, 0.0, z)
}

/// A straight vessel of radius 2 along z (0..60), narrowed to 1 at z = 30.
fn stenosed() -> (Mesh, VesselPath) {
    vessel(straight, |z| 2.0 - (-((z - 30.0) / 3.0).powi(2)).exp(), 60.0, 48)
}

fn sections_at(path: &VesselPath, a: f64, b: f64) -> [StentSection; 2] {
    // Sections at arc lengths `a` and `b` of a path sampled every 0.25.
    let at = |s: f64| {
        let i = (s / 0.25).round() as usize;
        StentSection { center: path.points[i], normal: (path.points[i + 1] - path.points[i - 1]).normalize() }
    };
    [at(a), at(b)]
}

const ARC: f64 = 20.0;

fn arc(s: f64) -> DVec3 {
    DVec3::new(ARC * (s / ARC).cos(), ARC * (s / ARC).sin(), 0.0)
}

fn bare(diameter: f64, length: f64) -> StentParams {
    StentParams { diameter, length, straightness: 0.0, stiffness: 1.0, remesh: false, ..Default::default() }
}

#[test]
fn stent_is_centred_on_the_sections() {
    // A 30 mm stent over 20 mm of vessel reaches 5 mm past each section; a 14 mm one stops
    // 3 mm short of each.
    let (_, path) = stenosed();
    let pl = place_stent(&path, sections_at(&path, 20.0, 40.0), &bare(4.0, 30.0)).unwrap();
    assert!((pl.centerline_length - 20.0).abs() < 0.05 && (pl.path_length - 20.0).abs() < 0.05, "{} {}", pl.centerline_length, pl.path_length);
    let [a, b] = pl.overhang();
    assert!((a - 5.0).abs() < 0.05 && (b - 5.0).abs() < 0.05, "{a} {b}");
    assert!(pl.point(0.0).distance(straight(15.0)) < 0.05 && pl.point(30.0).distance(straight(45.0)) < 0.05);
    // Picked in either order.
    let [s0, s1] = sections_at(&path, 20.0, 40.0);
    let pl = place_stent(&path, [s1, s0], &bare(4.0, 14.0)).unwrap();
    let [a, b] = pl.overhang();
    assert!((a + 3.0).abs() < 0.05 && (b + 3.0).abs() < 0.05, "{a} {b}");
}

#[test]
fn bare_stent_opens_the_narrowing_and_nothing_else() {
    let (m0, path) = stenosed();
    let sections = sections_at(&path, 20.0, 40.0);
    let radius = |p: DVec3| p.truncate().length();
    // Stiffness 1: a round lumen of the stent's radius from 15 to 45 (the stent's tube joined
    // to the lumen); past the end blend (2) nothing changes, not even vertex ids.
    let mut m = m0.clone();
    let params = bare(4.0, 30.0);
    let pl = place_stent(&path, sections, &params).unwrap();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert_eq!(rep.pushed, None);
    assert_eq!(crossings(&m), 0);
    assert!((rep.narrowest[0] - 1.0).abs() < 0.05 && (rep.narrowest[1] - 2.0).abs() < 0.05, "{:?}", rep.narrowest);
    for q in m.vertex_ids().map(|v| m.vertex(v)).filter(|q| (15.5..44.5).contains(&q.z)) {
        assert!(radius(q) > 1.98 && radius(q) < 2.03, "radius {} at z = {}", radius(q), q.z);
    }
    for v in m0.vertex_ids().filter(|&v| !(12.5..47.5).contains(&m0.vertex(v).z)) {
        assert!(m.is_vertex(v) && m.vertex(v).distance(m0.vertex(v)) < 1e-12, "changed at z = {}", m0.vertex(v).z);
    }
    // Stiffness ½ opens the narrowing half way; stiffness 0 and following the vessel change
    // nothing.
    let mut m = m0.clone();
    let half = StentParams { stiffness: 0.5, ..params };
    let rep = apply_stent(&mut m, &pl, &half, None).unwrap();
    assert!((rep.narrowest[1] - 1.5).abs() < 0.03, "{:?}", rep.narrowest);
    let mut m = m0.clone();
    let none = StentParams { stiffness: 0.0, ..params };
    let rep = apply_stent(&mut m, &place_stent(&path, sections, &none).unwrap(), &none, None).unwrap();
    assert_eq!(rep.moved, 0);
    // Remeshed, the lumen stays open and the mesh even.
    let mut m = m0.clone();
    let remeshed = StentParams { remesh: true, ..params };
    apply_stent(&mut m, &pl, &remeshed, None).unwrap();
    assert_valid(&m);
    let narrowest = m.vertex_ids().map(|v| m.vertex(v)).filter(|p| (16.0..44.0).contains(&p.z)).map(radius).fold(f64::INFINITY, f64::min);
    assert!(narrowest > 1.95, "remeshed lumen {narrowest}");
    assert_eq!(boundary_loops(&m).len(), 2);
}

#[test]
fn a_wall_doubling_back_keeps_its_layers_apart() {
    // Radius 3, narrowed to 1 from z = 19 to 40 by a lip that leans back (an undercut, as where
    // a stenosis meets a wider sinus): from z = 20 the wall runs back to z = 19 as it narrows,
    // so in the slices between, the lip and the narrow tube both lie inside the stent.
    let corners: [(f64, f64); 6] = [(3.0, 0.0), (3.0, 20.0), (1.0, 19.0), (1.0, 40.0), (3.0, 40.0), (3.0, 60.0)];
    let mut profile = vec![corners[0]];
    for w in corners.windows(2) {
        let ((r0, z0), (r1, z1)) = (w[0], w[1]);
        let k = ((r1 - r0).hypot(z1 - z0) / 0.25).ceil() as usize;
        profile.extend((1..=k).map(|j| {
            let f = j as f64 / k as f64;
            (r0 + (r1 - r0) * f, z0 + (z1 - z0) * f)
        }));
    }
    let m0 = crate::part::revolve(&profile, 48, false);
    let points: Vec<DVec3> = (0..=240).map(|k| straight(0.25 * k as f64)).collect();
    let path = VesselPath { radii: points.iter().map(|p| if (19.0..40.0).contains(&p.z) { 1.0 } else { 3.0 }).collect(), points };
    let sections = sections_at(&path, 10.0, 50.0);
    let params = bare(5.0, 40.0);
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &place_stent(&path, sections, &params).unwrap(), &params, None).unwrap();
    assert_valid(&m);
    // Opened to the stent (no wall inside its radius), and the lip and the tube that both
    // landed on it do not lie on one another.
    assert!((rep.narrowest[1] - 2.5).abs() < 0.05, "{:?}", rep.narrowest);
    assert_eq!(crossings(&m), 0);
}

#[test]
fn the_stent_bends_no_tighter_than_its_diameter() {
    // The vessel's course jogs 2.5 to the side within 2 (an eccentric narrowing); a stent of
    // radius 2 following it (straightness 0) eases the jog.
    let jog = |z: f64| DVec3::new(2.5 * smoothstep((z - 29.0) / 2.0), 0.0, z);
    let (_, path) = vessel(jog, |_| 2.0, 60.0, 24);
    let params = bare(4.0, 30.0);
    let pl = place_stent(&path, sections_at(&path, 15.0, 45.0), &params).unwrap();
    let k = pl.s.len();
    let sharpest = (1..k - 1)
        .filter(|&i| (0.0..=30.0).contains(&pl.s[i]))
        .map(|i| {
            let (a, b, c) = (pl.axis[i - 1], pl.axis[i], pl.axis[i + 1]);
            2.0 * (b - a).cross(c - b).length() / (a.distance(b) * b.distance(c) * a.distance(c))
        })
        .fold(0.0, f64::max);
    assert!(sharpest * pl.radius < 0.55, "radius × curvature {:.2}", sharpest * pl.radius);
    // Still from one section's centre to the other's.
    assert!(pl.point(pl.sections[0]).distance(path.points[60]) < 0.05 && pl.point(pl.sections[1]).distance(path.points[180]) < 0.05);
}

#[test]
fn partial_stiffness_keeps_the_lumens_shape() {
    // A straight vessel of radius 3 narrowed at z = 30 to an ellipse of half-axes 1 (along x)
    // and 2.5 (along y). A 6 mm stent at 50 % opens each way half way to its radius: about 2
    // along x and 2.75 along y, still elliptical; at 100 % it is round.
    let bump = |z: f64| (-((z - 30.0) / 4.0).powi(2)).exp();
    let n = 64;
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for k in 0..=240 {
        let z = 0.25 * k as f64;
        let (rx, ry) = (3.0 - 2.0 * bump(z), 3.0 - 0.5 * bump(z));
        for j in 0..n {
            let a = std::f64::consts::TAU * j as f64 / n as f64;
            pos.push(DVec3::new(rx * a.cos(), ry * a.sin(), z));
        }
        if k > 0 {
            let (p, q) = (((k - 1) * n) as u32, (k * n) as u32);
            for j in 0..n as u32 {
                let jn = (j + 1) % n as u32;
                tris.push([p + j, p + jn, q + jn]);
                tris.push([p + j, q + jn, q + j]);
            }
        }
    }
    let (m0, _) = Mesh::from_triangles(&pos, &tris, None);
    let points: Vec<DVec3> = (0..=240).map(|k| straight(0.25 * k as f64)).collect();
    let path = VesselPath { radii: vec![3.0; points.len()], points };
    let half_widths = |m: &Mesh| {
        let mid: Vec<DVec3> = m.vertex_ids().map(|v| m.vertex(v)).filter(|p| (p.z - 30.0).abs() < 0.2).collect();
        let along = |f: fn(DVec3) -> (f64, f64)| mid.iter().filter(|&&p| f(p).1.abs() < 0.25).map(|&p| f(p).0.abs()).fold(0.0, f64::max);
        (along(|p| (p.x, p.y)), along(|p| (p.y, p.x)))
    };
    for (stiffness, want) in [(0.5, (2.0, 2.75)), (1.0, (3.0, 3.0))] {
        let params = StentParams { stiffness, ..bare(6.0, 30.0) };
        let mut m = m0.clone();
        apply_stent(&mut m, &place_stent(&path, sections_at(&path, 15.0, 45.0), &params).unwrap(), &params, None).unwrap();
        assert_valid(&m);
        assert_eq!(crossings(&m), 0, "stiffness {stiffness}");
        let (x, y) = half_widths(&m);
        assert!((x - want.0).abs() < 0.12 && (y - want.1).abs() < 0.12, "stiffness {stiffness}: half-widths {x:.2} × {y:.2}, want {:.2} × {:.2}", want.0, want.1);
    }
}

#[test]
fn a_torn_move_is_evened_out() {
    // A flat sheet 20 × 20 (edges 0.25) whose left half is moved 1 up and right half not: a
    // step. Evened out, no edge more than doubles, and the sheet away from it keeps its moves.
    let n = 81;
    let pos: Vec<DVec3> = (0..n * n).map(|i| DVec3::new((i % n) as f64 * 0.25, (i / n) as f64 * 0.25, 0.0)).collect();
    let mut tris = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = (j * n + i) as u32;
            tris.push([a, a + 1, a + n as u32 + 1]);
            tris.push([a, a + n as u32 + 1, a + n as u32]);
        }
    }
    let (m, _) = Mesh::from_triangles(&pos, &tris, None);
    let mut moves: Vec<(u32, DVec3)> = m.vertex_ids().map(|v| (v, m.vertex(v) + if m.vertex(v).x < 10.0 { DVec3::Z } else { DVec3::ZERO })).collect();
    crate::stent::relax(&m, &mut moves);
    let moved: std::collections::HashMap<u32, DVec3> = moves.iter().copied().collect();
    let worst = m.edge_ids().map(|e| {
        let [a, b] = m.edge_vertices(e);
        moved[&a].distance(moved[&b]) / m.vertex(a).distance(m.vertex(b)) - 1.0
    }).fold(0.0, f64::max);
    assert!(worst <= 1.0 + 1e-6, "an edge stretched by {:.0} %", 100.0 * worst);
    for (&v, p) in &moved {
        let x = m.vertex(v).x;
        if x < 6.0 {
            assert!((p.z - 1.0).abs() < 1e-9, "moved at x = {x}");
        } else if x > 14.0 {
            assert!(p.z.abs() < 1e-9, "moved at x = {x}");
        }
    }
}

#[test]
fn smoothest_path_between_sections_on_an_arc_is_the_arc() {
    // Sections square to an arc: the G1 / G2 path of least bending is the arc itself, G0 the
    // chord.
    let (_, path) = vessel(arc, |_| 1.0, 30.0, 24);
    let sections = sections_at(&path, 7.0, 23.0);
    for continuity in [EndContinuity::G1, EndContinuity::G2] {
        let params = StentParams { diameter: 2.0, length: 16.0, straightness: 1.0, continuity, ..bare(2.0, 16.0) };
        let pl = place_stent(&path, sections, &params).unwrap();
        let off = (0..pl.s.len()).filter(|&i| (0.0..=16.0).contains(&pl.s[i])).map(|i| (pl.axis[i].length() - ARC).abs()).fold(0.0, f64::max);
        assert!(off < 0.03, "{continuity:?}: {off}");
        assert!((pl.path_length - 16.0).abs() < 0.05, "{continuity:?}: {}", pl.path_length);
        let t = pl.tangent(pl.sections[0]);
        assert!(t.dot(sections[0].normal).abs() > 0.999, "{continuity:?} leaves along the normal");
    }
    let params = StentParams { straightness: 1.0, continuity: EndContinuity::G0, ..bare(2.0, 16.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let chord = sections[0].center.distance(sections[1].center);
    assert!((pl.path_length - chord).abs() < 1e-6, "{} vs {chord}", pl.path_length);
    // The stent keeps its length, so on the shorter chord it reaches further past each end.
    let [a, b] = pl.overhang();
    assert!((a - 0.5 * (16.0 - chord)).abs() < 0.02 && (a - b).abs() < 1e-6, "{a} {b}");
}

#[test]
fn straightness_moves_a_bent_vessel_onto_the_stent() {
    let (m0, path) = vessel(arc, |_| 1.0, 30.0, 24);
    let sections = sections_at(&path, 7.0, 23.0);
    let middle: Vec<u32> = m0.vertex_ids().filter(|&v| (m0.vertex(v).y.atan2(m0.vertex(v).x) - 0.75).abs() < 0.012).collect();
    let centre = |m: &Mesh| middle.iter().map(|&v| m.vertex(v)).sum::<DVec3>() / middle.len() as f64;
    let sagitta = ARC * (1.0 - 0.4f64.cos());
    for (w, want) in [(1.0, sagitta), (0.5, 0.5 * sagitta)] {
        let mut m = m0.clone();
        let params = StentParams { straightness: w, continuity: EndContinuity::G0, ..bare(2.0, 16.0) };
        let pl = place_stent(&path, sections, &params).unwrap();
        let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
        assert_valid(&m);
        assert!(!rep.outside);
        assert_eq!(crossings(&m), 0);
        let moved = ARC - centre(&m).length();
        assert!((moved - want).abs() < 0.12 * sagitta, "straightness {w}: moved {moved:.3} of {want:.3}");
        // Moved as a whole: the ring stays round about the stent's axis.
        let c = centre(&m);
        let radii: Vec<f64> = middle.iter().map(|&v| m.vertex(v).distance(c)).collect();
        let (lo, hi) = (radii.iter().copied().fold(f64::INFINITY, f64::min), radii.iter().copied().fold(0.0, f64::max));
        assert!(lo > 0.93 && hi < 1.07, "ring radii {lo:.3}..{hi:.3}");
    }
}

#[test]
fn floating_stent_end_leaves_a_wide_lumen_alone() {
    // The stent reaches from a vessel of its own size into a wide one (an "elephant trunk"):
    // straightened, it carries the narrow stretch with it but not the wide lumen it floats
    // in, whose wall it never touches (the straight stent's tip ends up 3.6 off the
    // centerline there).
    let width = |s: f64| 1.0 + 5.0 * smoothstep((s - 18.0) / 4.0);
    let (m0, path) = vessel(arc, width, 32.0, 32);
    let sections = sections_at(&path, 6.0, 16.0);
    let mut m = m0.clone();
    let params = StentParams { straightness: 1.0, continuity: EndContinuity::G0, ..bare(2.0, 26.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert_eq!(crossings(&m), 0);
    let along = |p: DVec3| p.y.atan2(p.x) * ARC;
    let (mut narrow, mut wide): (f64, f64) = (0.0, 0.0);
    for v in m.vertex_ids() {
        let (p, d) = (m0.vertex(v), m0.vertex(v).distance(m.vertex(v)));
        if (9.0..13.0).contains(&along(p)) {
            narrow = narrow.max(d);
        }
        if along(p) > 23.5 {
            wide = wide.max(d);
        }
    }
    assert!(narrow > 0.3, "the narrow stretch straightens ({narrow:.3})");
    assert!(wide < 0.05, "the wide lumen stays put ({wide:.3})");
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[test]
fn covered_stent_lines_a_dilated_stretch() {
    // A fusiform dilation (radius 2 widening to 4): covered, the lumen is the stent's tube.
    let (mut m, path) = vessel(straight, |z| 2.0 + 2.0 * (-((z - 30.0) / 5.0).powi(2)).exp(), 60.0, 48);
    let params = StentParams { covered: true, remesh: true, ..bare(4.0, 30.0) };
    let pl = place_stent(&path, sections_at(&path, 20.0, 40.0), &params).unwrap();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert!(rep.removed_triangles > 0);
    assert_eq!(crossings(&m), 0);
    assert_eq!(boundary_loops(&m).len(), 2, "only the vessel's own ends stay open");
    let widest = m.vertex_ids().map(|v| m.vertex(v)).filter(|p| (16.0..44.0).contains(&p.z)).map(|p| p.truncate().length()).fold(0.0, f64::max);
    assert!(widest < 2.1, "lined to the stent ({widest:.3})");
    let widest_outside = m.vertex_ids().map(|v| m.vertex(v)).filter(|p| p.z < 12.0 || p.z > 48.0).map(|p| p.truncate().length()).fold(0.0, f64::max);
    assert!(widest_outside < 2.1 && widest_outside > 1.9);
}

/// A closed vessel along z (radius 2, 0..60) with a side branch (radius 1) along x at z = 30.
fn branched() -> (Mesh, VesselPath) {
    let main = primitives::cylinder(2.0, 60.0, 48, 120, true);
    let mut side = primitives::cylinder(1.0, 10.0, 24, 20, true);
    side.transform(|p| DVec3::new(p.z, p.y, 30.0 - p.x));
    let m = mesh_boolean(&main, &side, BooleanOp::Union).unwrap().mesh;
    let points: Vec<DVec3> = (0..=240).map(|k| straight(k as f64 * 0.25)).collect();
    (m, VesselPath { radii: vec![2.0; points.len()], points })
}

#[test]
fn bare_stent_keeps_a_side_branch_open() {
    let (mut m, path) = branched();
    let params = StentParams { remesh: true, ..bare(4.4, 30.0) };
    let pl = place_stent(&path, sections_at(&path, 20.0, 40.0), &params).unwrap();
    apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert!(m.is_closed());
    assert_eq!(crossings(&m), 0);
    assert!(m.vertex_ids().any(|v| m.vertex(v).x > 9.0), "the branch is still there");
}

#[test]
fn covered_stent_seals_off_a_side_branch() {
    let (mut m, path) = branched();
    let params = StentParams { covered: true, remesh: true, ..bare(4.0, 30.0) };
    let pl = place_stent(&path, sections_at(&path, 20.0, 40.0), &params).unwrap();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert!(m.is_closed(), "sealed, not left open");
    assert_eq!(crossings(&m), 0);
    assert!(rep.removed_triangles > 0);
    let reach = m.vertex_ids().map(|v| m.vertex(v).x).fold(f64::NEG_INFINITY, f64::max);
    assert!(reach < 2.2, "the branch is gone ({reach:.2})");
    assert_eq!(connected_components(&m).len(), 1);
}



/// Vertices still there with the same neighbours and position.
fn unchanged(before: &Mesh, after: &Mesh, v: u32) -> bool {
    let ring = |m: &Mesh| {
        let mut n: Vec<u32> = m.vertex_neighbors(v).collect();
        n.sort_unstable();
        n
    };
    after.is_vertex(v) && after.vertex(v) == before.vertex(v) && ring(after) == ring(before)
}

#[test]
fn nothing_changes_past_the_end_blend() {
    // A stent straightened across a bend, opening the vessel and remeshed: past each end the
    // vessel is back on its course by the end of that end's blend, and nothing beyond it moves
    // or is rebuilt.
    let (m0, path) = vessel(arc, |_| 1.5, 40.0, 24);
    let sections = sections_at(&path, 14.0, 26.0);
    for (w, continuity, end_blend) in [(1.0, EndContinuity::G0, [3.0; 2]), (0.5, EndContinuity::G1, [3.0; 2]), (1.0, EndContinuity::G0, [1.5, 6.0])] {
        let params = StentParams { straightness: w, continuity, end_blend, remesh: true, ..bare(3.4, 16.0) };
        let pl = place_stent(&path, sections, &params).unwrap();
        let mut m = m0.clone();
        apply_stent(&mut m, &pl, &params, None).unwrap();
        assert_valid(&m);
        assert_eq!(crossings(&m), 0);
        let along = |p: DVec3| ARC * p.y.atan2(p.x);
        let (a, b) = (along(pl.point(0.0)), along(pl.point(pl.length)));
        let beyond: Vec<u32> = m0.vertex_ids().filter(|&v| along(m0.vertex(v)) < a - end_blend[0] - 0.5 || along(m0.vertex(v)) > b + end_blend[1] + 0.5).collect();
        assert!(beyond.len() > 1000);
        let changed = beyond.iter().filter(|&&v| !unchanged(&m0, &m, v)).count();
        assert_eq!(changed, 0, "straightness {w}, end blend {end_blend:?}: {changed} of {} vertices past the end blend changed", beyond.len());
        // While the stretch itself was straightened and opened.
        let mid = m0.vertex_ids().filter(|&v| (along(m0.vertex(v)) - 0.5 * (a + b)).abs() < 1.0).map(|v| m.vertex(v).distance(m0.vertex(v))).fold(0.0, f64::max);
        assert!(mid > 0.15, "straightness {w}: the middle moved {mid:.3}");
        // A longer blend at one end reaches further there: wall past the shorter blend's
        // reach, within the longer one's, moved.
        if end_blend[1] > end_blend[0] + 2.0 {
            let eased = m0.vertex_ids().filter(|&v| (b + end_blend[0] + 1.0..b + end_blend[1] - 1.0).contains(&along(m0.vertex(v)))).filter(|&v| m.is_vertex(v) && m.vertex(v).distance(m0.vertex(v)) > 1e-3).count();
            assert!(eased > 0, "end blend {end_blend:?}: nothing moved within the longer end blend");
        }
    }
}

#[test]
fn wall_passing_near_the_stent_is_not_carried() {
    // A hairpin: the vessel turns back 4 mm from the stented stretch. Every vertex counts as
    // the vessel's own (as a trace running on round the turn marks it), yet the returning
    // leg, near the stent but not part of its stretch, stays exactly where it was.
    let bump = |s: f64| -1.5 * (std::f64::consts::PI * s / 40.0).sin().powi(2);
    let turn = 2.0 * std::f64::consts::PI;
    let axis = move |s: f64| {
        if s <= 40.0 {
            DVec3::new(s, bump(s), 0.0)
        } else if s <= 40.0 + turn {
            let a = -std::f64::consts::FRAC_PI_2 + (s - 40.0) / 2.0;
            DVec3::new(40.0 + 2.0 * a.cos(), 2.0 + 2.0 * a.sin(), 0.0)
        } else {
            DVec3::new(40.0 - (s - 40.0 - turn), 4.0, 0.0)
        }
    };
    let (m0, path) = vessel(axis, |_| 1.2, 80.0 + turn, 24);
    let sections = sections_at(&path, 12.0, 28.0);
    let owner = vec![true; m0.max_vid()];
    let params = StentParams { straightness: 1.0, continuity: EndContinuity::G0, end_blend: [3.0; 2], remesh: true, ..bare(3.0, 16.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &pl, &params, Some(&owner)).unwrap();
    assert_valid(&m);
    assert!(rep.moved > 0);
    let back: Vec<u32> = m0.vertex_ids().filter(|&v| m0.vertex(v).y > 2.4 && m0.vertex(v).x < 38.0).collect();
    assert!(back.len() > 1000);
    let changed = back.iter().filter(|&&v| !unchanged(&m0, &m, v)).count();
    assert_eq!(changed, 0, "{changed} of {} vertices of the returning leg changed", back.len());
}

#[test]
fn deformed_wall_follows_the_stent_past_its_ends() {
    // A 5 mm stent in a 4 mm vessel (straight, z 10..30), its wall deformed: along the stent
    // the lumen is round at the stent's radius; past each end the push eases out over the end
    // blend, as the joined tube does; past the end blend nothing changes. No remesh: the wall
    // keeps its vertices.
    let (m0, path) = vessel(straight, |_| 2.0, 40.0, 48);
    let sections = sections_at(&path, 12.0, 28.0);
    let radius = |p: DVec3| p.truncate().length();
    let params = StentParams { wall: StentWall::Deform, spread: 1.5, end_blend: [8.0; 2], ..bare(5.0, 20.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert!(rep.deformed && rep.deform_fallback.is_none(), "{:?}", rep.deform_fallback);
    assert_eq!((m.vertex_count(), m.triangle_count()), (m0.vertex_count(), m0.triangle_count()));
    assert_eq!(crossings(&m), 0);
    assert!((rep.narrowest[1] - 2.5).abs() < 0.03, "{:?}", rep.narrowest);
    let ring = |z0: f64| m.vertex_ids().filter(|&v| (m0.vertex(v).z - z0).abs() < 0.13).map(|v| radius(m.vertex(v))).fold(0.0, f64::max);
    for z in [11.0, 20.0, 29.0] {
        assert!((ring(z) - 2.5).abs() < 0.03, "radius {} at z = {z}", ring(z));
    }
    // Past each end: eased out over the end blend (2 + 0.5 (1 - smoother(d / 8)) at d past
    // it), nothing past the blend.
    let eased = |d: f64| {
        let x = (d / 8.0).clamp(0.0, 1.0);
        2.0 + 0.5 * (1.0 - x * x * x * (x * (6.0 * x - 15.0) + 10.0))
    };
    for d in [0.5, 2.0, 4.0, 6.0] {
        for z in [10.0 - d, 30.0 + d] {
            assert!((ring(z) - eased(d)).abs() < 0.04, "radius {} at z = {z}, eased {}", ring(z), eased(d));
        }
    }
    for v in m0.vertex_ids().filter(|&v| !(1.5..38.5).contains(&m0.vertex(v).z)) {
        assert!(m.vertex(v).distance(m0.vertex(v)) < 1e-12, "changed at z = {}", m0.vertex(v).z);
    }
    // A shorter end blend returns sooner.
    let short = StentParams { end_blend: [2.0; 2], ..params };
    let mut m2 = m0.clone();
    apply_stent(&mut m2, &pl, &short, None).unwrap();
    let ring2 = |z0: f64| m2.vertex_ids().filter(|&v| (m0.vertex(v).z - z0).abs() < 0.13).map(|v| radius(m2.vertex(v))).fold(0.0, f64::max);
    for z in [8.5, 31.5] {
        assert!(ring2(z) < 2.1 && ring(z) > 2.4, "radius {} (end blend 2) and {} (8) at z = {z}", ring2(z), ring(z));
    }
    for v in m0.vertex_ids().filter(|&v| !(7.9..32.1).contains(&m0.vertex(v).z)) {
        assert!(m2.vertex(v).distance(m0.vertex(v)) < 1e-12, "changed at z = {}", m0.vertex(v).z);
    }
    // No end blend and spread 0: only the wall the stent touches moves.
    let tight = StentParams { spread: 0.0, end_blend: [0.0; 2], ..params };
    let mut m = m0.clone();
    apply_stent(&mut m, &pl, &tight, None).unwrap();
    for v in m0.vertex_ids().filter(|&v| !(9.9..30.1).contains(&m0.vertex(v).z)) {
        assert!(m.vertex(v).distance(m0.vertex(v)) < 1e-12, "changed at z = {}", m0.vertex(v).z);
    }
    // Remeshed where stretched: still open and valid.
    let remeshed = StentParams { remesh: true, ..params };
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &pl, &remeshed, None).unwrap();
    assert_valid(&m);
    assert!(rep.deformed && !rep.remesh_undone);
    assert_eq!(crossings(&m), 0);
    let narrowest = m.vertex_ids().map(|v| m.vertex(v)).filter(|p| (11.0..29.0).contains(&p.z)).map(radius).fold(f64::INFINITY, f64::min);
    assert!(narrowest > 2.45, "remeshed lumen {narrowest}");
}

#[test]
fn spread_rounds_the_edge_of_contact() {
    // A 4 mm vessel bulging to 6 mm at z = 20, a 5 mm stent along it (z 10..30): the stent
    // does not touch the bulge. Without a spread the pushed wall meets it in a crease; with one
    // the wall bends smoothly from the stent into it (no edge sharper than the tube's own 7.5°
    // facets), dipping a little inside its old place beside the contact as a shell does.
    let (m0, path) = vessel(straight, |z| 2.0 + (-((z - 20.0) / 2.5).powi(2)).exp(), 40.0, 48);
    let sections = sections_at(&path, 12.0, 28.0);
    let radius = |p: DVec3| p.truncate().length();
    let bulge: Vec<u32> = m0.vertex_ids().filter(|&v| radius(m0.vertex(v)) > 2.6 && (15.0..25.0).contains(&m0.vertex(v).z)).collect();
    assert!(bulge.len() > 100);
    let deform = |spread: f64| {
        let params = StentParams { wall: StentWall::Deform, spread, end_blend: [4.0; 2], ..bare(5.0, 20.0) };
        let pl = place_stent(&path, sections, &params).unwrap();
        let mut m = m0.clone();
        let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
        assert!(rep.deformed, "{:?}", rep.deform_fallback);
        assert_eq!(crossings(&m), 0);
        let d: Vec<f64> = bulge.iter().map(|&v| radius(m.vertex(v)) - radius(m0.vertex(v))).collect();
        let crease = m
            .edge_ids()
            .filter_map(|e| {
                let ([a, b], [x, y]) = (m.edge_triangles(e), m.edge_vertices(e));
                let z = 0.5 * (m0.vertex(x).z + m0.vertex(y).z);
                (b != mm_core::INVALID && (14.0..26.0).contains(&z)).then(|| m.tri_normal(a).angle_between(m.tri_normal(b)).to_degrees())
            })
            .fold(0.0, f64::max);
        (d.iter().copied().fold(f64::INFINITY, f64::min), d.iter().copied().fold(f64::NEG_INFINITY, f64::max), crease)
    };
    let (lo, hi, crease) = deform(0.0);
    assert!(lo.abs() < 1e-12 && hi.abs() < 1e-12 && crease > 12.0, "{lo} {hi} {crease}");
    let (lo, hi, crease) = deform(1.5);
    assert!(crease < 8.0 && lo > -0.15 && hi < 0.01, "{lo} {hi} {crease}");
}

#[test]
fn deformed_wall_opens_a_narrowing() {
    let (m0, path) = stenosed();
    let sections = sections_at(&path, 20.0, 40.0);
    let radius = |p: DVec3| p.truncate().length();
    let params = StentParams { wall: StentWall::Deform, ..bare(4.0, 30.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert!(rep.deformed, "{:?}", rep.deform_fallback);
    assert_eq!(crossings(&m), 0);
    assert!((rep.narrowest[1] - 2.0).abs() < 0.05, "{:?}", rep.narrowest);
    for q in m.vertex_ids().map(|v| m.vertex(v)).filter(|q| (15.5..44.5).contains(&q.z)) {
        assert!(radius(q) > 1.98 && radius(q) < 2.05, "radius {} at z = {}", radius(q), q.z);
    }
    // Half the stiffness: half way.
    let mut m = m0.clone();
    let half = StentParams { stiffness: 0.5, ..params };
    let rep = apply_stent(&mut m, &pl, &half, None).unwrap();
    assert!((rep.narrowest[1] - 1.5).abs() < 0.05, "{:?}", rep.narrowest);
}

#[test]
fn struts_stand_off_the_wall() {
    // A 4 mm stent in a 3.8 mm vessel: the wall is pushed onto the stent, then each strut
    // stands half its 0.2 mm thickness off it (half pressed into the wall).
    let (m0, path) = vessel(straight, |_| 1.9, 30.0, 40);
    let sections = sections_at(&path, 10.0, 20.0);
    let radius = |p: DVec3| p.truncate().length();
    let tex = StentTexture { strut_width: 0.2, strut_thickness: 0.2, embedding: 0.5, crowns: 6, ring_length: 2.0, ring_gap: 0.5, ..Default::default() };
    for wall in [StentWall::Deform, StentWall::Join] {
        let params = StentParams { wall, texture: Some(tex), end_blend: [3.0; 2], ..bare(4.0, 10.0) };
        let pl = place_stent(&path, sections, &params).unwrap();
        let mut m = m0.clone();
        let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
        assert_valid(&m);
        assert_eq!(crossings(&m), 0, "{wall:?}");
        let struts = rep.struts.clone().unwrap();
        assert!(struts.apposed > 0.98 && struts.raised > 100 && struts.added_triangles > 1000, "{wall:?}: {struts:?}");
        let inside: Vec<f64> = m.vertex_ids().map(|v| m.vertex(v)).filter(|q| (11.0..19.0).contains(&q.z)).map(radius).collect();
        let lowest = inside.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((lowest - 1.9).abs() < 0.03, "{wall:?}: the struts' tops lie at {lowest}");
        let on_struts = inside.iter().filter(|&&x| x < 1.95).count() as f64 / inside.len() as f64;
        assert!((0.05..0.7).contains(&on_struts), "{wall:?}: {on_struts} of the wall on struts");
        // Nothing past the stent's ends is raised (the struts stop there).
        let past = m.vertex_ids().map(|v| m.vertex(v)).filter(|q| q.z < 4.5 || q.z > 25.5).map(radius).fold(f64::INFINITY, f64::min);
        assert!(past > 1.89, "{wall:?}: {past}");
    }
    // Braided: where wires cross, twice as high.
    let braid = StentTexture { pattern: StrutPattern::Braided, wires: 8, braid_angle: 50.0, strut_width: 0.15, strut_thickness: 0.15, embedding: 0.0, ..Default::default() };
    let params = StentParams { wall: StentWall::Deform, texture: Some(braid), end_blend: [3.0; 2], ..bare(4.0, 10.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let mut m = m0.clone();
    apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert_eq!(crossings(&m), 0);
    let lowest = m.vertex_ids().map(|v| m.vertex(v)).filter(|q| (11.0..19.0).contains(&q.z)).map(radius).fold(f64::INFINITY, f64::min);
    assert!((lowest - (2.0 - 0.3)).abs() < 0.04, "braided crossings at {lowest}");
}

#[test]
fn covered_stent_with_struts_outside_its_fabric() {
    let (m0, path) = vessel(straight, |_| 1.9, 30.0, 40);
    let sections = sections_at(&path, 10.0, 20.0);
    let tex = StentTexture { strut_width: 0.2, strut_thickness: 0.15, crowns: 6, outside_fabric: true, ..Default::default() };
    let params = StentParams { covered: true, texture: Some(tex), end_blend: [3.0; 2], remesh: true, ..bare(4.0, 10.0) };
    let pl = place_stent(&path, sections, &params).unwrap();
    let mut m = m0.clone();
    let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
    assert_valid(&m);
    assert_eq!(crossings(&m), 0);
    let struts = rep.struts.unwrap();
    assert!(struts.apposed > 0.98 && struts.raised > 100, "{struts:?}");
    let lowest = m.vertex_ids().map(|v| m.vertex(v)).filter(|q| (11.0..19.0).contains(&q.z)).map(|p| p.truncate().length()).fold(f64::INFINITY, f64::min);
    assert!((lowest - 1.85).abs() < 0.04, "the fabric's ridges at {lowest}");
}

/// Timing and size of a strut texture on a venous-sinus-sized vessel (8 mm stent, 40 mm long,
/// 0.35 mm edges): `cargo test --release -p mm-edit struts_timing -- --ignored --nocapture`.
#[test]
#[ignore]
fn struts_timing() {
    let (m0, path) = vessel(straight, |z| 3.8 - 1.5 * (-((z - 40.0) / 5.0).powi(2)).exp(), 80.0, 72);
    let sections = sections_at(&path, 22.0, 58.0);
    for (label, tex) in [("rings", StentTexture::default()), ("braided", StentTexture { pattern: StrutPattern::Braided, strut_width: 0.15, strut_thickness: 0.15, ..Default::default() })] {
        for wall in [StentWall::Deform, StentWall::Join] {
            let params = StentParams { wall, texture: Some(tex), end_blend: [4.0; 2], remesh: true, ..bare(8.0, 40.0) };
            let pl = place_stent(&path, sections, &params).unwrap();
            let mut m = m0.clone();
            let t = std::time::Instant::now();
            let rep = apply_stent(&mut m, &pl, &params, None).unwrap();
            eprintln!("{label} {wall:?}: {:.2} s, {} → {} triangles, struts {:?}", t.elapsed().as_secs_f64(), m0.triangle_count(), m.triangle_count(), rep.struts.map(|s| (s.apposed, s.length.round(), s.raised)));
            let mut m = m0.clone();
            let t = std::time::Instant::now();
            apply_stent(&mut m, &pl, &StentParams { texture: None, ..params }, None).unwrap();
            eprintln!("   without struts: {:.2} s", t.elapsed().as_secs_f64());
        }
    }
}

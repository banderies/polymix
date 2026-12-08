use super::*;
use crate::label::*;
use crate::thicken::{thicken, ThickenParams};
use glam::DVec2;
use mm_core::Bvh;
use std::collections::HashSet;

/// A triangle by its corners' exact positions, whichever corner comes first.
fn key(m: &Mesh, t: u32) -> [u64; 9] {
    let mut c: Vec<[u64; 3]> = m.triangle(t).iter().map(|&v| m.vertex(v).to_array().map(f64::to_bits)).collect();
    c.sort();
    [c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2], c[2][0], c[2][1], c[2][2]]
}

/// An open tube along x of radius 3, thickened outward into a 1.5 mm wall: a printed vessel.
fn vessel() -> Mesh {
    let points: Vec<DVec3> = (0..=160).map(|k| DVec3::new(-20.0 + 0.25 * k as f64, 0.0, 0.0)).collect();
    let tube = primitives::tube_along(&points, &vec![3.0; points.len()], 48);
    thicken(&tube, &ThickenParams { thickness: 1.5, ..Default::default() }, None).unwrap().mesh
}

#[test]
fn text_is_laid_out_in_centred_lines() {
    let (loops, size) = label_loops("H", 5.0).unwrap();
    assert!((size.y - 5.0).abs() < 1e-9, "a capital is the letter height tall: {size}");
    let (min, max) = loops.iter().flatten().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    assert!((min + max).length() < 1e-9, "centred");
    // Two lines: the second a line pitch below the first, both centred across.
    let (two, size2) = label_loops("pid01\n  l ts ", 4.0).unwrap();
    assert!((size2.y - 4.0 * (1.0 + LabelParams::LINE_PITCH)).abs() < 0.1, "{size2}");
    let (one, size1) = label_loops("PID01", 4.0).unwrap();
    assert!((size1.x - size2.x).abs() < 1e-9, "lower case as capitals; the wider line sets the width");
    assert!(two.len() > one.len());
    // Outer loops counter-clockwise, the holes in letters clockwise.
    let holes = one.iter().filter(|l| crate::stencil::signed_area(l) < 0.0).count();
    assert!(holes >= 3, "P, D and 0 have holes: {holes}");
    assert!(label_loops("A@B", 4.0).unwrap_err().contains("label font has no @"));
    assert!(label_loops(" \n ", 4.0).is_err());
}

/// The vessel's lumen (its inner wall away from the open ends), by exact triangle.
fn lumen(shell: &Mesh) -> Vec<[u64; 9]> {
    let radial = |q: DVec3| q.y.hypot(q.z);
    shell.triangle_ids().filter(|&t| shell.triangle(t).iter().all(|&v| radial(shell.vertex(v)) < 3.01 && shell.vertex(v).x.abs() < 19.0)).map(|t| key(shell, t)).collect()
}

/// `shell` with `plan`'s label: closed, one piece, the lumen as it was, the label's groups in it.
fn applied(shell: &Mesh, plan: &LabelPlan) -> (Mesh, [i32; 2]) {
    let (m, groups) = apply_label(shell, plan).unwrap();
    assert_valid(&m);
    assert!(m.is_closed());
    assert_eq!(n_components(&m), 1, "one piece");
    let kept: HashSet<[u64; 9]> = m.triangle_ids().map(|t| key(&m, t)).collect();
    assert!(lumen(shell).iter().all(|k| kept.contains(k)), "the lumen is unchanged");
    let present: HashSet<i32> = m.triangle_ids().map(|t| m.tri_group(t)).collect();
    assert!(groups.iter().all(|g| present.contains(g)), "{groups:?} in {present:?}");
    (m, groups)
}

/// Height above the label's face.
fn above(plan: &LabelPlan, q: DVec3) -> f64 {
    (q - plan.origin).dot(plan.axis)
}

/// The area of `groups[0]`'s triangles lying flat on the face.
fn flat_face(m: &Mesh, plan: &LabelPlan, group: i32) -> f64 {
    m.triangle_ids().filter(|&t| m.tri_group(t) == group && m.tri_normal(t).dot(plan.axis) > 0.9999 && above(plan, m.tri_centroid(t)).abs() < 1e-6).map(|t| m.tri_area(t)).sum()
}

#[test]
fn the_face_goes_through_the_clicked_point_and_fills_down_to_the_vessel() {
    let shell = vessel();
    let bvh = Bvh::build(&shell);
    let p = LabelParams { letter_height: 3.0, depth: 0.6, margin: 1.0, ..Default::default() };
    let plan = plan_label(&shell, &bvh, DVec3::new(2.0, 0.0, 6.0), &LabelPose::default(), "R TS", &p).unwrap();
    assert!(plan.ok(), "{plan:?}");
    assert!(plan.anchor.distance(DVec3::new(2.0, 0.0, 4.5)) < 0.05 && plan.origin == plan.anchor, "through the clicked point: {}", plan.origin);
    assert!(plan.along.dot(DVec3::X).abs() > 0.999 && plan.axis.z > 0.999, "along the vessel, square to it: {} {}", plan.along, plan.axis);
    let (length, width) = plan.size;
    assert!((length - plan.text_size.x - 2.0).abs() < 1e-9 && (width - plan.text_size.y - 2.0).abs() < 1e-9 && (plan.text_size.y - 3.0).abs() < 0.01);
    // A round vessel falls away from its crown: nothing cut, filled down to it at the edges.
    let drop = 4.5 - (4.5f64 * 4.5 - 0.25 * width * width).sqrt();
    assert!(plan.cut == 0.0 && (plan.fill - drop).abs() < 0.1, "cut {} fill {} (about {drop})", plan.cut, plan.fill);
    // On its own: closed, the plate's top on the face, straight sides, the letters `depth` up.
    let m = label_mesh(&plan).unwrap();
    assert_valid(&m);
    assert!(m.is_closed());
    assert_eq!(n_components(&m), 1);
    assert_eq!(m.triangle_ids().map(|t| m.tri_group(t)).collect::<HashSet<_>>(), HashSet::from([0, 1]));
    for v in m.vertex_ids() {
        let d = m.vertex(v) - plan.origin;
        assert!(d.dot(plan.along).abs() <= 0.5 * length + 1e-9 && d.dot(plan.across).abs() <= 0.5 * width + 1e-9, "outside the face: {d}");
    }
    let highest = m.vertex_ids().map(|v| above(&plan, m.vertex(v))).fold(f64::NEG_INFINITY, f64::max);
    assert!((highest - 0.6).abs() < 1e-9, "{highest}");
    assert!(flat_face(&m, &plan, 0) > 0.5 * length * width);
    // With the vessel: the face where it was, the letters on it.
    let (all, groups) = applied(&shell, &plan);
    assert!(flat_face(&all, &plan, groups[0]) > 0.5 * length * width);
    assert!(volume(&all) > volume(&shell) + 1.0);
}

#[test]
fn a_face_sunk_into_the_wall_is_cut_flat() {
    let shell = vessel();
    let bvh = Bvh::build(&shell);
    let p = LabelParams { letter_height: 3.0, depth: 0.6, margin: 1.0, ..Default::default() };
    let pose = LabelPose { offset: -0.5, ..Default::default() };
    let plan = plan_label(&shell, &bvh, DVec3::new(2.0, 0.0, 6.0), &pose, "R TS", &p).unwrap();
    assert!(plan.ok(), "{plan:?}");
    assert!((plan.cut - 0.5).abs() < 0.02 && plan.wall_left.is_some_and(|w| (w - 1.0).abs() < 0.02), "cut {}, wall left {:?}", plan.cut, plan.wall_left);
    let (all, groups) = applied(&shell, &plan);
    // Inside the outline nothing stands over the face but the letters.
    let (l, w) = plan.size;
    let inside = |q: DVec3| {
        let d = q - plan.origin;
        d.dot(plan.along).abs() < 0.5 * l - 0.05 && d.dot(plan.across).abs() < 0.5 * w - 0.05
    };
    for v in all.vertex_ids().filter(|&v| inside(all.vertex(v))) {
        assert!(above(&plan, all.vertex(v)) < 0.6 + 1e-9, "over the letters' tops: {}", all.vertex(v));
    }
    assert!(flat_face(&all, &plan, groups[0]) > 0.5 * l * w, "a flat face");
    let raised: f64 = all.triangle_ids().filter(|&t| all.tri_group(t) == groups[1] && all.tri_normal(t).dot(plan.axis) > 0.9999).map(|t| all.tri_area(t)).sum();
    assert!(raised > 1.0, "the letters' tops: {raised}");
    // Sunk further than 60% of the 1.5 mm wall: refused.
    let deep = LabelPose { offset: -1.0, ..Default::default() };
    let plan = plan_label(&shell, &bvh, DVec3::new(2.0, 0.0, 6.0), &deep, "R TS", &p).unwrap();
    assert!(plan.cuts_through && !plan.ok());
    assert!(apply_label(&shell, &plan).is_err());
}

#[test]
fn a_tilted_face_is_filled_on_one_side_and_cut_on_the_other() {
    let shell = vessel();
    let bvh = Bvh::build(&shell);
    let p = LabelParams { letter_height: 3.0, depth: 0.6, margin: 1.0, ..Default::default() };
    let pose = LabelPose { tilt_deg: [20.0, 0.0], ..Default::default() };
    let plan = plan_label(&shell, &bvh, DVec3::new(2.0, 0.0, 6.0), &pose, "R TS", &p).unwrap();
    assert!((plan.axis.dot(plan.normal) - 20f64.to_radians().cos()).abs() < 1e-9);
    // Its top edge out, its bottom edge into the wall.
    let (_, w) = plan.size;
    assert!((plan.world(0.0, 0.5 * w, 0.0) - plan.anchor).dot(plan.normal) > 0.5 && (plan.world(0.0, -0.5 * w, 0.0) - plan.anchor).dot(plan.normal) < -0.5);
    assert!(plan.ok() && plan.cut > 0.05 && plan.fill > 1.0, "cut {} fill {}", plan.cut, plan.fill);
    let (all, groups) = applied(&shell, &plan);
    assert!(flat_face(&all, &plan, groups[0]) > 0.5 * plan.size.0 * w);
    // Out of range.
    assert!(plan_label(&shell, &bvh, DVec3::new(2.0, 0.0, 6.0), &LabelPose { tilt_deg: [0.0, 70.0], ..Default::default() }, "R", &p).is_err());
}

#[test]
fn a_label_wider_than_the_vessel_goes_straight_down_past_it() {
    let shell = vessel();
    let bvh = Bvh::build(&shell);
    // Across the vessel, a long text: the face overhangs both sides.
    let p = LabelParams { letter_height: 4.0, margin: 1.0, ..Default::default() };
    let pose = LabelPose { angle_deg: 90.0, ..Default::default() };
    let plan = plan_label(&shell, &bvh, DVec3::new(0.0, 0.0, 6.0), &pose, "LONG LABEL", &p).unwrap();
    assert!(plan.along.dot(DVec3::Y).abs() > 0.999);
    assert!(plan.size.0 > 12.0 && plan.overhang > 0.2 && plan.ok(), "{:?} {}", plan.size, plan.overhang);
    let m = label_mesh(&plan).unwrap();
    assert_valid(&m);
    assert!(m.is_closed());
    let (l, w) = plan.size;
    for v in m.vertex_ids() {
        let d = m.vertex(v) - plan.origin;
        assert!(d.dot(plan.along).abs() <= 0.5 * l + 1e-9 && d.dot(plan.across).abs() <= 0.5 * w + 1e-9, "a side leans out: {d}");
    }
    // Down the vessel's sides, to the lowest point the face meets (the vessel is widest 4.5
    // mm below its top; the grid's rays meet it to within about a grid step of that).
    let lowest = m.vertex_ids().map(|v| above(&plan, m.vertex(v))).fold(f64::INFINITY, f64::min);
    assert!(lowest < -3.0, "{lowest}");
    applied(&shell, &plan);
}

#[test]
fn engraved_letters_are_cut_into_the_face() {
    let ball = primitives::icosphere(12.0, 4);
    let bvh = Bvh::build(&ball);
    let raised = LabelParams { letter_height: 4.0, depth: 0.5, ..Default::default() };
    let engraved = LabelParams { relief: LabelRelief::Engraved, ..raised };
    let at = DVec3::new(0.0, 0.0, 13.0);
    let up = plan_label(&ball, &bvh, at, &LabelPose::default(), "B8", &raised).unwrap();
    let cut = plan_label(&ball, &bvh, at, &LabelPose::default(), "B8", &engraved).unwrap();
    let (a, b) = (apply_label(&ball, &up).unwrap().0, apply_label(&ball, &cut).unwrap());
    let (b, groups) = b;
    for m in [&a, &b] {
        assert_valid(m);
        assert!(m.is_closed());
    }
    assert!(volume(&a) > volume(&b) + 1.0, "{} {}", volume(&a), volume(&b));
    // The cuts' floors `depth` below the face, in the letters' group; nothing over the face.
    let floor = b.triangle_ids().filter(|&t| b.tri_group(t) == groups[1] && b.tri_normal(t).dot(cut.axis) > 0.999).map(|t| above(&cut, b.tri_centroid(t))).fold(f64::INFINITY, f64::min);
    assert!((floor + 0.5).abs() < 1e-6, "floor {floor}");
    assert!(b.vertex_ids().all(|v| above(&cut, b.vertex(v)) <= 1e-6));
    // Into a hollow vessel's 1.5 mm wall: no more than 60% of the way through.
    let shell = vessel();
    let sb = Bvh::build(&shell);
    let deep = LabelParams { letter_height: 3.0, depth: 1.0, margin: 1.0, relief: LabelRelief::Engraved };
    let plan = plan_label(&shell, &sb, DVec3::new(0.0, 0.0, 6.0), &LabelPose::default(), "R", &deep).unwrap();
    assert!(plan.too_deep && !plan.ok());
    let fine = plan_label(&shell, &sb, DVec3::new(0.0, 0.0, 6.0), &LabelPose::default(), "R", &LabelParams { depth: 0.6, ..deep }).unwrap();
    assert!(fine.ok());
    applied(&shell, &fine);
}

/// Time to plan and build a label as the tool does on every change:
/// `cargo test --release -p mm-edit label_timing -- --ignored --nocapture`.
#[test]
#[ignore]
fn label_timing() {
    let shell = vessel();
    let bvh = Bvh::build(&shell);
    for (text, h) in [("R1", 3.0), ("PID01 LEFT TS", 4.0), ("PID01\nLEFT TRANSVERSE 2026", 3.0)] {
        for relief in [LabelRelief::Raised, LabelRelief::Engraved] {
            let p = LabelParams { letter_height: h, relief, depth: 0.5, ..Default::default() };
            let t = std::time::Instant::now();
            let plan = plan_label(&shell, &bvh, DVec3::new(0.0, 0.0, 6.0), &LabelPose { offset: -0.3, ..Default::default() }, text, &p).unwrap();
            let planned = t.elapsed().as_secs_f64();
            let m = label_mesh(&plan).unwrap();
            let built = t.elapsed().as_secs_f64();
            let (all, _) = apply_label(&shell, &plan).unwrap();
            eprintln!(
                "{text:?} {relief:?}: plan {:.0} ms, label {:.0} ms ({} triangles), applied {:.0} ms ({} → {} triangles)",
                1e3 * planned,
                1e3 * (built - planned),
                m.triangle_count(),
                1e3 * (t.elapsed().as_secs_f64() - built),
                shell.triangle_count(),
                all.triangle_count()
            );
        }
    }
}

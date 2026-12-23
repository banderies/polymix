//! Side by side, the vessel of one scan followed and shown while the other scan, which has no
//! centerline, is in use: what is done along the vessel is done in the first, and what is done
//! with the scan in use shows in both.

use super::tests::{centerline, Rig};
use super::*;
use crate::agent;
use crate::scans::tests::act;
use crate::vessel_marks::Kind;
use crate::vessels::tests::{click, frame};
use egui::accesskit;
use mm_segment::PathStart;
use polymix_imaging::{measure::measure_oblique, MeasureTool};
use serde_json::{json, Value};

/// Scan 1's vessel followed at 40 % of its length, scan 2 in use. And how long the path is.
fn rig_with(pose: Option<DMat4>) -> (Rig, f64) {
    let mut rig = Rig::paired(PairLayout::Columns);
    centerline(&mut rig);
    if let Some(p) = pose {
        rig.ws.scans.set_pose(p);
        rig.idle(3);
    }
    rig.ws.show_vessel(true);
    rig.ws.vessels.pick(0, PathStart::Root).unwrap();
    rig.ws.sync_path();
    let long = rig.ws.vessels.path.as_ref().unwrap().path.length();
    rig.ws.go_along(long * 0.4);
    rig.idle(3);
    rig.ws.activate_other().unwrap();
    rig.idle(3);
    rig.ws.message = None;
    assert!(rig.ws.in_use() == 1 && rig.ws.vessels.result.is_none() && !rig.ws.leads_vessel() && followed(&rig));
    (rig, long)
}

fn rig() -> (Rig, f64) {
    rig_with(None)
}

fn followed(rig: &Rig) -> bool {
    rig.ws.vessels_shown().following.is_some()
}

fn at(rig: &Rig) -> f64 {
    rig.ws.vessels_shown().s
}

fn ask(rig: &mut Rig, tool: &str) -> Result<Value, String> {
    let ctx = rig.ctx.clone();
    match agent::call(&mut rig.ws, tool, &json!({}), &ctx) {
        polymix_workspace::agent::AgentReply::Now(r) => r,
        _ => panic!("{tool}: later"),
    }
}

/// How far measurement 0 of the scan in use is from being on the plane its view shows (mm), and
/// how far that is turned from its own.
fn off(rig: &Rig) -> (f64, f64) {
    let (vol, st, m) = (rig.ws.volume.as_ref().unwrap(), rig.ws.state.as_ref().unwrap(), &rig.ws.measure.items[0]);
    let k = PLANES.iter().position(|p| *p == m.plane).unwrap();
    let n = st.frames.expect("turned")[k][2];
    let far = m.points.iter().map(|p| (vol.geometry.world(*p) - vol.geometry.world(st.cursor)).dot(n).abs()).fold(0.0, f64::max);
    (far, 1.0 - n.dot(m.frame.unwrap()[2]).abs())
}

#[test]
fn a_measurement_of_the_scan_in_use_is_gone_to_on_the_plane_it_was_made_on() {
    // Also placed with a stretch, under which a plane's directions do not go there and back alike.
    let truth = Rig::new(crate::look::Look::Current).ws.scans.pose;
    for pose in [None, Some(truth * DMat4::from_scale(DVec3::new(1.03, 0.98, 1.0)) * DMat4::from_rotation_z(0.3))] {
        let (mut rig, long) = rig_with(pose);
        for (view, half) in (0..3).flat_map(|k| [(k, 3.0), (k, 14.0)]) {
            // Along the vessel or across it, a short one and one that ends well off its axis.
            rig.ws.on_vessel(|ws| ws.go_along(long * 0.4));
            rig.idle(3);
            let across = rig.ws.cross_section();
            assert!(across.is_some());
            let (was, vol) = (at(&rig), rig.ws.volume.clone().unwrap());
            let f = rig.ws.state.as_ref().unwrap().frames.unwrap()[view];
            let c = vol.geometry.world(rig.ws.state.as_ref().unwrap().cursor);
            let ends = [c - f[0] * half, c + f[0] * half].map(|p| vol.geometry.matrix().inverse().transform_point3(p));
            rig.ws.measure.items = vec![measure_oblique(&vol, MeasureTool::Ruler, PLANES[view], f, ends.to_vec())];
            rig.ws.on_vessel(|ws| ws.go_along(long * 0.75));
            rig.idle(3);
            rig.ws.go_to_measurement(Some(0), ends[0]);
            rig.idle(3);
            let (far, turned) = off(&rig);
            assert!(far < 1e-3 && turned < 1e-6, "view {view}, {half} mm: {far} mm off, turned {turned}");
            // A short one across it is where it was made. Of another the end can be too far from
            // there to be found, and stretched the planes only nearly go through the same points:
            // that following ended is said.
            if across == Some(view) && half < 5.0 && pose.is_none() {
                assert!(followed(&rig) && (at(&rig) - was).abs() < 1e-2, "at {} for {was}: {:?}", at(&rig), rig.ws.message);
            } else {
                assert!(followed(&rig) || rig.ws.message.as_ref().is_some_and(|m| m.0.contains("measured on another plane")), "view {view}, {half} mm: {:?}", rig.ws.message);
            }
            assert!(rig.apart() < 1e-6 && rig.ws.in_use() == 1);
        }
    }
}

#[test]
fn a_measurement_the_vessel_is_nowhere_across_ends_following_and_is_shown() {
    for apart in [false, true] {
        let (mut rig, _) = rig();
        if apart {
            rig.ws.scans.pair.linked = false;
            rig.idle(2);
        }
        let (vol, cursor) = (rig.ws.volume.clone().unwrap(), rig.ws.state.as_ref().unwrap().cursor);
        let f = [DVec3::Y, (DVec3::X - DVec3::Z).normalize(), (DVec3::X + DVec3::Z).normalize()];
        let b = vol.geometry.matrix().inverse().transform_point3(vol.geometry.world(cursor) + DVec3::Y * 5.0);
        rig.ws.measure.items = vec![measure_oblique(&vol, MeasureTool::Ruler, PLANES[0], f, vec![cursor, b])];
        rig.ws.go_to_measurement(Some(0), cursor);
        rig.idle(3);
        let (far, turned) = off(&rig);
        assert!(far < 1e-3 && turned < 1e-6, "apart {apart}: {far} mm off, turned {turned}");
        // (Kept apart, scan 1 goes on by itself.)
        assert_eq!(followed(&rig), apart);
        assert!(apart || rig.ws.message.as_ref().is_some_and(|m| m.0.contains("measured on another plane")), "{:?}", rig.ws.message);
    }
}

#[test]
fn agents_measure_and_go_along_the_vessel_shown() {
    let (mut rig, long) = rig();
    let ctx = rig.ctx.clone();
    let go = |rig: &mut Rig, what: &str, a: Value| {
        let r = act(&mut rig.ws, &ctx, what, a);
        rig.idle(2);
        r.map(|v| v["done"].as_str().unwrap_or_default().to_string())
    };
    let count = |rig: &mut Rig| ask(rig, "segmentation_state").unwrap()["vessel_view"]["measured_along"].clone();
    let said = go(&mut rig, "measure_along", json!({"kind": "length", "from_mm": 8.0, "to_mm": 18.0})).unwrap();
    assert!(said.contains("10.0 mm along") && said.contains("scan 1"), "{said}");
    go(&mut rig, "measure_along", json!({"kind": "length", "from_mm": 8.0, "to_mm": 12.0})).unwrap();
    assert_eq!(count(&mut rig), json!(2));
    let said = go(&mut rig, "go_to_section", json!({"distance_mm": long * 0.6})).unwrap();
    assert!((at(&rig) - long * 0.6).abs() < 1e-3 && said.contains("scan 1"), "{said}");
    assert!(rig.apart() < 1e-6 && rig.ws.in_use() == 1);
    // What there is to read is that vessel's, and says so.
    let c = ask(&mut rig, "segmentation_centerline").unwrap();
    assert_eq!((c["of_scan"].clone(), c["measured_along"].as_array().unwrap().len()), (json!(1), 2));
    let s = ask(&mut rig, "segmentation_state").unwrap();
    assert_eq!((&s["centerline"]["of_scan"], &s["vessel_view"]["of_scan"]), (&json!(1), &json!(1)));
    assert!(go(&mut rig, "measure_along", json!({"remove": 7})).is_err());
    let said = go(&mut rig, "measure_along", json!({"clear": true})).unwrap();
    assert!(said.contains("scan 1") && count(&mut rig) == json!(0), "{said}");
    // Comparing is for the scan in use: which has the centerline is said.
    let e = go(&mut rig, "compare", json!({"with": "other_scan"})).unwrap_err();
    assert!(e.contains("scan 1"), "{e}");
    // The planes turned by one: following ends, and that is said.
    let turn = json!({"turn": {"view": "axial", "degrees": 20.0}});
    act(&mut rig.ws, &ctx, "display", turn).unwrap();
    assert!(!followed(&rig));
}

#[test]
fn a_comparison_along_the_vessel_shown_is_read() {
    let mut rig = Rig::paired(PairLayout::Columns);
    centerline(&mut rig);
    rig.ws.compare.source = crate::compare::Source::OtherScan;
    rig.ws.compare.other_segment = Some(rig.ws.scans.other.as_ref().unwrap().seg.as_ref().unwrap().segments[0].label);
    let ctx = rig.ctx.clone();
    rig.ws.start_compare(&ctx, None, None);
    crate::vessels::tests::finish(&mut rig.ws, &ctx);
    rig.idle(2);
    let was = ask(&mut rig, "segmentation_compare").unwrap();
    rig.ws.activate_other().unwrap();
    rig.idle(2);
    let now = ask(&mut rig, "segmentation_compare").unwrap();
    assert_eq!((&now["branches"], &now["of_scan"]), (&was["branches"], &json!(1)));
    assert!(ask(&mut rig, "segmentation_state").unwrap()["comparison"].is_object());
}

#[test]
fn script_steps_are_for_the_vessel_shown() {
    let (mut rig, _) = rig();
    let ctx = rig.ctx.clone();
    for step in ["seg.length:8,18", "seg.narrowing:12,6", "seg.path:1,start"] {
        rig.ws.message = None;
        rig.ws.run_script_step(step.into(), &ctx);
        assert!(rig.ws.message.as_ref().is_some_and(|m| !m.1), "{step}: {:?}", rig.ws.message);
    }
    assert_eq!(rig.ws.vessels_shown().marks.items.iter().map(|i| i.kind).collect::<Vec<_>>(), [Kind::Length, Kind::Narrowing]);
    assert!(rig.ws.vessels.marks.items.is_empty());
}

#[test]
fn the_panel_has_what_is_measured_along_the_vessel_shown() {
    let (mut rig, long) = rig();
    rig.ws.on_vessel(|ws| ws.add_mark(Kind::Length, &[8.0, 18.0])).unwrap();
    let ctx = rig.ctx.clone();
    click(&mut rig.ws, &ctx, "Centerline");
    let shown = frame(&mut rig.ws, &ctx, vec![]);
    let has = |shown: &[(String, egui::Pos2)], t: &str| shown.iter().any(|x| x.0.contains(t));
    assert!(has(&shown, "Along scan 1's vessel") && has(&shown, "Extract centerline"), "{shown:?}");
    // Gone to, in both scans; a tool chosen there is in hand; and it is deleted.
    click(&mut rig.ws, &ctx, "Length: 10.0 mm");
    rig.time = ctx.input(|i| i.time);
    rig.idle(3);
    assert!((at(&rig) - 8.0).abs() < 1e-3 && long > 18.0 && rig.apart() < 1e-6 && rig.ws.in_use() == 1);
    click(&mut rig.ws, &ctx, "Narrowing");
    assert_eq!(rig.ws.vessels_shown().marks.tool, Some(Kind::Narrowing));
    click(&mut rig.ws, &ctx, "×");
    assert!(rig.ws.vessels_shown().marks.items.is_empty());
    // Folded away with the vessel view closed, nothing would say that the tool is in hand.
    rig.ws.show_vessel(false);
    click(&mut rig.ws, &ctx, "Centerline");
    for _ in 0..4 {
        frame(&mut rig.ws, &ctx, vec![]);
    }
    assert_eq!(rig.ws.vessels_shown().marks.tool, None);
    // The scan with the vessel in use, it is all there without another heading.
    rig.ws.activate_other().unwrap();
    click(&mut rig.ws, &ctx, "Centerline");
    assert!(!has(&frame(&mut rig.ws, &ctx, vec![]), "Along scan"));
}

/// Placed otherwise (typed, registered, undone), the vessel followed stays, and the other scan
/// comes to it: whichever is in use.
#[test]
fn a_change_of_the_placement_and_its_undo_leave_the_vessel_followed() {
    let (mut rig, _) = rig();
    for active in [1, 0] {
        assert_eq!(rig.ws.in_use(), active);
        let (s, stood) = (at(&rig), rig.state(0).frames);
        let pose = DMat4::from_translation(DVec3::new(3.0, -2.0, 1.0)) * DMat4::from_rotation_x(0.2) * rig.ws.scans.pose;
        rig.ws.scans.set_pose(pose);
        rig.idle(3);
        assert!(followed(&rig) && at(&rig) == s && rig.state(0).frames == stood && rig.apart() < 1e-6, "scan {}: {} for {s}, {:?}", active + 1, at(&rig), rig.ws.message);
        assert!(rig.ws.scans.undo_pose());
        rig.idle(3);
        assert!(followed(&rig) && at(&rig) == s && rig.state(0).frames == stood && rig.apart() < 1e-6, "undone, scan {}: {:?}", active + 1, rig.ws.message);
        rig.ws.activate_other().unwrap();
        rig.idle(3);
    }
}

/// Linked anew, the scan in use stays where the user took it, whatever vessel the other one was
/// gone along before.
#[test]
fn linked_anew_the_scan_in_use_stays_though_the_other_ones_vessel_was_followed() {
    let elsewhere = |rig: &mut Rig| {
        let v = rig.state(1).cursor + DVec3::new(5.0, -4.0, 3.0);
        rig.ws.state.as_mut().unwrap().cursor = v;
        rig.idle(2);
        rig.state(1).cursor
    };
    // Side by side switched on after a look at scan 2 alone.
    let (mut rig, _) = rig();
    rig.ws.set_side_by_side(false).unwrap();
    rig.idle(2);
    assert_eq!(rig.ws.in_use(), 1);
    let v = elsewhere(&mut rig);
    rig.ws.set_side_by_side(true).unwrap();
    rig.idle(3);
    assert!(rig.state(1).cursor.distance(v) < 0.51 && rig.apart() < 1e-6, "{} for {v}", rig.state(1).cursor);

    // Not linked for a while, then linked and aligned again.
    let (mut rig, _) = self::rig();
    rig.ws.scans.pair.linked = false;
    rig.idle(2);
    let v = elsewhere(&mut rig);
    rig.ws.scans.pair.linked = true;
    rig.idle(2);
    let ctx = rig.ctx.clone();
    act(&mut rig.ws, &ctx, "two_scans", json!({"align_again": true})).unwrap();
    rig.idle(3);
    assert!(rig.state(1).cursor.distance(v) < 0.51 && rig.apart() < 1e-6, "{} for {v}", rig.state(1).cursor);

    // The planes alone not linked, and straight in scan 2.
    let (mut rig, _) = self::rig();
    rig.ws.scans.pair.set_link("angle", false);
    rig.idle(2);
    rig.ws.straighten();
    rig.idle(2);
    let straight = rig.state(1).frames;
    rig.ws.scans.pair.set_link("angle", true);
    rig.idle(3);
    let grid = polymix_imaging::grid_frames(rig.ws.volume.as_ref().unwrap());
    let turned = |a: Option<[[DVec3; 3]; 3]>, b: Option<[[DVec3; 3]; 3]>| {
        let of = |f: Option<[[DVec3; 3]; 3]>| f.unwrap_or(grid);
        (0..3).map(|k| 1.0 - of(a)[k][2].dot(of(b)[k][2]).abs()).fold(0.0, f64::max)
    };
    let now = rig.state(1).frames;
    assert!(turned(now, straight) < 1e-9, "{now:?} for {straight:?}");
}

/// Whether the planes follow is one setting for both scans, however they are shown afterwards.
#[test]
fn following_switched_off_stays_off_in_the_other_scan() {
    for by_agent in [false, true] {
        let (mut rig, _) = rig();
        let ctx = rig.ctx.clone();
        if by_agent {
            act(&mut rig.ws, &ctx, "go_to_section", json!({"distance_mm": 9.0, "align": false})).unwrap();
        } else {
            rig.ws.on_vessel(|ws| ws.set_following(false));
        }
        rig.idle(2);
        rig.ws.set_side_by_side(false).unwrap();
        rig.idle(2);
        rig.ws.switch_scan().unwrap();
        assert!(rig.ws.in_use() == 0 && !rig.ws.vessels.align, "agent {by_agent}");
    }
}

#[test]
fn the_centerline_shown_is_in_the_3d_view_too() {
    let mut rig = Rig::paired(PairLayout::PlaneAnd3d);
    centerline(&mut rig);
    rig.ws.sync_path();
    let long = rig.ws.vessels.path.as_ref().unwrap().path.length();
    rig.ws.go_along(long * 0.4);
    let drawn = |rig: &mut Rig| -> Vec<egui::Rect> {
        rig.idle(3);
        let (ctx, ws) = (rig.ctx.clone(), &mut rig.ws);
        let input = egui::RawInput { time: Some(ctx.input(|i| i.time) + 0.1), screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, rig.size)), ..Default::default() };
        let out = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
        let view = rig.ws.rects[1];
        let line = |s: &egui::Shape| matches!(s, egui::Shape::Path(p) if p.stroke.color == egui::epaint::ColorMode::Solid(crate::vessel_path::LINE));
        out.shapes.iter().filter(|s| view.contains_rect(s.clip_rect) && line(&s.shape)).map(|s| s.shape.visual_bounding_rect()).collect()
    };
    let was = drawn(&mut rig);
    assert!(!was.is_empty());
    rig.ws.activate_other().unwrap();
    // (Seen as it was: the camera goes along.)
    let now = drawn(&mut rig);
    assert_eq!(now.len(), was.len());
    for (a, b) in was.iter().zip(&now) {
        assert!(a.center().distance(b.center()) < 3.0, "{a:?} {b:?}");
    }
}

/// A text set as assistive software and agents do it, without the field having the focus.
#[test]
fn a_text_set_without_focus_is_kept() {
    let mut rig = Rig::paired(PairLayout::Columns);
    centerline(&mut rig);
    rig.ws.sync_path();
    rig.ws.add_mark(Kind::Length, &[8.0, 18.0]).unwrap();
    rig.ctx.enable_accesskit();
    let ctx = rig.ctx.clone();
    click(&mut rig.ws, &ctx, "Centerline (");
    for hidden in [false, true] {
        rig.ws.set_name_mask(std::sync::Arc::new(move |s| if hidden { s.replace("DOE", "\u{2022}") } else { s.to_string() }), hidden);
        for text in ["set by an agent", "DOE, again", ""] {
            let out = ctx.run_ui(egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(500.0, 1000.0))), ..Default::default() }, |ui| rig.ws.vessels_section(ui));
            let tree = out.platform_output.accesskit_update.expect("a tree");
            let field = tree.nodes.iter().find(|n| n.1.role() == accesskit::Role::TextInput).expect("the field").0;
            let request = accesskit::ActionRequest { action: accesskit::Action::SetValue, target_tree: accesskit::TreeId::ROOT, target_node: field, data: Some(accesskit::ActionData::Value(text.into())) };
            frame(&mut rig.ws, &ctx, vec![egui::Event::AccessKitActionRequest(request)]);
            assert_eq!(rig.ws.vessels.marks.items[0].note, text, "hidden {hidden}");
            assert!(!hidden || !frame(&mut rig.ws, &ctx, vec![]).iter().any(|t| t.0.contains("DOE")));
        }
    }
}

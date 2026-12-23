//! The toolbar, the bars under the views and the status bar in a window 1100 points wide: nothing
//! is cut off, in any look, and the views stay where they are as MPR and slabs come and go.

use super::tests::{beside_middle, Rig};
use super::PairLayout;
use crate::look::Look;
use egui::{vec2, Rect};
use polymix_imaging::SlabMode;

const TOOLBAR: [&str; 8] = ["2D", "MPR", "⟲", "Window ▾", "Overlay ▾", "Fit", "Info", "Measure ▾"];

fn narrow(look: Look, layout: Option<PairLayout>) -> Rig {
    let mut rig = Rig::new(look);
    rig.size = vec2(1100.0, 760.0);
    if let Some(l) = layout {
        rig.ws.scans.pair.show(l, 0);
        rig.ws.set_side_by_side(true).unwrap();
    }
    rig.idle(4);
    rig
}

fn views(rig: &Rig) -> Vec<Rect> {
    if rig.ws.side_by_side() {
        (0..2).flat_map(|n| (0..3).map(move |k| (n, k))).map(|(n, k)| rig.view(n, k)).collect()
    } else {
        rig.ws.rects.to_vec()
    }
}

#[test]
fn nothing_is_cut_off_in_a_narrow_window_and_the_views_stay() {
    for look in [Look::Current, Look::Sections, Look::Stages, Look::Workbench] {
        for layout in [None, Some(PairLayout::Plane), Some(PairLayout::PlaneAnd3d), Some(PairLayout::Columns), Some(PairLayout::Rows)] {
            let mut rig = narrow(look, layout);
            let there = views(&rig);
            let top = there.iter().filter(|r| r.is_positive()).map(|r| r.top()).fold(f32::INFINITY, f32::min);
            for (mpr, slab, mm) in [(false, SlabMode::Off, 5.0), (true, SlabMode::Off, 5.0), (true, SlabMode::Max, 5.0), (true, SlabMode::Mean, 120.5)] {
                rig.ws.set_mpr(mpr);
                let s = rig.ws.state.as_mut().unwrap();
                (s.slab.mode, s.slab.mm) = (slab, mm);
                rig.idle(3);
                let what = format!("{look:?} {layout:?} mpr {mpr} {slab:?} {mm}");
                assert_eq!(views(&rig), there, "the views move: {what}");
                for name in TOOLBAR {
                    assert!(rig.texts.iter().any(|t| t.0 == name && t.1.y < top), "{name} is not there: {what}");
                }
                if layout.is_some() {
                    assert!(["Linked ▾", "Side by side"].iter().all(|name| rig.texts.iter().any(|t| t.0 == *name)), "{what}");
                }
                // (The panels at the sides scroll: only what is over, in and under the views.)
                let first = there.iter().filter(|r| r.is_positive()).map(|r| r.left()).fold(f32::INFINITY, f32::min);
                let last = there.iter().chain(rig.ws.rects.iter()).map(|r| r.right()).fold(0.0, f32::max);
                let cut: Vec<_> = rig.cut.iter().filter(|c| !c.0.contains("GPU")).filter(|c| c.1.top() < top || c.1.top() > 735.0 || (c.1.left() >= first && c.1.left() < last)).collect();
                assert!(cut.is_empty(), "{what}: {cut:?}");
            }
        }
    }
}

/// The toolbar is full, or nearly, in some windows: the sign that an overlay is being read has its
/// place in it already.
#[test]
fn an_overlay_being_read_does_not_move_the_views() {
    for look in [Look::Current, Look::Sections, Look::Stages, Look::Workbench] {
        for paired in [None, Some(PairLayout::Plane)] {
            for width in (1080..1600).step_by(20) {
                let mut rig = narrow(look, paired);
                rig.size.x = width as f32;
                rig.idle(3);
                let there = views(&rig);
                let job = crate::Job::spawn("t", rig.ctx.clone(), |_| Err(anyhow::anyhow!("not looked at")));
                rig.ws.fusion_job = Some(crate::OverlayLoad { job, cancel: Default::default() });
                rig.idle(3);
                assert!(rig.ws.overlay_loading() && views(&rig) == there, "{look:?} {paired:?} {width}");
            }
        }
    }
}

/// In a window of the usual width the toolbar is one row, with two scans side by side or not.
#[test]
fn the_toolbar_is_one_row_at_1440_points() {
    for paired in [None, Some(PairLayout::Plane)] {
        let mut rig = narrow(Look::Current, paired);
        rig.size = vec2(1440.0, 900.0);
        rig.idle(3);
        assert!((rig.text("MPR").y - rig.text("Smooth").y).abs() < 2.0, "{paired:?}");
    }
}

#[test]
fn what_has_no_room_under_a_view_is_in_a_menu() {
    let mut rig = narrow(Look::Workbench, Some(PairLayout::Columns));
    rig.ws.set_mpr(true);
    rig.idle(2);
    let more = |rig: &Rig| rig.texts.iter().filter(|t| t.0 == "… ▾").map(|t| t.1).collect::<Vec<_>>();
    assert_eq!(more(&rig).len(), 6);
    assert!(!rig.texts.iter().any(|t| t.0 == "Thin MPR ▾"));
    let at = more(&rig)[0];
    rig.click(at);
    rig.idle(2);
    assert!(["Thin MPR ▾", "0.8 mm ▾"].iter().all(|m| rig.texts.iter().any(|t| t.0 == *m)), "{:?}", rig.texts.iter().rev().take(12).collect::<Vec<_>>());
    let at = rig.text("Thin MPR ▾");
    rig.click(at);
    rig.idle(3);
    let at = rig.text("Maximum intensity (MIP)");
    rig.click(at);
    rig.idle(2);
    assert_eq!(rig.ws.state.as_ref().unwrap().slab.mode, SlabMode::Max);
    // In a wider window all is in the bar.
    rig.size = vec2(1900.0, 900.0);
    rig.idle(3);
    assert!(more(&rig).is_empty());
}

#[test]
fn the_status_bar_keeps_what_is_under_the_pointer_whole() {
    let mut rig = narrow(Look::Current, Some(PairLayout::Columns));
    let p = beside_middle(&rig, 0, 0);
    rig.point(p);
    rig.idle(1);
    assert!(rig.texts.iter().any(|t| t.0.contains(" · scan 2: ")));
    assert!(!rig.cut.iter().any(|c| c.0.contains("scan 2: ")), "{:?}", rig.cut);
}

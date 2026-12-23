//! Thick slabs through large scans, twice: while one scan's planes are moved, the other's, which
//! follow, are drawn with half the pixels, and in full once they have stood still for a moment.
//! The views the user moves are always drawn in full, but going along a vessel turns all three
//! planes: then only the one across it is.

use super::Side;
use crate::SegmentationWorkspace;
use glam::DVec3;
use polymix_imaging::{grid_frames, Slab};
use std::time::Duration;

/// How long (seconds) after its last change a view is drawn in full again.
const STILL: f64 = 0.15;

/// For each scan's three views: whether its plane was moved since last drawn, and until when it
/// is drawn quickly.
#[derive(Clone, Copy, Default)]
pub(crate) struct Quick {
    moved: [[bool; 3]; 2],
    /// The same for the views the user moves, along a vessel.
    along: [[bool; 3]; 2],
    until: [[f64; 3]; 2],
}

impl Quick {
    /// Scan `n` followed the other: the planes of it that `moved`. The other leads.
    pub(super) fn led(&mut self, n: usize, moved: [bool; 3]) {
        (self.moved[1 - n], self.until[1 - n]) = Default::default();
        for k in 0..3 {
            self.moved[n][k] |= moved[k];
        }
    }

    /// Scan `n` went along its vessel, which view `across` cuts across.
    pub(crate) fn went_along(&mut self, n: usize, across: usize) {
        self.along[n] = std::array::from_fn(|k| k != across);
    }
}

/// Where a view cuts its scan: the plane's normal, how far along it, and the slab.
pub(super) type Cut = (DVec3, f64, Slab);

pub(super) fn cuts(s: &Side) -> [Cut; 3] {
    let at = s.vol.geometry.world(s.state.cursor);
    s.state.frames.unwrap_or_else(|| grid_frames(s.vol)).map(|f| (f[2], at.dot(f[2]), s.state.slab))
}

/// Which planes changed from `a` to `b`: not for the crosshair moved within one. (Turned within
/// itself a plane does not change either, but is sampled anew: another turns with it, so no
/// harm.)
pub(super) fn moved(a: &[Cut; 3], b: &[Cut; 3]) -> [bool; 3] {
    std::array::from_fn(|k| a[k].0.distance(b[k].0) > 1e-9 || (a[k].1 - b[k].1).abs() > 1e-6 || a[k].2 != b[k].2)
}

impl SegmentationWorkspace {
    /// Whether scan `n`'s view `k` is drawn in full, for a picture of it. (Side by side only.)
    pub(crate) fn drawn_in_full(&self, ctx: &egui::Context, n: usize, k: usize) -> bool {
        let q = &self.scans.pair.quick;
        !q.moved[n][k] && !q.along[n][k] && q.until[n][k] <= ctx.input(|i| i.time)
    }

    /// Before scan `n`'s views are drawn, lent to the workspace: which of them quickly. None with
    /// a shape or a measurement half drawn over them.
    pub(super) fn draw_quickly(&mut self, ctx: &egui::Context, n: usize) {
        let now = ctx.input(|i| i.time);
        let busy = self.sketch.is_some() || self.measure.in_progress();
        let q = &mut self.scans.pair.quick;
        for k in 0..3 {
            if std::mem::take(&mut q.moved[n][k]) | std::mem::take(&mut q.along[n][k]) {
                q.until[n][k] = now + STILL;
            }
            let left = q.until[n][k] - now;
            self.views[k].quick = left > 0.0 && !busy;
            if self.views[k].quick {
                ctx.request_repaint_after(Duration::from_secs_f64(left));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::pair::tests::{beside_middle, centerline, Rig};
    use crate::pair::PairLayout;
    use egui::{vec2, Modifiers, PointerButton};
    use polymix_imaging::SlabMode;

    fn quick(rig: &mut Rig) -> [[bool; 3]; 2] {
        rig.ws.sides().unwrap().map(|s| [0, 1, 2].map(|k| s.views[k].quick))
    }

    #[test]
    fn only_the_scan_that_follows_is_drawn_quickly_and_only_while_it_moves() {
        const NONE: [[bool; 3]; 2] = [[false; 3]; 2];
        for (n, mpr) in [(0, false), (0, true), (1, true)] {
            let mut rig = Rig::paired(PairLayout::Columns);
            rig.ws.set_mpr(mpr);
            let s = rig.ws.state.as_mut().unwrap();
            (s.slab.mode, s.slab.mm) = (SlabMode::Max, 6.0);
            rig.idle(6);
            assert_eq!(quick(&mut rig), NONE);
            // Through the slices: that plane of the other scan, and no other.
            let p = beside_middle(&rig, n, 0);
            rig.wheel(p, 1.0);
            let mut want = NONE;
            want[1 - n][0] = true;
            assert_eq!(quick(&mut rig), want, "scan {} led, mpr {mpr}", n + 1);
            // Full again a moment after.
            rig.idle(3);
            assert_eq!(quick(&mut rig), NONE);
            // Zoom, pan and window cost nothing: never.
            for button in [PointerButton::Secondary, PointerButton::Middle] {
                let (was, until) = (rig.stood(), rig.ws.scans.pair.quick.until[1 - n]);
                rig.drag(p, vec2(12.0, 9.0), button, Modifiers::NONE);
                assert!(rig.stood() != was);
                assert_eq!(rig.ws.scans.pair.quick.until[1 - n], until, "{button:?}");
            }
        }
    }

    #[test]
    fn along_a_vessel_the_view_across_it_is_drawn_in_full() {
        const NONE: [[bool; 3]; 2] = [[false; 3]; 2];
        let mut rig = Rig::paired(PairLayout::Columns);
        centerline(&mut rig);
        rig.ws.show_vessel(true);
        rig.ws.vessels.align = true;
        let s = rig.ws.state.as_mut().unwrap();
        (s.slab.mode, s.slab.mm) = (SlabMode::Max, 6.0);
        let from = rig.ws.vessels.path.as_ref().unwrap().path.length() * 0.3;
        rig.ws.go_along(from);
        rig.idle(6);
        assert_eq!(quick(&mut rig), NONE);
        let across = rig.ws.cross_section().unwrap();
        for step in 1..4 {
            rig.ws.go_along(from + 2.0 * step as f64);
            rig.idle(1);
            let is = quick(&mut rig);
            assert_eq!(is[0], [0, 1, 2].map(|k| k != across), "step {step}");
            assert!(is[1][across], "the scan that follows");
        }
        // Held where it is, as the mouse in the graph does, it is drawn in full again.
        for _ in 0..4 {
            rig.ws.go_along(from + 6.0);
            rig.idle(1);
        }
        assert_eq!(quick(&mut rig), NONE);
    }

    #[test]
    fn a_view_with_a_measurement_half_drawn_stays_full() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.set_mpr(true);
        rig.ws.state.as_mut().unwrap().slab.mode = SlabMode::Max;
        rig.idle(4);
        // The first end of a distance in scan 1, then scan 2 moved by the wheel.
        rig.ws.measure.choose(Some(polymix_imaging::measure::MeasureTool::Ruler));
        rig.idle(1);
        let p = beside_middle(&rig, 0, 0);
        rig.click(p);
        assert!(rig.ws.measure.in_progress());
        let there = beside_middle(&rig, 1, 0);
        let was = rig.state(0).cursor;
        rig.wheel(there, 1.0);
        assert!(rig.state(0).cursor != was);
        assert_eq!(quick(&mut rig), [[false; 3]; 2]);
    }
}

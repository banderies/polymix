//! What is under the pointer in one scan, in the other beside it: a small cross at the same
//! anatomy, and the value there in the status bar.

use super::carry;
use crate::SegmentationWorkspace;
use egui::{vec2, Color32, Stroke};
use glam::DVec3;
use mm_volume::slice::plane_axes;
use polymix_imaging::SlabMode;

impl SegmentationWorkspace {
    /// The other scan (0 or 1) than the one under the pointer, and the same anatomy in its
    /// voxels, as the views are kept; the view it is under too. While their places are linked.
    fn pointer_beside(&self) -> Option<(usize, usize, DVec3)> {
        let pair = &self.scans.pair;
        let (n, plane, v) = pair.hover.filter(|_| self.side_by_side() && pair.linking() && pair.links.place)?;
        let (a, b) = self.scan_pair()?;
        let (here, there) = if n == 0 { (a, b) } else { (b, a) };
        let k = crate::PLANES.iter().position(|p| *p == plane)?;
        Some((1 - n, k, carry(here, v, there, pair.to_other(n, self.scans.pose))))
    }

    /// The cross in the other scan's view of the same plane, where that shows the point: with the
    /// planes not linked it may lie off its slice, and with a placement that shears them they part
    /// away from the crosshair. In the slice, for this, is in either scan's, or in the slab.
    pub(super) fn paint_pointer(&self, ui: &egui::Ui) {
        let Some((o, k, v)) = self.pointer_beside().filter(|_| self.info && !self.pictured()) else { return };
        let Some((_, map)) = self.scans.pair.widgets[o][k].filter(|w| w.1.gap == 0.0) else { return };
        let (at, off) = map.project(v);
        let Some((a, b)) = self.scan_pair() else { return };
        let mm = [a, b].map(|v| v.geometry.spacing[plane_axes(&v.geometry, crate::PLANES[k]).slice]);
        let off = off.abs() * map.oblique.map_or(mm[o], |g| g.px);
        let slab = self.state.as_ref().map(|s| s.slab).filter(|s| s.mode != SlabMode::Off).map_or(0.0, |s| s.mm);
        if off > 0.5 * mm[0].max(mm[1]).max(slab) + 1e-6 {
            return;
        }
        let painter = ui.painter_at(map.rect);
        for stroke in [Stroke::new(3.0, Color32::from_black_alpha(170)), Stroke::new(1.2, Color32::from_rgb(120, 230, 255))] {
            for arm in [vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)] {
                painter.line_segment([at + arm * 3.0, at + arm * 9.0], stroke);
            }
        }
    }

    /// The other scan's value at the pointer, for the status bar (" · scan 2: 145").
    pub(crate) fn value_beside(&self) -> String {
        let Some((o, _, v)) = self.pointer_beside() else { return String::new() };
        let Some(vol) = self.scan_pair().map(|(a, b)| if o == 0 { a } else { b }) else { return String::new() };
        let v = v.round();
        let inside = (0..3).all(|a| v[a] >= 0.0 && v[a] < vol.dims[a] as f64);
        let value = if inside { crate::value_text(vol.get(v.x as usize, v.y as usize, v.z as usize)) } else { "outside".into() };
        format!(" · scan {}: {value}", o + 1)
    }
}

#[cfg(test)]
mod tests {
    use crate::pair::tests::{beside_middle, Rig};
    use crate::pair::PairLayout;
    use egui::{vec2, Key, Pos2};
    use glam::DVec3;

    /// Where the cross is drawn: the middle of its arms.
    fn cross(rig: &Rig) -> Vec<Pos2> {
        let arms: Vec<_> = rig.lines.iter().filter(|l| l.0 == egui::Color32::from_rgb(120, 230, 255)).map(|l| l.1).collect();
        assert!(arms.len() % 4 == 0);
        arms.chunks(4).map(|c| c[0][0] + (c[1][0] - c[0][0]) * 0.5).collect()
    }

    #[test]
    fn the_pointers_place_is_shown_in_the_other_scan_with_its_value() {
        for (layout, mpr) in [(PairLayout::Plane, false), (PairLayout::Columns, false), (PairLayout::Rows, true)] {
            let mut rig = Rig::paired(layout);
            rig.ws.set_mpr(mpr);
            rig.idle(2);
            for n in [0, 1] {
                let p = beside_middle(&rig, n, 0);
                rig.point(p);
                rig.idle(2);
                let at = cross(&rig);
                assert_eq!(at.len(), 1, "scan {}", n + 1);
                // The views look alike: at the same place of the other scan's.
                let there = p - rig.view(n, 0).center() + rig.view(1 - n, 0).center().to_vec2();
                assert!(at[0].distance(there.to_pos2()) < 0.1 + (n as f32) * 0.1, "{at:?} {there}");
                // The value there.
                let (_, _, v) = rig.ws.scans.pair.hover.unwrap();
                let (a, b) = rig.ws.scan_pair().map(|(a, b)| (a.clone(), b.clone())).unwrap();
                let pose = rig.ws.scans.pose;
                let (here, other, to) = if n == 0 { (&a, &b, pose.inverse()) } else { (&b, &a, pose) };
                let w = other.geometry.matrix().inverse().transform_point3(to.transform_point3(here.geometry.world(v))).round();
                let value = format!("scan {}: {}", 2 - n, other.get(w.x as usize, w.y as usize, w.z as usize));
                assert!(rig.texts.iter().any(|t| t.0.contains(&value)), "{value}: {:?}", rig.texts);
            }
            // Over neither, with Info off, and while one moves alone: nothing.
            let p = beside_middle(&rig, 0, 0);
            rig.point(p);
            rig.idle(1);
            assert_eq!(cross(&rig).len(), 1);
            rig.ws.info = false;
            rig.idle(2);
            assert!(cross(&rig).is_empty() && rig.texts.iter().any(|t| t.0.contains("scan 2: ")));
            rig.ws.info = true;
            rig.key(Key::L);
            rig.idle(2);
            assert!(cross(&rig).is_empty() && !rig.texts.iter().any(|t| t.0.contains("scan 2: ")));
            rig.key(Key::L);
            rig.point(Pos2::new(5.0, 5.0));
            rig.idle(2);
            assert!(cross(&rig).is_empty());
        }
    }

    /// A placement that shears tilts the planes a little: the same anatomy is in the slice still.
    #[test]
    fn a_slight_shear_does_not_take_the_cross_away() {
        for mpr in [false, true] {
            let mut rig = Rig::paired(PairLayout::Plane);
            rig.ws.scans.pair.show(PairLayout::Plane, 1);
            rig.ws.set_mpr(mpr);
            // (The planes keep their right angles: 13 mm up or down a sagittal plane they are then
            // 0.33 mm apart, less than half of scan 1's 0.8 mm slices.)
            let mut shear = glam::DMat4::IDENTITY;
            shear.x_axis.z = 0.025;
            rig.ws.scans.set_pose(shear * rig.ws.scans.pose);
            rig.idle(2);
            for (n, up) in [(0, 13.0), (0, -13.0), (1, 13.0), (1, -13.0)] {
                let rect = rig.view(n, 1);
                let s = rig.ws.sides().unwrap().into_iter().nth(n).unwrap();
                let look = s.views[1].sight(s.vol, s.state, rect);
                rig.point(rect.center() + look.cross + vec2(0.0, up * look.ppm));
                rig.idle(2);
                assert_eq!(cross(&rig).len(), 1, "scan {}, {up} mm, mpr {mpr}", n + 1);
            }
        }
        // Planes not linked: on another slice it is not shown.
        let mut rig = Rig::paired(PairLayout::Plane);
        let turn = glam::DMat4::from_axis_angle(DVec3::X, 0.5);
        rig.ws.scans.set_pose(turn * rig.ws.scans.pose);
        rig.ws.scans.pair.set_link("angle", false);
        rig.point(rig.view(0, 0).center() + vec2(5.0, 90.0));
        rig.idle(2);
        assert!(rig.ws.scans.pair.hover.is_some() && cross(&rig).is_empty());
    }

    #[test]
    fn where_the_other_scan_has_nothing_it_says_so() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.scans.set_pose(glam::DMat4::from_translation(DVec3::Z * 200.0));
        rig.idle(2);
        let p = beside_middle(&rig, 0, 0);
        rig.point(p);
        rig.idle(2);
        assert!(cross(&rig).is_empty() && rig.texts.iter().any(|t| t.0.contains("scan 2: outside")), "{:?}", rig.texts);
        // One over the other there is no such thing.
        rig.ws.set_side_by_side(false).unwrap();
        rig.point(p);
        rig.idle(2);
        assert!(!rig.texts.iter().any(|t| t.0.contains("scan 2: ")));
    }
}

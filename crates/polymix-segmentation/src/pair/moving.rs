//! The Move tool with the scans side by side: the image dragged, either one, goes with the
//! pointer, and the other stays as it is. So the same anatomy is brought under both crosshairs.

use super::{carry, same_grid, same_planes, Stand};
use crate::SegmentationWorkspace;
use egui::Pos2;
use glam::{DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use mm_volume::slice::Plane;
use polymix_imaging::{grid_frames, SliceResponse, ViewMap};

/// The scan and the view (index into [`crate::PLANES`]) dragged, and where the pointer was last.
pub(super) type Moving = (usize, usize, Pos2);

impl SegmentationWorkspace {
    /// The Move tool in the views of scan `n`, lent to the workspace: a left drag moves its image,
    /// ⇧ + drag turns it about its crosshair.
    pub(super) fn pair_move(&mut self, ctx: &egui::Context, vol: &LoadedVolume, n: usize, responses: &[(Plane, SliceResponse)]) {
        let (pressed, pos, shift) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.latest_pos(), i.modifiers.shift));
        let Some(p) = pos else { return };
        for (k, r) in responses.iter().filter_map(|(plane, r)| Some((crate::PLANES.iter().position(|p| p == plane)?, r))) {
            match self.scans.pair.moving {
                None if pressed && r.left_drag_voxel.is_some() => {
                    self.scans.pair.moving = Some((n, k, p));
                    // (The placement's fields leave the undo step open meanwhile.)
                    self.scans.drag = Some((k, DVec3::ZERO));
                    if shift && !self.scans.pair.links.angle {
                        self.say("To turn a scan, link the plane angle first (Linked ▾): each shows its own slices now", true);
                    }
                }
                Some((m, j, from)) if (m, j) == (n, k) && from != p => {
                    self.scans.pair.moving = Some((n, k, p));
                    if let Some(step) = self.move_step(vol, &r.map, [from, p], shift) {
                        self.move_image(n, step);
                        ctx.request_repaint();
                    }
                }
                _ => {}
            }
        }
    }

    /// The motion of the image drawn as `map` that takes what is under the first point to the
    /// second (its own world, mm).
    fn move_step(&self, vol: &LoadedVolume, map: &ViewMap, at: [Pos2; 2], turn: bool) -> Option<DMat4> {
        let g = &vol.geometry;
        let [a, b] = at.map(|p| g.world(map.voxel_at(p)));
        if !turn {
            return Some(DMat4::from_translation(b - a));
        }
        let k = crate::PLANES.iter().position(|p| *p == map.plane)?;
        let normal = map.oblique.map_or_else(|| grid_frames(vol)[k], |o| o.frame)[2];
        let centre = g.world(self.state.as_ref()?.shown());
        crate::scans::turn_step(centre, normal, a, b).filter(|_| self.scans.pair.links.angle)
    }

    /// Place the scans as when the image of scan `n` moves by `step` (its world) under its
    /// crosshair, from how they are shown: a difference kept between them goes into the placement.
    fn move_image(&mut self, n: usize, step: DMat4) {
        if self.vessels.following.is_some() {
            self.stop_following("Stopped following the vessel: its scan is being moved");
        }
        let pose = DMat4::from_translation(self.scans.pair.offset) * self.scans.pose;
        self.scans.adjust(if n == 1 { pose * step } else { step.inverse() * pose });
        self.stay(1 - n);
    }

    /// Scan `1 - still`'s views as the placement now has them, seen from scan `still`'s, which do
    /// not change (not even to slices of its own, as [`Self::link`] would have them).
    fn stay(&mut self, still: usize) {
        let pose = self.scans.pose;
        let pair = &mut self.scans.pair;
        (pair.offset, pair.strayed) = (DVec3::ZERO, false);
        let (to, angle, rects) = (pair.to_other(still, pose), pair.links.angle, pair.rects[1 - still]);
        let Some([a, b]) = self.sides() else { return };
        let (l, o) = if still == 0 { (a, b) } else { (b, a) };
        let cut = super::quick::cuts(&o);
        let seen = [0, 1, 2].map(|k| rects[k].is_positive().then(|| o.views[k].sight(o.vol, o.state, rects[k])));
        if angle {
            let frames = l.state.frames.unwrap_or_else(|| grid_frames(l.vol)).map(|f| crate::scans::carried(f, &to));
            let own = l.state.frames.is_none() && same_grid(l.vol, o.vol, to) && same_planes(&frames, &grid_frames(o.vol), 1e-3);
            o.state.frames = (!own).then_some(frames);
            o.state.resliced = !own && !o.state.mpr;
        }
        o.state.cursor = carry(l.vol, l.state.shown(), o.vol, to);
        for (k, s) in seen.into_iter().enumerate() {
            if let Some(s) = s {
                o.views[k].look_at(o.vol, o.state, rects[k], s);
            }
        }
        let moved = super::quick::moved(&cut, &super::quick::cuts(&o));
        self.scans.pair.quick.led(1 - still, moved);
        let stood = self.sides().map(|sides| sides.map(|s| Stand::of(s.state, s.views)));
        let pair = &mut self.scans.pair;
        (pair.stood, pair.pose) = (stood, pose);
    }

    /// The button is up (or another joined it, or the tool was put away): that was one step to
    /// undo, and the scan in use shows its own slices again.
    pub(super) fn end_move(&mut self, ctx: &egui::Context) {
        let held = ctx.input(|i| i.pointer.primary_down() && !i.pointer.secondary_down() && !i.pointer.middle_down());
        if self.scans.pair.moving.is_none() || (held && self.moving()) {
            return;
        }
        self.scans.pair.moving = None;
        self.scans.drag = None;
        self.scans.adjusting = false;
        self.scans.pair.stood = None;
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{Look, Stage};
    use crate::pair::tests::{beside_middle, Rig};
    use crate::pair::PairLayout;
    use egui::{vec2, Event, Key, Modifiers, PointerButton, Rect, Vec2};

    fn send(rig: &mut Rig, shift: bool, e: Event) {
        rig.frame(vec![Event::ModifiersChanged(if shift { Modifiers::SHIFT } else { Modifiers::NONE }), e]);
    }

    fn press(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
    }

    /// Pressed at `from` and moved by `by`, the button still down.
    fn hold(rig: &mut Rig, shift: bool, from: Pos2, by: Vec2) {
        rig.point(from);
        send(rig, shift, press(from, true));
        for k in 1..=4 {
            send(rig, shift, Event::PointerMoved(from + by * (k as f32 / 4.0)));
        }
        rig.idle(1);
    }

    fn let_go(rig: &mut Rig, p: Pos2) {
        send(rig, false, press(p, false));
        rig.idle(3);
    }

    /// The point of scan `n`'s image (its world) drawn at `p` in plane `k`, and its view's map.
    fn under(rig: &mut Rig, n: usize, k: usize, p: Pos2) -> (DVec3, ViewMap) {
        let rect = rig.view(n, k);
        let s = rig.ws.sides().unwrap().into_iter().nth(n).unwrap();
        let map = s.views[k].map_now(s.vol, s.state, rect);
        (s.vol.geometry.world(map.voxel_at(p)), map)
    }

    fn drawn_at(rig: &mut Rig, n: usize, k: usize, w: DVec3) -> Pos2 {
        let map = under(rig, n, k, Pos2::ZERO).1;
        let s = rig.ws.sides().unwrap().into_iter().nth(n).unwrap();
        map.project(s.vol.geometry.matrix().inverse().transform_point3(w)).0
    }

    #[test]
    fn the_image_dragged_goes_with_the_pointer_and_the_other_stays() {
        for (in_use, n, mpr, turned, shift) in (0..32).map(|b| (b & 1, b >> 1 & 1, b & 4 > 0, b & 8 > 0, b & 16 > 0)).filter(|c| c.2 || !c.3) {
            let what = format!("scan {} in use, {} dragged, mpr {mpr} {turned}, ⇧ {shift}", in_use + 1, n + 1);
            let mut rig = Rig::paired(PairLayout::Columns);
            if in_use == 1 {
                rig.ws.activate_other().unwrap();
            }
            rig.ws.set_mpr(mpr);
            if turned {
                let vol = rig.ws.volume.clone().unwrap();
                rig.ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(grid_frames(&vol), 0, 0.3));
            }
            rig.ws.scans.move_tool = true;
            rig.idle(3);
            let k = 1;
            let from = beside_middle(&rig, n, k);
            let by = if shift { vec2(-9.0, 21.0) } else { vec2(26.0, -17.0) };
            let (w, _) = under(&mut rig, n, k, from);
            let (before, pose, undo) = (rig.stood(), rig.ws.scans.pose, rig.ws.scans.undo.len());
            let there = |rig: &mut Rig| rig.ws.sides().unwrap().map(|s| (0..3).map(|k| s.views[k].map_now(s.vol, s.state, Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0)))).collect::<Vec<_>>());
            let maps = there(&mut rig);
            hold(&mut rig, shift, from, by);
            assert!(rig.stood()[1 - n] == before[1 - n] && there(&mut rig)[1 - n] == maps[1 - n], "the other stays: {what}");
            assert!(rig.ws.scans.pose != pose && rig.ws.in_use() == in_use, "{what}");
            let at = drawn_at(&mut rig, n, k, w);
            if shift {
                // Turned about its crosshair, by as much as the pointer went round it.
                let cross = crosshair(&mut rig, n, k);
                assert!(((at - cross).angle() - (from + by - cross).angle()).abs() < 0.02 && ((at - cross).length() - (from - cross).length()).abs() < 1.0, "{what}: {at} {from}");
            } else {
                assert!(at.distance(from + by) < 1.0, "{what}: {at} for {}", from + by);
            }
            assert!(rig.apart() < 1e-6, "{what}");
            rig.alike(&what);
            let placed = rig.ws.scans.pose;
            let_go(&mut rig, from + by);
            // Let go: placed as it was, the scan in use on its own slices again, one step to undo.
            assert!(rig.ws.scans.pose == placed && rig.apart() < 1e-6, "{what}");
            rig.alike(&what);
            assert!(rig.state(0).mpr == mpr && rig.state(1).mpr == mpr);
            if !mpr {
                assert!(rig.state(in_use).frames.is_none() && rig.state(1 - in_use).resliced, "{what}");
            }
            assert_eq!(rig.ws.scans.undo.len(), undo + 1, "{what}");
            assert!(rig.ws.scans.undo_pose() && rig.ws.scans.pose == pose);
            assert_eq!(rig.ws.in_use(), in_use);
        }
    }

    fn crosshair(rig: &mut Rig, n: usize, k: usize) -> Pos2 {
        let map = under(rig, n, k, Pos2::ZERO).1;
        map.project(rig.state(n).shown()).0
    }

    #[test]
    fn two_drags_are_two_steps_and_a_click_is_none() {
        // (With the placement's fields shown, which end the steps they make.)
        let mut rig = Rig::new(Look::Stages);
        rig.ws.look.stage = Stage::Align;
        rig.ws.set_side_by_side(true).unwrap();
        rig.ws.scans.move_tool = true;
        rig.idle(3);
        assert!(rig.texts.iter().any(|t| t.0 == "Shift"), "the fields are there");
        let undo = rig.ws.scans.undo.len();
        for (step, n) in [(1, 1), (2, 0)] {
            let p = beside_middle(&rig, n, 0);
            hold(&mut rig, false, p, vec2(20.0, 10.0));
            let_go(&mut rig, p + vec2(20.0, 10.0));
            assert_eq!(rig.ws.scans.undo.len(), undo + step);
        }
        let was = (rig.ws.scans.pose, rig.stood());
        let p = beside_middle(&rig, 1, 0);
        rig.click(p);
        assert!(rig.ws.scans.pose == was.0 && rig.ws.scans.undo.len() == undo + 2 && rig.ws.in_use() == 0);
        // The wheel and the right button look around as ever.
        rig.wheel(p, 1.0);
        rig.drag(p, vec2(15.0, 5.0), PointerButton::Secondary, Modifiers::NONE);
        assert!(rig.stood() != was.1 && rig.ws.scans.pose == was.0 && rig.apart() < 1e-6);
        // Past the image and back; then another button ends it.
        hold(&mut rig, false, p, vec2(4000.0, 0.0));
        send(&mut rig, false, Event::PointerMoved(p));
        rig.idle(1);
        assert!(rig.ws.scans.pose.abs_diff_eq(was.0, 1e-6), "back where it was");
        send(&mut rig, false, Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed: true, modifiers: Modifiers::NONE });
        send(&mut rig, false, Event::PointerMoved(p + vec2(30.0, 0.0)));
        assert!(rig.ws.scans.pose.abs_diff_eq(was.0, 1e-6) && rig.ws.scans.pair.moving.is_none());
        send(&mut rig, false, Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed: false, modifiers: Modifiers::NONE });
        let_go(&mut rig, p);
        rig.key(Key::Escape);
        assert!(!rig.ws.scans.move_tool);
    }

    /// What is seen is where it starts from: scans kept apart, linked or not.
    #[test]
    fn a_difference_kept_goes_into_the_placement() {
        for linked in [true, false] {
            let mut rig = Rig::paired(PairLayout::Plane);
            rig.key(Key::L);
            let p = beside_middle(&rig, 1, 0);
            rig.wheel(p, 4.0);
            if linked {
                rig.key(Key::L);
            }
            rig.idle(2);
            assert!(rig.apart() > 1.0 && rig.ws.scans.pair.linked == linked);
            let (pose, still) = (rig.ws.scans.pose, rig.stood()[0]);
            rig.ws.message = None;
            rig.ws.scans.move_tool = true;
            let w = under(&mut rig, 1, 0, p).0;
            hold(&mut rig, false, p, vec2(24.0, 13.0));
            assert!(rig.stood()[0] == still && rig.apart() < 1e-6, "{}", rig.apart());
            assert!(drawn_at(&mut rig, 1, 0, w).distance(p + vec2(24.0, 13.0)) < 1.0);
            let_go(&mut rig, p + vec2(24.0, 13.0));
            assert!(rig.apart() < 1e-6 && rig.ws.scans.pair.apart().is_none() && rig.ws.message.is_none(), "{:?}", rig.ws.message);
            assert!(rig.ws.scans.undo_pose() && rig.ws.scans.pose == pose, "in one step");
        }
    }

    #[test]
    fn turning_needs_the_angle_linked() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.scans.pair.set_link("angle", false);
        rig.ws.scans.move_tool = true;
        rig.idle(2);
        let (p, pose) = (beside_middle(&rig, 1, 0), rig.ws.scans.pose);
        hold(&mut rig, true, p, vec2(-10.0, 20.0));
        let_go(&mut rig, p + vec2(-10.0, 20.0));
        assert!(rig.ws.scans.pose == pose && rig.ws.message.as_ref().unwrap().0.contains("link the plane angle"));
        // Shifted, each on its own slices still.
        hold(&mut rig, false, p, vec2(-10.0, 20.0));
        let_go(&mut rig, p + vec2(-10.0, 20.0));
        assert!(rig.ws.scans.pose != pose && rig.state(0).frames.is_none() && rig.state(1).frames.is_none());
    }
}

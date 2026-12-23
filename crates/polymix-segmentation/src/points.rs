//! The points placed in the views for the tools that work from them — the seeds of Threshold
//! grow and Select part, the points of Guided vessel, Draw tube and Surface cut, the ends of the
//! centerline, and the landmarks matched between two scans — once they are there: a press on one
//! selects it, a drag moves it, a right click, Backspace or Delete deletes it.

use crate::SegmentationWorkspace;
use egui::Pos2;
use glam::DVec3;
use mm_volume::slice::Plane;
use mm_volume::load::LoadedVolume;
use polymix_imaging::{SliceResponse, ViewMap};

/// Which points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Set {
    /// The effect's (`SegmentationWorkspace::markers`).
    Markers,
    /// The centerline's ends.
    Ends,
    /// The landmarks marked in the scan in the views, to match the other's. They are deleted
    /// with their match: the pairs go by their order.
    Matches,
}

/// How near the pointer has to be (screen points), and how near the slice (in slices): one that
/// shows faintly from another slice does not keep a new one from being placed over it.
const NEAR: f32 = 8.0;
pub(crate) const ON_SLICE: f64 = 0.5;
/// A press that moves less than this is a click.
const STILL: f32 = 4.0;

#[derive(Clone, Debug)]
struct Held {
    set: Set,
    index: usize,
    /// The slice view it is dragged in (`None`: the 3D view).
    map: Option<ViewMap>,
    press: Pos2,
    /// From the press to where the point was drawn (3D view).
    beside: egui::Vec2,
    was: DVec3,
    /// Where it is drawn now: it takes effect when the button is let go (a region grown from
    /// it is not worked out anew all along the way).
    at: DVec3,
    moved: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Points {
    /// The view the pointer was over.
    over: Option<ViewMap>,
    over_3d: bool,
    hot: Option<(Set, usize)>,
    /// It is under the pointer in the 3D view.
    hot_3d: bool,
    selected: Option<(Set, usize)>,
    /// A view shows the one selected.
    seen: bool,
    /// The measurement selected last: one selected since takes the selection from the points.
    measured: Option<usize>,
    held: Option<Held>,
    /// The pointer is on the other scan's landmark (a ring).
    ring: bool,
    /// The right click this frame was a point's.
    pub took_right_click: bool,
}

impl Points {
    /// Points were taken out elsewhere: what is held by its number is let go.
    pub fn forget(&mut self) {
        (self.hot, self.selected, self.held) = (None, None, None);
    }

    /// The one under the pointer is not lit up in this frame.
    pub fn unlit(&mut self) {
        self.hot = None;
    }

    /// The pointer is over this view: of the scan just taken for the tools, whose points are to
    /// be found in the frame it was pressed in.
    pub fn enter(&mut self, map: ViewMap) {
        self.over = Some(map);
    }

    /// The pointer is on a point, or drags one.
    pub fn busy(&self) -> bool {
        self.hot.is_some() || self.held.is_some()
    }

    pub fn mouse_hint(&self) -> Option<&'static str> {
        let Some(set) = self.held.as_ref().map(|h| h.set).or(self.hot.map(|h| h.0)) else {
            return self.ring.then_some("The other scan's point · Click: put the crosshair here, to mark its match · Right-click: delete it in both scans");
        };
        Some(match set {
            Set::Markers | Set::Ends => "Click: select the point (Backspace deletes it) · Drag: move it · Right-click: delete it",
            Set::Matches => "Click: select the point · Drag: move it in this scan · Right-click or, once selected, Backspace: delete it in both scans",
        })
    }

    /// The pointer is on a point in the 3D view, or drags one there: the camera stays.
    pub fn in_3d(&self) -> bool {
        self.held.as_ref().map_or(self.hot.is_some() && self.hot_3d, |h| h.map.is_none())
    }

    /// Where the point dragged in the 3D view is to go: what is under this place in the view.
    pub fn aim_3d(&mut self, ctx: &egui::Context) -> Option<Pos2> {
        let h = self.held.as_mut().filter(|h| h.map.is_none())?;
        let p = ctx.input(|i| i.pointer.latest_pos())?;
        h.moved |= p.distance(h.press) > STILL;
        h.moved.then_some(p + h.beside)
    }

    /// Where point `k` of `set`, kept at `p`, is drawn, and how much it stands out: 1 selected,
    /// less under the pointer, 0 neither.
    pub fn shown(&self, set: Set, k: usize, p: DVec3) -> (DVec3, f32) {
        let held = self.held.as_ref().filter(|h| (h.set, h.index) == (set, k));
        let out = if held.is_some() || self.selected == Some((set, k)) { 1.0 } else if self.hot == Some((set, k)) { 0.45 } else { 0.0 };
        (held.map_or(p, |h| h.at), out)
    }
}

/// The ring around a point that stands out.
pub(crate) fn ring(painter: &egui::Painter, at: Pos2, r: f32, out: f32) {
    if out > 0.0 {
        painter.circle_stroke(at, r + 2.5, egui::Stroke::new(3.0, egui::Color32::from_black_alpha((140.0 * out) as u8)));
        painter.circle_stroke(at, r + 2.5, egui::Stroke::new(1.5, egui::Color32::from_white_alpha((255.0 * out) as u8)));
    }
}

impl SegmentationWorkspace {
    /// The points the pointer works on now.
    fn point_sets(&self) -> &'static [Set] {
        if self.running.is_some() || (self.scans.move_tool && self.scans.other.is_some()) {
            &[]
        } else if self.vessels.placing {
            &[Set::Ends]
        } else if self.measure.tool.is_some() {
            &[]
        } else if let Some(e) = self.effect.filter(|e| e.takes_points() || self.settings.as_ref().is_some_and(|s| s.takes_left_button(*e))) {
            if e.takes_points() { &[Set::Markers] } else { &[] }
        } else if self.info {
            // Not being placed, they are there to be moved all the same (where they show).
            &[Set::Matches, Set::Ends]
        } else {
            &[]
        }
    }

    /// Where the points of `set` are, in voxels of the scan in the views.
    fn points_of(&self, set: Set) -> Vec<DVec3> {
        match set {
            Set::Markers => self.markers.clone(),
            Set::Ends => self.vessels.ends.clone(),
            Set::Matches => self.match_points(self.scans.editing_second as usize),
        }
    }

    fn move_point(&mut self, set: Set, k: usize, v: DVec3) {
        let p = match set {
            Set::Markers => self.markers.get_mut(k),
            Set::Ends => self.vessels.ends.get_mut(k),
            Set::Matches => self.scans.points[self.scans.editing_second as usize].get_mut(k),
        };
        let world = |vol: &std::sync::Arc<LoadedVolume>| vol.geometry.world(v);
        if let (Some(p), Some(v)) = (p, if set == Set::Matches { self.volume.as_ref().map(world) } else { Some(v) }) {
            *p = v;
        }
    }

    /// Place a point of the effect, or an end of the centerline (selected then).
    pub(crate) fn place_point(&mut self, set: Set, v: DVec3) {
        let points = match set {
            Set::Markers => &mut self.markers,
            Set::Ends => &mut self.vessels.ends,
            // (Added at the crosshair: `add_match_point`.)
            Set::Matches => return,
        };
        points.push(v);
        let k = points.len() - 1;
        self.select_point(Some((set, k)));
    }

    /// One selection at a time: a point's or a measurement's.
    pub(crate) fn select_point(&mut self, p: Option<(Set, usize)>) {
        self.points.selected = p;
        if p.is_some() {
            self.measure.deselect();
            self.points.measured = None;
        }
    }

    fn delete_point(&mut self, set: Set, k: usize) {
        match set {
            Set::Markers if k < self.markers.len() => drop(self.markers.remove(k)),
            Set::Ends if k < self.vessels.ends.len() => drop(self.vessels.ends.remove(k)),
            Set::Matches => {
                let r = self.remove_match_point(k);
                self.say_result(r);
            }
            _ => {}
        }
        self.points.forget();
    }

    fn point_at(&self, map: &ViewMap, p: Pos2) -> Option<(Set, usize)> {
        let of = |&set: &Set| {
            let near = move |(k, v): (usize, DVec3)| {
                let (at, off) = map.project(v);
                let d = at.distance(p);
                (off.abs() <= ON_SLICE && d <= NEAR).then_some(((set, k), d))
            };
            self.points_of(set).into_iter().enumerate().filter_map(near)
        };
        self.point_sets().iter().flat_map(of).min_by(|a, b| a.1.total_cmp(&b.1)).map(|n| n.0)
    }

    /// The number of the other scan's landmark at `p`, drawn as a ring. A click passes it by:
    /// the crosshair goes there, to mark its match. A right click deletes the pair.
    fn ring_at(&self, p: Pos2, project: impl Fn(DVec3) -> Option<Pos2>) -> Option<usize> {
        if !self.point_sets().contains(&Set::Matches) {
            return None;
        }
        let near = |(k, v): (usize, DVec3)| project(v).map(|at| (k, at.distance(p))).filter(|n| n.1 <= NEAR);
        self.match_points(!self.scans.editing_second as usize).into_iter().enumerate().filter_map(near).min_by(|a, b| a.1.total_cmp(&b.1)).map(|n| n.0)
    }

    fn ring_on(&self, map: &ViewMap, p: Pos2) -> Option<usize> {
        self.ring_at(p, |v| Some(map.project(v)).filter(|n| n.1.abs() <= ON_SLICE).map(|n| n.0))
    }

    /// `p` is on the handle that moves the MPR planes' centre, which goes before a point that is
    /// only there to be moved: a landmark just added lies right under it.
    fn on_centre(&self, map: &ViewMap, p: Pos2) -> bool {
        let Some(s) = self.state.as_ref().filter(|s| s.mpr && self.crosshair && self.info) else { return false };
        let placing = self.vessels.placing || self.effect.is_some_and(|e| e.takes_points());
        !placing && map.project(s.cursor).0.distance(p) <= polymix_imaging::mpr::NEAR_CENTRE
    }

    /// The matched points can be moved in the views now: no tool has the mouse, and they show.
    pub(crate) fn matches_free(&self) -> bool {
        self.point_sets().contains(&Set::Matches)
    }

    /// The point drawn nearest to `p` in the 3D view in `rect`.
    fn point_at_3d(&self, rect: egui::Rect, p: Pos2) -> Option<((Set, usize), Pos2)> {
        let project = self.view3d.projector(self.volume.as_ref()?, rect);
        let mut nearest: Option<((Set, usize), Pos2)> = None;
        for &set in self.point_sets() {
            for (k, v) in self.points_of(set).into_iter().enumerate() {
                if let Some(at) = project(v).filter(|at| at.distance(p) <= nearest.map_or(NEAR, |n| n.1.distance(p))) {
                    nearest = Some(((set, k), at));
                }
            }
        }
        nearest
    }

    /// Before the views are drawn: what is under the pointer, and the keys that delete the
    /// point selected.
    pub(crate) fn points_before(&mut self, ctx: &egui::Context) {
        self.points.took_right_click = false;
        let sets = self.point_sets();
        if sets.is_empty() {
            self.points = Points::default();
            return;
        }
        let counts: Vec<(Set, usize)> = sets.iter().map(|&s| (s, self.points_of(s).len())).collect();
        let there = |s: &(Set, usize)| counts.iter().any(|(set, n)| s.0 == *set && s.1 < *n);
        self.points.selected = self.points.selected.filter(there);
        self.points.hot = self.points.hot.filter(there);
        let measured = self.measure.selected();
        if measured.is_some() && measured != self.points.measured {
            self.points.selected = None;
        }
        self.points.measured = measured;
        let rect_3d = self.rects[1];
        if self.points.held.as_ref().is_some_and(|h| !there(&(h.set, h.index)) || (h.map.is_none() && !rect_3d.is_positive())) {
            self.points.held = None;
        }
        if self.points.held.is_none() && ctx.input(|i| !i.pointer.any_down() || i.pointer.any_pressed()) {
            let p = ctx.pointer_hover_pos().filter(|_| !ctx.input(|i| i.modifiers.any()));
            let over = self.points.over.zip(p).filter(|(m, p)| m.rect.contains(*p));
            self.points.hot = over.and_then(|(m, p)| self.point_at(&m, p).filter(|_| !self.on_centre(&m, p)));
            self.points.ring = self.points.hot.is_none() && !self.measure.on_one() && over.is_some_and(|(m, p)| self.ring_on(&m, p).is_some());
            self.points.hot_3d = false;
            if let Some(p) = p.filter(|p| self.points.over_3d && rect_3d.contains(*p)) {
                self.points.hot = self.point_at_3d(rect_3d, p).map(|n| n.0);
                self.points.hot_3d = self.points.hot.is_some();
            }
        }
        if let Some((set, k)) = self.points.selected.filter(|_| self.points.seen && self.points.held.is_none()) {
            use egui::{Key, Modifiers};
            if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Backspace) | i.consume_key(Modifiers::NONE, Key::Delete)) {
                self.delete_point(set, k);
            }
        }
    }

    /// A right click in the views deletes the point it is on, or the pair of the other scan's
    /// landmark. Whether it was on one.
    fn right_click(&mut self, responses: &[(Plane, SliceResponse)]) -> bool {
        let right = responses.iter().filter(|(_, r)| r.response.secondary_clicked()).find_map(|(_, r)| Some((r.map, r.response.interact_pointer_pos()?)));
        let Some((m, p)) = right else { return false };
        // (A measurement there is what the pointer is on: the click is its menu's.)
        let ring = || self.ring_on(&m, p).filter(|_| !self.measure.on_one()).map(|k| (Set::Matches, k));
        let on = self.point_at(&m, p).or_else(ring);
        match on {
            Some((set, k)) => self.delete_point(set, k),
            None => self.points.selected = None,
        }
        on.is_some()
    }

    /// The mouse on the points of the scan beside the one in use, lent to the workspace: a right
    /// click works there too, and a press takes hold of one ([`Points::enter`]). Whether a right
    /// click was theirs.
    pub(crate) fn points_beside(&mut self, responses: &[(Plane, SliceResponse)]) -> bool {
        // (Not with a tool in hand: the first press there only takes the scan, and seeds show on the
        // scan in use alone.)
        if !self.matches_free() || self.scans.other.as_ref().is_some_and(|o| o.vessels.placing) {
            return false;
        }
        let on = |(_, r): &(Plane, SliceResponse)| r.response.hover_pos().is_some_and(|p| self.point_at(&r.map, p).is_some());
        if let Some((_, r)) = responses.iter().find(|r| on(r)) {
            r.response.ctx.set_cursor_icon(egui::CursorIcon::Grab);
        }
        self.right_click(responses)
    }

    /// The buttons over the points, before any tool gets what the views say of them: a click or
    /// drag on a point is taken out of `responses`.
    pub(crate) fn points_input(&mut self, vol: &LoadedVolume, responses: &mut [(Plane, SliceResponse)]) {
        self.points.seen = self.points.selected.is_some() && self.rects[1].is_positive();
        self.points.over = responses.iter().find(|(_, r)| r.response.hovered()).map(|(_, r)| r.map);
        let Some(ctx) = responses.first().map(|(_, r)| r.response.ctx.clone()).filter(|_| !self.point_sets().is_empty()) else { return };
        self.points.took_right_click = self.right_click(responses);
        let (pressed, down, others, latest) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down(), i.pointer.latest_pos()));
        if pressed && !others {
            // (Pressed and let go within one frame, a tap is a click only.)
            let on = |r: &SliceResponse| r.response.is_pointer_button_down_on() || r.response.clicked();
            if let Some((map, p)) = responses.iter().filter(|(_, r)| on(r)).find_map(|(_, r)| Some((r.map, r.response.interact_pointer_pos()?))) {
                self.hold(Some(map), p, egui::Vec2::ZERO);
            }
        }
        let here = self.points.held.as_ref().is_some_and(|h| h.map.is_some());
        if others && here {
            self.points.held = None;
            // A window / level drag after all: the point stays, and no tool takes up the drag.
            self.press_again = true;
        }
        if let Some((h, map)) = self.points.held.as_mut().and_then(|h| h.map.map(|m| (h, m))) {
            if let Some(p) = latest.filter(|p| map.on_image(*p)) {
                h.moved |= p.distance(h.press) > STILL;
                if h.moved {
                    let last = DVec3::from(vol.dims.map(|n| n as f64 - 1.0));
                    h.at = (h.was + map.voxel_at(p) - map.voxel_at(h.press)).clamp(DVec3::ZERO, last);
                }
            }
            if !down {
                self.let_go();
            }
            for (_, r) in responses.iter_mut() {
                (r.clicked_voxel, r.left_drag_voxel) = (None, None);
            }
        }
        let maps: Vec<ViewMap> = responses.iter().map(|(_, r)| r.map).collect();
        self.points.seen |= self.points.selected.is_some_and(|(set, k)| self.points_of(set).get(k).is_some_and(|&v| maps.iter().any(|m| m.project(v).1.abs() <= ON_SLICE)));
        if self.points.busy() && self.points.over.is_some() {
            ctx.set_cursor_icon(if self.points.held.is_some() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
        }
    }

    /// A press in a view: it selects the point under it, or none, and takes hold of it.
    fn hold(&mut self, map: Option<ViewMap>, press: Pos2, beside: egui::Vec2) {
        self.select_point(self.points.hot);
        if let Some((set, index)) = self.points.hot {
            if let Some(&was) = self.points_of(set).get(index) {
                self.points.held = Some(Held { set, index, map, press, beside, was, at: was, moved: false });
            }
        }
    }

    fn let_go(&mut self) {
        let Some(h) = self.points.held.take() else { return };
        if h.moved {
            self.move_point(h.set, h.index, h.at);
        }
    }

    /// The buttons over the points in the 3D view, whose response is `r`; `under` is the voxel
    /// shown where the one dragged is to go ([`Points::aim_3d`]). Whether the click was theirs.
    pub(crate) fn points_input_3d(&mut self, r: &egui::Response, under: Option<DVec3>) -> bool {
        self.points.over_3d = r.hovered();
        if self.point_sets().is_empty() {
            return false;
        }
        let pos = r.interact_pointer_pos();
        if let Some(p) = pos.filter(|_| r.secondary_clicked()) {
            let ring = || self.ring_at(p, self.view3d.projector(self.volume.as_ref()?, r.rect)).map(|k| (Set::Matches, k));
            match self.point_at_3d(r.rect, p).map(|n| n.0).or_else(ring) {
                Some((set, k)) => self.delete_point(set, k),
                None => self.points.selected = None,
            }
            return true;
        }
        let (pressed, down, others) = r.ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down()));
        if let Some(p) = pos.filter(|_| pressed && !others && (r.is_pointer_button_down_on() || r.clicked())) {
            let beside = self.point_at_3d(r.rect, p).map_or(egui::Vec2::ZERO, |(_, at)| at - p);
            self.points.hot = self.points.hot.filter(|_| self.points.hot_3d);
            self.hold(None, p, beside);
        }
        if self.points.in_3d() && self.points.held.is_none() && r.hovered() {
            r.ctx.set_cursor_icon(egui::CursorIcon::Grab);
        }
        let Some(h) = self.points.held.as_mut().filter(|h| h.map.is_none()) else { return false };
        if others {
            self.points.held = None;
            return true;
        }
        h.at = under.unwrap_or(h.at);
        r.ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
        if !down {
            self.let_go();
        }
        true
    }

    /// The points over the 3D view in `rect`.
    pub(crate) fn paint_points_3d(&self, ui: &egui::Ui, vol: &LoadedVolume, rect: egui::Rect) {
        let project = self.view3d.projector(vol, rect);
        let painter = ui.painter_at(rect);
        let ends: &[DVec3] = if self.info_shown() { &self.vessels.ends } else { &[] };
        for (set, points) in [(Set::Markers, &self.markers[..]), (Set::Ends, ends)] {
            for (k, p) in points.iter().enumerate() {
                let (p, out) = self.points.shown(set, k, *p);
                if let Some(at) = project(p) {
                    ring(&painter, at, 4.0, out);
                    painter.circle_filled(at, 4.0, crate::sketch::LINE);
                }
            }
        }
        if self.info_shown() {
            self.paint_matches(|v, draw| {
                if let Some(at) = project(v) {
                    draw(&painter, at, true);
                }
            });
        }
    }
}

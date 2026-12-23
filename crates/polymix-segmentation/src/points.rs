//! The points clicked in the slice views for the tools that work from them — the seeds of
//! Threshold grow and Select part, the points of Guided vessel, Draw tube and Surface cut, and
//! the ends of the centerline — once they are there: a press on one selects it, a drag moves
//! it, a right click, Backspace or Delete deletes it.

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
}

/// How near the pointer has to be (screen points), and how near the slice (in slices): one that
/// shows faintly from another slice does not keep a new one from being placed over it.
const NEAR: f32 = 8.0;
const ON_SLICE: f64 = 0.5;
/// A press that moves less than this is a click.
const STILL: f32 = 4.0;

#[derive(Clone, Debug)]
struct Held {
    set: Set,
    index: usize,
    map: ViewMap,
    press: Pos2,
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
    hot: Option<(Set, usize)>,
    selected: Option<(Set, usize)>,
    /// A view shows the one selected.
    seen: bool,
    held: Option<Held>,
    /// The right click this frame was a point's.
    pub took_right_click: bool,
}

impl Points {
    /// The pointer is on a point, or drags one.
    pub fn busy(&self) -> bool {
        self.hot.is_some() || self.held.is_some()
    }

    pub fn mouse_hint(&self) -> Option<&'static str> {
        self.busy().then_some("Drag: move the point · Right-click or Backspace: delete it")
    }

    /// Where point `k` of `set`, kept at `p`, is drawn, and whether it stands out (selected or
    /// under the pointer).
    pub fn shown(&self, set: Set, k: usize, p: DVec3) -> (DVec3, bool) {
        let held = self.held.as_ref().filter(|h| (h.set, h.index) == (set, k));
        (held.map_or(p, |h| h.at), held.is_some() || self.hot == Some((set, k)) || self.selected == Some((set, k)))
    }
}

/// The ring around a point that stands out.
pub(crate) fn ring(painter: &egui::Painter, at: Pos2, r: f32) {
    painter.circle_stroke(at, r + 2.5, egui::Stroke::new(3.0, egui::Color32::from_black_alpha(140)));
    painter.circle_stroke(at, r + 2.5, egui::Stroke::new(1.5, egui::Color32::WHITE));
}

impl SegmentationWorkspace {
    /// The points the pointer works on now.
    fn point_set(&self) -> Option<Set> {
        if self.running.is_some() || (self.scans.move_tool && self.scans.other.is_some()) {
            None
        } else if self.vessels.placing {
            Some(Set::Ends)
        } else if self.measure.tool.is_some() {
            None
        } else if let Some(e) = self.effect.filter(|e| e.takes_points() || self.settings.as_ref().is_some_and(|s| s.takes_left_button(*e))) {
            e.takes_points().then_some(Set::Markers)
        } else {
            // Not being placed, they are there to be moved all the same (where they show).
            self.info.then_some(Set::Ends)
        }
    }

    fn points_mut(&mut self, set: Set) -> &mut Vec<DVec3> {
        match set {
            Set::Markers => &mut self.markers,
            Set::Ends => &mut self.vessels.ends,
        }
    }

    /// Place a point (selected then).
    pub(crate) fn place_point(&mut self, set: Set, v: DVec3) {
        let points = self.points_mut(set);
        points.push(v);
        self.points.selected = Some((set, points.len() - 1));
    }

    fn delete_point(&mut self, set: Set, k: usize) {
        let points = self.points_mut(set);
        if k < points.len() {
            points.remove(k);
        }
        (self.points.hot, self.points.selected, self.points.held) = (None, None, None);
    }

    fn point_at(&mut self, set: Set, map: &ViewMap, p: Pos2) -> Option<usize> {
        let near = |(k, v): (usize, &DVec3)| {
            let (at, off) = map.project(*v);
            let d = at.distance(p);
            (off.abs() <= ON_SLICE && d <= NEAR).then_some((k, d))
        };
        self.points_mut(set).iter().enumerate().filter_map(near).min_by(|a, b| a.1.total_cmp(&b.1)).map(|n| n.0)
    }

    /// Before the views are drawn: what is under the pointer, and the keys that delete the
    /// point selected.
    pub(crate) fn points_before(&mut self, ctx: &egui::Context) {
        self.points.took_right_click = false;
        let Some(set) = self.point_set() else {
            self.points = Points::default();
            return;
        };
        let n = self.points_mut(set).len();
        let there = |s: &(Set, usize)| s.0 == set && s.1 < n;
        self.points.selected = self.points.selected.filter(there);
        if self.points.held.as_ref().is_some_and(|h| !there(&(h.set, h.index))) {
            self.points.held = None;
        }
        if self.points.held.is_none() && !ctx.input(|i| i.pointer.any_down()) {
            let p = ctx.pointer_hover_pos().filter(|_| !ctx.input(|i| i.modifiers.any()));
            let over = self.points.over.zip(p).filter(|(m, p)| m.rect.contains(*p));
            self.points.hot = over.and_then(|(m, p)| self.point_at(set, &m, p)).map(|k| (set, k));
        }
        if let Some((set, k)) = self.points.selected.filter(|_| self.points.seen && self.points.held.is_none()) {
            use egui::{Key, Modifiers};
            if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Backspace) | i.consume_key(Modifiers::NONE, Key::Delete)) {
                self.delete_point(set, k);
            }
        }
    }

    /// The buttons over the points, before any tool gets what the views say of them: a click or
    /// drag on a point is taken out of `responses`.
    pub(crate) fn points_input(&mut self, vol: &LoadedVolume, responses: &mut [(Plane, SliceResponse)]) {
        self.points.over = responses.iter().find(|(_, r)| r.response.hovered()).map(|(_, r)| r.map);
        let (Some(set), Some(ctx)) = (self.point_set(), responses.first().map(|(_, r)| r.response.ctx.clone())) else { return };
        let right = responses.iter().filter(|(_, r)| r.response.secondary_clicked()).find_map(|(_, r)| Some((r.map, r.response.interact_pointer_pos()?)));
        if let Some(k) = right.and_then(|(m, p)| self.point_at(set, &m, p)) {
            self.delete_point(set, k);
            self.points.took_right_click = true;
        }
        let (pressed, down, others, latest) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down(), i.pointer.latest_pos()));
        if pressed && !others {
            if let Some((map, p)) = responses.iter().filter(|(_, r)| r.response.is_pointer_button_down_on()).find_map(|(_, r)| Some((r.map, r.response.interact_pointer_pos()?))) {
                self.points.selected = self.points.hot;
                if let Some((set, index)) = self.points.hot {
                    let was = self.points_mut(set)[index];
                    self.points.held = Some(Held { set, index, map, press: p, was, at: was, moved: false });
                }
            }
        }
        if others && self.points.held.take().is_some() {
            // A window / level drag after all: the point stays, and no tool takes up the drag.
            self.press_again = true;
        }
        if let Some(h) = &mut self.points.held {
            if let Some(p) = latest.filter(|p| h.map.on_image(*p)) {
                h.moved |= p.distance(h.press) > STILL;
                if h.moved {
                    let last = DVec3::from(vol.dims.map(|n| n as f64 - 1.0));
                    h.at = (h.was + h.map.voxel_at(p) - h.map.voxel_at(h.press)).clamp(DVec3::ZERO, last);
                }
            }
            let (set, index, at) = (h.set, h.index, h.at);
            if !down {
                self.points.held = None;
                self.points_mut(set)[index] = at;
            }
            for (_, r) in responses.iter_mut() {
                (r.clicked_voxel, r.left_drag_voxel) = (None, None);
            }
        }
        let maps: Vec<ViewMap> = responses.iter().map(|(_, r)| r.map).collect();
        self.points.seen = self.points.selected.is_some_and(|(set, k)| self.points_mut(set).get(k).copied().is_some_and(|v| maps.iter().any(|m| m.project(v).1.abs() <= ON_SLICE)));
        if self.points.busy() && self.points.over.is_some() {
            ctx.set_cursor_icon(if self.points.held.is_some() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
        }
    }
}

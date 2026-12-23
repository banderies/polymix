//! The vessel view: a pane across the bottom of the view area with the vessel of the path shown
//! straightened from left to right, its diameters under it on the same axis, and beside them the
//! course of the vessel stretched out flat. With two scans it shows them blended, as the slices do, or one above the other. It is closed until the user
//! opens it, and everything in it is the user's to set: how much is shown across the vessel, how
//! it is turned, how high the pane is.
//!
//! The place shown is the one the graph, the slices and the keys share ([`crate::vessels::Vessels::s`]).

use crate::picture::VESSEL;
use crate::vessel_follow::Following;
use crate::vessel_marks::{Item, Reading, MARK};
use crate::vessel_path::{smallest, vessel_graph, GraphAnswer, GraphInput, GraphMark, PathKey, LINE};
use crate::{mpr, OverlayKey, SegmentationWorkspace};
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, UiBuilder};
use glam::{DQuat, DVec3};
use mm_segment::PathStart;
use polymix_imaging::{drag_window, layers, strip, Compare, Fusion, LabelOverlay, Nav, Sight, StripGrid, StripImage, StripMap, StripView, Track, VesselGeom, ViewState};
use polymix_workspace::agent::Args;
use serde_json::{json, Value};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// The pane filling the view area ([`SegmentationWorkspace::maximized`]).
pub(crate) const FULL: usize = 4;
/// The pane's top edge, which is dragged.
const EDGE: f32 = 5.0;
const GAP: f32 = 2.0;
/// The least and the most of the view area it takes.
const SHARES: std::ops::RangeInclusive<f32> = 0.2..=0.75;
/// Millimetres shown across the vessel.
const ACROSS: std::ops::RangeInclusive<f64> = 2.0..=200.0;
/// Under this height the graph is left out.
const GRAPH_FROM: f32 = 150.0;
/// Under this height the curved view is left out (and under twice this width).
const CURVED_FROM: f32 = 90.0;
/// The straightened vessel's share of the width beside the curved view.
const LUMEN_WIDE: f32 = 0.62;
/// The row over the pictures with what is measured.
const RESULT: f32 = 18.0;
/// How near the pointer has to be to a point of a measurement to take it, in points.
const NEAR_MARK: f32 = 8.0;

const ABOUT: &str = "The vessel straightened: the centerline runs level through the middle, from the path's start at the left to its tip at the right. Distances across the vessel are true. Along it they are true on the centerline only: off it a bend is stretched or squeezed, and beyond a dotted line on its inner side the picture repeats itself. So nothing is measured in it by ruler: use Narrowing and Length";

/// The pane, as the user set it, and what it shows.
pub(crate) struct Pane {
    pub show: bool,
    /// Its share of the view area's height.
    pub share: f32,
    pub across_mm: f64,
    /// How the vessel is turned about itself, degrees (0: the head up at the path's start, or
    /// the front).
    pub turn_deg: f64,
    /// The two scans one above the other, not blended.
    pub both: bool,
    /// The vessel's course is shown beside it.
    pub curved: bool,
    /// How much *Zoom to vessel* shows, mm.
    zoom_mm: f64,
    /// The straightened vessel in scan 1 and in scan 2.
    lumen: [StripView; 2],
    /// Its course, the same.
    curve: [StripView; 2],
    geom: Option<(PathKey, Arc<VesselGeom>)>,
    grids: Option<(GridKey, Grids)>,
    held: Option<Held>,
    before: Option<Box<Before>>,
    /// The height its controls took in the last frame.
    bar: f32,
    /// The pointer is over its pictures or the graph (as last drawn).
    pub hovered: bool,
    /// Where its pictures and the graph are, under its bar (nothing: none are shown): what a
    /// picture of the pane is of.
    pub view: Rect,
    /// Its camera was clicked, and with Shift (to copy the picture): taken once all is drawn.
    pub picture: Option<bool>,
    /// Where each part was drawn (for scripts).
    pub rects: Vec<(String, Rect)>,
}

impl Default for Pane {
    fn default() -> Self {
        Self {
            show: false,
            share: 0.42,
            across_mm: 20.0,
            turn_deg: 0.0,
            both: false,
            curved: true,
            zoom_mm: 40.0,
            lumen: Default::default(),
            curve: Default::default(),
            geom: None,
            grids: None,
            held: None,
            before: None,
            bar: mpr::BAR,
            hovered: false,
            view: Rect::NOTHING,
            picture: None,
            rects: Vec::new(),
        }
    }
}

/// What the grids were made for: the path, the turn, how much across, the voxel size, the most
/// pixels along a side, and whether the course is shown.
type GridKey = (PathKey, [u64; 3], usize, bool);

/// Where the pixels of the pictures are.
#[derive(Clone)]
struct Grids {
    lumen: StripGrid,
    /// Where the straightened one repeats itself ([`VesselGeom::bends`]).
    bends: Arc<Vec<Vec<[f64; 2]>>>,
    curve: Option<(StripGrid, Arc<Track>)>,
}

/// One of the pictures.
struct Shown<'a> {
    /// `lumen` or `curved`.
    name: &'static str,
    grid: &'a StripGrid,
    /// Where the centerline runs in it (`None`: level through the middle).
    track: Option<&'a Track>,
    bends: &'a [Vec<[f64; 2]>],
}

impl Shown<'_> {
    /// Where the centerline is on the screen `s` mm along the vessel.
    fn on_line(&self, map: &StripMap, s: f64) -> Pos2 {
        let (along, down) = self.track.map_or((s, 0.0), |t| t.of_s(s));
        map.screen(along, down)
    }
}

/// Which way the pictures are held, in the patient: what the turn is worked out from again when
/// another path (or scan) is shown, whose turns count from another direction.
struct Held {
    key: PathKey,
    /// How far along that path.
    s: f64,
    /// In scan 2's millimetres.
    second: bool,
    at: DVec3,
    /// Along the vessel there.
    along: DVec3,
    down: DVec3,
}

/// All that a press in the pane moves, as it was before.
struct Before {
    s: f64,
    away: bool,
    seen: Option<DVec3>,
    following: Option<Following>,
    /// (Without its second image, which it would keep in memory.)
    state: ViewState,
    views: [Nav; 3],
    marks: (Vec<Item>, Option<usize>),
}

impl Pane {
    /// Degrees from 0 to 360.
    fn turned(deg: f64) -> f64 {
        let d = deg.rem_euclid(360.0);
        if d.is_finite() && d < 360.0 { d } else { 0.0 }
    }

    /// Turned on by `angle` (radians): the views along the vessel were.
    pub fn turn_by(&mut self, angle: f64) {
        self.turn_deg = Self::turned(self.turn_deg + angle.to_degrees());
    }

    /// As a project keeps it.
    pub fn json(&self) -> Value {
        json!({"show": self.show, "share": self.share, "across_mm": self.across_mm, "turn_deg": self.turn_deg, "both": self.both, "curved": self.curved})
    }

    pub fn of(v: &Value) -> Self {
        let d = Self::default();
        let number = |k: &str, or: f64| v[k].as_f64().filter(|x| x.is_finite()).unwrap_or(or);
        Self {
            show: v["show"].as_bool().unwrap_or(d.show),
            share: (number("share", d.share as f64) as f32).clamp(*SHARES.start(), *SHARES.end()),
            across_mm: number("across_mm", d.across_mm).clamp(*ACROSS.start(), *ACROSS.end()),
            turn_deg: Self::turned(number("turn_deg", d.turn_deg)),
            both: v["both"].as_bool().unwrap_or(d.both),
            curved: v["curved"].as_bool().unwrap_or(d.curved),
            ..d
        }
    }

    pub fn hash(&self, h: &mut impl Hasher) {
        (self.show, self.share.to_bits(), self.across_mm.to_bits(), self.turn_deg.to_bits(), self.both, self.curved).hash(h);
    }

    /// Show the whole vessel again.
    pub fn fit(&mut self) {
        self.lumen.iter_mut().chain(&mut self.curve).for_each(|v| v.nav.reset());
    }

    /// Let go of what the pictures were read from; their zoom and pan stay.
    pub fn let_go(&mut self) {
        self.lumen.iter_mut().chain(&mut self.curve).for_each(StripView::let_go);
        self.before = None;
    }

    pub fn set_across(&mut self, mm: f64) {
        if mm.is_finite() {
            self.across_mm = mm.clamp(*ACROSS.start(), *ACROSS.end());
        }
    }

    fn views(&mut self, of: &Shown) -> &mut [StripView; 2] {
        if of.track.is_some() { &mut self.curve } else { &mut self.lumen }
    }

    fn seen(&mut self, name: impl Into<String>, rect: Rect) {
        self.rects.push((name.into(), rect));
    }
}

/// Text over a picture, on a dark ground so that it is read on any image: at the first of
/// `places` where it stands clear of what is `taken` already, which it then is too. In none of
/// them it is left out.
fn written(painter: &egui::Painter, places: &[(Pos2, Align2)], text: impl Into<String>, colour: Color32, taken: &mut Vec<Rect>) -> Option<Rect> {
    let galley = painter.layout_no_wrap(text.into(), FontId::proportional(12.0), colour);
    let clip = painter.clip_rect();
    let at = places.iter().map(|(at, anchor)| {
        let of = anchor.anchor_size(*at, galley.size());
        // (Within the view, whatever it stands beside.)
        of.translate(vec2((clip.left() + 3.0 - of.left()).max(0.0) + (clip.right() - 3.0 - of.right()).min(0.0), 0.0))
    });
    let of = at.into_iter().find(|of| clip.expand(1.0).contains_rect(*of) && clear(*of, taken))?;
    painter.rect_filled(of.expand2(vec2(2.0, 0.0)), 2.0, Color32::from_black_alpha(150));
    painter.galley(of.min, galley, colour);
    taken.push(of);
    Some(of)
}

/// `r` is not on, nor right beside, anything `taken`.
fn clear(r: Rect, taken: &[Rect]) -> bool {
    !taken.iter().any(|t| t.expand2(vec2(3.0, 1.0)).intersects(r))
}

/// A ring seen on bright and on dark.
fn ring(painter: &egui::Painter, at: Pos2) {
    for (width, colour) in [(3.5, Color32::from_black_alpha(160)), (1.5, Color32::WHITE)] {
        painter.circle_stroke(at, 4.0, Stroke::new(width, colour));
    }
}

/// The version of labels given to a picture: of what they are, not of when they were shown.
fn version(of: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    of.hash(&mut h);
    h.finish()
}

/// What is written over a picture.
struct Over {
    window: (f64, f64),
    /// What is measured at the place shown, for one of the pictures.
    says: Option<String>,
    /// Where the names and the slider go.
    taken: Vec<Rect>,
}

impl SegmentationWorkspace {
    // ------------------------------------------------------------------ open and closed

    /// The pane is on the screen: open, and no slice or 3D view fills the area.
    pub(crate) fn vessel_shown(&self) -> bool {
        self.pane.show && (self.side_by_side() || self.maximized.is_none_or(|m| m == FULL))
    }

    /// Open or close the pane: the only way it changes, so that the view area is never left
    /// empty, nor the pane open behind another view.
    pub(crate) fn show_vessel(&mut self, on: bool) {
        self.pane.show = on;
        if !on {
            self.pane.let_go();
        }
        let fills = self.maximized == Some(FULL);
        if fills != on && (fills || !self.side_by_side()) {
            self.maximized = None;
        }
    }

    /// The pane alone in the view area, or with the views again.
    pub(crate) fn fill_vessel(&mut self, on: bool) {
        if on {
            self.show_vessel(true);
        }
        self.maximized = on.then_some(FULL);
    }

    /// Show one view alone by its name ("vessel": the pane), or all of them again ("none").
    pub(crate) fn maximize(&mut self, what: &str) {
        if what == "vessel" {
            return self.fill_vessel(true);
        }
        self.maximized.take_if(|m| *m == FULL);
        if !self.pair_maximize(what) {
            self.maximized = ["axial", "3d", "sagittal", "coronal"].iter().position(|n| *n == what);
        }
    }

    /// Another image is opened, which has nothing to do with this one: the vessel is not turned,
    /// all of it is shown, and the pane does not stand in front of the image.
    pub(crate) fn forget_vessel_view(&mut self) {
        self.pane.let_go();
        self.pane.fit();
        (self.pane.held, self.pane.turn_deg) = (None, 0.0);
        self.maximized = self.maximized.filter(|m| *m != FULL);
    }

    /// The toolbar's button (side by side it is in the row under it, which has the room).
    pub(crate) fn vessel_button(&mut self, ui: &mut egui::Ui) {
        let on = self.vessel_shown();
        if ui.selectable_label(on, "Vessel").on_hover_text("The vessel along its centerline, straightened, with its diameters under it (V)").clicked() {
            self.show_vessel(!on);
        }
    }

    /// The part of `full` the views have, and the pane's when it is shown.
    pub(crate) fn pane_split(&mut self, full: Rect) -> (Rect, Option<Rect>) {
        (self.pane.hovered, self.pane.view) = (false, Rect::NOTHING);
        self.pane.rects.clear();
        if self.maximized == Some(FULL) && !self.pane.show {
            self.maximized = None;
        }
        if !self.vessel_shown() || self.volume.is_none() || self.state.is_none() {
            return (full, None);
        }
        if self.maximized == Some(FULL) {
            return (full, Some(full));
        }
        let (views, pane) = full.split_top_bottom_at_y(full.bottom() - (full.height() * self.pane.share).round());
        (views, Some(pane))
    }

    // ------------------------------------------------------------------ the turn

    /// Turn the vessel to `deg` about itself: the picture here, and the two views that run along
    /// it while it is followed.
    pub(crate) fn turn_vessel(&mut self, deg: f64) {
        let deg = Pane::turned(deg);
        let by = (deg - self.pane.turn_deg).to_radians();
        self.pane.turn_deg = deg;
        self.turn_following(by);
        if self.vessels.path.is_none() {
            // (The turn is that of the next path, not what the last one was held at.)
            self.pane.held = None;
        }
        self.carry_turn();
    }

    /// Keep the direction the pictures are held in when another path or scan is shown: turns
    /// count from where a path starts, so the same number there would spin the picture. It is
    /// turned as little as brings the one vessel's course to the other's, as the slices are
    /// ([`Following`]): so they stay together, and going there and back undoes itself.
    pub(crate) fn carry_turn(&mut self) {
        let second = self.scans.editing_second;
        let Some(p) = &self.vessels.path else { return };
        // (Away from the vessel the place says nothing: it is held where it was last seen.)
        let mut s = self.vessels.s;
        if let Some(h) = self.pane.held.as_ref().filter(|h| h.key == p.key) {
            s = if self.vessels.away { h.s } else { s };
        } else if let Some(h) = &self.pane.held {
            let to = if h.second == second { glam::DMat4::IDENTITY } else { self.to_other_as_kept().inverse() };
            let there = p.path.nearest(to.transform_point3(h.at)).0;
            let f = p.path.at(there);
            let [along, down] = [h.along, h.down].map(|x| to.transform_vector3(x).normalize());
            let down = DQuat::from_rotation_arc(along, f.tangent * along.dot(f.tangent).signum()) * down;
            self.pane.turn_deg = Pane::turned(down.dot(f.v).atan2(down.dot(f.u)).to_degrees());
            s = if self.vessels.away { there } else { s };
        }
        let f = p.path.at(s);
        self.pane.held = Some(Held { key: p.key, s, second, at: f.centre, along: f.tangent, down: f.dir(self.pane.turn_deg.to_radians()) });
    }

    // ------------------------------------------------------------------ the pane

    /// Draw the pane in `rect`, of the view area `full` (after the views, over their edge).
    pub(crate) fn pane_ui(&mut self, ui: &mut egui::Ui, rect: Rect, full: Rect) {
        ui.scope_builder(UiBuilder::new().max_rect(rect).id_salt("segmentation.vessel_pane"), |ui| {
            // (It stands among the images: dark on either theme.)
            if !ui.visuals().dark_mode {
                let selection = ui.visuals().selection;
                *ui.visuals_mut() = egui::Visuals { selection, ..egui::Visuals::dark() };
            }
            ui.set_clip_rect(rect.intersect(ui.clip_rect()));
            ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
            self.pane.seen("pane", rect);
            self.pane_edge(ui, rect, full);
            let top = rect.top() + if self.maximized == Some(FULL) { 0.0 } else { EDGE };
            let bar = Rect::from_min_size(pos2(rect.left(), top), vec2(rect.width(), self.pane.bar));
            self.sync_path();
            self.pane_bar(ui, bar);
            let body = Rect::from_min_max(pos2(rect.left(), bar.bottom()), rect.max);
            if !self.pane.show || !body.is_positive() {
                return;
            }
            if self.vessels.path.is_none() {
                return self.pane_empty(ui, body);
            }
            self.pane.view = body;
            // (A picture of the images alone has nothing measured in it.)
            let line = self.mark_line().filter(|_| self.pictures.snaps.info(true));
            let row = if line.is_some() && body.height() > 4.0 * RESULT { RESULT } else { 0.0 };
            let (above, body) = body.split_top_bottom_at_y(body.top() + row);
            // (What to do next is not for a picture.)
            if let Some((line, _)) = line.filter(|(_, result)| row > 0.0 && (*result || !self.pictured())) {
                self.pane.seen("result", above);
                let label = egui::Label::new(RichText::new(line).size(12.0).color(MARK)).truncate();
                let within = egui::UiBuilder::new().max_rect(above.shrink2(vec2(8.0, 0.0))).layout(egui::Layout::left_to_right(egui::Align::Center));
                ui.scope_builder(within, |ui| {
                    ui.shrink_clip_rect(above);
                    ui.add(label);
                });
            }
            self.pane_pictures(ui, body);
        });
    }

    /// Its top edge: dragged, it makes the pane higher or lower.
    fn pane_edge(&mut self, ui: &mut egui::Ui, rect: Rect, full: Rect) {
        if self.maximized == Some(FULL) {
            return;
        }
        let edge = Rect::from_min_size(rect.min, vec2(rect.width(), EDGE));
        let r = ui.interact(edge, egui::Id::unique("segmentation.vessel_pane.edge"), egui::Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeVertical);
        if let Some(p) = r.interact_pointer_pos().filter(|_| r.dragged()) {
            self.pane.share = ((full.bottom() - p.y) / full.height().max(1.0)).clamp(*SHARES.start(), *SHARES.end());
            ui.ctx().request_repaint();
        }
        ui.painter().rect_filled(edge, 0.0, Color32::from_gray(if r.hovered() || r.dragged() { 130 } else { 70 }));
    }

    /// The controls, in as many rows as they need.
    fn pane_bar(&mut self, ui: &mut egui::Ui, bar: Rect) {
        ui.painter().rect_filled(bar, 0.0, Color32::from_rgb(52, 53, 57));
        let close = Rect::from_min_size(pos2(bar.right() - 25.0, bar.top() + 2.0), vec2(22.0, mpr::BAR - 4.0));
        if ui.put(close, egui::Button::new("×")).on_hover_text("Close the vessel view (V)").clicked() {
            self.show_vessel(false);
        }
        let camera = Rect::from_min_size(close.min - vec2(25.0, 0.0), close.size());
        let vessel = self.vessels.path.is_some();
        self.pane.picture = ui.add_enabled_ui(vessel, |ui| Self::picture_camera(ui, VESSEL, camera)).inner;
        let inner = Rect::from_min_max(bar.min + vec2(4.0, 2.0), pos2(camera.left() - 4.0, bar.bottom()));
        let used = ui
            .scope_builder(UiBuilder::new().max_rect(inner).id_salt("bar"), |ui| {
                ui.spacing_mut().button_padding = vec2(5.0, 1.0);
                ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                ui.spacing_mut().interact_size.y = mpr::BAR - 4.0;
                ui.horizontal_wrapped(|ui| self.pane_controls(ui)).response.rect.height()
            })
            .inner;
        let high = (used + 4.0).clamp(mpr::BAR, 4.0 * mpr::BAR);
        if (high - self.pane.bar).abs() > 0.5 {
            self.pane.bar = high;
            ui.ctx().request_repaint();
        }
    }

    fn pane_controls(&mut self, ui: &mut egui::Ui) {
        self.path_menu(ui);
        let mut turn = self.pane.turn_deg;
        if ui.add(egui::DragValue::new(&mut turn).speed(1.0).custom_formatter(|v, _| whole_turn(v)).prefix("Turn ").suffix("°")).on_hover_text("Turn the vessel about itself (⌥ + drag up or down over the picture, or ⇧ + wheel). The letters say which side is up").changed() {
            self.turn_vessel(turn);
        }
        ui.add(egui::DragValue::new(&mut self.pane.across_mm).speed(0.1).range(ACROSS).max_decimals(1).suffix(" mm across")).on_hover_text("How much is shown across the vessel");
        if self.scan_pair().is_some() {
            ui.selectable_value(&mut self.pane.both, false, "Blended").on_hover_text("The other scan over this one, as the slider between them has it");
            ui.selectable_value(&mut self.pane.both, true, "Both").on_hover_text("Scan 1 above scan 2, at the same places along the vessel, each with its own window and segments");
        }
        self.pane_compare(ui);
        ui.toggle_value(&mut self.pane.curved, "Curved").on_hover_text("Its course beside it, stretched out flat: every length in that picture is true. Turn turns it about the line from its start to the point farthest from it");
        let mut follow = self.vessels.align;
        if ui.toggle_value(&mut follow, "Follow").on_hover_text("The slices follow the vessel: one view its cross-section, the other two along it").clicked() {
            self.set_following(follow);
        }
        let zoom = ui.add_enabled(self.across().is_some(), egui::Button::new("Zoom to vessel"));
        let zoom = zoom.on_hover_text("Have the cross-section show this many millimetres, the vessel in its middle").on_disabled_hover_text("Follow the vessel first: this zooms the view across it");
        if zoom.clicked() {
            self.zoom_to_vessel();
        }
        ui.add(egui::DragValue::new(&mut self.pane.zoom_mm).speed(0.2).range(5.0..=300.0).max_decimals(1).suffix(" mm")).on_hover_text("How much of the cross-section Zoom to vessel shows");
        if ui.button("Fit").on_hover_text("The whole vessel again").clicked() {
            self.pane.fit();
        }
        if self.vessels.path.is_some() {
            self.mark_tools(ui);
        }
        ui.add(egui::Label::new(RichText::new("ⓘ").weak()).sense(egui::Sense::hover())).on_hover_text(ABOUT);
        if self.vessels.result.as_ref().zip(self.seg.as_ref()).is_some_and(|(r, s)| r.version != s.version) {
            ui.colored_label(crate::WARN, "⚠ segments changed").on_hover_text("The segments changed since the centerline was extracted: the outline is as they are now, the path and the diameters are not. Extract the centerline again");
        }
    }

    /// The other scan lies over this one in the vessel view alone: side by side, where the
    /// slices show each by itself and there is no bar for how the two are shown together.
    pub(crate) fn blended_here_alone(&self) -> bool {
        self.side_by_side() && self.vessel_shown() && !self.pane.both && self.state.as_ref().is_some_and(|s| s.fusion.is_none())
    }

    /// How the two scans are shown together, where only the pane shows them so.
    fn pane_compare(&mut self, ui: &mut egui::Ui) {
        let Some(was) = self.other_over().filter(|_| self.blended_here_alone()) else { return };
        let mut f = was.clone();
        ui.menu_button(format!("{} ▾", f.compare.label()), |ui| {
            for c in Compare::ALL {
                if ui.selectable_label(f.compare == c, c.label()).clicked() {
                    f.compare = c;
                }
            }
        })
        .response
        .on_hover_text("How the two scans are shown together: blended by the slider in the picture, scan 1 or 2 on either side of a divider, or one at a time (T)");
        match f.compare {
            Compare::Blend => {}
            Compare::Wipe => {
                ui.add(egui::DragValue::from_get_set(|v| {
                    f.wipe = v.map_or(f.wipe, |v| (v / 100.0) as f32);
                    f.wipe as f64 * 100.0
                }).speed(0.5).range(0.0..=100.0).max_decimals(0).prefix("Divider ").suffix(" %"))
                .on_hover_text("Where the divider stands, from the left");
            }
            Compare::Toggle => {
                let n = if f.showing != self.scans.editing_second { 2 } else { 1 };
                if ui.button(format!("Scan {n} shown")).on_hover_text("Show the other one (T)").clicked() {
                    f.showing = !f.showing;
                }
            }
        }
        if f != was {
            self.scans.look.set(&f, self.scans.editing_second);
        }
    }

    /// Which path is shown, and the others there are.
    fn path_menu(&mut self, ui: &mut egui::Ui) {
        let v = &self.vessels;
        let Some(r) = &v.result else { return };
        let to = v.branch + 1;
        let text = match v.start {
            PathStart::Junction => format!("Branch {to} ▾"),
            PathStart::Root => format!("Start → {to} ▾"),
            PathStart::Tip(k) => format!("Tip {} → {to} ▾", k + 1),
        };
        let (mut chosen, now) = (None, (v.branch, v.start));
        ui.menu_button(text, |ui| {
            ui.weak("To the tip of");
            for (k, b) in r.tree.branches.iter().enumerate() {
                if ui.selectable_label(k == now.0, format!("Branch {} · {:.1} mm", k + 1, b.length_mm)).clicked() {
                    chosen = Some((k, now.1));
                }
            }
            let starts = v.starts(now.0);
            if starts.len() > 1 {
                ui.separator();
                ui.weak("From");
                for (s, name) in starts {
                    if ui.selectable_label(s == now.1, name).clicked() {
                        chosen = Some((now.0, s));
                    }
                }
            }
        })
        .response
        .on_hover_text("The path shown: to which branch's tip, and from where");
        if let Some((branch, start)) = chosen {
            self.vessels.pick_or_branch(branch, start);
            self.sync_path();
        }
    }

    /// The view across the vessel at the scale that shows [`Pane::zoom_mm`].
    fn zoom_to_vessel(&mut self) {
        let Some(k) = self.across() else { return };
        let rect = self.rects[[0, 2, 3][k]];
        let (Some(vol), Some(st), true) = (&self.volume, &self.state, rect.is_positive()) else {
            return self.say("The view across the vessel is not shown now", false);
        };
        let ppm = rect.width().min(rect.height()) / self.pane.zoom_mm as f32;
        self.views[k].look_at(vol, st, rect, Sight { ppm, cross: egui::Vec2::ZERO });
    }

    /// Why there is nothing to show, and what to do about it.
    fn pane_empty(&mut self, ui: &mut egui::Ui, body: Rect) {
        let other = self.scans.other.as_ref().is_some_and(|o| o.vessels.result.is_some());
        let n = self.scans.editing_second as usize;
        let (text, button) = if let Some(r) = &self.running {
            (format!("{}…", r.what), None)
        } else if self.vessels.result.is_some() {
            ("This path is too short to be shown: choose another branch".to_string(), None)
        } else if other {
            (format!("The centerline is scan {}'s: switch to it to see both scans along it", 2 - n), Some(format!("Switch to scan {}", 2 - n)))
        } else if !self.seg.as_mut().is_some_and(|s| s.counts()[1..].iter().any(|n| *n > 0)) {
            ("Segment the vessel first (for example with Threshold or Guided vessel), then extract its centerline here".to_string(), None)
        } else if self.seg.as_ref().is_none_or(|s| s.selected_segment().is_none()) {
            ("Select the vessel's segment in the list, then extract its centerline here".to_string(), None)
        } else {
            ("Extract the centerline of the segment selected".to_string(), Some("Extract centerline".to_string()))
        };
        // (Behind the text and the button: the other views come back from here too.)
        if ui.interact(body, egui::Id::unique("segmentation.vessel_pane.empty"), egui::Sense::click()).double_clicked() {
            self.fill_vessel(self.maximized != Some(FULL));
            ui.ctx().request_repaint();
        }
        let at = Rect::from_center_size(body.center(), vec2(body.width(), 60.0_f32.min(body.height())));
        let clicked = ui.scope_builder(UiBuilder::new().max_rect(at), |ui| {
            ui.vertical_centered(|ui| {
                ui.label(text);
                button.is_some_and(|b| ui.button(b).clicked())
            })
            .inner
        });
        if clicked.inner && other {
            let r = self.switch_scan();
            self.say_result(r);
        } else if clicked.inner {
            self.extract_centerline(&ui.ctx().clone());
        }
    }

    // ------------------------------------------------------------------ the pictures

    /// Where the pictures' pixels are.
    fn pane_grids(&mut self, ctx: &egui::Context) -> Option<Grids> {
        let p = self.vessels.path.as_ref()?;
        let mut voxel = smallest(&self.volume.as_ref()?.geometry);
        // (Fine enough for the other scan shown with it.)
        if let Some(o) = self.scans.other_volume() {
            voxel = voxel.min(smallest(&o.geometry));
        }
        let side = ctx.input(|i| i.max_texture_side).min(strip::SIDE);
        let (turn, across, curved) = (self.pane.turn_deg.to_radians(), self.pane.across_mm, self.pane.curved);
        let key = (p.key, [turn, across, voxel].map(f64::to_bits), side, curved);
        if self.pane.grids.as_ref().is_none_or(|g| g.0 != key) {
            let geom = match &self.pane.geom {
                Some((k, g)) if *k == p.key => g.clone(),
                _ => Arc::new(VesselGeom { frames: p.path.frames().iter().map(|f| [f.centre, f.tangent, f.u, f.v]).collect(), step: p.path.step() }),
            };
            let lumen = StripGrid::lumen(&geom, turn, across, voxel, side)?;
            let curve = if curved { StripGrid::curved(&geom, turn, across, voxel, side).map(|(g, t)| (g, Arc::new(t))) } else { None };
            self.pane.grids = Some((key, Grids { lumen, bends: Arc::new(geom.bends(turn, across)), curve }));
            self.pane.geom = Some((p.key, geom));
        }
        self.pane.grids.as_ref().map(|g| g.1.clone())
    }

    /// The image shown over the one in the views: the slices', or side by side, where they have
    /// none, the other scan as the slider between them has it.
    fn pane_fusion(&self) -> Option<Fusion> {
        let own = self.state.as_ref()?.fusion.clone();
        if self.side_by_side() && own.is_none() { self.other_over() } else { own }
    }

    /// Show one picture, of the scan in the views or the other: on `grid`, in `rect`.
    fn picture(&self, ui: &mut egui::Ui, view: &mut StripView, grid: &StripGrid, rect: Rect, here: bool, fusion: Option<&Fusion>) -> Option<polymix_imaging::StripResponse> {
        let slab = self.state.as_ref()?.slab;
        let (vol, state, seg) = match (&self.scans.other, here) {
            (_, true) => (self.volume.as_ref()?, self.state.as_ref()?, self.seg.as_ref()),
            (Some(o), false) => (o.volume.as_ref()?, o.state.as_ref()?, o.seg.as_ref()),
            (None, false) => return None,
        };
        let colours = if here { self.view_colours() } else { seg.map(|s| s.colours()).unwrap_or_default() };
        let style = seg.map_or(0, |s| s.style_version);
        let shown = if here && !self.scans.lent { crate::shown_labels(self.part.as_ref(), self.grow.as_ref(), self.preview.as_ref(), seg) } else { seg.map(|s| (OverlayKey::Labels(s.version, style), &s.labels[..])) };
        let labels = shown.filter(|_| seg.is_some_and(|s| !s.segments.is_empty())).map(|(key, labels)| LabelOverlay { labels, colours: &colours, opacity: self.opacity, version: version((key, seg.map(|s| s.id))) });
        let to_voxel = vol.geometry.matrix().inverse();
        let img = StripImage {
            vol,
            to_voxel: if here { to_voxel } else { to_voxel * self.to_other_as_kept() },
            window: state.window,
            colour_map: if here || self.side_by_side() { state.colour_map } else { self.scans.look.colour_map },
            slab,
            smooth: self.smooth,
            fusion,
            labels: labels.as_ref(),
            info: self.info_shown(),
            chrome: !self.pictured(),
        };
        Some(ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| view.ui(ui, grid, &img)).inner)
    }

    /// The pictures and the graph, the mouse in them, and what is drawn over them.
    fn pane_pictures(&mut self, ui: &mut egui::Ui, body: Rect) {
        let Some(grids) = self.pane_grids(ui.ctx()) else { return };
        let here = self.scans.editing_second as usize;
        let both = self.pane.both && self.scan_pair().is_some();
        let sides = if both { vec![0, 1] } else { vec![here] };
        let fusion = self.pane_fusion().filter(|f| !both || !self.scans.is_ours(f));
        let curved = grids.curve.is_some() && body.height() >= CURVED_FROM && body.width() >= 2.0 * CURVED_FROM;
        let (left, right) = if curved { body.split_left_right_at_x((body.left() + body.width() * LUMEN_WIDE).round()) } else { (body, Rect::NOTHING) };
        let left = Rect::from_min_max(left.min, pos2(left.right() - if curved { GAP } else { 0.0 }, left.bottom()));
        let graph_high = if body.height() + self.pane.bar < GRAPH_FROM { 0.0 } else { (body.height() * 0.3).clamp(50.0, 150.0).round() };
        let (above, graph) = left.split_top_bottom_at_y(left.bottom() - graph_high);
        let lumen = Shown { name: "lumen", grid: &grids.lumen, track: None, bends: &grids.bends };
        let curve = grids.curve.as_ref().map(|(g, t)| Shown { name: "curved", grid: g, track: Some(t), bends: &[] });
        let mut maps = None;
        for (what, area) in [(Some(&lumen), above), (curve.as_ref().filter(|_| curved), right)] {
            let Some(what) = what else { continue };
            let mut views = std::mem::take(self.pane.views(what));
            let mut drawn = Vec::new();
            for (row, &n) in sides.iter().enumerate() {
                let rect = rows(area, sides.len(), row);
                if !rect.is_positive() {
                    continue;
                }
                self.pane.seen(format!("{}{}", what.name, n + 1), rect);
                let Some(r) = self.picture(ui, &mut views[n], what.grid, rect, n == here, fusion.as_ref().filter(|_| n == here)) else { continue };
                // One zoom and pan for both.
                let (zoom, pan) = (views[n].nav.zoom, views[n].nav.pan);
                (views[1 - n].nav.zoom, views[1 - n].nav.pan) = (zoom, pan);
                if r.moved {
                    ui.ctx().request_repaint();
                }
                drawn.push((n, r));
            }
            *self.pane.views(what) = views;
            for (n, r) in &drawn {
                self.picture_input(ui, r, *n == here, what);
            }
            if what.track.is_none() {
                maps = drawn.first().map(|(_, r)| r.map);
            }
            self.paint_over(ui, what, &drawn, both, fusion.as_ref());
        }
        if let Some(map) = maps.filter(|_| graph.is_positive()) {
            self.pane.seen("graph", graph);
            self.pane_graph(ui, graph, &map);
        }
    }

    /// All that is written and drawn over the pictures `drawn` (of these scans).
    fn paint_over(&mut self, ui: &mut egui::Ui, what: &Shown, drawn: &[(usize, polymix_imaging::StripResponse)], both: bool, fusion: Option<&Fusion>) {
        if !self.corners_shown() {
            return;
        }
        let (info, pictured) = (self.info_shown(), self.pictured());
        let readings = self.read_marks(&None);
        for (row, (n, r)) in drawn.iter().enumerate() {
            let (mut names, mut fade) = self.pane_names(*n, both, fusion);
            // (One slider will do.)
            fade = fade.filter(|_| what.track.is_none());
            let state = if *n == self.scans.editing_second as usize { self.state.as_ref() } else { self.scans.other.as_ref().and_then(|o| o.state.as_ref()) };
            let window = state.map(|s| s.window).unwrap_or_default();
            let place = Some(self.vessels.s).filter(|_| !self.vessels.away);
            let says = place.filter(|_| row == 0 && what.track.is_none()).map(|s| self.place_text(s));
            if !info {
                // (A picture of the images alone.)
                names.clear();
            }
            // (Right of the letter at the left edge; the names start lower in a slice view.)
            let corner = Rect::from_min_max(r.map.rect.min + vec2(14.0, -19.0), r.map.rect.max);
            if info {
                let taken = layers::corner_covers(ui.painter(), corner, &layers::Corner { names: &names, fade: fade.as_mut(), foot: 0.0, pictured });
                self.paint_strip(ui, &r.map, what, &readings, &Over { window, says, taken });
            }
            let clip = ui.clip_rect();
            ui.set_clip_rect(r.map.rect.intersect(clip));
            let changed = layers::view_corner(ui, &format!("vessel {} {n}", what.name), corner, layers::Corner { names: &names, fade: fade.as_mut(), foot: 0.0, pictured });
            ui.set_clip_rect(clip);
            if let Some(f) = fade.filter(|_| changed) {
                self.set_fade(f);
                ui.ctx().request_repaint();
            }
        }
    }

    /// The names over the picture of scan `n`, and what its slider shows.
    fn pane_names(&self, n: usize, both: bool, fusion: Option<&Fusion>) -> (Vec<(String, f32)>, Option<f32>) {
        let (first, second) = self.scan_labels();
        if both {
            let mut names = vec![(format!("{} · {}", n + 1, [first, second][n]), 1.0)];
            names.extend(fusion.filter(|_| n == self.scans.editing_second as usize).map(|f| (format!("+ {}", f.name), 1.0)));
            return (names, None);
        }
        if self.side_by_side() && fusion.is_some_and(|f| self.scans.is_ours(f)) {
            let shows = fusion.map_or(0.0, crate::scans::shows);
            let fade = if self.scans.editing_second { 1.0 - shows } else { shows };
            return (vec![(format!("1 · {first}"), 1.0 - fade), (format!("2 · {second}"), fade)], fusion.is_some_and(|f| f.compare == Compare::Blend).then_some(fade));
        }
        self.corner_names()
    }

    /// The place `s` in words: how far along, and how wide it is there.
    fn place_text(&self, s: f64) -> String {
        let Some((p, i)) = self.vessels.path.as_ref().and_then(|p| Some((p, p.section_near(s)?))) else { return format!("{s:.1} mm") };
        if p.sections[i].area_mm2 <= 0.0 { format!("{s:.1} mm · no lumen") } else { format!("{s:.1} mm · ⌀ {:.2}", p.sections[i].equivalent_diameter_mm) }
    }

    /// The mouse in one of the pictures.
    fn picture_input(&mut self, ui: &egui::Ui, r: &polymix_imaging::StripResponse, here: bool, what: &Shown) {
        self.pane.hovered |= r.response.hovered();
        let ctx = ui.ctx();
        if r.pressed {
            self.pane.before = self.as_it_was();
        }
        if r.undone {
            self.put_back();
            ctx.request_repaint();
        }
        let scrub = r.scrub.map(|x| what.track.map_or(x, |t| t.s_at(x)));
        self.strip_marks(ui, r, scrub, &|s| what.on_line(&r.map, s));
        if r.scroll != 0.0 {
            self.step_along(r.scroll as f64);
            ctx.request_repaint();
        }
        if r.turn != 0.0 {
            self.turn_vessel(self.pane.turn_deg + r.turn as f64);
            ctx.request_repaint();
        }
        if let Some(d) = r.window {
            let state = if here { self.state.as_mut() } else { self.scans.other.as_mut().and_then(|o| o.state.as_mut()) };
            if let Some(s) = state {
                s.window = drag_window(s.window, d);
            }
            ctx.request_repaint();
        }
        if r.double_clicked && self.vessels.marks.tool.is_none() {
            self.fill_vessel(self.maximized != Some(FULL));
            ctx.request_repaint();
        }
    }

    /// The left button in a picture, as in the graph: a press goes there, a point of a
    /// measurement under it is dragged, and a tool places its points.
    fn strip_marks(&mut self, ui: &egui::Ui, r: &polymix_imaging::StripResponse, scrub: Option<f64>, on_line: &dyn Fn(f64) -> Pos2) {
        let released = ui.input(|i| i.pointer.primary_released());
        let mut answer = GraphAnswer { released, ..Default::default() };
        let readings = self.read_marks(&None);
        let v = &mut self.vessels;
        let (Some(p), Some(result)) = (&v.path, &v.result) else { return };
        if let (Some(s), Some(q)) = (scrub, r.response.interact_pointer_pos()) {
            let marks = v.marks.in_graph(&readings, p);
            let off = |m: &&GraphMark| on_line(m.mm).distance(q);
            let near = marks.iter().filter(|m| m.of.is_some() && off(m) <= NEAR_MARK).min_by(|a, b| off(a).total_cmp(&off(b)).then(b.selected.cmp(&a.selected)));
            answer.pressed = r.pressed;
            answer.moved = r.response.dragged() && (v.marks.moving() || ui.input(|i| i.pointer.press_origin()) != Some(q));
            answer.clicked = r.response.clicked();
            answer.grabbed = near.filter(|_| r.pressed).and_then(|m| m.of);
            answer.place = Some(near.filter(|_| !answer.moved).map_or(s, |m| m.mm).clamp(0.0, p.path.length()));
        }
        v.marks.graph(&answer, p, result.label);
        if let Some(mm) = answer.place {
            self.go_along(mm);
            ui.ctx().request_repaint();
        }
    }

    fn as_it_was(&self) -> Option<Box<Before>> {
        let (v, state) = (&self.vessels, self.state.as_ref()?);
        Some(Box::new(Before { s: v.s, away: v.away, seen: v.seen, following: v.following.clone(), state: ViewState { fusion: None, ..state.clone() }, views: std::array::from_fn(|k| self.views[k].nav.clone()), marks: v.marks.as_they_are() }))
    }

    /// The press turned out to be the first button of a window / level drag: what it moved is
    /// put back, MPR too if that came with it.
    fn put_back(&mut self) {
        let Some(b) = self.pane.before.take() else { return };
        let v = &mut self.vessels;
        (v.s, v.away, v.seen, v.following) = (b.s, b.away, b.seen, b.following);
        v.marks.put_back(b.marks);
        if self.in_mpr() && !b.state.mpr {
            self.set_mpr(false);
        }
        if let Some(s) = &mut self.state {
            *s = ViewState { window: s.window, fusion: s.fusion.take(), ..b.state };
        }
        for (view, nav) in self.views.iter_mut().zip(b.views) {
            view.nav = nav;
        }
    }

    /// The diameters under the pictures, on their axis.
    fn pane_graph(&mut self, ui: &mut egui::Ui, rect: Rect, map: &StripMap) {
        let other = self.other_lumen().and_then(Result::ok);
        let readings = self.read_marks(&None);
        let over = ui.rect_contains_pointer(rect);
        // (As shown it is as on the screen, where Space leaves its lines.)
        let (pictured, bare) = (self.pictured(), !self.pictures.snaps.info(true));
        self.pane.hovered |= over;
        let v = &mut self.vessels;
        let (Some(p), Some(r)) = (&v.path, &v.result) else { return };
        let g = GraphInput { place: (!v.away).then_some(v.s), moving: v.marks.moving(), marks: v.marks.in_graph(&readings, p), other: other.as_deref(), references: crate::vessels::references(&readings), lengths: crate::vessels::lengths(&readings), pictured, bare };
        let answer = vessel_graph(ui, rect, egui::Id::unique("segmentation.vessel_pane.graph"), p, &|mm| map.screen(mm, 0.0).x, &|x| map.at(pos2(x, 0.0)).0, &g);
        v.marks.graph(&answer, p, r.label);
        if let Some(mm) = answer.place {
            self.go_along(mm);
            ui.ctx().request_repaint();
        }
        // (The wheel as over the picture above it.)
        let plain = ui.input(|i| i.modifiers.is_none());
        let wheel = if over && plain { polymix_imaging::take_wheel(ui.ctx()) } else { 0.0 };
        if wheel != 0.0 {
            self.step_along(wheel as f64);
            ui.ctx().request_repaint();
        }
    }

    // ------------------------------------------------------------------ drawn over them

    /// What is drawn over one picture.
    fn paint_strip(&self, ui: &egui::Ui, map: &StripMap, what: &Shown, readings: &[Reading], over: &Over) {
        let (Some(vol), Some(state)) = (&self.volume, &self.state) else { return };
        let painter = ui.painter_at(map.rect);
        let faint = Color32::from_rgb(255, 230, 120).gamma_multiply(0.6);
        for line in what.bends {
            let line: Vec<Pos2> = line.iter().map(|[s, w]| map.screen(*s, *w)).collect();
            painter.extend(egui::Shape::dotted_line(&thinned(&line), faint, 5.0, 0.8));
        }
        if let Some(t) = what.track {
            let line: Vec<Pos2> = t.at.iter().map(|a| map.screen(a[1], a[2])).collect();
            painter.line(thinned(&line), Stroke::new(1.0, LINE.gamma_multiply(0.8)));
        }
        let place = Some(self.vessels.s).filter(|_| !self.vessels.away);
        let mut taken = over.taken.clone();
        // (First the names and what is measured here: the rest gives way to them.)
        if let Some(s) = place {
            let c = what.on_line(map, s);
            // (Dark beside it: it crosses what is as bright.)
            painter.vline(c.x, map.rect.y_range(), Stroke::new(3.0, Color32::from_black_alpha(130)));
            painter.vline(c.x, map.rect.y_range(), Stroke::new(1.0, Color32::from_gray(235)));
            if what.track.is_some() {
                ring(&painter, c);
            } else {
                // The crosshair, where it is beside the axis in the plane shown.
                let (down, through) = what.grid.off(s, vol.geometry.world(state.cursor));
                if through.abs() <= 0.5 * smallest(&vol.geometry) && down.abs() > 0.5 * what.grid.px {
                    ring(&painter, map.screen(s, down));
                }
            }
            if let Some(text) = &over.says {
                let (right, left) = ((5.0, Align2::LEFT_BOTTOM), (-5.0, Align2::RIGHT_BOTTOM));
                let sides = if c.x + 90.0 < map.rect.right() { [right, left] } else { [left, right] };
                // (Higher where neither side is free.)
                let places: Vec<_> = [3.0, 20.0, 37.0].iter().flat_map(|up| sides.map(|(x, anchor)| (pos2(c.x + x, map.rect.bottom() - up), anchor))).collect();
                written(&painter, &places, text.clone(), Color32::WHITE, &mut taken);
            }
        }
        self.paint_letters(&painter, map, what, place, &mut taken);
        self.paint_strip_marks(&painter, readings, what.track.is_some(), &|mm| what.on_line(map, mm), &mut taken);
        self.paint_scale(&painter, map, over, &mut taken);
    }

    /// The points of what is measured along the vessel.
    fn paint_strip_marks(&self, painter: &egui::Painter, readings: &[Reading], dots: bool, on_line: &dyn Fn(f64) -> Pos2, taken: &mut Vec<Rect>) {
        let Some(p) = &self.vessels.path else { return };
        for m in self.vessels.marks.in_graph(readings, p) {
            let c = on_line(m.mm);
            for (width, colour) in [(3.0, Color32::from_black_alpha(200)), (1.0, MARK)] {
                if dots {
                    painter.circle_filled(c, 1.5 + width + if m.selected { 1.0 } else { 0.0 }, colour);
                    continue;
                }
                painter.vline(c.x, egui::Rangef::new(c.y - 9.0, c.y + 9.0), Stroke::new(width + if m.selected { 1.0 } else { 0.0 }, colour));
            }
            written(painter, &[(c + vec2(0.0, -10.0), Align2::CENTER_BOTTOM), (c + vec2(0.0, 10.0), Align2::CENTER_TOP)], m.label, MARK, taken);
        }
    }

    /// The patient's directions at the top and the bottom: at the place shown, and at the ends of
    /// what is seen of the vessel. (They are the same all along its course.)
    fn paint_letters(&self, painter: &egui::Painter, map: &StripMap, what: &Shown, place: Option<f64>, taken: &mut Vec<Rect>) {
        let seen = map.rect.intersect(map.image);
        if !seen.is_positive() {
            return;
        }
        let at_place = place.filter(|_| what.track.is_none()).map(|s| map.screen(s, 0.0).x - 5.0);
        // (Not one on the other.)
        let clear = |x: f32| at_place.is_none_or(|p| (p - x).abs() > 22.0);
        let mut ends = vec![(seen.left() + 5.0, Align2::LEFT_CENTER), (seen.right() - 5.0, Align2::RIGHT_CENTER)];
        if what.track.is_some() {
            ends = vec![(map.rect.left() + 5.0, Align2::LEFT_CENTER)];
        }
        let all = ends.into_iter().filter(|(x, _)| clear(*x)).chain(at_place.map(|x| (x, Align2::RIGHT_CENTER)));
        for (x, anchor) in all.filter(|(x, _)| map.rect.x_range().contains(*x)) {
            let [top, bottom] = what.grid.letters(map.at(pos2(x, 0.0)).0);
            for (letter, y) in [(top, map.rect.top() + 11.0), (bottom, map.rect.bottom() - 11.0)] {
                written(painter, &[(pos2(x, y), anchor)], letter, Color32::from_gray(200), taken);
            }
        }
    }

    /// Ten millimetres both ways, or fewer in a small view, at the bottom right, and the window
    /// beside it: as far left as other writing asks for.
    fn paint_scale(&self, painter: &egui::Painter, map: &StripMap, over: &Over, taken: &mut Vec<Rect>) {
        let k = map.points_per_mm();
        let most = 0.45 * map.rect.width().min(map.rect.height());
        let grey = Color32::from_gray(210);
        let mut left = map.rect.right() - 26.0;
        let steps = |from: f32| (0..).map(move |n| from - 12.0 * n as f32).take_while(|x| *x > map.rect.left() + 20.0);
        for mm in [10.0, 5.0, 2.0, 1.0].into_iter().filter(|mm| mm * k <= most && mm * k > 6.0) {
            let lines = |x: f32| {
                let corner = pos2(x, map.rect.bottom() - 6.0);
                [corner - vec2(mm * k, 0.0), corner - vec2(0.0, mm * k)].map(|e| [corner, e])
            };
            let free = |x: &f32| lines(*x).iter().all(|l| clear(Rect::from_two_pos(l[0], l[1]), taken));
            let places: Vec<_> = steps(left).filter(free).map(|x| (pos2(x - mm * k - 5.0, map.rect.bottom() - 3.0), Align2::RIGHT_BOTTOM)).collect();
            let Some(of) = written(painter, &places, format!("{mm:.0} mm"), grey, taken) else { continue };
            for l in lines(of.right() + mm * k + 5.0) {
                painter.line_segment(l, Stroke::new(1.5, grey));
                taken.push(Rect::from_two_pos(l[0], l[1]));
            }
            left = of.left() - 10.0;
            break;
        }
        let (c, w) = over.window;
        let places: Vec<_> = steps(left).map(|x| (pos2(x, map.rect.bottom() - 3.0), Align2::RIGHT_BOTTOM)).collect();
        written(painter, &places, format!("W {w:.0}  L {c:.0}"), Color32::from_gray(170), taken);
    }

    // ------------------------------------------------------------------ scripts, saving, agents

    /// `seg.vessel…` script steps; whether `cmd` is one.
    pub(crate) fn vessel_step(&mut self, cmd: &str, arg: &str) -> bool {
        let number = arg.trim().parse::<f64>().ok();
        match (cmd, number) {
            ("seg.vessel", _) => self.show_vessel(arg != "off"),
            ("seg.vessel_turn", Some(deg)) => self.on_vessel(|ws| ws.turn_vessel(deg)),
            ("seg.vessel_across", Some(mm)) => self.pane.set_across(mm),
            ("seg.vessel_curved", _) => self.pane.curved = arg != "off",
            ("seg.vessel_scans", _) => self.pane.both = arg == "both",
            _ => return false,
        }
        true
    }

    /// What `seg.log` says of it.
    pub(crate) fn vessel_log(&self) -> String {
        if !self.vessel_shown() {
            return String::new();
        }
        let v = self.vessels_shown();
        let length = v.path.as_ref().map_or(0.0, |p| p.path.length());
        let at = if v.away { "away".to_string() } else { format!("{:.1}", v.s) };
        let rects: String = self.pane.rects.iter().map(|(n, r)| format!(" {}={:.0},{:.0},{:.0},{:.0}", if n == "pane" { "rect" } else { n }, r.min.x, r.min.y, r.width(), r.height())).collect();
        format!(" vessel=on at={at}/{length:.1} turn={} across={:.1} scans={} curved={}{rects}", whole_turn(self.pane.turn_deg), self.pane.across_mm, if self.pane.both { "both" } else { "blended" }, if self.pane.curved { "on" } else { "off" })
    }

    /// What `vessel_view` asks of the pane; whether it asks anything.
    pub(crate) fn pane_act(&mut self, a: &Args) -> Result<bool, String> {
        if let Some(mm) = a.opt_f64("across_mm") {
            if !ACROSS.contains(&mm) {
                return Err(format!("across_mm is {} to {}", ACROSS.start(), ACROSS.end()));
            }
            self.pane.across_mm = mm;
        }
        if let Some(s) = a.opt_str("scans") {
            if s == "both" && self.scan_pair().is_none() {
                return Err("There is no second scan to show with this one (two_scans open)".into());
            }
            self.pane.both = s == "both";
        }
        if let Some(on) = a.opt_bool("curved") {
            self.pane.curved = on;
        }
        if let Some(on) = a.opt_bool("show") {
            self.show_vessel(on);
        }
        Ok(["across_mm", "scans", "curved", "show"].iter().any(|k| a.has(k)))
    }

    /// The pane as agents are told of it.
    pub(crate) fn pane_json(&self) -> Value {
        let v = &self.vessels;
        let off = self.volume.as_ref().zip(self.state.as_ref()).zip(v.path.as_ref()).map(|((vol, st), p)| p.path.nearest(vol.geometry.world(st.cursor)).1);
        json!({
            "shown": self.vessel_shown(),
            "turn_deg": (self.pane.turn_deg * 10.0).round() / 10.0,
            "across_mm": self.pane.across_mm,
            "scans": if self.pane.both { "both" } else { "blended" },
            "curved": self.pane.curved,
            "off_centerline_mm": off.map(|x| (x * 100.0).round() / 100.0),
        })
    }
}

/// A turn in whole degrees, 0 to 359 (a full turn is none).
fn whole_turn(deg: f64) -> String {
    format!("{}", (deg.round() as i64).rem_euclid(360))
}

/// Row `k` of `n` as high ones in `r`.
fn rows(r: Rect, n: usize, k: usize) -> Rect {
    let high = (r.height() - GAP * (n - 1) as f32) / n as f32;
    Rect::from_min_size(pos2(r.left(), r.top() + k as f32 * (high + GAP)), vec2(r.width(), high))
}

/// `line` without the points that hardly go on from the last.
fn thinned(line: &[Pos2]) -> Vec<Pos2> {
    let mut out: Vec<Pos2> = Vec::new();
    for p in line {
        if out.last().is_none_or(|q| q.distance(*p) >= 3.0) {
            out.push(*p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::Look;
    use crate::pair::PairLayout;
    use crate::scans::tests::{act, scan, segment_vessels, source};
    use crate::vessel_marks::Kind;
    use egui::{Event, Key, Modifiers, PointerButton, PointerButton::Primary, Vec2};
    use glam::{DMat3, DMat4};

    /// The tab as it is drawn, with an MRI-like scan and a finer one on turned axes, each with its
    /// segment and its centerline, the pane open.
    struct Rig {
        ws: SegmentationWorkspace,
        ctx: egui::Context,
        size: Vec2,
        texts: Vec<(String, Pos2)>,
        places: Vec<(String, Rect)>,
        /// How many shapes other than text the last frame drew inside the first picture.
        shapes: usize,
    }

    fn texts(s: &egui::Shape, out: &mut Vec<(String, Rect)>) {
        match s {
            egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
            egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
            _ => {}
        }
    }

    impl Rig {
        fn new() -> Self {
            let ctx = egui::Context::default();
            let mut ws = SegmentationWorkspace::new(&ctx, None);
            let truth = DMat4::from_translation(DVec3::new(2.5, -1.5, 1.0)) * DMat4::from_axis_angle(DVec3::new(0.3, -0.5, 1.0).normalize(), 0.09);
            let r = DMat3::from_axis_angle(DVec3::new(1.0, 1.0, 0.2).normalize(), 0.5);
            ws.finish_loading(Ok(scan("mri", [56, 52, 40], 0.8, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(0.0, -2.0, 0.0), DMat4::IDENTITY)), false);
            ws.source = Some(source("T1 post"));
            segment_vessels(&mut ws);
            ws.finish_second(Ok(scan("cbct", [72, 72, 60], 0.5, [r.x_axis, r.y_axis, r.z_axis], DVec3::new(1.0, -3.0, 2.0), truth)), source("CBCT"));
            ws.switch_scan().unwrap();
            segment_vessels(&mut ws);
            ws.switch_scan().unwrap();
            ws.scans.set_pose(truth);
            let mut rig = Self { ws, ctx, size: vec2(1440.0, 900.0), texts: Vec::new(), places: Vec::new(), shapes: 0 };
            for _ in 0..2 {
                rig.centerline();
                rig.ws.switch_scan().unwrap();
            }
            rig.ws.message = None;
            rig.ws.show_vessel(true);
            rig.idle(4);
            rig
        }

        fn paired(layout: PairLayout) -> Self {
            let mut rig = Self::new();
            rig.ws.set_side_by_side(true).unwrap();
            rig.ws.scans.pair.show(layout, 0);
            rig.idle(4);
            rig
        }

        fn centerline(&mut self) {
            act(&mut self.ws, &self.ctx, "centerline", json!({"segment": "lumen"})).unwrap();
            for _ in 0..400 {
                polymix_workspace::Workspace::tick(&mut self.ws, &self.ctx, true);
                if self.ws.vessels.result.is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            // (The trunk and its longest branch.)
            self.ws.vessels.pick(0, PathStart::Root).unwrap();
            self.ws.sync_path();
        }

        fn frame(&mut self, events: Vec<Event>) {
            let time = self.ctx.input(|i| i.time) + 0.12;
            let input = egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)), events, ..Default::default() };
            let ws = &mut self.ws;
            let out = self.ctx.run_ui(input, |ui| {
                ws.place_other();
                ws.keys(&ui.ctx().clone());
                ws.look_strip(ui);
                if ws.look.look == Look::Current {
                    egui::Panel::top("toolbar").show(ui, |ui| ws.toolbar(ui));
                    ws.read_back();
                    egui::Panel::bottom("status").show(ui, |ui| ws.status(ui));
                    egui::Panel::left("editor").default_size(340.0).show(ui, |ui| ws.editor(ui));
                } else {
                    ws.look_panels(ui);
                }
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| ws.views_ui(ui, None));
            });
            self.places.clear();
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut self.places));
            self.texts = self.places.iter().map(|(t, r)| (t.clone(), r.center())).collect();
            let lumen = self.ws.pane.rects.iter().find(|r| r.0.starts_with("lumen")).map(|r| r.1);
            self.shapes = out.shapes.iter().filter(|s| lumen.is_some_and(|r| r.expand(0.5).contains_rect(s.shape.visual_bounding_rect()))).count();
        }

        fn idle(&mut self, n: usize) {
            (0..n).for_each(|_| self.frame(vec![]));
        }

        fn press(&mut self, pos: Pos2, button: PointerButton, pressed: bool) {
            self.frame(vec![Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE }]);
        }

        fn point(&mut self, p: Pos2) {
            self.frame(vec![Event::PointerMoved(p)]);
        }

        fn click(&mut self, p: Pos2) {
            self.point(p);
            self.press(p, Primary, true);
            self.press(p, Primary, false);
            self.idle(4);
        }

        fn drag(&mut self, from: Pos2, by: Vec2, button: PointerButton) {
            self.point(from);
            self.press(from, button, true);
            (1..=4).for_each(|k| self.point(from + by * (k as f32 / 4.0)));
            self.press(from + by, button, false);
            self.idle(4);
        }

        fn double_click(&mut self, p: Pos2) {
            self.point(p);
            for down in [true, false, true, false] {
                self.press(p, Primary, down);
            }
            self.idle(4);
        }

        fn key(&mut self, key: Key) {
            for pressed in [true, false] {
                self.frame(vec![Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE }]);
            }
            self.idle(2);
        }

        fn wheel(&mut self, p: Pos2, notches: f32, modifiers: Modifiers) {
            self.point(p);
            self.frame(vec![
                Event::ModifiersChanged(modifiers),
                Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: vec2(0.0, notches), phase: egui::TouchPhase::Move, modifiers, source: egui::MouseWheelSource::Wheel },
            ]);
            self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
            self.idle(2);
        }

        fn rect(&self, name: &str) -> Rect {
            self.ws.pane.rects.iter().find(|r| r.0 == name).unwrap_or_else(|| panic!("no {name} in {:?}", self.ws.pane.rects)).1
        }

        /// Where `mm` along the path is in the picture of scan `n`, on its line.
        fn along(&self, n: usize, mm: f64) -> Pos2 {
            let grid = &self.ws.pane.grids.as_ref().unwrap().1.lumen;
            self.ws.pane.lumen[n].map(grid, self.rect(&format!("lumen{}", n + 1))).screen(mm, 0.0)
        }

        fn length(&self) -> f64 {
            self.ws.vessels.path.as_ref().unwrap().path.length()
        }

        fn crosshair(&self) -> DVec3 {
            self.ws.volume.as_ref().unwrap().geometry.world(self.ws.state.as_ref().unwrap().cursor)
        }

        fn on_path(&self, mm: f64) -> DVec3 {
            self.ws.vessels.path.as_ref().unwrap().path.at(mm).centre
        }

        /// The texts drawn over the pane's pictures.
        fn over(&self) -> Vec<&str> {
            let rects: Vec<Rect> = self.ws.pane.rects.iter().filter(|r| r.0.starts_with("lumen")).map(|r| r.1).collect();
            self.texts.iter().filter(|t| rects.iter().any(|r| r.contains(t.1))).map(|t| t.0.as_str()).collect()
        }
    }

    /// The direction the lumen view has down, in scan 1's millimetres.
    fn down(rig: &Rig, second: bool) -> DVec3 {
        let ws = &rig.ws;
        let p = ws.vessels.path.as_ref().unwrap();
        let d = p.path.at(ws.vessels.s).dir(ws.pane.turn_deg.to_radians());
        if second { ws.scans.pose.transform_vector3(d) } else { d }
    }

    #[test]
    fn the_pane_fits_in_every_look_and_layout() {
        let mut rig = Rig::new();
        let mut seen = 0;
        for size in [vec2(900.0, 600.0), vec2(1440.0, 900.0)] {
            rig.size = size;
            for look in Look::ALL {
                rig.ws.look.look = look;
                for (pair, layouts) in [(false, 3), (true, 4)] {
                    rig.ws.set_side_by_side(pair).unwrap();
                    for l in 0..layouts {
                        for both in [false, true] {
                            if pair {
                                rig.ws.scans.pair.show(PairLayout::ALL[l], 0);
                            } else {
                                rig.ws.layout = polymix_imaging::Layout::ALL[l];
                            }
                            rig.ws.pane.both = both;
                            rig.idle(3);
                            let what = format!("{size} {look:?} pair {pair} layout {l} both {both}");
                            let pane = rig.rect("pane");
                            assert!(pane.is_positive() && Rect::from_min_size(Pos2::ZERO, size).contains_rect(pane), "{what}: {pane}");
                            let views: Vec<Rect> = if pair { rig.ws.scans.pair.rects.iter().flatten().copied().chain([rig.ws.rects[1]]).collect() } else { rig.ws.rects.to_vec() };
                            let views: Vec<Rect> = views.into_iter().filter(|r| r.is_positive()).collect();
                            assert!(views.len() >= 2 && views.iter().all(|r| r.bottom() <= pane.top() + 0.5), "{what}: {views:?} {pane}");
                            let parts: Vec<&(String, Rect)> = rig.ws.pane.rects.iter().skip(1).collect();
                            assert_eq!(parts.iter().filter(|p| p.0.starts_with("lumen")).count(), 1 + both as usize, "{what}");
                            // (Over the graph or beside it.)
                            let apart = |a: Rect, b: Rect| a.top() >= b.bottom() - 0.5 || b.top() >= a.bottom() - 0.5 || a.left() >= b.right() - 0.5 || b.left() >= a.right() - 0.5;
                            for (k, a) in parts.iter().enumerate() {
                                assert!(a.1.is_positive() && a.1.width() > 50.0 && a.1.height() > 15.0 && pane.expand(0.5).contains_rect(a.1), "{what}: {a:?}");
                                assert!(parts[k + 1..].iter().all(|b| apart(a.1, b.1)), "{what}: {parts:?}");
                            }
                            // (egui says so on the screen when two things have one id.)
                            assert!(!rig.texts.iter().any(|t| t.0.contains("use of") && t.0.contains("ID")), "{what}: {:?}", rig.texts);
                            seen += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(seen, 2 * Look::ALL.len() * 14);
    }

    #[test]
    fn a_press_in_a_picture_goes_there_and_left_and_right_together_set_its_window() {
        for (pair, mpr) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            rig.ws.pane.both = true;
            rig.ws.set_mpr(mpr);
            rig.ws.vessels.align = true;
            rig.idle(3);
            let length = rig.length();
            for n in [0, 1] {
                let what = format!("pair {pair} mpr {mpr} scan {}", n + 1);
                let (a, b) = (rig.along(n, length * 0.3), rig.along(n, length * 0.7));
                rig.click(a);
                assert!((rig.ws.vessels.s - length * 0.3).abs() < 0.1, "{what}: {}", rig.ws.vessels.s);
                assert!(rig.crosshair().distance(rig.on_path(length * 0.3)) < 0.15, "{what}");
                assert!(!rig.ws.scans.editing_second, "{what}: the scan in use stays");
                // Dragged on.
                rig.press(a, Primary, true);
                rig.point(a.lerp(b, 0.5));
                rig.point(b);
                assert!((rig.ws.vessels.s - length * 0.7).abs() < 0.1, "{what}: {}", rig.ws.vessels.s);
                rig.press(b, Primary, false);
                rig.idle(4);
                // Left, then right: a window drag, and what the press moved is put back.
                let window = |ws: &SegmentationWorkspace, k: usize| if k == 0 { ws.state.as_ref().unwrap().window } else { ws.scans.other.as_ref().unwrap().state.as_ref().unwrap().window };
                let (was, at) = ([0, 1].map(|k| window(&rig.ws, k)), rig.crosshair());
                let (frames, s) = (rig.ws.state.as_ref().unwrap().frames, rig.ws.vessels.s);
                rig.point(a);
                rig.press(a, Primary, true);
                assert!((rig.ws.vessels.s - length * 0.3).abs() < 0.1);
                rig.press(a, PointerButton::Secondary, true);
                rig.point(a + vec2(30.0, 20.0));
                rig.point(a + vec2(60.0, 30.0));
                rig.press(a + vec2(60.0, 30.0), PointerButton::Secondary, false);
                rig.press(a + vec2(60.0, 30.0), Primary, false);
                rig.idle(3);
                assert!((rig.ws.vessels.s - s).abs() < 1e-6 && rig.crosshair().distance(at) < 1e-6, "{what}: {}", rig.ws.vessels.s);
                let now = rig.ws.state.as_ref().unwrap().frames;
                assert!(now.is_some() == frames.is_some() && now.iter().flatten().flatten().zip(frames.iter().flatten().flatten()).all(|(a, b)| a.distance(*b) < 1e-9), "{what}");
                assert!(window(&rig.ws, n) != was[n] && window(&rig.ws, 1 - n) == was[1 - n], "{what}: its own window");
            }
        }
    }

    #[test]
    fn a_press_on_the_course_goes_to_the_place_above_or_below_it() {
        for (pair, both) in [(false, false), (false, true), (true, true)] {
            let mut rig = if pair { Rig::paired(PairLayout::Rows) } else { Rig::new() };
            rig.ws.pane.both = both;
            rig.idle(2);
            let length = rig.length();
            for n in 0..1 + both as usize {
                let (grid, track) = rig.ws.pane.grids.as_ref().unwrap().1.curve.clone().unwrap();
                let map = rig.ws.pane.curve[n].map(&grid, rig.rect(&format!("curved{}", n + 1)));
                for part in [0.3, 0.8] {
                    let (x, y) = track.of_s(length * part);
                    rig.click(map.screen(x, y) + vec2(0.0, 9.0));
                    assert!((rig.ws.vessels.s - length * part).abs() < 0.3, "pair {pair} scan {} at {part}: {} of {length}", n + 1, rig.ws.vessels.s);
                }
                // Its zoom is its own.
                let at = map.rect.center();
                rig.drag(at, vec2(0.0, -40.0), PointerButton::Middle);
                assert!(rig.ws.pane.curve[n].nav.zoom != 1.0 && rig.ws.pane.curve[0].nav.zoom == rig.ws.pane.curve[1].nav.zoom && rig.ws.pane.lumen[n].nav.zoom == 1.0);
                rig.ws.pane.fit();
                rig.idle(1);
                // The letters say what is up; Space takes them and the line away.
                assert!(rig.texts.iter().filter(|t| map.rect.contains(t.1)).any(|t| ["S", "A", "P", "I", "L", "R"].contains(&t.0.as_str())), "{:?}", rig.texts);
            }
            // Left out, the straightened vessel has the width.
            let narrow = rig.rect("lumen1").width();
            rig.ws.pane.curved = false;
            rig.idle(2);
            assert!(rig.rect("lumen1").width() > 1.4 * narrow && !rig.ws.pane.rects.iter().any(|r| r.0.starts_with("curved")));
        }
    }

    /// What a turn, a step along and a change of the window cost on a large volume.
    #[test]
    #[ignore = "timing"]
    fn timing_on_a_large_volume() {
        for two in [false, true] {
            let mut rig = Rig::new();
            let big = |name: &str| scan(name, [512, 512, 600], 0.3, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO, DMat4::IDENTITY);
            let mut ws = SegmentationWorkspace::new(&rig.ctx, None);
            ws.finish_loading(Ok(big("a")), false);
            ws.source = Some(source("a"));
            if two {
                ws.finish_second(Ok(big("b")), source("b"));
            }
            let points: Vec<DVec3> = (0..=600).map(|k| k as f64 * 0.0222).map(|a| DVec3::new(21.0 * a.cos(), 21.0 * a.sin(), 7.0 * a - 45.0)).collect();
            ws.vessels.result = Some(crate::vessel_follow::tests::line(ws.volume.as_ref().unwrap(), &points, 5));
            rig.ws = ws;
            rig.ws.pane.both = two;
            rig.ws.show_vessel(true);
            rig.idle(3);
            println!("two {two}: {:.0} mm, lumen {:?}", rig.length(), rig.ws.pane.grids.as_ref().unwrap().1.lumen.size());
            let time = |what: &str, rig: &mut Rig, step: &mut dyn FnMut(&mut Rig, usize)| {
                let t = std::time::Instant::now();
                (0..20).for_each(|k| {
                    step(rig, k);
                    rig.frame(vec![]);
                });
                println!("two {two}: {what} {:.1} ms a frame", t.elapsed().as_secs_f64() * 50.0);
            };
            time("nothing", &mut rig, &mut |_, _| ());
            time("turn", &mut rig, &mut |r, k| r.ws.turn_vessel(k as f64 * 3.0));
            time("along", &mut rig, &mut |r, k| r.ws.go_along(100.0 + k as f64));
            time("window", &mut rig, &mut |r, k| r.ws.state.as_mut().unwrap().window = (100.0 + k as f64, 300.0));
            rig.ws.show_vessel(false);
            time("along, the pane closed", &mut rig, &mut |r, k| r.ws.go_along(150.0 + k as f64));
        }
    }

    #[test]
    fn a_window_drag_begun_in_2d_leaves_it_in_2d() {
        let mut rig = Rig::new();
        rig.ws.vessels.align = true;
        rig.ws.set_mpr(false);
        rig.idle(3);
        let (a, at) = (rig.along(0, 5.0), rig.crosshair());
        rig.point(a);
        rig.press(a, Primary, true);
        assert!(rig.ws.in_mpr(), "a press follows the vessel");
        rig.press(a, PointerButton::Secondary, true);
        rig.point(a + vec2(40.0, 0.0));
        rig.press(a, PointerButton::Secondary, false);
        rig.press(a, Primary, false);
        rig.idle(3);
        assert!(!rig.ws.in_mpr() && rig.crosshair().distance(at) < 1e-6 && rig.ws.vessels.following.is_none());
    }

    #[test]
    fn the_wheel_goes_along_and_with_shift_it_turns_the_vessel() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Rows) } else { Rig::new() };
            rig.ws.vessels.align = true;
            let length = rig.length();
            let p = rig.along(0, length * 0.5);
            rig.click(p);
            for name in ["lumen1", "graph"] {
                let (at, s) = (rig.rect(name).center(), rig.ws.vessels.s);
                rig.wheel(at, 2.0, Modifiers::NONE);
                let up = rig.ws.vessels.s - s;
                assert!(up > 0.5, "pair {pair} {name}: {up}");
                rig.wheel(at, -2.0, Modifiers::NONE);
                assert!((rig.ws.vessels.s - s).abs() < 1e-6);
            }
            // The arrow keys while the pointer is there.
            let s = rig.ws.vessels.s;
            rig.key(Key::ArrowUp);
            assert!(rig.ws.vessels.s > s + 0.1);
            // Turned: the view along the vessel in the plane of the picture turns with it.
            let at = |rig: &Rig| rig.ws.vessels.path.as_ref().unwrap().path.at(rig.ws.vessels.s);
            let shown = |rig: &Rig| {
                let (f, d, across) = (rig.ws.state.as_ref().unwrap().frames.unwrap(), down(rig, false), rig.ws.across().unwrap());
                let through = at(rig).tangent.cross(d);
                (0..3).filter(|k| *k != across).map(|k| f[k][2].dot(through).abs()).fold(0.0, f64::max)
            };
            assert!(shown(&rig) > 1.0 - 1e-6, "one of them shows the picture's plane: {}", shown(&rig));
            let deg = rig.ws.pane.turn_deg;
            rig.wheel(rig.rect("lumen1").center(), 3.0, Modifiers::SHIFT);
            let by = Pane::turned(rig.ws.pane.turn_deg - deg);
            assert!((by - 15.0).abs() < 1e-6 || (by - 345.0).abs() < 1e-6, "{by}");
            assert!(shown(&rig) > 1.0 - 1e-6 && rig.ws.across().is_some(), "{}", shown(&rig));
        }
    }

    #[test]
    fn marks_are_placed_and_dragged_in_the_picture() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            let length = rig.length();
            rig.ws.vessels.marks.choose(Some(Kind::Length));
            rig.idle(2);
            rig.click(rig.along(0, length * 0.2));
            rig.click(rig.along(0, length * 0.6));
            assert_eq!(rig.ws.vessels.marks.items.len(), 1);
            let mm = |rig: &Rig| match rig.ws.read_marks(&None).first() {
                Some(r) => r.found.as_ref().unwrap().text(),
                None => panic!("no reading"),
            };
            let first = mm(&rig);
            assert!(first.contains(&format!("{:.1}", length * 0.4)), "{first} of {length}");
            rig.ws.vessels.marks.choose(None);
            rig.idle(2);
            let (a, b) = (rig.along(0, length * 0.6), rig.along(0, length * 0.8));
            // (Beside it: the point does not jump to the pointer.)
            rig.point(a + vec2(3.0, 2.0));
            rig.press(a + vec2(3.0, 2.0), Primary, true);
            rig.point(a.lerp(b, 0.5));
            rig.point(b);
            rig.press(b, Primary, false);
            rig.idle(3);
            assert!(mm(&rig).contains(&format!("{:.1}", length * 0.6)), "{} of {length}", mm(&rig));
            assert_eq!(rig.ws.vessels.marks.items.len(), 1);
        }
    }

    /// The vessel in the other scan and the line graph's second curve are at the anatomy the
    /// slices show beside each other, also when that is not where the placement has it.
    #[test]
    fn scans_kept_apart_are_so_in_the_pane_and_the_graph() {
        let mut rig = Rig::paired(PairLayout::Columns);
        rig.idle(2);
        let to_voxel = |rig: &Rig| rig.ws.profile_images().pop().unwrap().to_voxel;
        let at = rig.ws.state.as_ref().unwrap().cursor;
        let beside = |rig: &Rig| rig.ws.scans.other.as_ref().unwrap().state.as_ref().unwrap().cursor;
        assert!(to_voxel(&rig).transform_point3(at).distance(beside(&rig)) < 1e-6);
        // Scan 1 moved alone, and linked again.
        rig.ws.scans.pair.linked = false;
        rig.idle(1);
        rig.ws.state.as_mut().unwrap().cursor += DVec3::new(0.0, 4.0, 1.0);
        rig.idle(1);
        let placed = rig.ws.scans.to_other_world();
        assert_eq!(rig.ws.to_other_as_kept(), placed, "not linked, there is only the placement");
        rig.ws.scans.pair.linked = true;
        rig.idle(2);
        let apart = rig.ws.scans.pair.apart().expect("kept apart");
        for _ in 0..2 {
            let at = rig.ws.state.as_ref().unwrap().cursor;
            assert!(to_voxel(&rig).transform_point3(at).distance(beside(&rig)) < 1e-6);
            let (here, w) = (rig.ws.to_other_as_kept(), rig.crosshair());
            assert!((here.transform_point3(w).distance(rig.ws.scans.to_other_world().transform_point3(w)) - apart).abs() < 1e-6);
            rig.ws.switch_scan().unwrap();
            rig.idle(2);
        }
        // And one over the other: the placement alone.
        rig.ws.set_side_by_side(false).unwrap();
        assert_eq!(rig.ws.to_other_as_kept(), rig.ws.scans.to_other_world());
    }

    #[test]
    fn what_is_measured_with_clicks_is_read_in_the_pane() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            let length = rig.length();
            let says = |rig: &Rig| rig.texts.iter().find(|t| rig.ws.pane.rects.iter().any(|r| r.0 == "result" && r.1.contains(t.1))).map(|t| t.0.clone());
            assert_eq!(says(&rig), None);
            rig.ws.vessels.marks.choose(Some(Kind::Narrowing));
            rig.idle(2);
            assert!(says(&rig).unwrap().starts_with("Click the narrow place"));
            rig.click(rig.along(0, length * 0.5));
            assert!(says(&rig).unwrap().starts_with("Click a normal place"));
            rig.click(rig.along(0, length * 0.2));
            let result = says(&rig).unwrap();
            assert!(result.starts_with("Narrowing: ") && result.contains(" by diameter"), "{result}");
            rig.ws.vessels.marks.choose(Some(Kind::Length));
            rig.idle(1);
            rig.click(rig.along(0, length * 0.3));
            rig.click(rig.along(0, length * 0.7));
            assert!(says(&rig).unwrap().starts_with("Length: ") && says(&rig).unwrap().contains(&format!("{:.1} mm", length * 0.4)), "{:?}", says(&rig));
            // Dragged, it is read on; none selected, the pictures stay where they are.
            rig.ws.vessels.marks.choose(None);
            rig.idle(1);
            let (a, b, at) = (rig.along(0, length * 0.7), rig.along(0, length * 0.8), rig.rect("lumen1"));
            rig.point(a);
            rig.press(a, Primary, true);
            rig.point(a.lerp(b, 0.5));
            rig.point(b);
            rig.idle(1);
            assert!(says(&rig).unwrap().contains(&format!("{:.1} mm", length * 0.5)), "{:?}", says(&rig));
            rig.press(b, Primary, false);
            rig.ws.vessels.marks.selected = None;
            rig.idle(2);
            assert!(says(&rig).unwrap().contains("to read it here") && rig.rect("lumen1") == at);
        }
    }

    /// In narrow panes, with the slider and with points near the names.
    #[test]
    fn what_is_written_over_the_pictures_is_not_on_other_writing() {
        let mut seen = 0;
        for (size, look, pair) in [(vec2(1100.0, 760.0), Look::Workbench, true), (vec2(1100.0, 760.0), Look::Current, true), (vec2(900.0, 600.0), Look::Sections, false)] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            (rig.size, rig.ws.look.look) = (size, look);
            let length = rig.length();
            rig.ws.vessels.marks.choose(Some(Kind::Narrowing));
            rig.idle(3);
            for part in [0.5, 0.06, 0.9] {
                rig.click(rig.along(0, length * part));
            }
            rig.ws.vessels.marks.choose(None);
            for (both, across) in [(false, 20.0), (true, 20.0), (false, 6.0), (true, 6.0)] {
                rig.ws.pane.both = both;
                rig.ws.pane.set_across(across);
                for part in [0.05, 0.3, 0.6, 0.95] {
                    rig.ws.go_along(length * part);
                    rig.idle(3);
                    for n in 0..1 + both as usize {
                        let view = rig.rect(&format!("lumen{}", n + 1));
                        // (A shadowed text is there several times, a point aside.)
                        let over: Vec<&(String, Rect)> = rig.places.iter().filter(|t| view.contains(t.1.center())).collect();
                        for (k, a) in over.iter().enumerate() {
                            for b in over[k + 1..].iter().filter(|b| b.0 != a.0) {
                                assert!(!a.1.shrink(0.5).intersects(b.1.shrink(0.5)), "{look:?} both {both} across {across} at {part}: {a:?} {b:?}");
                                seen += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(seen > 500, "{seen}");
    }

    #[test]
    fn it_opens_closes_and_fills_without_leaving_the_area_empty() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            let views = |rig: &Rig| if pair { rig.ws.scans.pair.rects.iter().flatten().any(|r| r.is_positive()) } else { rig.ws.rects.iter().any(|r| r.is_positive()) };
            assert!(views(&rig) && rig.ws.vessel_shown());
            rig.double_click(rig.rect("lumen1").center());
            assert!(rig.ws.maximized == Some(FULL) && !views(&rig) && rig.rect("pane").height() > 600.0, "pair {pair}");
            rig.key(Key::V);
            assert!(!rig.ws.vessel_shown() && views(&rig) && rig.ws.maximized.is_none() && rig.ws.pane.rects.is_empty(), "pair {pair}");
            rig.key(Key::V);
            assert!(rig.ws.vessel_shown() && views(&rig));
            rig.double_click(rig.rect("lumen1").center());
            rig.double_click(rig.rect("lumen1").center());
            assert!(rig.ws.vessel_shown() && views(&rig) && rig.ws.maximized.is_none());
            // Its height is dragged, and kept within bounds.
            let (pane, from) = (rig.rect("pane"), rig.rect("pane").center_top() + vec2(0.0, 2.0));
            rig.point(from);
            rig.press(from, Primary, true);
            rig.point(from - vec2(0.0, 60.0));
            rig.idle(1);
            assert!((rig.rect("pane").height() - pane.height() - 60.0).abs() < 4.0, "{} {}", rig.rect("pane"), pane);
            rig.point(pos2(from.x, 5.0));
            rig.idle(1);
            assert_eq!(rig.ws.pane.share, *SHARES.end());
            rig.press(pos2(from.x, 5.0), Primary, false);
            // Its own button.
            let close = rig.texts.iter().find(|t| t.0 == "×" && rig.rect("pane").contains(t.1)).unwrap().1;
            rig.click(close);
            assert!(!rig.ws.vessel_shown() && views(&rig));
        }
        // Another view fills the area: V shows the pane, and the other views again.
        let mut rig = Rig::new();
        rig.ws.maximized = Some(0);
        rig.idle(2);
        assert!(!rig.ws.vessel_shown() && rig.ws.pane.rects.is_empty());
        rig.key(Key::V);
        assert!(rig.ws.vessel_shown() && rig.ws.maximized.is_none());
        rig.ws.fill_vessel(true);
        rig.idle(1);
        rig.ws.set_side_by_side(true).unwrap();
        rig.idle(2);
        assert!(rig.ws.vessel_shown() && rig.ws.scans.pair.rects.iter().flatten().any(|r| r.is_positive()));
    }

    #[test]
    fn the_names_are_the_ones_the_app_shows_and_space_hides_all_that_is_written() {
        for both in [false, true] {
            let mut rig = Rig::new();
            rig.ws.pane.both = both;
            rig.idle(1);
            rig.click(rig.along(0, 6.0));
            assert!(rig.over().iter().any(|t| t.contains("T1 post")) && rig.over().iter().any(|t| t.contains("CBCT")), "{:?}", rig.over());
            assert!(rig.over().iter().any(|t| t.starts_with("6.0 mm")), "{:?}", rig.over());
            assert!(rig.over().iter().any(|t| t.starts_with("W ")) && rig.over().iter().any(|t| t.ends_with(" mm")));
            rig.ws.name_images(&|_| "hidden".into());
            rig.idle(1);
            assert!(!rig.over().iter().any(|t| t.contains("T1 post") || t.contains("CBCT")), "{:?}", rig.over());
            assert!(rig.over().iter().any(|t| t.contains("hidden")));
            let with = rig.shapes;
            rig.key(Key::Space);
            assert!(!rig.ws.info && rig.over().is_empty(), "{:?}", rig.over());
            assert!(rig.shapes < with, "{} {with}", rig.shapes);
        }
    }

    #[test]
    fn what_is_written_at_the_bottom_stands_apart() {
        for (width, across) in [(1440.0, 20.0), (1000.0, 60.0), (900.0, 200.0)] {
            let mut rig = Rig::new();
            rig.size.x = width;
            rig.ws.pane.set_across(across);
            rig.idle(3);
            let length = rig.length();
            for part in [0.1, 0.4, 0.6, 0.95] {
                rig.ws.go_along(length * part);
                rig.idle(2);
                let view = rig.rect("lumen1");
                let of = |start: &str| rig.places.iter().find(|t| t.0.starts_with(start) && view.contains(t.1.center())).unwrap_or_else(|| panic!("no {start}, {width} {across} {part}")).1;
                let (window, place) = (of("W "), of(&format!("{:.1} mm", length * part)));
                assert!(!window.intersects(place) && view.contains_rect(window), "{width} {across} {part}: {window} {place}");
            }
        }
    }

    #[test]
    fn the_direction_held_stays_when_the_path_or_the_scan_changes() {
        let mut rig = Rig::new();
        rig.click(rig.along(0, 8.0));
        rig.ws.turn_vessel(70.0);
        rig.idle(2);
        let (deg, held) = (rig.ws.pane.turn_deg, down(&rig, false));
        rig.ws.switch_scan().unwrap();
        rig.idle(3);
        let there = down(&rig, true);
        assert!(there.dot(held) > 0.95, "{there} {held}");
        rig.ws.switch_scan().unwrap();
        rig.idle(3);
        let off = |rig: &Rig| (rig.ws.pane.turn_deg - deg + 180.0).rem_euclid(360.0) - 180.0;
        assert!(off(&rig).abs() < 0.2, "{}", off(&rig));
        // From the other end the vessel runs the other way: what is down stays down.
        let starts = rig.ws.vessels.starts(0);
        let tip = starts.iter().find(|s| matches!(s.0, PathStart::Tip(_))).expect("another tip").0;
        rig.ws.vessels.pick(0, tip).unwrap();
        rig.idle(3);
        assert!(rig.ws.vessels.path.as_ref().unwrap().key.1 == tip);
        let s = rig.ws.vessels.s;
        assert!(down(&rig, false).dot(held) > 0.8 || rig.ws.vessels.away, "at {s}: {} {held}", down(&rig, false));
    }

    #[test]
    fn going_from_scan_to_scan_does_not_turn_the_vessel_little_by_little() {
        // The second scan's line leans 15 degrees to the first's, on a bend; and once more
        // running the other way.
        for back in [false, true] {
            for follow in [false, true] {
                let mut rig = Rig::new();
                let bend = |lean: f64, back: bool| {
                    let q = DQuat::from_axis_angle(DVec3::Y, lean.to_radians());
                    let mut line: Vec<DVec3> = (0..=60).map(|k| k as f64 / 60.0).map(|a| q * DVec3::new(14.0 * (1.0 - a.cos()), 2.0 * a, 14.0 * a.sin() - 6.0)).collect();
                    if back {
                        line.reverse();
                    }
                    line
                };
                rig.ws.scans.set_pose(DMat4::IDENTITY);
                for (n, lean) in [(0, 0.0), (1, 15.0)] {
                    rig.ws.on_side(n, |ws| {
                        ws.vessels = crate::vessels::Vessels { align: follow, ..Default::default() };
                        ws.vessels.result = Some(crate::vessel_follow::tests::line(ws.volume.as_ref().unwrap(), &bend(lean, back && n == 1), 900 + n as u64));
                    });
                }
                rig.idle(2);
                rig.ws.go_along(7.0);
                rig.ws.turn_vessel(75.0);
                rig.idle(2);
                assert_eq!(rig.ws.across().is_some(), follow);
                let (deg, frames) = (rig.ws.pane.turn_deg, rig.ws.state.as_ref().unwrap().frames);
                for k in 0..20 {
                    rig.ws.switch_scan().unwrap();
                    rig.idle(2);
                    if k % 2 == 0 {
                        assert_eq!(rig.ws.across().is_some(), follow);
                        continue;
                    }
                    let off = (rig.ws.pane.turn_deg - deg + 180.0).rem_euclid(360.0) - 180.0;
                    assert!(off.abs() < 1.0, "back {back} follow {follow}, there and back {} times: {off} degrees", k / 2 + 1);
                }
                // The slices are where they were too, and with the picture.
                if let (Some(a), Some(b)) = (frames, rig.ws.state.as_ref().unwrap().frames) {
                    assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| a.dot(*b) > 1f64.to_radians().cos()), "back {back}: {a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn a_window_drag_begun_on_a_point_leaves_the_measurement_as_it_was() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            let length = rig.length();
            rig.ws.add_mark(Kind::Narrowing, &[length * 0.3, length * 0.6]).unwrap();
            rig.ws.add_mark(Kind::Length, &[length * 0.1, length * 0.8]).unwrap();
            rig.idle(2);
            let was = rig.ws.vessels.marks.as_they_are();
            let at = rig.along(0, length * 0.6);
            rig.point(at + vec2(2.0, 0.0));
            rig.press(at + vec2(2.0, 0.0), Primary, true);
            rig.point(at + vec2(12.0, 1.0));
            assert!(rig.ws.vessels.marks.moving() && rig.ws.vessels.marks.items != was.0, "the point is dragged so far");
            rig.press(at + vec2(12.0, 1.0), PointerButton::Secondary, true);
            for x in [30.0, 60.0] {
                rig.point(at + vec2(x, 9.0));
            }
            rig.press(at + vec2(60.0, 9.0), PointerButton::Secondary, false);
            rig.point(at + vec2(70.0, 9.0));
            rig.press(at + vec2(70.0, 9.0), Primary, false);
            rig.idle(2);
            assert!(rig.ws.vessels.marks.as_they_are() == was && !rig.ws.vessels.marks.moving(), "pair {pair}");
        }
    }

    #[test]
    fn another_image_starts_with_a_vessel_view_of_its_own() {
        let mut rig = Rig::new();
        rig.ws.pane.set_across(33.0);
        rig.ws.turn_vessel(70.0);
        rig.ws.pane.lumen[0].nav.zoom = 5.0;
        rig.ws.fill_vessel(true);
        rig.idle(2);
        // The same segments on another image of the grid: as it was.
        rig.ws.forget_volume(true);
        assert!(rig.ws.pane.turn_deg == 70.0 && rig.ws.maximized == Some(FULL));
        rig.ws.forget_volume(false);
        rig.ws.finish_loading(Ok(scan("next", [40, 44, 48], 0.7, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO, DMat4::IDENTITY)), false);
        rig.idle(3);
        assert!(rig.ws.vessel_shown() && rig.ws.rects.iter().any(|r| r.is_positive()), "the image is seen");
        assert_eq!(rig.ws.pane.lumen[0].nav.zoom, 1.0);
        rig.ws.vessels.result = Some(crate::vessel_follow::tests::line(rig.ws.volume.as_ref().unwrap(), &[DVec3::new(0.0, 0.0, -8.0), DVec3::new(1.0, 4.0, 8.0)], 901));
        rig.idle(3);
        assert_eq!((rig.ws.pane.turn_deg, rig.ws.pane.across_mm), (0.0, 33.0), "turned by nobody; what is set stays");
    }

    #[test]
    fn a_double_click_in_the_empty_pane_brings_the_views_back() {
        let mut rig = Rig::new();
        rig.ws.vessels.result = None;
        rig.ws.fill_vessel(true);
        rig.idle(3);
        let at = rig.rect("pane").center() + vec2(0.0, 150.0);
        rig.double_click(at);
        assert!(rig.ws.maximized.is_none() && rig.ws.rects.iter().any(|r| r.is_positive()) && rig.ws.vessel_shown());
        rig.double_click(rig.rect("pane").left_bottom() + vec2(30.0, -20.0));
        assert_eq!(rig.ws.maximized, Some(FULL));
    }

    #[test]
    fn a_scan_closed_is_let_go_by_the_pane() {
        for (pair, both, shown) in [(false, false, true), (false, false, false), (false, true, true), (true, false, true), (true, true, false)] {
            let mut rig = if pair { Rig::paired(PairLayout::Columns) } else { Rig::new() };
            rig.ws.pane.both = both;
            // (Either scan in the views: each is held over the other.)
            for _ in 0..2 {
                rig.idle(2);
                rig.click(rig.along(rig.ws.scans.editing_second as usize, 5.0));
                rig.ws.switch_scan().unwrap();
            }
            rig.idle(2);
            let second = std::sync::Arc::downgrade(rig.ws.scans.other_volume().unwrap());
            rig.ws.show_vessel(shown);
            rig.ws.close_second().unwrap();
            assert_eq!(second.strong_count(), 0, "pair {pair} both {both} shown {shown}");
            rig.idle(2);
            let first = std::sync::Arc::downgrade(rig.ws.volume.as_ref().unwrap());
            rig.ws.forget_volume(true);
            assert_eq!(first.strong_count(), 0, "pair {pair} both {both} shown {shown}");
        }
    }

    #[test]
    fn side_by_side_the_blended_picture_has_its_own_choice_of_wipe_and_toggle() {
        let mut rig = Rig::new();
        rig.ws.scans.look.compare = Compare::Toggle;
        rig.ws.scans.look.showing_second = false;
        rig.ws.set_side_by_side(true).unwrap();
        for second in [false, true] {
            if rig.ws.scans.editing_second != second {
                rig.ws.switch_scan().unwrap();
            }
            rig.idle(3);
            assert!(rig.ws.state.as_ref().unwrap().fusion.is_none());
            let says = |rig: &Rig, text: &str| rig.texts.iter().find(|t| t.0 == text && rig.rect("pane").contains(t.1)).map(|t| t.1);
            // Which is shown: T and the button change it, whichever scan is in use.
            let n = |rig: &Rig| if says(rig, "Scan 2 shown").is_some() { 2 } else { says(rig, "Scan 1 shown").map_or(0, |_| 1) };
            let shown = |rig: &Rig| if rig.ws.pane_fusion().unwrap().showing != second { 2 } else { 1 };
            let was = n(&rig);
            assert!(was > 0 && shown(&rig) == was, "{:?}", rig.texts);
            rig.key(Key::T);
            assert!(n(&rig) == 3 - was && shown(&rig) == 3 - was);
            let button = says(&rig, &format!("Scan {} shown", 3 - was)).unwrap();
            rig.click(button);
            assert_eq!((n(&rig), shown(&rig)), (was, was));
        }
        // Another way to show them, from the menu; T then goes from one end of the slider to the
        // other, as in the slices.
        let menu = rig.texts.iter().find(|t| t.0 == "Toggle ▾").unwrap().1;
        rig.click(menu);
        let blend = rig.texts.iter().filter(|t| t.0 == "Blend").next_back().expect("a menu").1;
        rig.click(blend);
        assert_eq!(rig.ws.scans.look.compare, Compare::Blend);
        rig.key(Key::T);
        let fade = rig.ws.scans.look.fade;
        rig.key(Key::T);
        assert!((fade - rig.ws.scans.look.fade).abs() == 1.0, "{fade} {}", rig.ws.scans.look.fade);
        // One above the other there is nothing to choose, and T does nothing.
        rig.ws.pane.both = true;
        rig.idle(2);
        let look = rig.ws.scans.look;
        rig.key(Key::T);
        assert!(rig.ws.scans.look == look && !rig.texts.iter().any(|t| t.0 == "Blend ▾"));
    }

    #[test]
    fn option_and_a_drag_turn_the_vessel_and_go_nowhere() {
        for pair in [false, true] {
            let mut rig = if pair { Rig::paired(PairLayout::Rows) } else { Rig::new() };
            let p = rig.along(0, 6.0);
            rig.click(p);
            let (s, deg) = (rig.ws.vessels.s, rig.ws.pane.turn_deg);
            let alt = Modifiers::ALT;
            let button = |pos: Pos2, pressed: bool| Event::PointerButton { pos, button: Primary, pressed, modifiers: alt };
            rig.frame(vec![Event::ModifiersChanged(alt), Event::PointerMoved(p), button(p, true)]);
            for y in [15.0, 40.0] {
                rig.point(p - vec2(0.0, y));
            }
            rig.frame(vec![button(p - vec2(0.0, 40.0), false), Event::ModifiersChanged(Modifiers::NONE)]);
            rig.idle(3);
            assert!((Pane::turned(rig.ws.pane.turn_deg - deg) - 20.0).abs() < 1e-3, "pair {pair}: {deg} {}", rig.ws.pane.turn_deg);
            assert!((rig.ws.vessels.s - s).abs() < 1e-9);
        }
    }

    #[test]
    fn each_strip_shows_the_segments_of_its_own_scan() {
        let mut rig = Rig::new();
        rig.ws.pane.both = true;
        rig.idle(2);
        let outlined = |rig: &Rig, n: usize| rig.ws.pane.lumen[n].read().1.iter().filter(|l| **l != 0).count();
        let was = [0, 1].map(|n| outlined(&rig, n));
        assert!(was[0] > 50 && was[1] > 50, "{was:?}");
        // A preview over scan 1 that covers everything shows in its strip.
        let labels = vec![1; rig.ws.seg.as_ref().unwrap().labels.len()];
        let key = crate::PreviewKey { version: 0, range: (0.0, 0.0), masking: rig.ws.masking, label: 0 };
        rig.ws.preview = Some((key, 77, labels));
        let shown = shown_now(&rig);
        assert!(matches!(shown, Some(OverlayKey::Preview(77, _))));
        // With the other scan in the views, scan 1's strip shows its segments.
        rig.ws.switch_scan().unwrap();
        rig.idle(3);
        let now = [0, 1].map(|n| outlined(&rig, n));
        assert!((now[0] as f64 / was[0] as f64 - 1.0).abs() < 0.2 && now[1] > 50, "{was:?} {now:?}");
    }

    fn shown_now(rig: &Rig) -> Option<OverlayKey> {
        let ws = &rig.ws;
        crate::shown_labels(ws.part.as_ref(), ws.grow.as_ref(), ws.preview.as_ref(), ws.seg.as_ref()).map(|s| s.0)
    }

    #[test]
    fn both_scans_show_the_same_vessel_at_the_same_place() {
        for second in [false, true] {
            let mut rig = Rig::new();
            if second {
                rig.ws.switch_scan().unwrap();
            }
            rig.ws.pane.both = true;
            rig.idle(3);
            let grid = rig.ws.pane.grids.as_ref().unwrap().1.lumen.clone();
            let [columns, rows] = grid.size();
            // Along the line both are inside the lumen (but at the very ends).
            for n in [0, 1] {
                let values = rig.ws.pane.lumen[n].read().0;
                let line: Vec<f32> = (columns / 8..columns * 7 / 8).map(|c| values[rows / 2 * columns + c]).collect();
                let bright = line.iter().filter(|v| **v > 150.0).count();
                assert!(bright as f64 > 0.95 * line.len() as f64, "scan {} from {second}: {bright} of {}", n + 1, line.len());
            }
        }
    }

    #[test]
    fn without_a_centerline_it_says_what_to_do() {
        let mut rig = Rig::new();
        rig.ws.vessels.result = None;
        rig.idle(3);
        let at = rig.texts.iter().find(|t| t.0 == "Switch to scan 2").expect("the other scan has one").1;
        rig.click(at);
        assert!(rig.ws.scans.editing_second && rig.ws.pane.rects.iter().any(|r| r.0.starts_with("lumen")));
        rig.ws.vessels.result = None;
        rig.idle(3);
        let at = rig.texts.iter().find(|t| t.0 == "Extract centerline" && rig.rect("pane").contains(t.1)).expect("a button").1;
        rig.click(at);
        assert!(rig.ws.running.is_some() || rig.ws.vessels.result.is_some());
    }

    #[test]
    fn without_a_segment_it_says_to_make_one_first() {
        let mut rig = Rig::new();
        rig.ws.close_second().unwrap();
        rig.ws.vessels.result = None;
        let says = |rig: &mut Rig| {
            rig.idle(3);
            let pane = rig.rect("pane");
            let texts: Vec<String> = rig.texts.iter().filter(|t| pane.contains(t.1)).map(|t| t.0.clone()).collect();
            (texts.iter().any(|t| t == "Extract centerline"), texts.join(" "))
        };
        assert!(says(&mut rig).0);
        rig.ws.seg.as_mut().unwrap().selected = None;
        let (button, text) = says(&mut rig);
        assert!(!button && text.contains("Select the vessel's segment in the list"), "{text}");
        let volume = rig.ws.volume.clone().unwrap();
        rig.ws.seg = Some(crate::segmentation::Segmentation::new(volume.dims));
        let (button, text) = says(&mut rig);
        assert!(!button && text.contains("Segment the vessel first"), "{text}");
    }

    #[test]
    fn a_layout_chosen_brings_the_views_back_over_the_vessel_view() {
        for by in ["menu", "script", "agent"] {
            let mut rig = Rig::paired(PairLayout::Columns);
            let ctx = rig.ctx.clone();
            rig.ws.fill_vessel(true);
            rig.idle(3);
            let shown = |rig: &Rig| rig.ws.scans.pair.rects.iter().flatten().any(|r| r.is_positive());
            assert!(!shown(&rig) && rig.ws.maximized == Some(FULL));
            // An agent is told that the vessel view is all there is.
            assert_eq!(crate::agent::tests_state(&mut rig.ws)["maximized_view"], json!("vessel"));
            match by {
                "menu" => rig.ws.show_pair(PairLayout::Columns, 0),
                "script" => assert!(rig.ws.pair_step("seg.pair_layout", "rows")),
                _ => _ = act(&mut rig.ws, &ctx, "two_scans", json!({"side_layout": "rows"})).unwrap(),
            }
            rig.idle(3);
            assert!(shown(&rig) && rig.ws.maximized.is_none(), "{by}");
        }
    }

    #[test]
    fn a_full_turn_reads_as_none() {
        assert_eq!([0.0, 359.99, 359.4, -0.2, 40.0].map(whole_turn), ["0", "0", "359", "0", "40"]);
    }

    #[test]
    fn it_is_kept_with_the_project_and_read_with_care() {
        let pane = Pane { show: true, share: 0.5, across_mm: 12.0, turn_deg: 33.0, both: true, curved: false, ..Default::default() };
        assert_eq!(Pane::of(&pane.json()).json(), pane.json());
        assert_eq!(Pane::of(&Value::Null).json(), Pane::default().json());
        let odd = Pane::of(&json!({"share": 9.0, "across_mm": -3.0, "turn_deg": -30.0, "both": "yes"}));
        assert!(odd.share == *SHARES.end() && odd.across_mm == *ACROSS.start() && odd.turn_deg == 330.0 && !odd.both && !odd.show);
    }

    #[test]
    fn agents_open_and_set_it() {
        let mut rig = Rig::new();
        let ctx = rig.ctx.clone();
        rig.ws.show_vessel(false);
        rig.idle(1);
        act(&mut rig.ws, &ctx, "vessel_view", json!({"show": true, "turn_deg": 40.0, "across_mm": 14.0, "scans": "both", "curved": false, "at_mm": 7.0})).unwrap();
        rig.idle(2);
        let j = rig.ws.pane_json();
        assert_eq!((&j["shown"], &j["turn_deg"], &j["across_mm"], &j["scans"]), (&json!(true), &json!(40.0), &json!(14.0), &json!("both")));
        assert!((rig.ws.vessels.s - 7.0).abs() < 1e-6 && j["curved"] == json!(false) && j["off_centerline_mm"].as_f64().unwrap() < 0.1);
        assert!(act(&mut rig.ws, &ctx, "vessel_view", json!({"across_mm": 900.0})).is_err());
        act(&mut rig.ws, &ctx, "display", json!({"maximize": "vessel"})).unwrap();
        assert!(rig.ws.maximized == Some(FULL));
        act(&mut rig.ws, &ctx, "vessel_view", json!({"show": false})).unwrap();
        assert!(rig.ws.maximized.is_none() && !rig.ws.vessel_shown());
        // Without a centerline it is opened all the same.
        rig.ws.vessels.result = None;
        rig.idle(2);
        let (_, before) = (rig.ws.turn_vessel(10.0), rig.ws.pane.turn_deg);
        act(&mut rig.ws, &ctx, "vessel_view", json!({"show": true, "turn_deg": 40.0})).unwrap();
        assert!(rig.ws.vessel_shown() && before == 10.0 && rig.ws.pane.turn_deg == 40.0);
        act(&mut rig.ws, &ctx, "vessel_view", json!({"turn_deg": 55.0})).unwrap();
        // (Kept by the centerline then extracted.)
        rig.centerline();
        rig.idle(2);
        assert_eq!(rig.ws.pane.turn_deg, 55.0);
        assert!(rig.ws.vessel_log().starts_with(" vessel=on"));
    }
}

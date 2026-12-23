//! Cropping the 3D view: a box, turned as the user likes, and a cut that follows one of the
//! slices (only the slab around it, or everything on one side of it hidden). Only what is seen
//! is cropped: the image, the segments and what is measured stay whole.

use crate::mpr::grid_slab_mm;
use crate::oblique::{direction_letter, Frame};
use crate::planes3d::{slice_plane, to_voxels};
use crate::render3d::VolumeView3d;
use crate::slice_view::{grid_frames, ViewState};
use crate::PLANES;
use egui::containers::menu::{MenuButton, MenuConfig};
use egui::{Color32, DragValue, PopupCloseBehavior, Pos2, Rect, Sense, Stroke, Vec2};
use glam::{DMat4, DVec3, DVec4};
use mm_volume::load::LoadedVolume;

/// As many half-spaces as the ray caster can leave out: a box's six, and a slab's two.
pub(crate) const MOST: usize = 8;
/// The smallest side of a box, mm.
const SMALLEST: f64 = 1.0;
/// How far (mm) beyond a cut something may lie and still be on it: the slice a cut follows does,
/// by rounding.
pub(crate) const ON_PLANE: f64 = 1e-6;
/// The handles' reach, points.
const REACH: f32 = 14.0;
/// The box's colour: none of the slice planes'.
const LINES: Color32 = Color32::from_rgb(205, 160, 255);

/// A box in RAS millimetres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropBox {
    /// Its axes: across, along and up the patient, as the sagittal, coronal and axial slices
    /// are counted (or as these planes were turned when it was laid along them).
    pub frame: Frame,
    pub centre: DVec3,
    /// Half its size along each axis.
    pub half: DVec3,
}

/// What of the volume a slice's plane hides. (`view`: which of [`PLANES`].)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cut {
    #[default]
    None,
    /// All but the slab around the slice, as thick as the slices' slab.
    Slab { view: usize },
    /// The side the slices are counted towards; `flip`: the other one.
    Plane { view: usize, flip: bool },
}

/// What of the volume the 3D view shows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Crop3d {
    pub bounds: Option<CropBox>,
    pub cut: Cut,
}

/// The axes of a box along the slice planes: the normals of the sagittal, coronal and axial.
fn box_axes(frames: &[Frame; 3]) -> Frame {
    ["Sagittal", "Coronal", "Axial"].map(|name| frames[PLANES.iter().position(|p| p.label() == name).unwrap_or(0)][2])
}

fn corners(vol: &LoadedVolume) -> [DVec3; 8] {
    std::array::from_fn(|c| vol.geometry.world(DVec3::from([0, 1, 2].map(|a| if c >> a & 1 == 0 { -0.5 } else { vol.dims[a] as f64 - 0.5 }))))
}

impl CropBox {
    /// The whole of `vol`, along its grid.
    pub fn whole(vol: &LoadedVolume) -> Self {
        let frame = box_axes(&grid_frames(vol));
        let mut b = Self { frame, centre: DVec3::ZERO, half: DVec3::ZERO };
        for (a, axis) in frame.iter().enumerate() {
            let along = corners(vol).map(|c| c.dot(*axis));
            let (lo, hi) = along.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(*x), h.max(*x)));
            b.centre += *axis * (lo + hi) * 0.5;
            b.half[a] = (hi - lo) * 0.5;
        }
        b
    }

    /// A box that can be drawn: finite, with a size, its axes at right angles.
    pub fn valid(&self) -> bool {
        let f = self.frame;
        let square = (0..3).all(|a| (f[a].length() - 1.0).abs() < 1e-3 && f[a].dot(f[(a + 1) % 3]).abs() < 1e-3);
        self.centre.is_finite() && self.half.is_finite() && self.half.min_element() > 0.0 && square
    }

    /// The box with side `2 · half` along axis `a`: at least the smallest.
    pub fn set_size(&mut self, a: usize, mm: f64) {
        self.half[a] = (mm * 0.5).max(SMALLEST * 0.5);
    }

    /// Its faces: 0 and 1 the first axis' (towards it, and away from it), and so on.
    fn face(&self, k: usize) -> (DVec3, DVec3) {
        let outward = self.frame[k / 2] * if k % 2 == 0 { 1.0 } else { -1.0 };
        (self.centre + outward * self.half[k / 2], outward)
    }

    /// The box with face `k` moved outwards by `mm`, the face across from it where it is.
    fn with_face_moved(&self, k: usize, mm: f64) -> Self {
        let mut b = *self;
        b.set_size(k / 2, self.half[k / 2] * 2.0 + mm);
        b.centre += self.face(k).1 * (b.half[k / 2] - self.half[k / 2]);
        b
    }

    /// Its axes along the slices as they are turned in `state`.
    pub fn along_slices(&mut self, vol: &LoadedVolume, state: &ViewState) {
        self.frame = box_axes(&state.frames.unwrap_or_else(|| grid_frames(vol)));
    }

    /// The box as `m` (one world → another) places it, `turn` its frame.
    pub fn placed(&self, m: &DMat4, turn: impl Fn(Frame) -> Frame) -> Self {
        Self { frame: turn(self.frame), centre: m.transform_point3(self.centre), half: self.half }
    }

    fn corner(&self, c: usize) -> DVec3 {
        (0..3).fold(self.centre, |p, a| p + self.frame[a] * self.half[a] * if c >> a & 1 == 0 { -1.0 } else { 1.0 })
    }
}

impl Crop3d {
    pub fn is_on(&self) -> bool {
        self.bounds.is_some() || self.cut != Cut::None
    }

    /// What is shown lies where `n · x + w` is not negative for each of these (RAS mm, in the
    /// world of `vol`): all of them, for whatever is drawn there ([`cutting`]).
    pub fn planes(&self, vol: &LoadedVolume, state: &ViewState) -> Vec<DVec4> {
        let mut planes = Vec::new();
        if let Some(b) = &self.bounds {
            planes.extend((0..6).map(|k| {
                let (at, outward) = b.face(k);
                (-outward).extend(outward.dot(at))
            }));
        }
        let shift = |p: DVec4, by: f64| DVec4::new(p.x, p.y, p.z, p.w + by);
        match self.cut {
            Cut::None => {}
            Cut::Slab { view } => {
                let (p, half) = (slice_plane(vol, state, view), slab_mm(vol, state, view) * 0.5);
                planes.extend([shift(p, half), shift(-p, half)]);
            }
            Cut::Plane { view, flip } => {
                let p = slice_plane(vol, state, view);
                planes.push(if flip { p } else { -p });
            }
        }
        planes
    }
}

/// Those of `planes` that cut something off `vol`, which lies where `placed` (the planes' world →
/// its own) has it. A plane on its very edge would only compete with that edge: rounding would
/// decide, ray by ray, whether there is a cut face.
pub(crate) fn cutting(planes: &[DVec4], vol: &LoadedVolume, placed: Option<DMat4>) -> Vec<DVec4> {
    let back = placed.map(|m| m.inverse());
    let ends = corners(vol).map(|c| back.map_or(c, |m| m.transform_point3(c)));
    planes.iter().copied().filter(|p| ends.iter().any(|c| p.dot(c.extend(1.0)) < -1e-3)).collect()
}

/// Whether each voxel (coordinates of `vol`) lies in what `planes` (RAS mm) leave.
pub fn kept(vol: &LoadedVolume, planes: &[DVec4]) -> impl Fn(DVec3) -> bool + Sync + use<> {
    let planes: Vec<DVec4> = planes.iter().map(|p| to_voxels(vol, *p)).collect();
    // (The slice a cut follows goes through its voxels' centres: they are shown.)
    move |v| planes.iter().all(|p| p.dot(v.extend(1.0)) >= -ON_PLANE)
}

/// How thick a slab the 3D view shows around the slice of view `k`: the slices' own slab, also
/// while they show thin slices.
pub fn slab_mm(vol: &LoadedVolume, state: &ViewState, k: usize) -> f64 {
    if state.frames.is_some() { state.slab.mm } else { grid_slab_mm(vol, state.slab.mm, k) }
}

/// Planes of the camera's world in the texture coordinates `world_to_tex` maps it to, each at
/// unit length there (so the shader can tell a ray along one), and how many.
pub(crate) fn clip_uniforms(planes: &[DVec4], world_to_tex: DMat4) -> ([[f32; 4]; MOST], f32) {
    let mut clip = [[0.0, 0.0, 0.0, 1.0]; MOST];
    let m = world_to_tex.inverse().transpose();
    for (c, p) in clip.iter_mut().zip(planes) {
        let p = m * *p;
        *c = (p / p.truncate().length().max(1e-300)).as_vec4().to_array();
    }
    (clip, planes.len().min(MOST) as f32)
}

/// What is left of the line from `from` to `to` between `t0` and `t1` (0 to 1) on the inner side
/// of `planes`, and whether it then starts on one of them.
pub(crate) fn clip_span(planes: &[DVec4], from: DVec3, to: DVec3, mut t0: f64, mut t1: f64) -> Option<(f64, f64, bool)> {
    let mut cap = false;
    for n in planes {
        let (f, g) = (n.dot(from.extend(1.0)), n.dot(to.extend(1.0)));
        if f < 0.0 && g < 0.0 {
            return None;
        }
        if (f < 0.0) != (g < 0.0) {
            let t = f / (f - g);
            if f < 0.0 && t > t0 {
                (t0, cap) = (t, true);
            } else if g < 0.0 {
                t1 = t1.min(t);
            }
        }
    }
    (t0 < t1).then_some((t0, t1, cap))
}

/// A handle being dragged: which (6: the middle), and the box and the pointer when it began.
pub(crate) struct Drag {
    handle: usize,
    from: CropBox,
    press: Pos2,
}

impl VolumeView3d {
    /// The box's outline and handles over the view drawn in `rect`: a dot on each face moves
    /// that face, one in the middle the whole box. After the view's own response, so that they
    /// have the pointer before it. Only the left button is theirs: the others and the wheel work
    /// on the view as beside them (a window / level drag is returned, as by `navigate`).
    pub(crate) fn crop_handles(&mut self, ui: &egui::Ui, vol: &LoadedVolume, rect: Rect) -> Option<Vec2> {
        let Some(b) = self.crop.bounds.filter(|_| self.lines) else {
            self.crop_drag = None;
            return None;
        };
        let to_voxel = vol.geometry.matrix().inverse();
        let voxels = self.projector(vol, rect);
        let project = |x: DVec3| voxels(to_voxel.transform_point3(x));
        let painter = ui.painter_at(rect);
        for c in 0..8usize {
            for a in (0..3).filter(|a| c >> a & 1 == 0) {
                if let (Some(p), Some(q)) = (project(b.corner(c)), project(b.corner(c | 1 << a))) {
                    painter.line_segment([p, q], Stroke::new(1.0, LINES.gamma_multiply(0.8)));
                }
            }
        }
        if !self.handles {
            self.crop_drag = None;
            return None;
        }
        // Points per millimetre across the view at the box's middle.
        let (eye, target, up, fov) = self.camera(vol);
        let (eye, ahead) = (eye.as_dvec3(), (target - eye).as_dvec3().normalize());
        let depth = (b.centre - eye).dot(ahead);
        let scale = rect.height() as f64 / (2.0 * depth.max(1e-6) * (fov as f64 * 0.5).tan());
        let mut now = b;
        let mut held = false;
        let mut windowed = None;
        let only_left = ui.input(|i| i.pointer.primary_down() && !i.pointer.secondary_down() && !i.pointer.middle_down());
        for k in 0..7 {
            // (The way a face goes on the screen, per millimetre. One that comes straight at
            // the viewer goes nowhere: it cannot be dragged.)
            let (at, way) = if k == 6 { (project(b.centre), None) } else {
                let (at, outward) = b.face(k);
                let p = project(at);
                (p, p.zip(project(at + outward)).map(|(p, q)| q - p))
            };
            let Some(at) = at.filter(|p| rect.contains(*p)) else { continue };
            let stuck = way.is_some_and(|w| (w.length() as f64) < 0.15 * scale);
            let r = ui.interact(Rect::from_center_size(at, Vec2::splat(REACH)), ui.scope_id().with(("crop", self.crop_id(), k)), if stuck { Sense::hover() } else { Sense::drag() });
            let hot = !stuck && (r.hovered() || r.dragged());
            let colour = if stuck { Color32::from_gray(110) } else if hot { Color32::WHITE } else { LINES };
            if k == 6 {
                // (A frame, which the crosshair's ring leaves in sight when both are there.)
                let square = Rect::from_center_size(at, Vec2::splat(REACH));
                painter.rect_stroke(square, 2.0, Stroke::new(3.0, Color32::from_black_alpha(150)), egui::StrokeKind::Middle);
                painter.rect_stroke(square, 2.0, Stroke::new(if hot { 2.0 } else { 1.5 }, colour), egui::StrokeKind::Middle);
            } else {
                painter.circle(at, if hot { 5.5 } else { 4.5 }, colour, Stroke::new(1.5, Color32::from_black_alpha(190)));
            }
            let r = r.on_hover_text(match (k, stuck) {
                (6, _) => "Drag to move the box",
                (_, true) => "This side faces you: turn the view to move it, or type the box's size in Crop",
                _ => "Drag to move this side of the box",
            });
            if r.drag_started_by(egui::PointerButton::Primary) {
                let press = ui.input(|i| i.pointer.press_origin()).unwrap_or(at);
                self.crop_drag = Some(Drag { handle: k, from: b, press });
            }
            if !stuck && !only_left && self.crop_drag.is_none() {
                windowed = windowed.or(self.navigate(ui, &r, rect, vol));
            }
            let dragged = self.crop_drag.as_ref().filter(|d| d.handle == k && r.dragged_by(egui::PointerButton::Primary));
            if let (Some(d), Some(p)) = (dragged, r.interact_pointer_pos()) {
                held = true;
                let by = p - d.press;
                now = if k == 6 {
                    let right = ahead.cross(up.as_dvec3()).normalize();
                    let up = right.cross(ahead);
                    CropBox { centre: d.from.centre + (right * by.x as f64 - up * by.y as f64) / scale, ..d.from }
                } else {
                    // As the face went when the drag began: it follows the pointer evenly.
                    let (at, outward) = d.from.face(k);
                    let w = project(at).zip(project(at + outward)).map_or(Vec2::ZERO, |(p, q)| q - p);
                    d.from.with_face_moved(k, (by.dot(w) / w.length_sq().max(1e-9)) as f64)
                };
            }
        }
        if !held {
            self.crop_drag = None;
        }
        if now != b {
            self.crop.bounds = Some(now);
            ui.ctx().request_repaint();
        }
        windowed
    }

    /// The menu of what the view shows of the volume. (It stays open while numbers are typed.)
    pub(crate) fn crop_menu(&mut self, ui: &mut egui::Ui, vol: &LoadedVolume, state: &mut ViewState) {
        let on = self.crop.is_on();
        let mut button = egui::Button::new(if on { "Cropped ▾" } else { "Crop ▾" });
        if on {
            button = button.fill(ui.visuals().selection.bg_fill);
        }
        let config = MenuConfig::new().close_behavior(PopupCloseBehavior::CloseOnClickOutside);
        let (r, _) = MenuButton::from_button(button).config(config).ui(ui, |ui| crop_settings(ui, &mut self.crop, vol, state));
        r.on_hover_text("Show only part of the volume in the 3D view: a box, a slab, or one side of a slice. The image itself stays whole");
    }
}

/// What is in the Crop menu.
fn crop_settings(ui: &mut egui::Ui, crop: &mut Crop3d, vol: &LoadedVolume, state: &mut ViewState) {
    ui.set_min_width(260.0);
    // (A menu draws buttons and numbers as bare text: here they are fields to type in.)
    ui.visuals_mut().widgets = ui.ctx().global_style().visuals.widgets.clone();
    let mut on = crop.bounds.is_some();
    if ui.checkbox(&mut on, "Box").on_hover_text("Show only what lies in a box (of the other scan too). It starts around the whole volume in the views: drag its sides' dots, or type its size").changed() {
        crop.bounds = on.then(|| CropBox::whole(vol));
    }
    if let Some(b) = &mut crop.bounds {
        box_settings(ui, b, vol, state);
    }
    ui.separator();
    cut_settings(ui, &mut crop.cut, vol, state);
    ui.separator();
    if ui.add_enabled(crop.is_on(), egui::Button::new("Show everything")).on_hover_text("No box and no cut").clicked() {
        *crop = Crop3d::default();
        ui.close();
    }
}

fn mm(v: &mut f64) -> DragValue<'_> {
    DragValue::new(v).speed(0.2).fixed_decimals(1)
}

fn box_settings(ui: &mut egui::Ui, b: &mut CropBox, vol: &LoadedVolume, state: &ViewState) {
    egui::Grid::new("crop.box").num_columns(4).show(ui, |ui| {
        ui.label("");
        for (a, name) in ["R–L", "A–P", "S–I"].into_iter().enumerate() {
            ui.weak(name).on_hover_text(format!("The box's axis {}, towards {}", a + 1, direction_letter(b.frame[a])));
        }
        ui.end_row();
        ui.label("Size (mm)");
        for a in 0..3 {
            let mut size = b.half[a] * 2.0;
            if ui.add(mm(&mut size).range(SMALLEST..=5000.0)).changed() {
                b.set_size(a, size);
            }
        }
        ui.end_row();
        ui.label("Centre (R, A, S mm)");
        for a in 0..3 {
            ui.add(mm(&mut b.centre[a]).range(-5000.0..=5000.0));
        }
        ui.end_row();
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Around the crosshair").on_hover_text("Move the box's centre to the crosshair, its size as it is").clicked() {
            b.centre = vol.geometry.world(state.cursor);
        }
        if ui.button("Along the slice planes").on_hover_text("Turn the box about its centre to lie along the slices as they are turned now").clicked() {
            b.along_slices(vol, state);
        }
        if ui.button("Whole volume").on_hover_text("The box around everything again").clicked() {
            *b = CropBox::whole(vol);
        }
    });
}

fn cut_settings(ui: &mut egui::Ui, cut: &mut Cut, vol: &LoadedVolume, state: &mut ViewState) {
    ui.label("Cut along a slice").on_hover_text("It follows that slice as it moves and turns");
    ui.radio_value(cut, Cut::None, "None");
    ui.horizontal(|ui| {
        ui.label("Only the slab at");
        for (view, p) in PLANES.iter().enumerate() {
            ui.selectable_value(cut, Cut::Slab { view }, p.label());
        }
    });
    if let Cut::Slab { .. } = cut {
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            ui.add(mm(&mut state.slab.mm).range(0.1..=500.0).suffix(" mm")).on_hover_text("The thickness of the slab: the same as in the slices");
            ui.weak("thick, as the slices' slab");
        });
    }
    ui.horizontal(|ui| {
        ui.label("One side of");
        for (view, p) in PLANES.iter().enumerate() {
            if ui.selectable_label(matches!(cut, Cut::Plane { view: v, .. } if *v == view), p.label()).clicked() {
                *cut = Cut::Plane { view, flip: matches!(cut, Cut::Plane { flip: true, .. }) };
            }
        }
    });
    if let Cut::Plane { view, flip } = cut {
        let towards = hidden_side(vol, state, *view, *flip);
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            ui.label(format!("Hides the side towards {towards}"));
            if ui.button("Flip").on_hover_text("Hide the other side").clicked() {
                *flip = !*flip;
            }
        });
    }
}

/// Which way a cut along view `view` is flipped to hide the side towards `letter` (R, L, A, P, S
/// or I). `None` for a letter the slice does not face.
pub fn flip_to_hide(vol: &LoadedVolume, state: &ViewState, view: usize, letter: &str) -> Option<bool> {
    let to = match letter {
        "R" => DVec3::X,
        "L" => DVec3::NEG_X,
        "A" => DVec3::Y,
        "P" => DVec3::NEG_Y,
        "S" => DVec3::Z,
        "I" => DVec3::NEG_Z,
        _ => return None,
    };
    let along = slice_plane(vol, state, view).truncate().dot(to);
    (along.abs() > 0.3).then_some(along < 0.0)
}

/// The patient's direction (its letter) that a cut along view `view` hides.
pub fn hidden_side(vol: &LoadedVolume, state: &ViewState, view: usize, flip: bool) -> &'static str {
    direction_letter(slice_plane(vol, state, view).truncate() * if flip { -1.0 } else { 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pick3d::Hit;
    use crate::render3d::Mode3d;
    use egui::{vec2, Event, Modifiers, PointerButton};
    use mm_volume::geometry::Geometry;
    use std::sync::Arc;

    const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2 { x: 700.0, y: 600.0 } };
    const VIEW: Rect = Rect { min: Pos2 { x: 0.0, y: 0.0 }, max: Pos2 { x: 700.0, y: 600.0 } };

    fn volume(spacing: [f64; 3], axes: [DVec3; 3]) -> LoadedVolume {
        let g = Geometry::from_axes([40, 36, 30, 1], spacing, axes, DVec3::new(-3.0, 5.0, 1.0));
        LoadedVolume::from_values("t", [40, 36, 30], vec![100.0; 40 * 36 * 30], g)
    }

    fn straight() -> LoadedVolume {
        volume([1.0, 1.0, 1.5], [DVec3::X, DVec3::Y, DVec3::Z])
    }

    fn view_of(name: &str) -> usize {
        PLANES.iter().position(|p| p.label() == name).unwrap()
    }

    /// How far inside every plane `x` lies.
    fn inside(planes: &[DVec4], x: DVec3) -> f64 {
        planes.iter().map(|p| p.dot(x.extend(1.0))).fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn a_box_starts_as_the_whole_volume_and_cuts_only_with_faces_inside_it() {
        let r = glam::DMat3::from_rotation_z(0.4);
        for vol in [straight(), volume([0.5, 0.6, 2.0], [r.x_axis, r.y_axis, r.z_axis])] {
            let state = ViewState::new(&vol);
            let whole = CropBox::whole(&vol);
            assert!(whole.valid());
            let size = DVec3::from([0, 1, 2].map(|a| vol.dims[a] as f64 * vol.geometry.spacing[a]));
            assert!((whole.half * 2.0 - size).length() < 1e-9, "{whole:?}");
            assert_eq!(cutting(&Crop3d { bounds: Some(whole), cut: Cut::None }.planes(&vol, &state), &vol, None), vec![]);
            let smaller = whole.with_face_moved(0, -10.0);
            let planes = cutting(&Crop3d { bounds: Some(smaller), cut: Cut::None }.planes(&vol, &state), &vol, None);
            assert_eq!(planes.len(), 1);
            // The side across from it stays; what is within 10 mm of the moved one is cut off.
            assert!((smaller.face(1).0 - whole.face(1).0).length() < 1e-9);
            assert!((inside(&planes, whole.face(0).0) + 10.0).abs() < 1e-9 && inside(&planes, whole.centre) > 0.0);
            // Never turned inside out.
            let least = whole.with_face_moved(3, -1e4);
            assert!((least.half.y - 0.5).abs() < 1e-12 && (least.face(2).0 - whole.face(2).0).length() < 1e-9);
        }
    }

    #[test]
    fn cuts_follow_the_slices() {
        let vol = straight();
        let mut state = ViewState::new(&vol);
        state.cursor = DVec3::new(12.4, 20.0, 9.6);
        state.slab.mm = 10.0;
        for turn in [false, true] {
            if turn {
                state.frames = Some(crate::mpr::turned(grid_frames(&vol), view_of("Sagittal"), 0.4));
            }
            for (view, name) in PLANES.iter().enumerate().map(|(k, p)| (k, p.label())) {
                let at = vol.geometry.world(if turn { state.cursor } else { state.cursor.round() });
                let n = state.frames.unwrap_or(grid_frames(&vol))[view][2];
                // As thick as the slices' slab: whole slices along the grid (7 of 1.5 mm is
                // 10.5, 9 or 11 of 1 mm).
                let mm = slab_mm(&vol, &state, view);
                let half = Slab { mode: SlabMode::Max, mm: 10.0 }.half(if name == "Axial" { 1.5 } else { 1.0 });
                assert!((mm - if turn { 10.0 } else { (2 * half + 1) as f64 * if name == "Axial" { 1.5 } else { 1.0 } }).abs() < 1e-9, "{name}: {mm}");
                let slab = Crop3d { bounds: None, cut: Cut::Slab { view } }.planes(&vol, &state);
                assert_eq!(slab.len(), 2);
                assert!((inside(&slab, at) - mm * 0.5).abs() < 1e-9);
                assert!(inside(&slab, at + n * (mm * 0.5 + 0.1)) < 0.0 && inside(&slab, at - n * (mm * 0.5 + 0.1)) < 0.0);
                let hides = |flip| Crop3d { bounds: None, cut: Cut::Plane { view, flip } }.planes(&vol, &state);
                assert!(inside(&hides(false), at + n) < 0.0 && inside(&hides(false), at - n) > 0.0);
                assert!(inside(&hides(true), at + n) > 0.0 && inside(&hides(true), at - n) < 0.0);
            }
        }
        state.frames = None;
        let letters = |flip| ["Axial", "Sagittal", "Coronal"].map(|v| hidden_side(&vol, &state, view_of(v), flip));
        assert_eq!(letters(false), ["S", "R", "A"]);
        assert_eq!(letters(true), ["I", "L", "P"]);
    }

    use crate::layers::{Slab, SlabMode};

    #[test]
    fn picks_reach_only_what_is_left() {
        let vol = straight();
        let mut state = ViewState::new(&vol);
        state.window = (50.0, 100.0);
        state.cursor = DVec3::new(20.0, 20.0, 15.0);
        let mut view = VolumeView3d::new();
        view.set_aim(0.0, 0.0, 1.0);
        view.mode = Mode3d::Surface;
        let at = VIEW.center();
        let pick = |v: &VolumeView3d| v.pick_at(&vol, &state, None, None, VIEW, at);
        assert!((pick(&view).unwrap().voxel.y - 35.5).abs() < 1e-6);
        // The front cut off at the coronal slice: the face there.
        view.crop.cut = Cut::Plane { view: view_of("Coronal"), flip: false };
        let hit = pick(&view).unwrap();
        assert!((hit.voxel.y - 20.0).abs() < 1e-6 && hit.hit == Hit::Surface, "{hit:?}");
        // The effects' picks too.
        assert!((view.pick(&vol, &state, None, VIEW, at).unwrap().y - 20.0).abs() < 1.0);
        // And nothing where nothing is left.
        view.crop.bounds = Some(CropBox { centre: DVec3::new(0.0, 0.0, 0.0), half: DVec3::splat(3.0), ..CropBox::whole(&vol) });
        assert_eq!(pick(&view), None);
        assert_eq!(view.pick(&vol, &state, None, VIEW, at), None);
    }

    /// A box around all of a small scan cuts a larger one that is placed over it, on every side
    /// it reaches past.
    #[test]
    fn a_box_around_this_scan_cuts_a_larger_one_over_it() {
        let vol = straight();
        let mut state = ViewState::new(&vol);
        state.window = (500.0, 100.0);
        let g = Geometry::from_axes([80, 80, 80, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let large = Arc::new(LoadedVolume::from_values("large", [80, 80, 80], vec![100.0; 80 * 80 * 80], g));
        // (Its middle where the small one's is.)
        let middle = CropBox::whole(&vol).centre;
        let to_world = DMat4::from_translation(DVec3::splat(39.5) - middle) * DMat4::from_translation(middle) * DMat4::from_rotation_z(0.2) * DMat4::from_translation(-middle);
        let mut view = VolumeView3d::new();
        view.set_aim(0.0, 0.0, 1.0);
        view.mode = Mode3d::Surface;
        let mut theirs = VolumeView3d::new();
        let mut front = |crop: Crop3d| {
            view.crop = crop;
            let over = crate::Over { view: &mut theirs, volume: &large, window: (50.0, 100.0), labels: None, to_world, opacity: 1.0 };
            view.pick_at(&vol, &state, None, Some(&over), VIEW, VIEW.center()).unwrap().voxel.y
        };
        let whole = Crop3d { bounds: Some(CropBox::whole(&vol)), cut: Cut::None };
        assert!(front(Crop3d::default()) > 50.0);
        assert!((front(whole) - 35.5).abs() < 1e-6, "at the box, though it cuts nothing off this scan");
        let planes = whole.planes(&vol, &state);
        assert_eq!((cutting(&planes, &vol, None).len(), cutting(&planes, &large, Some(to_world)).len()), (0, 6));
    }

    /// The 3D view drawn frame by frame, with the mouse.
    struct Bench {
        ctx: egui::Context,
        vol: Arc<LoadedVolume>,
        state: ViewState,
        view: VolumeView3d,
        texts: Vec<(String, Rect)>,
        clicked: usize,
    }

    impl Bench {
        fn new() -> Self {
            let vol = Arc::new(straight());
            let mut b = Self { ctx: egui::Context::default(), state: ViewState::new(&vol), vol, view: VolumeView3d::new(), texts: Vec::new(), clicked: 0 };
            b.view.set_aim(0.6, 0.4, 1.0);
            b.frames(3);
            b
        }

        fn frame(&mut self, events: Vec<Event>) {
            let time = self.ctx.input(|i| i.time) + 0.12;
            let input = egui::RawInput { time: Some(time), screen_rect: Some(SCREEN), events, ..Default::default() };
            let (ctx, view, state, vol, clicked) = (self.ctx.clone(), &mut self.view, &mut self.state, &self.vol, &mut self.clicked);
            let out = ctx.run_ui(input, |ui| *clicked += view.ui(ui, None, vol, state, None).clicked() as usize);
            self.texts.clear();
            fn texts(s: &egui::Shape, out: &mut Vec<(String, Rect)>) {
                match s {
                    egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
                    egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                    _ => {}
                }
            }
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut self.texts));
        }

        fn frames(&mut self, n: usize) {
            (0..n).for_each(|_| self.frame(Vec::new()));
        }

        fn button(pos: Pos2, pressed: bool) -> Event {
            Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
        }

        fn drag(&mut self, a: Pos2, b: Pos2) {
            for e in [Event::PointerMoved(a), Self::button(a, true), Event::PointerMoved(a.lerp(b, 0.5)), Event::PointerMoved(b), Self::button(b, false)] {
                self.frame(vec![e]);
            }
            self.frames(4);
        }

        fn click(&mut self, p: Pos2) {
            for e in [Event::PointerMoved(p), Self::button(p, true), Self::button(p, false)] {
                self.frame(vec![e]);
            }
            self.frames(4);
        }

        fn find(&self, text: &str) -> Option<Rect> {
            self.texts.iter().find(|t| t.0.starts_with(text)).map(|t| t.1)
        }

        fn click_on(&mut self, text: &str) {
            let at = self.find(text).unwrap_or_else(|| panic!("no “{text}” in {:?}", self.texts)).center();
            self.click(at);
        }

        /// Where RAS point `x` is in the view.
        fn at(&self, x: DVec3) -> Pos2 {
            self.view.project(&self.vol, VIEW, self.vol.geometry.matrix().inverse().transform_point3(x)).unwrap()
        }
    }

    #[test]
    fn dots_move_the_sides_and_the_box_and_not_the_camera() {
        let mut b = Bench::new();
        let whole = CropBox::whole(&b.vol);
        b.view.crop.bounds = Some(whole);
        b.frames(2);
        let aim = b.view.aim();
        // The side towards the patient's right, inwards by 8 mm.
        let (from, outward) = whole.face(0);
        let to = b.at(from - outward * 8.0);
        b.drag(b.at(from), to);
        let now = b.view.crop.bounds.unwrap();
        assert!((now.half.x * 2.0 - (whole.half.x * 2.0 - 8.0)).abs() < 0.8, "{now:?} from {whole:?}");
        assert!((now.face(1).0 - whole.face(1).0).length() < 1e-9 && now.half.y == whole.half.y);
        // The middle.
        let shift = vec2(40.0, -25.0);
        let middle = b.at(now.centre);
        b.drag(middle, middle + shift);
        let moved = b.view.crop.bounds.unwrap();
        assert_eq!(moved.half, now.half);
        assert!(b.at(moved.centre).distance(middle + shift) < 1.0);
        assert_eq!(b.view.aim(), aim, "the camera stays");
        assert_eq!(b.clicked, 0);
        // Without the handles, or the lines, the same drag turns the view.
        let at = b.at(moved.centre);
        b.view.lines = false;
        b.drag(at, at + shift);
        assert_eq!(b.view.crop.bounds, Some(moved));
        assert_ne!(b.view.aim(), aim);
    }

    /// Over a handle the right and middle buttons, both buttons together and the wheel do what
    /// they do beside it.
    #[test]
    fn handles_leave_the_other_buttons_and_the_wheel_to_the_view() {
        let gestures = |on_handle: bool| {
            let mut b = Bench::new();
            let whole = CropBox::whole(&b.vol);
            b.view.crop.bounds = Some(whole);
            b.view.handles = on_handle;
            b.frames(2);
            let at = b.at(whole.centre);
            let press = |button, pressed, pos| Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE };
            let mut after = Vec::new();
            for buttons in [&[PointerButton::Secondary][..], &[PointerButton::Middle], &[PointerButton::Secondary, PointerButton::Primary]] {
                b.view.reset_camera();
                b.frame(vec![Event::PointerMoved(at)]);
                b.frames(1);
                for button in buttons {
                    b.frame(vec![press(*button, true, at)]);
                }
                for k in 1..4 {
                    b.frame(vec![Event::PointerMoved(at + vec2(12.0, 7.0) * k as f32)]);
                }
                for button in buttons {
                    b.frame(vec![press(*button, false, at + vec2(36.0, 21.0))]);
                }
                b.frames(3);
                after.push((b.at(whole.centre), b.view.aim(), b.state.window));
            }
            b.view.reset_camera();
            b.frame(vec![Event::PointerMoved(at)]);
            b.frames(2);
            b.frame(vec![Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: vec2(0.0, 30.0), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel, modifiers: Modifiers::NONE }]);
            b.frame(vec![Event::Zoom(1.2)]);
            b.frames(20);
            after.push((b.at(whole.centre), b.view.aim(), b.state.window));
            assert_eq!(b.view.crop.bounds, Some(whole), "the box stays");
            after
        };
        let (on, beside) = (gestures(true), gestures(false));
        for (n, (a, b)) in on.iter().zip(&beside).enumerate() {
            assert!(a.0.distance(b.0) < 0.5 && (a.1.2 - b.1.2).abs() < 1e-3 && (a.1.0, a.1.1) == (b.1.0, b.1.1) && a.2 == b.2, "gesture {n}: {a:?} on it, {b:?} beside it");
        }
        // (And these do something.)
        let still = Bench::new();
        assert!(on[0].0.distance(still.at(CropBox::whole(&still.vol).centre)) > 20.0 && on[1].1.2 < 0.95 && on[2].2 != still.state.window && on[3].1.2 > 1.1, "{on:?}");
    }

    #[test]
    fn a_side_that_faces_the_viewer_cannot_be_dragged() {
        let mut b = Bench::new();
        // (From in front: the side towards A.)
        b.view.set_aim(0.0, 0.0, 1.0);
        let whole = CropBox { half: DVec3::new(12.0, 6.0, 12.0), ..CropBox::whole(&b.vol) };
        b.view.crop.bounds = Some(CropBox { centre: whole.centre + DVec3::new(3.0, 0.0, 4.0), ..whole });
        b.frames(2);
        let before = b.view.crop.bounds;
        let at = b.at(before.unwrap().face(2).0);
        // (Beside the middle's own dot, over which it lies.)
        b.view.handles = true;
        b.drag(at + vec2(0.0, 0.0), at + vec2(0.0, 40.0));
        let after = b.view.crop.bounds.unwrap();
        assert_eq!(after.half, whole.half, "its size stays");
    }

    #[test]
    fn numbers_are_typed_in_the_menu_which_stays_open() {
        let mut b = Bench::new();
        assert!(b.find("Cropped").is_none());
        b.click_on("Crop ▾");
        b.click_on("Box");
        assert_eq!(b.view.crop.bounds, Some(CropBox::whole(&b.vol)));
        assert!(b.find("Size (mm)").is_some(), "the menu is still open");
        // The first size, typed.
        b.click_on("40.0");
        for e in [Event::Text("25".into()), Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE }] {
            b.frame(vec![e]);
        }
        b.frames(3);
        assert_eq!(b.view.crop.bounds.unwrap().half.x, 12.5);
        assert!(b.find("Size (mm)").is_some() && b.find("Cropped").is_some());
        b.click_on("Around the crosshair");
        assert_eq!(b.view.crop.bounds.unwrap().centre, b.vol.geometry.world(b.state.cursor));
        // A cut, and its other side.
        let coronals: Vec<Rect> = b.texts.iter().filter(|t| t.0 == "Coronal").map(|t| t.1).collect();
        b.click(coronals.last().unwrap().center());
        assert_eq!(b.view.crop.cut, Cut::Plane { view: view_of("Coronal"), flip: false });
        assert!(b.find("Hides the side towards A").is_some());
        b.click_on("Flip");
        assert!(b.find("Hides the side towards P").is_some());
        // Beside the menu: it closes, and the crop stays.
        b.click(pos_free());
        assert!(b.find("Size (mm)").is_none() && b.view.crop.is_on());
        b.click_on("Cropped");
        b.click_on("Show everything");
        assert_eq!(b.view.crop, Crop3d::default());
        assert!(b.find("Size (mm)").is_none());
    }

    fn pos_free() -> Pos2 {
        Pos2::new(680.0, 590.0)
    }
}

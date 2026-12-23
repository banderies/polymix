//! Two scans side by side: each in slice views of its own, scan 1 always at the left (or above),
//! in the same planes and of the same size. The scan in use has a bright strip over its views;
//! the tools, the panels and the keys work on it.

use crate::{mpr, SegmentationWorkspace, PLANES};
use eframe::egui_wgpu;
use egui::{pos2, vec2, Color32, Pos2, Rect, RichText};
use glam::DVec3;
use mm_volume::slice::Plane;
use polymix_imaging::layers;

/// What the scans are called over their views.
pub(crate) const NAMES: [&str; 2] = ["Scan 1", "Scan 2"];
/// The strip over each view that says whose tools these are: always there, so that nothing moves
/// when the scan in use changes.
const STRIP: f32 = 3.0;
const IN_USE: Color32 = Color32::from_rgb(255, 230, 120);
const NOT_IN_USE: Color32 = Color32::from_rgb(52, 53, 57);
/// Between views, and between the scans.
const GAP: f32 = 2.0;
/// The width of each scan's name in the toolbar, whatever it is called.
const NAME_WIDTH: f32 = 150.0;

/// Which views of the two scans are shown.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum PairLayout {
    /// One plane, as large as it goes.
    #[default]
    Plane,
    /// One plane, and the 3D view under it.
    PlaneAnd3d,
    /// The three planes, a column for each scan.
    Columns,
    /// The three planes, a row for each scan.
    Rows,
}

impl PairLayout {
    pub const ALL: [PairLayout; 4] = [PairLayout::Plane, PairLayout::PlaneAnd3d, PairLayout::Columns, PairLayout::Rows];

    pub fn label(self) -> &'static str {
        match self {
            PairLayout::Plane => "Plane",
            PairLayout::PlaneAnd3d => "Plane + 3D",
            PairLayout::Columns => "Columns",
            PairLayout::Rows => "Rows",
        }
    }

    fn about(self) -> &'static str {
        match self {
            PairLayout::Plane => "One plane of both scans, as large as it goes",
            PairLayout::PlaneAnd3d => "One plane of both scans, and the 3D view under them",
            PairLayout::Columns => "The three planes, a column for each scan",
            PairLayout::Rows => "The three planes, a row for each scan",
        }
    }

    /// Name in scripts.
    pub fn key(self) -> &'static str {
        match self {
            PairLayout::Plane => "plane",
            PairLayout::PlaneAnd3d => "plane_3d",
            PairLayout::Columns => "columns",
            PairLayout::Rows => "rows",
        }
    }

    /// One plane at a time (the others are chosen beside the layout).
    fn one_plane(self) -> bool {
        matches!(self, PairLayout::Plane | PairLayout::PlaneAnd3d)
    }

    /// The views in `full`, `gap` apart, with plane `plane` (its index in [`PLANES`]) where one
    /// is shown.
    fn rects(self, full: Rect, plane: usize, gap: f32) -> PairRects {
        let mut out = PairRects { slices: [[Rect::NOTHING; 3]; 2], view3d: Rect::NOTHING };
        // Cell (i, j) of nx × ny equal ones in `r`.
        let cell = |r: Rect, (nx, ny): (usize, usize), (i, j): (usize, usize)| {
            let size = vec2((r.width() - gap * (nx - 1) as f32) / nx as f32, (r.height() - gap * (ny - 1) as f32) / ny as f32);
            Rect::from_min_size(r.min + vec2(i as f32 * (size.x + gap), j as f32 * (size.y + gap)), size)
        };
        for scan in 0..2 {
            match self {
                PairLayout::Plane => out.slices[scan][plane] = cell(full, (2, 1), (scan, 0)),
                PairLayout::PlaneAnd3d => {
                    let cut = (full.top() + full.height() * 0.62).round();
                    out.slices[scan][plane] = cell(Rect::from_min_max(full.min, pos2(full.right(), cut)), (2, 1), (scan, 0));
                    out.view3d = Rect::from_min_max(pos2(full.left(), cut + gap), full.max);
                }
                PairLayout::Columns => out.slices[scan] = std::array::from_fn(|k| cell(full, (2, 3), (scan, k))),
                PairLayout::Rows => out.slices[scan] = std::array::from_fn(|k| cell(full, (3, 2), (k, scan))),
            }
        }
        out
    }
}

/// Where the views go: each scan's (scan 1's, scan 2's) in the order of [`PLANES`], and the 3D
/// view. Those not shown are not positive.
pub(crate) struct PairRects {
    pub slices: [[Rect; 3]; 2],
    pub view3d: Rect,
}

/// The two scans side by side: whether, and how.
pub(crate) struct Pair {
    pub on: bool,
    pub layout: PairLayout,
    /// The layout a double click on the one plane shown goes back to.
    before: PairLayout,
    /// The plane shown where one is (its index in [`PLANES`]).
    pub plane: usize,
    /// The plane last under the pointer.
    pub pointed: usize,
    /// Where each scan's slice views were drawn last, and their widgets.
    pub rects: [[Rect; 3]; 2],
    ids: [[Option<egui::Id>; 3]; 2],
    /// The scan, the plane and the voxel under the pointer.
    pub hover: Option<(usize, Plane, DVec3)>,
    /// They were drawn side by side, and what that left in the scans is to be put back.
    drawn: bool,
}

impl Default for Pair {
    fn default() -> Self {
        Self {
            on: false,
            layout: PairLayout::Plane,
            before: PairLayout::Columns,
            plane: 0,
            pointed: 0,
            rects: [[Rect::NOTHING; 3]; 2],
            ids: Default::default(),
            hover: None,
            drawn: false,
        }
    }
}

impl Pair {
    pub fn show(&mut self, layout: PairLayout, plane: usize) {
        if self.layout != PairLayout::Plane {
            self.before = self.layout;
        }
        (self.layout, self.plane) = (layout, plane.min(2));
    }

    /// A double click on plane `k`: it alone, as large as it goes, or back.
    fn enlarge(&mut self, k: usize) {
        let to = if self.layout == PairLayout::Plane { self.before } else { PairLayout::Plane };
        self.show(to, k);
    }
}

impl SegmentationWorkspace {
    /// The two scans are shown side by side (asked for, and both are there).
    pub(crate) fn side_by_side(&self) -> bool {
        self.scans.pair.on && self.both_open()
    }

    fn both_open(&self) -> bool {
        self.scan_pair().is_some() && self.state.is_some() && self.scans.other.as_ref().is_some_and(|o| o.state.is_some())
    }

    /// The scan in use (0: scan 1, 1: scan 2).
    fn in_use(&self) -> usize {
        self.scans.editing_second as usize
    }

    /// Show the scans side by side, or one over the other again as before. Every way to change it
    /// (the button, the key, scripts) comes here.
    pub(crate) fn set_side_by_side(&mut self, on: bool) -> Result<String, String> {
        if on && !self.both_open() {
            return Err("Open a second scan first (Two scans)".into());
        }
        if on == self.scans.pair.on {
            return Ok(if on { "The scans are side by side" } else { "The scans are shown one over the other" }.into());
        }
        self.scans.pair.on = on;
        if on {
            let pair = &mut self.scans.pair;
            pair.plane = match self.maximized {
                Some(0) => 0,
                Some(2) => 1,
                Some(3) => 2,
                _ => pair.pointed,
            };
            self.drop_ours();
            Ok("The scans are side by side: click a view to use its scan".into())
        } else {
            self.leave_pair();
            // The other scan is over this one again at once: what reads its controls back later
            // in this frame would take it for closed.
            self.place_other();
            Ok("The scans are shown one over the other".into())
        }
    }

    /// Side by side ended (switched off, or a scan closed): each scan on its own again.
    pub(crate) fn leave_pair(&mut self) {
        if !self.scans.pair.drawn || self.side_by_side() {
            return;
        }
        let pair = &mut self.scans.pair;
        (pair.drawn, pair.hover, pair.ids) = (false, None, Default::default());
        let other = self.scans.other.as_mut().and_then(|o| Some((o.volume.as_ref()?, o.state.as_mut()?)));
        for (vol, s) in self.volume.as_ref().zip(self.state.as_mut()).into_iter().chain(other) {
            if std::mem::take(&mut s.resliced) {
                s.frames = None;
            }
            s.cursor = s.cursor.clamp(DVec3::ZERO, DVec3::from_array(vol.dims.map(|n| n as f64 - 1.0)));
        }
    }

    /// The view area with the scans side by side.
    pub(crate) fn pair_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        let Some(vol) = self.volume.clone() else { return };
        let cells = self.scans.pair.layout.rects(ui.available_rect_before_wrap(), self.scans.pair.plane, GAP);
        // A strip above each view, and its bar under it.
        self.scans.pair.rects = cells.slices.map(|s| s.map(|c| if c.is_positive() { Rect::from_min_max(c.min + vec2(0.0, STRIP), c.max - vec2(0.0, mpr::BAR)) } else { Rect::NOTHING }));
        self.scans.pair.drawn = true;
        self.scans.pair.hover = None;
        let active = self.in_use();
        let own = self.scans.pair.rects[active];
        self.rects = [own[0], cells.view3d, own[1], own[2]];
        for (n, side) in cells.slices.iter().enumerate() {
            for c in side.iter().filter(|c| c.is_positive()) {
                ui.painter().rect_filled(Rect::from_min_size(c.min, vec2(c.width(), STRIP)), 0.0, if n == active { IN_USE } else { NOT_IN_USE });
            }
        }
        let first = self.under_pointer(ui.ctx()).unwrap_or(active);
        let mut enlarged = None;
        for n in [first, 1 - first] {
            let k = self.on_side(n, |ws| ws.side_ui(ui, n, n == active));
            enlarged = enlarged.or(k);
        }
        self.view_3d(ui, render_state, &vol, cells.view3d);
        self.corner_3d(ui, cells.view3d);
        if let Some(k) = enlarged {
            self.scans.pair.enlarge(k);
            ui.ctx().request_repaint();
        }
    }

    /// The scan whose view was pressed, while a button is down, or is under the pointer: it is
    /// drawn first, so that the other follows it in the same frame.
    fn under_pointer(&self, ctx: &egui::Context) -> Option<usize> {
        let p = ctx.input(|i| if i.pointer.any_down() { i.pointer.press_origin() } else { i.pointer.latest_pos() })?;
        self.side_at(p)
    }

    fn side_at(&self, p: Pos2) -> Option<usize> {
        self.scans.pair.rects.iter().position(|side| side.iter().any(|r| r.is_positive() && r.contains(p)))
    }

    /// Scan `n`'s bars and slice views, lent to the workspace; `live`: the scan in use's. The
    /// plane double-clicked.
    fn side_ui(&mut self, ui: &mut egui::Ui, n: usize, live: bool) -> Option<usize> {
        let vol = self.volume.clone()?;
        let rects = self.scans.pair.rects[n];
        for (k, r) in rects.into_iter().enumerate().filter(|(_, r)| r.is_positive()) {
            self.viewer_bar(ui, k, Rect::from_min_size(r.left_bottom(), vec2(r.width(), mpr::BAR)));
        }
        let mut show = self.slice_views(ui, &vol, rects, live, Some(n));
        self.scans.pair.ids[n] = [None; 3];
        for (plane, r) in &show.responses {
            let k = PLANES.iter().position(|p| p == plane).unwrap_or(0);
            self.scans.pair.ids[n][k] = Some(r.response.id);
            if let Some(v) = r.hover_voxel {
                self.scans.pair.hover = Some((n, *plane, v));
                self.scans.pair.pointed = k;
            }
        }
        if live {
            self.slice_input(ui, &vol, &mut show);
        } else {
            self.measure.input(&vol, &show.responses);
        }
        self.slice_overlays(ui, &vol, &show.maps, live);
        // (Indices into `rects`: the 3D view is second there.)
        show.toggle.map(|at| if at == 0 { 0 } else { at - 1 })
    }

    /// The corners of one scan's slice views: its name, brighter for the scan in use (`live`),
    /// and the image its Overlay menu shows over it with its slider.
    pub(crate) fn side_corners(&mut self, ui: &mut egui::Ui, maps: &[polymix_imaging::ViewMap], live: bool) {
        let n = self.in_use();
        let Some(source) = &self.source else { return };
        let mut names = vec![(format!("{} · {}", n + 1, source.label), if live { 1.0 } else { 0.35 })];
        let mut fade = None;
        if let Some(f) = self.state.as_mut().and_then(|s| s.fusion.as_mut()) {
            let blended = f.compare == polymix_imaging::Compare::Blend;
            names.push((format!("+ {}", f.name), if blended { f.opacity } else { 1.0 }));
            fade = blended.then_some(&mut f.opacity);
        }
        let mut changed = false;
        for m in maps {
            changed |= layers::view_corner(ui, &format!("{n} {}", m.plane.label()), m.rect, layers::Corner { names: &names, fade: fade.as_deref_mut() });
        }
        if changed {
            ui.ctx().request_repaint();
        }
    }

    /// How far the 3D view is faded to the other scan, side by side: as its slider says, which is
    /// the one over the slices when the scans are over each other.
    pub(crate) fn pair_fade(&self) -> f32 {
        let fade = self.scans.look.fade;
        if self.scans.editing_second { 1.0 - fade } else { fade }
    }

    /// The 3D view's slider between the scans, with their names, clear of its controls.
    fn corner_3d(&mut self, ui: &mut egui::Ui, rect: Rect) {
        if !rect.is_positive() || !self.info {
            return;
        }
        let (a, b) = self.scan_labels();
        let fade = self.scans.look.fade;
        let names = [(format!("1 · {a}"), 1.0 - fade), (format!("2 · {b}"), fade)];
        let below = Rect::from_min_max(rect.min + vec2(0.0, 10.0), rect.max);
        if layers::view_corner(ui, "3d", below, layers::Corner { names: &names, fade: Some(&mut self.scans.look.fade) }) {
            ui.ctx().request_repaint();
        }
    }

    /// B: the scans side by side, or one over the other.
    pub(crate) fn pair_keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::B)) {
            let r = self.set_side_by_side(!self.side_by_side());
            self.say_result(r);
        }
    }

    // ------------------------------------------------------------------ the toolbar

    /// The toolbar's Side by side button (once two scans are open) and, with it on, what is shown
    /// and how the scans are linked.
    pub(crate) fn pair_controls(&mut self, ui: &mut egui::Ui) {
        if !self.both_open() {
            return;
        }
        let on = self.side_by_side();
        if ui.selectable_label(on, "Side by side").on_hover_text("Each scan in views of its own, scan 1 at the left; or one over the other (B)").clicked() {
            let r = self.set_side_by_side(!on);
            self.say_result(r);
        }
        if !self.side_by_side() {
            return;
        }
        let pair = &mut self.scans.pair;
        let mut layout = pair.layout;
        egui::ComboBox::from_id_salt("segmentation.pair_layout").selected_text(layout.label()).width(90.0).show_ui(ui, |ui| {
            for l in PairLayout::ALL {
                ui.selectable_value(&mut layout, l, l.label()).on_hover_text(l.about());
            }
        });
        let mut plane = pair.plane;
        if layout.one_plane() {
            for (k, name) in ["A", "S", "C"].into_iter().enumerate() {
                ui.selectable_value(&mut plane, k, name).on_hover_text(PLANES[k].label());
            }
        }
        if (layout, plane) != (pair.layout, pair.plane) {
            pair.show(layout, plane);
        }
    }

    /// Both scans' names at the head of the toolbar, side by side: the one in use is marked. As
    /// wide whatever they are called, so that the views stay where they are.
    pub(crate) fn pair_heading(&self, ui: &mut egui::Ui) {
        let active = self.in_use();
        let other = self.scans.other.as_deref();
        for n in 0..2 {
            let (source, volume) = if n == active { (self.source.as_ref(), self.volume.as_ref()) } else { (other.and_then(|o| o.source.as_ref()), other.and_then(|o| o.volume.as_ref())) };
            let (Some(source), Some(v)) = (source, volume) else { continue };
            let g = &v.geometry;
            let mut about = format!("{}\n{} × {} × {} · {:.2} × {:.2} × {:.2} mm · {}", source.label, v.dims[0], v.dims[1], v.dims[2], g.spacing[0], g.spacing[1], g.spacing[2], g.orientation());
            let mut name = format!("{} · {}", n + 1, source.label);
            if source.missing {
                name = format!("⚠ {name}");
                about += "\n⚠ Image not found: the project's segments are here, on an empty image of the same grid";
            }
            if g.obliquity_deg() > 1.0 {
                about += &format!("\n⚠ Oblique {:.0}°: the views follow the voxel grid", g.obliquity_deg());
            }
            let size = vec2(NAME_WIDTH, ui.spacing().interact_size.y);
            let text = if n == active { RichText::new(name).strong() } else { RichText::new(name).weak() };
            let label = ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_min_size(size);
                ui.add(egui::Label::new(text).truncate())
            });
            label.inner.on_hover_text(about);
        }
    }

    /// Keeps the overlay bar's room while only the other scan has an image over it, so that the
    /// views stay where they are when the scan in use changes.
    pub(crate) fn no_overlay_row(&self, ui: &mut egui::Ui) {
        let has = |s: Option<&polymix_imaging::ViewState>| s.is_some_and(|s| s.fusion.is_some());
        if !self.side_by_side() || has(self.state.as_ref()) || !has(self.scans.other.as_ref().and_then(|o| o.state.as_ref())) {
            return;
        }
        ui.horizontal(|ui| ui.weak(format!("No overlay on scan {}", self.in_use() + 1)));
    }

    /// `seg.pair…` script steps; whether `cmd` is one.
    pub(crate) fn pair_step(&mut self, cmd: &str, arg: &str) -> bool {
        match cmd {
            "seg.pair" => {
                let r = self.set_side_by_side(arg != "off");
                self.say_result(r);
            }
            // seg.pair_layout:plane|plane_3d|columns|rows[,axial|sagittal|coronal]
            "seg.pair_layout" => {
                let (layout, plane) = arg.split_once(',').unwrap_or((arg, ""));
                let plane = ["axial", "sagittal", "coronal"].iter().position(|p| *p == plane).unwrap_or(self.scans.pair.plane);
                if let Some(l) = PairLayout::ALL.into_iter().find(|l| l.key() == layout) {
                    self.scans.pair.show(l, plane);
                }
            }
            _ => return false,
        }
        true
    }

    /// What `seg.log` says of it.
    pub(crate) fn pair_log(&self) -> String {
        if !self.side_by_side() {
            return String::new();
        }
        let pair = &self.scans.pair;
        let rects = pair.rects.iter().enumerate().flat_map(|(n, side)| {
            side.iter().enumerate().filter(|(_, r)| r.is_positive()).map(move |(k, r)| format!("{}{}={:.0},{:.0},{:.0},{:.0}", n + 1, ["a", "s", "c"][k], r.min.x, r.min.y, r.width(), r.height()))
        });
        format!(" pair={}/{} views=[{}]", pair.layout.key(), PLANES[pair.plane].label().to_lowercase(), rects.collect::<Vec<_>>().join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::Look;
    use crate::scans::tests::{scan, segment_vessels};
    use egui::{Event, Key, Modifiers, PointerButton};
    use glam::{DMat3, DMat4};

    /// The Volumes tab with an MRI-like scan and a finer one on turned axes, side by side or not,
    /// and what one frame of it drew.
    struct Rig {
        ws: SegmentationWorkspace,
        ctx: egui::Context,
        time: f64,
        size: egui::Vec2,
        texts: Vec<(String, Pos2)>,
    }

    fn texts(s: &egui::Shape, out: &mut Vec<(String, Pos2)>) {
        match s {
            egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect().center())),
            egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
            _ => {}
        }
    }

    impl Rig {
        fn new(look: Look) -> Self {
            let ctx = egui::Context::default();
            let mut ws = SegmentationWorkspace::new(&ctx, None);
            let truth = DMat4::from_translation(DVec3::new(2.5, -1.5, 1.0)) * DMat4::from_axis_angle(DVec3::new(0.3, -0.5, 1.0).normalize(), 0.09);
            let r = DMat3::from_axis_angle(DVec3::new(1.0, 1.0, 0.2).normalize(), 0.5);
            ws.finish_loading(Ok(scan("mri", [56, 52, 40], 0.8, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(0.0, -2.0, 0.0), DMat4::IDENTITY)), false);
            ws.source = Some(crate::images::tests::source("T1 post"));
            segment_vessels(&mut ws);
            ws.finish_second(Ok(scan("cbct", [72, 72, 60], 0.5, [r.x_axis, r.y_axis, r.z_axis], DVec3::new(1.0, -3.0, 2.0), truth)), crate::images::tests::source("CBCT"));
            ws.switch_scan().unwrap();
            segment_vessels(&mut ws);
            ws.switch_scan().unwrap();
            ws.scans.set_pose(truth);
            ws.look.look = look;
            ws.message = None;
            let mut rig = Self { ws, ctx, time: 0.0, size: vec2(1440.0, 900.0), texts: Vec::new() };
            rig.idle(3);
            rig
        }

        /// Side by side in `layout`, from the first frame.
        fn paired(layout: PairLayout) -> Self {
            let mut rig = Self::new(Look::Current);
            rig.ws.set_side_by_side(true).unwrap();
            rig.ws.scans.pair.show(layout, 0);
            rig.idle(3);
            rig
        }

        /// A frame as the workspace draws it.
        fn frame(&mut self, events: Vec<Event>) {
            self.time += 0.1;
            let input = egui::RawInput { time: Some(self.time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)), events, ..Default::default() };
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
            self.texts.clear();
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut self.texts));
        }

        fn idle(&mut self, n: usize) {
            (0..n).for_each(|_| self.frame(vec![]));
        }

        fn button(&mut self, pos: Pos2, button: PointerButton, pressed: bool) {
            self.frame(vec![Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE }]);
        }

        fn point(&mut self, p: Pos2) {
            self.frame(vec![Event::PointerMoved(p)]);
        }

        fn click(&mut self, p: Pos2) {
            self.point(p);
            self.button(p, PointerButton::Primary, true);
            self.button(p, PointerButton::Primary, false);
            self.idle(4);
        }

        fn key(&mut self, key: Key) {
            let event = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
            self.frame(vec![event(true)]);
            self.frame(vec![event(false)]);
        }

        fn text(&self, text: &str) -> Pos2 {
            self.texts.iter().find(|t| t.0 == text).unwrap_or_else(|| panic!("no {text:?} in {:?}", self.texts)).1
        }

        /// The texts drawn in scan `n`'s slice views.
        fn over(&self, n: usize) -> Vec<&str> {
            let views = self.ws.scans.pair.rects[n];
            self.texts.iter().filter(|t| views.iter().any(|r| r.is_positive() && r.contains(t.1))).map(|t| t.0.as_str()).collect()
        }

        fn view(&self, n: usize, k: usize) -> Rect {
            self.ws.scans.pair.rects[n][k]
        }
    }

    #[test]
    fn the_layouts_give_both_scans_the_same_room() {
        for size in [vec2(708.0, 800.0), vec2(1400.0, 900.0)] {
            let full = Rect::from_min_size(pos2(340.0, 60.0), size);
            for layout in PairLayout::ALL {
                for plane in 0..3 {
                    let r = layout.rects(full, plane, GAP);
                    let shown: Vec<usize> = (0..3).filter(|&k| r.slices[0][k].is_positive()).collect();
                    assert_eq!(shown, if layout.one_plane() { vec![plane] } else { vec![0, 1, 2] });
                    let all: Vec<Rect> = r.slices.iter().flatten().chain([&r.view3d]).copied().filter(|r| r.is_positive()).collect();
                    assert_eq!(all.len(), shown.len() * 2 + (layout == PairLayout::PlaneAnd3d) as usize);
                    for (i, a) in all.iter().enumerate() {
                        assert!(full.expand(0.01).contains_rect(*a), "{layout:?}: {a:?}");
                        assert!(all[i + 1..].iter().all(|b| !a.shrink(0.01).intersects(*b)), "{layout:?} at {size}");
                    }
                    for &k in &shown {
                        let (a, b) = (r.slices[0][k], r.slices[1][k]);
                        assert!((a.size() - b.size()).length() < 0.01);
                        // Scan 1 at the left, or above.
                        assert!(a.right() < b.left() || (layout == PairLayout::Rows && a.bottom() < b.top()));
                    }
                }
            }
        }
    }

    #[test]
    fn each_scan_is_named_over_its_own_views_only() {
        for layout in PairLayout::ALL {
            let mut rig = Rig::paired(layout);
            // (A name is drawn three times: itself on two shadows.)
            let shown = if layout.one_plane() { 3 } else { 9 };
            for (n, name) in ["1 · T1 post", "2 · CBCT"].into_iter().enumerate() {
                let over = rig.over(n);
                assert_eq!(over.iter().filter(|t| t.contains("·") && (t.contains("T1") || t.contains("CBCT"))).copied().collect::<Vec<_>>(), vec![name; shown], "{layout:?}");
            }
            // Hidden identifiers: nowhere, in the overlays offered for the scan beside neither.
            let image = |name: &str| mm_volume::model::Volume {
                format: mm_volume::model::Format::Nifti1,
                kind: mm_volume::model::Kind::Image,
                name: name.into(),
                files: Vec::new(),
                bytes: 0,
                geometry: None,
                data_type: None,
                fields: Vec::new(),
                warnings: Vec::new(),
                voxels: mm_volume::model::Voxels::Unsupported("test".into()),
                window: None,
                photometric: None,
                patient: None,
                frame_time_ms: None,
            };
            rig.ws.scans.other.as_mut().unwrap().overlay_choices = vec![(image("CBCT vesselness"), "CBCT vesselness".into())];
            rig.ws.name_images(&|_| "hidden".into());
            rig.idle(1);
            assert!(!rig.texts.iter().any(|t| t.0.contains("T1 post") || t.0.contains("CBCT")), "{:?}", rig.texts);
            assert_eq!(rig.ws.scans.other.as_ref().unwrap().overlay_choices[0].1, "hidden");
            // Space: nothing at all over the images.
            rig.key(Key::Space);
            assert!(rig.over(0).is_empty() && rig.over(1).is_empty(), "{layout:?}: {:?}", rig.over(1));
        }
    }

    #[test]
    fn the_blend_and_the_layout_are_back_when_side_by_side_ends() {
        for look in [Look::Current, Look::Workbench] {
            for by_key in [true, false] {
                let mut rig = Rig::new(look);
                rig.ws.maximized = Some(3);
                rig.ws.layout = polymix_imaging::Layout::Row;
                rig.ws.scans.look.fade = 0.2;
                rig.idle(2);
                let (was, rects) = (rig.ws.state.as_ref().unwrap().fusion.clone().unwrap(), rig.ws.rects);
                for on in [true, false] {
                    if by_key {
                        rig.key(Key::B);
                    } else {
                        let at = rig.text("Side by side");
                        rig.click(at);
                    }
                    rig.idle(2);
                    assert_eq!(rig.ws.side_by_side(), on, "{look:?} {by_key}: {:?}", rig.ws.message);
                    assert_eq!(rig.ws.state.as_ref().unwrap().fusion.is_some(), !on);
                    if on {
                        assert_eq!((rig.ws.scans.pair.layout, rig.ws.scans.pair.plane), (PairLayout::Plane, 2), "the plane that filled the area");
                    }
                }
                let s = rig.ws.state.as_ref().unwrap();
                assert!(rig.ws.scans.show && s.fusion.as_ref().unwrap().opacity == was.opacity && was.opacity == 0.2, "{look:?} {by_key}");
                assert!(rig.ws.maximized == Some(3) && rig.ws.rects == rects && s.frames.is_none() && !s.mpr);
            }
        }
        // Without a second scan it says what is missing.
        let mut rig = Rig::new(Look::Current);
        rig.ws.close_second().unwrap();
        rig.key(Key::B);
        assert!(!rig.ws.side_by_side() && rig.ws.message.as_ref().is_some_and(|m| m.1), "{:?}", rig.ws.message);
        assert!(!rig.texts.iter().any(|t| t.0 == "Side by side"));
    }

    #[test]
    fn a_double_click_enlarges_a_plane_and_goes_back() {
        for layout in [PairLayout::Columns, PairLayout::Rows, PairLayout::PlaneAnd3d] {
            let mut rig = Rig::paired(layout);
            let k = if layout.one_plane() { 0 } else { 1 };
            let double = |rig: &mut Rig, p: Pos2| {
                rig.point(p);
                for _ in 0..2 {
                    rig.button(p, PointerButton::Primary, true);
                    rig.button(p, PointerButton::Primary, false);
                }
                rig.idle(5);
            };
            let at = rig.view(0, k).center();
            double(&mut rig, at);
            assert_eq!((rig.ws.scans.pair.layout, rig.ws.scans.pair.plane), (PairLayout::Plane, k), "{layout:?}");
            let at = rig.view(0, k).center();
            double(&mut rig, at);
            assert_eq!(rig.ws.scans.pair.layout, layout);
        }
    }
}

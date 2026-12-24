//! Two scans side by side: each in slice views of its own, scan 1 always at the left (or above),
//! in the same planes and of the same size. The scan in use has a bright strip over its views;
//! the tools, the panels and the keys work on it.

use crate::vessel_follow::Went;
use crate::{mpr, SegmentationWorkspace, PLANES};
use eframe::egui_wgpu;
use egui::{pos2, vec2, Color32, Pos2, Rect, RichText, Vec2};
use glam::{DMat3, DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use mm_volume::slice::Plane;
use polymix_imaging::oblique::Frame;
use polymix_imaging::{grid_frames, layers, OtherGrid, Sight, Slab, SliceView, ViewMap, ViewState};
use std::sync::{Arc, Weak};

mod acts;
mod kept;
mod moving;
mod pointer;
mod quick;
#[cfg(test)]
mod narrow_tests;
#[cfg(test)]
mod vessel_tests;
pub(crate) use acts::{sent_alone, with_args};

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
const NAME_WIDTH: f32 = 130.0;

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

    fn of_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.key() == key)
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

/// What follows from one scan's views to the other's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Links {
    /// The crosshair: both at the same anatomy, as the placement has it.
    pub place: bool,
    /// The zoom, in points per millimetre; with the place, the pan too.
    pub zoom: bool,
    /// MPR, how the planes are turned, and the slab.
    pub angle: bool,
    /// The window's centre and width.
    pub window: bool,
}

impl Default for Links {
    fn default() -> Self {
        Self { place: true, zoom: true, angle: true, window: false }
    }
}

/// How one scan's views stand: a change of it is what the other scan's follow.
#[derive(Clone, Copy, PartialEq)]
struct Stand {
    cursor: DVec3,
    frames: Option<[Frame; 3]>,
    mpr: bool,
    slab: Slab,
    window: (f64, f64),
    nav: [(f32, Vec2, Vec2); 3],
}

impl Stand {
    fn of(s: &ViewState, views: &[SliceView; 3]) -> Self {
        let nav = [0, 1, 2].map(|k| &views[k].nav).map(|n| (n.zoom, n.pan, n.shift));
        Self { cursor: s.cursor, frames: s.frames, mpr: s.mpr, slab: s.slab, window: s.window, nav }
    }
}

/// One scan as the link sees it.
struct Side<'a> {
    vol: &'a Arc<LoadedVolume>,
    state: &'a mut ViewState,
    views: &'a mut [SliceView; 3],
}

/// The two scans side by side: whether, and how.
pub(crate) struct Pair {
    pub on: bool,
    pub layout: PairLayout,
    /// The layout a double click on the one plane shown goes back to.
    before: PairLayout,
    /// The last layout with all three planes.
    grid: PairLayout,
    /// The plane shown where one is (its index in [`PLANES`]).
    pub plane: usize,
    /// The plane last under the pointer.
    pub pointed: usize,
    /// Where each scan's slice views were drawn last, and their widgets with what they showed.
    pub rects: [[Rect; 3]; 2],
    widgets: [[Option<(egui::Id, ViewMap)>; 3]; 2],
    /// The scan, the plane and the voxel under the pointer.
    pub hover: Option<(usize, Plane, DVec3)>,
    /// The scan and the plane whose view is under the pointer, whatever it shows there.
    over: Option<(usize, Plane)>,
    pub links: Links,
    /// The scans' views move together.
    pub linked: bool,
    /// How far apart they are kept (scan 1's world, mm) since one was moved alone: scan 2's point
    /// p goes with scan 1's `pose` · p + this.
    pub offset: DVec3,
    /// L is held, which moves one scan alone; whether anything moved since.
    held: Option<bool>,
    /// How the scans stood when they were last looked at, the placement then, and where their
    /// views were. `None`: the scan in use leads.
    stood: Option<[Stand; 2]>,
    pose: DMat4,
    stood_in: [[Rect; 3]; 2],
    /// Their places were linked then.
    placed: bool,
    /// One was moved alone since.
    strayed: bool,
    /// The scan resliced to the other's slices, its crosshair as the link drew it, and where it was
    /// put (its voxels; see [`SegmentationWorkspace::exact_crosshair`]).
    exact: Option<(usize, DVec3, DVec3)>,
    /// What the mouse did in the views of the scan whose vessel is not the one followed.
    went: Went,
    /// The views following the other scan's that are moving.
    pub(crate) quick: quick::Quick,
    /// The Move tool's drag.
    moving: Option<moving::Moving>,
    /// The frame the views were drawn in last.
    drawn_in: u64,
    /// The scans these are.
    of: Option<[Weak<LoadedVolume>; 2]>,
    /// The press that made this scan the one in use is not the tool's, until the button is up.
    pub swallow: bool,
    /// They were drawn side by side, and what that left in the scans is to be put back.
    drawn: bool,
}

impl Default for Pair {
    fn default() -> Self {
        Self {
            on: false,
            layout: PairLayout::Plane,
            before: PairLayout::Columns,
            grid: PairLayout::Columns,
            plane: 0,
            pointed: 0,
            rects: [[Rect::NOTHING; 3]; 2],
            widgets: Default::default(),
            hover: None,
            over: None,
            links: Links::default(),
            linked: true,
            offset: DVec3::ZERO,
            held: None,
            stood: None,
            pose: DMat4::IDENTITY,
            stood_in: [[Rect::NOTHING; 3]; 2],
            placed: true,
            strayed: false,
            exact: None,
            went: Default::default(),
            quick: quick::Quick::default(),
            moving: None,
            drawn_in: 0,
            of: None,
            swallow: false,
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
        if !layout.one_plane() {
            self.grid = layout;
        }
    }

    /// The scan in use leads anew, placed by `pose`, and nothing is kept apart.
    fn restart(&mut self, pose: DMat4) {
        (self.stood, self.offset, self.placed, self.strayed, self.pose, self.exact) = (None, DVec3::ZERO, true, false, pose, None);
    }

    fn linking(&self) -> bool {
        self.linked && self.held.is_none()
    }

    /// Both are cut by the same planes.
    fn cut_alike(&self) -> bool {
        self.linking() && self.links.angle
    }

    /// Scan `n`'s world → the other's, as the views are kept: by the placement, and as far apart
    /// as they were left.
    pub(crate) fn to_other(&self, n: usize, pose: DMat4) -> DMat4 {
        let to_first = DMat4::from_translation(self.offset) * pose;
        if n == 0 { to_first.inverse() } else { to_first }
    }

    /// How far apart the views are kept (mm); `None`: not at all.
    pub fn apart(&self) -> Option<f64> {
        (self.offset != DVec3::ZERO).then(|| self.offset.length())
    }

    /// A double click on plane `k`: it alone, as large as it goes, or back.
    fn enlarge(&mut self, k: usize) {
        let to = if self.layout == PairLayout::Plane { self.before } else { PairLayout::Plane };
        self.show(to, k);
    }
}

impl SegmentationWorkspace {
    /// Show the views of `layout`: they come back when the vessel view filled the area.
    pub(crate) fn show_pair(&mut self, layout: PairLayout, plane: usize) {
        self.scans.pair.show(layout, plane);
        if self.side_by_side() {
            self.maximized.take_if(|m| *m == crate::vessel_pane::FULL);
        }
    }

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
        self.maximized.take_if(|m| *m == crate::vessel_pane::FULL);
        if on {
            let pose = self.scans.pose;
            let pair = &mut self.scans.pair;
            pair.plane = match self.maximized {
                Some(0) => 0,
                Some(2) => 1,
                Some(3) => 2,
                _ => pair.pointed,
            };
            pair.restart(pose);
            // (Not linked, each is where it was left: how far apart that is, is said.)
            pair.strayed = !(pair.linking() && pair.links.place);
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
        self.drop_move();
        let pair = &mut self.scans.pair;
        (pair.drawn, pair.hover, pair.over, pair.widgets, pair.held, pair.swallow) = (false, None, None, Default::default(), None, false);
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
        // (The vessel's pane filling the area leaves none for them.)
        let cells = if self.maximized == Some(crate::vessel_pane::FULL) { PairRects { slices: [[Rect::NOTHING; 3]; 2], view3d: Rect::NOTHING } } else { self.scans.pair.layout.rects(ui.available_rect_before_wrap(), self.scans.pair.plane, GAP) };
        // A strip above each view, and its bar under it.
        self.scans.pair.rects = cells.slices.map(|s| s.map(|c| if c.is_positive() { Rect::from_min_max(c.min + vec2(0.0, STRIP), c.max - vec2(0.0, mpr::BAR)) } else { Rect::NOTHING }));
        self.scans.pair.drawn = true;
        self.end_move_unseen(ui.ctx());
        (self.scans.pair.hover, self.scans.pair.over) = (None, None);
        self.press_other(ui.ctx());
        // (Only now: the press may have changed the scan in use, whose 3D view this is.)
        let Some(vol) = self.volume.clone() else { return };
        let active = self.in_use();
        let own = self.scans.pair.rects[active];
        self.rects = [own[0], cells.view3d, own[1], own[2]];
        for (n, side) in cells.slices.iter().enumerate() {
            for c in side.iter().filter(|c| c.is_positive()) {
                ui.painter().rect_filled(Rect::from_min_size(c.min, vec2(c.width(), STRIP)), 0.0, if n == active { IN_USE } else { NOT_IN_USE });
            }
        }
        // Both have the measuring tool in hand.
        let tool = self.measure.tool;
        if let Some(o) = self.scans.other.as_mut().filter(|o| o.measure.tool != tool) {
            o.measure.choose(tool);
        }
        // One graph of values for both: the one opened last, which is always the scan in use's.
        if let Some(o) = self.scans.other.as_mut().filter(|_| self.measure.profile.open) {
            o.measure.profile.open = false;
        }
        // What the keys, the panels and scripts changed goes to the other scan before either is
        // drawn, and what the mouse does in one before the other is.
        let held = ui.input(|i| i.pointer.any_down());
        let led = self.vessel_scan();
        self.on_side(led, |ws| ws.follow_vessel(None, held));
        let mut moved = self.link();
        let first = self.under_pointer(ui.ctx()).unwrap_or(active);
        let mut enlarged = None;
        for n in [first, 1 - first] {
            let k = self.on_side(n, |ws| ws.side_ui(ui, n, n == active));
            enlarged = enlarged.or(k);
            if n != led {
                // What was moved in the other scan's views moves the vessel followed in this one.
                moved |= self.link();
                let went = std::mem::take(&mut self.scans.pair.went);
                self.on_side(led, |ws| ws.follow_input(went, ui.ctx()));
            }
            moved |= self.link();
        }
        self.end_move(ui.ctx());
        self.paint_pointer(ui);
        if moved {
            ui.ctx().request_repaint();
        }
        self.view_3d(ui, render_state, &vol, cells.view3d);
        self.corner_3d(ui, cells.view3d);
        if let Some(k) = enlarged {
            self.scans.pair.enlarge(k);
            ui.ctx().request_repaint();
        }
        self.menu_beside(ui.ctx());
    }

    /// A measurement of the scan not in use was right-clicked: that scan is in use from now on, so
    /// that the keys act on the measurement whose menu is open, and nothing else is selected.
    fn menu_beside(&mut self, ctx: &egui::Context) {
        if !self.scans.other.as_ref().is_some_and(|o| o.measure.menu_open()) {
            return;
        }
        match self.activate_other() {
            Ok(said) if said.contains(';') => self.say(said, false),
            Ok(_) => {}
            Err(e) => {
                if let Some(o) = self.scans.other.as_mut() {
                    o.measure.cancel_pending();
                    o.measure.deselect();
                }
                self.say(e, false);
            }
        }
        ctx.request_repaint();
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
        self.draw_quickly(ui.ctx(), n);
        let mut show = self.slice_views(ui, &vol, rects, live, Some(n));
        self.scans.pair.widgets[n] = [None; 3];
        for (plane, r) in &show.responses {
            let k = PLANES.iter().position(|p| p == plane).unwrap_or(0);
            self.scans.pair.widgets[n][k] = Some((r.response.id, r.map));
            if let Some(v) = r.hover_voxel {
                self.scans.pair.hover = Some((n, *plane, v));
            }
            if r.response.hovered() {
                self.scans.pair.over = Some((n, *plane));
                self.scans.pair.pointed = k;
            }
        }
        if live {
            self.swallow_press(ui.ctx(), &mut show);
            self.slice_input(ui, &vol, &mut show);
        } else if !self.moving() && !self.points_beside(&show.responses) {
            self.measure.input(&vol, &show.responses);
        }
        let went = Went::of(&show.responses);
        if self.leads_vessel() {
            self.follow_input(went, ui.ctx());
        } else {
            self.scans.pair.went = went;
        }
        if self.moving() {
            self.pair_move(ui.ctx(), &vol, n, &show.responses);
        }
        self.slice_overlays(ui, &vol, &show.maps, live);
        // (Indices into `rects`: the 3D view is second there.)
        show.toggle.map(|at| if at == 0 { 0 } else { at - 1 })
    }

    /// The left button pressed on a slice view of the scan not in use: it is from now on. The press
    /// goes on as any other there (egui gave it to that view), unless the tool in hand would edit
    /// or place something: what is edited has to be seen first.
    fn press_other(&mut self, ctx: &egui::Context) {
        let pressed = ctx.input(|i| i.pointer.primary_pressed() && !i.pointer.secondary_down() && !i.pointer.middle_down());
        if !pressed || self.moving() {
            return;
        }
        // (The view's own press: not one on its slider, nor on a menu or a window over it.)
        let mut views = self.scans.pair.widgets[1 - self.in_use()].into_iter().flatten();
        let Some((_, map)) = views.find(|(id, _)| ctx.read_response(*id).is_some_and(|r| r.is_pointer_button_down_on())) else { return };
        match self.activate_other() {
            Err(e) => self.say(e, false),
            Ok(said) => {
                let effect = self.effect.filter(|e| self.measure.tool.is_none() && self.settings.as_ref().is_some_and(|s| s.takes_left_button(*e)));
                self.scans.pair.swallow = effect.is_some() || self.vessels.placing;
                if self.scans.pair.swallow {
                    let what = if self.vessels.placing { "to place an end".into() } else { effect.map_or_else(String::new, |e| format!("for {}", e.label())) };
                    self.say(format!("{} in use · press again {what}", NAMES[self.in_use()]), false);
                } else {
                    // (Why the vessel followed is not followed on.)
                    if said.contains(';') {
                        self.say(said, false);
                    }
                    // A point under it is taken hold of at once.
                    self.points.enter(map);
                }
            }
        }
    }

    /// Make the other scan the one in use. Nothing in the views moves: each scan stays where it is
    /// shown, and the tool in hand goes along.
    pub(crate) fn activate_other(&mut self) -> Result<String, String> {
        self.ready_to_place()?;
        let (tool, placing) = (self.measure.tool, self.vessels.placing);
        let to = self.scans.to_other_world();
        let in_3d = self.shown_in_3d(&to);
        let led = self.vessel_scan();
        let (followed, align) = self.on_side(led, |ws| (ws.vessels.following.is_some(), ws.vessels.align));
        self.swap_in()?;
        self.show_in_3d(in_3d);
        self.vessels.placing = placing;
        self.vessels.align = align;
        // (The vessel followed is still the same one while this scan has none of its own.)
        let note = if self.vessel_scan() == led { None } else { self.follow_into(followed, false, true) }.map_or(String::new(), |n| format!("; {n}"));
        if self.measure.tool != tool {
            self.measure.choose(tool);
        }
        if let Some(o) = self.scans.other.as_mut() {
            o.vessels.placing = false;
            // (A measurement half made, its menu, and the one selected.)
            while o.measure.cancel_pending() {}
            o.measure.deselect();
            if let (Some(v), Some(ov)) = (&self.volume, &o.volume) {
                self.view3d.adopt(v, &o.view3d, ov, to);
            }
        }
        Ok(format!("{} is in use{note}", NAMES[self.in_use()]))
    }

    /// While the press that changed the scan in use lasts ([`Pair::swallow`]), and as it is let go,
    /// the views tell the tools nothing of it.
    fn swallow_press(&mut self, ctx: &egui::Context, show: &mut crate::SliceShow) {
        if !self.scans.pair.swallow {
            return;
        }
        show.toggle = None;
        for (_, r) in &mut show.responses {
            (r.left_drag_voxel, r.clicked_voxel, r.tool_drag, r.double_clicked) = (None, None, None, false);
        }
        self.scans.pair.swallow = ctx.input(|i| i.pointer.primary_down());
    }

    /// The corners of one scan's slice views: its name, brighter for the scan in use (`live`),
    /// and the image its Overlay menu shows over it with its slider.
    pub(crate) fn side_corners(&mut self, ui: &mut egui::Ui, maps: &[polymix_imaging::ViewMap], live: bool) {
        let n = self.in_use();
        let Some(source) = &self.source else { return };
        let mut names = vec![(format!("{} · {}", n + 1, source.label), if live { 1.0 } else { 0.35 })];
        let feet: Vec<_> = maps.iter().map(|m| self.foot(m.plane)).collect();
        let (mut fade, pictured) = (None, self.pictured());
        if let Some(f) = self.state.as_mut().and_then(|s| s.fusion.as_mut()) {
            let blended = f.compare == polymix_imaging::Compare::Blend;
            names.push((format!("+ {}", f.name), if blended { f.opacity } else { 1.0 }));
            fade = blended.then_some(&mut f.opacity);
        }
        // (A picture of the images alone.)
        if !self.pictures.snaps.info(self.info) {
            names.clear();
        }
        let mut changed = false;
        for (m, foot) in maps.iter().zip(feet) {
            changed |= layers::view_corner(ui, &format!("{n} {}", m.plane.label()), m.rect, layers::Corner { names: &names, fade: fade.as_deref_mut(), foot, pictured });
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
        if !rect.is_positive() || !self.corners_shown() {
            return;
        }
        let (a, b) = self.scan_labels();
        let fade = self.scans.look.fade;
        let names = [(format!("1 · {a}"), 1.0 - fade), (format!("2 · {b}"), fade)];
        let below = Rect::from_min_max(rect.min + vec2(0.0, 10.0), rect.max);
        let (pictured, names) = (self.pictured(), if self.info_shown() { &names[..] } else { &[] });
        if layers::view_corner(ui, "3d", below, layers::Corner { names, fade: Some(&mut self.scans.look.fade), foot: 0.0, pictured }) {
            ui.ctx().request_repaint();
        }
    }

    // ------------------------------------------------------------------ the link

    fn sides(&mut self) -> Option<[Side<'_>; 2]> {
        let o = self.scans.other.as_deref_mut()?;
        let this = Side { vol: self.volume.as_ref()?, state: self.state.as_mut()?, views: &mut self.views };
        let other = Side { vol: o.volume.as_ref()?, state: o.state.as_mut()?, views: &mut o.views };
        Some(if self.scans.editing_second { [other, this] } else { [this, other] })
    }

    /// Have the scan that did not move follow the one that did, as far as they are linked: the
    /// same anatomy at the same place and size on the screen, cut by the same planes. Whether
    /// anything was changed.
    pub(crate) fn link(&mut self) -> bool {
        if !self.side_by_side() {
            return false;
        }
        let (active, pose) = (self.in_use(), self.scans.pose);
        self.check_link(pose);
        let along = !self.leads_vessel() && self.across_beside().is_some();
        let Some(sides) = self.sides() else { return false };
        let now = sides.map(|s| {
            // Planes turned by hand are MPR's.
            s.state.mpr |= s.state.frames.is_some() && !s.state.resliced;
            Stand::of(s.state, s.views)
        });
        let pair = &mut self.scans.pair;
        if !pair.linking() {
            if let Some(was) = pair.stood.filter(|was| *was != now) {
                pair.held = pair.held.map(|_| true);
                pair.strayed |= was[0].cursor != now[0].cursor || was[1].cursor != now[1].cursor;
            }
            // (Placed otherwise, they are no longer at the same anatomy either.)
            pair.strayed |= pair.pose != pose;
            (pair.stood, pair.placed) = (Some(now), false);
            return self.keep_apart();
        }
        let resumed = pair.links.place && !pair.placed;
        let (same_pose, same_views) = (pair.pose == pose, pair.stood_in == pair.rects);
        let lead = match pair.stood {
            Some(was) if same_pose && same_views && !resumed => match (was[active] != now[active], was[1 - active] != now[1 - active]) {
                (true, _) => active,
                (false, true) => 1 - active,
                _ => return false,
            },
            // Neither moved, but was placed otherwise: the one whose vessel both go along stays.
            Some(was) if along && !resumed && was == now => 1 - active,
            // Linked anew, the scan in use stays where it is.
            _ => active,
        };
        let fresh = resumed || !same_pose || pair.stood.is_none();
        let strayed = pair.strayed && resumed;
        if !same_pose {
            if (std::mem::take(&mut pair.offset) != DVec3::ZERO || strayed) && pair.links.place {
                self.say("The placement changed: the scans are aligned by it again", false);
            }
        } else if resumed {
            self.keep_apart();
        }
        self.follow(lead, fresh);
        let stood = self.sides().map(|sides| sides.map(|s| Stand::of(s.state, s.views)));
        let pair = &mut self.scans.pair;
        if pair.links.place {
            pair.strayed = false;
        } else if let (Some(was), Some(is)) = (&pair.stood, &stood) {
            pair.strayed |= !same_pose || was[0].cursor != is[0].cursor || was[1].cursor != is[1].cursor;
        }
        (pair.stood, pair.pose, pair.stood_in, pair.placed) = (stood, pose, pair.rects, pair.links.place);
        self.keep_apart();
        true
    }

    /// Since one was moved alone, how far apart they are is what they are kept at once linked.
    /// Whether that changed.
    fn keep_apart(&mut self) -> bool {
        let was = self.scans.pair.offset;
        if self.scans.pair.strayed {
            self.scans.pair.offset = self.apart_now();
        }
        self.scans.pair.offset != was
    }

    /// Start over with other scans, and leave the planes each its own when the placement mirrors
    /// one: a plane seen from its other side cannot be shown.
    fn check_link(&mut self, pose: DMat4) {
        let Some((a, b)) = self.scan_pair() else { return };
        let now = [Arc::downgrade(a), Arc::downgrade(b)];
        let pair = &mut self.scans.pair;
        if !pair.of.as_ref().is_some_and(|of| Weak::ptr_eq(&of[0], &now[0]) && Weak::ptr_eq(&of[1], &now[1])) {
            pair.of = Some(now);
            pair.restart(pose);
        }
        if pair.links.angle && DMat3::from_mat4(pose).determinant() < 0.0 {
            pair.links.angle = false;
            self.say("The placement mirrors scan 2: the scans' planes are not linked", true);
        }
    }

    /// How far scan 2's crosshair, placed, is from scan 1's (scan 1's world, mm).
    fn apart_now(&mut self) -> DVec3 {
        let pose = self.scans.pose;
        let Some([a, b]) = self.sides() else { return DVec3::ZERO };
        let d = a.vol.geometry.world(a.state.shown()) - pose.transform_point3(b.vol.geometry.world(b.state.shown()));
        if d.length() < 1e-6 { DVec3::ZERO } else { d }
    }

    /// Scan `1 - lead`'s views as scan `lead`'s are, as far as they are linked. `fresh`: all of
    /// it, not only what `lead` changed since.
    fn follow(&mut self, lead: usize, fresh: bool) {
        let pair = &self.scans.pair;
        let (links, rects) = (pair.links, pair.rects);
        let (to, was) = (pair.to_other(lead, self.scans.pose), pair.stood.filter(|_| !fresh).map(|s| s[lead]));
        let Some([a, b]) = self.sides() else { return };
        let (mut l, mut o) = if lead == 0 { (a, b) } else { (b, a) };
        let cut = quick::cuts(&o);
        let own = link_planes(&mut l, &mut o, links.angle, to, was.map(|w| w.frames));
        if links.window {
            o.state.window = l.state.window;
        }
        let mut exact = None;
        if links.place {
            exact = link_places(&mut l, &mut o, own, to).map(|(drawn, put)| (if own == Own::Other { lead } else { 1 - lead }, drawn, put));
        }
        for k in (0..3).filter(|_| links.zoom) {
            let (here, there) = (rects[lead][k], rects[1 - lead][k]);
            if here.is_positive() && there.is_positive() {
                let mut s = l.views[k].sight(l.vol, l.state, here);
                if !links.place {
                    // (Its crosshair is somewhere else: only as large.)
                    s.cross = o.views[k].sight(o.vol, o.state, there).cross;
                }
                o.views[k].look_at(o.vol, o.state, there, s);
            }
        }
        let moved = quick::moved(&cut, &quick::cuts(&o));
        self.scans.pair.quick.led(1 - lead, moved);
        if links.place {
            self.scans.pair.exact = exact;
        }
    }

    /// For the slice views of scan `n`, lent to the workspace: the other scan's slices, when those
    /// are what it shows the planes of.
    pub(crate) fn other_slices(&self, n: usize) -> Option<OtherGrid> {
        let pair = &self.scans.pair;
        if !self.side_by_side() || !pair.linking() || !pair.links.place || !pair.links.angle {
            return None;
        }
        self.state.as_ref()?.frames?;
        let o = self.scans.other.as_deref()?;
        o.state.as_ref()?.frames.is_none().then_some(())?;
        Some(OtherGrid::new(self.volume.as_ref()?, o.volume.as_ref()?, pair.to_other(n, self.scans.pose)))
    }

    /// The view of the scan held that shows the cross-section of the vessel followed in the other.
    /// Its wheel and left drag go along that too.
    pub(crate) fn across_beside(&self) -> Option<usize> {
        let pair = &self.scans.pair;
        let linked = self.side_by_side() && pair.linking() && pair.links.place && pair.links.angle;
        self.scans.other.as_deref().filter(|_| linked)?.vessels.following.as_ref().map(|f| f.across)
    }

    /// The arrow keys: `slices` on, in the view under the pointer, whichever scan's it is.
    pub(crate) fn pair_slices(&mut self, slices: i64) {
        let Some((n, plane)) = self.scans.pair.over else { return };
        if self.on_side(n, |ws| ws.cross_section()).is_some_and(|k| PLANES[k] == plane) {
            return self.on_vessel(|ws| ws.step_along(slices as f64));
        }
        self.on_side(n, |ws| {
            let of = ws.other_slices(n);
            if let (Some(v), Some(s)) = (&ws.volume, &mut ws.state) {
                polymix_imaging::step_beside(v, s, plane, slices, of.as_ref());
            }
        });
    }

    /// The crosshair of the scan in the views, where it was put (voxels). A scan resliced to the
    /// other's slices has it drawn in the middle of the other's voxel, which can be far coarser
    /// than its own.
    pub(crate) fn exact_crosshair(&self) -> Option<DVec3> {
        let at = self.state.as_ref()?.cursor;
        // (Unless it was moved since.)
        let exact = self.scans.pair.exact.filter(|(n, drawn, _)| self.side_by_side() && *n == self.in_use() && *drawn == at);
        Some(exact.map_or(at, |e| e.2))
    }

    /// How the scans fit the views of plane `k`, scan 1's and scan 2's: their outlines together,
    /// about the crosshair they share. While their places are not linked, each by itself, as
    /// large as the other. This is 100 % side by side.
    fn both_fit(&mut self, k: usize) -> Option<[Sight; 2]> {
        let pair = &self.scans.pair;
        let (rects, together) = (pair.rects, pair.linking() && pair.links.place);
        let rect = [rects[0][k], rects[1][k]].into_iter().chain(rects.into_iter().flatten()).find(|r| r.is_positive())?;
        let mut both = self.sides()?.map(|s| s.views[k].outline(s.vol, s.state));
        if together {
            both = [both[0].union(both[1]); 2];
        }
        let ppm = both.iter().map(|u| (rect.width() / u.width().max(1e-3)).min(rect.height() / u.height().max(1e-3))).fold(f32::INFINITY, f32::min);
        Some(both.map(|u| Sight { ppm, cross: -u.center().to_vec2() * ppm }))
    }

    /// The zoom of plane `k` of the scan lent to the workspace, over [`Self::both_fit`]'s.
    pub(crate) fn pair_zoom(&mut self, k: usize) -> f32 {
        let (rect, fit) = (self.scans.pair.rects[self.in_use()][k], self.both_fit(k));
        let (Some(fit), Some(v), Some(s)) = (fit, &self.volume, &self.state) else { return self.views[k].nav.zoom };
        self.views[k].sight(v, s, rect).ppm / fit[0].ppm
    }

    /// Zoom plane `k` of the scan lent to the workspace to `zoom` of [`Self::both_fit`]'s, about
    /// the view's middle.
    pub(crate) fn set_pair_zoom(&mut self, k: usize, zoom: f32) {
        let (rect, fit) = (self.scans.pair.rects[self.in_use()][k], self.both_fit(k));
        let (Some(fit), Some(v), Some(st)) = (fit, &self.volume, &self.state) else { return };
        let s = self.views[k].sight(v, st, rect);
        let ppm = zoom * fit[0].ppm;
        self.views[k].look_at(v, st, rect, Sight { ppm, cross: s.cross * (ppm / s.ppm) });
    }

    /// Fit plane `k` to both scans; to the one lent to the workspace alone while their zooms are
    /// not linked.
    pub(crate) fn fit_pair(&mut self, k: usize) {
        self.views[k].fit();
        let pair = &self.scans.pair;
        if !self.side_by_side() || !pair.linking() || !pair.links.zoom {
            return;
        }
        let shown = pair.rects.map(|side| [side[k]].into_iter().chain(side).find(|r| r.is_positive()));
        let (Some(fit), Some(sides)) = (self.both_fit(k), self.sides()) else { return };
        for ((s, fit), rect) in sides.into_iter().zip(fit).zip(shown) {
            if let Some(rect) = rect {
                s.views[k].look_at(s.vol, s.state, rect, fit);
            }
        }
    }

    /// B: the scans side by side, or one over the other. L held: only the scan moved moves; L
    /// tapped: each moves alone until it is tapped again.
    pub(crate) fn pair_keys(&mut self, ctx: &egui::Context) {
        self.hold_link(ctx);
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::B)) {
            let r = self.set_side_by_side(!self.side_by_side());
            self.say_result(r);
        }
    }

    /// L pressed, held and let go. (The system repeats a key held: only its first press counts.)
    fn hold_link(&mut self, ctx: &egui::Context) {
        if !self.side_by_side() {
            return;
        }
        let pair = &mut self.scans.pair;
        ctx.input(|i| {
            for e in &i.events {
                let egui::Event::Key { key: egui::Key::L, pressed, repeat, modifiers, .. } = e else { continue };
                match (pressed, pair.held) {
                    (true, None) if !repeat && modifiers.is_none() => pair.held = Some(false),
                    (false, Some(moved)) => {
                        pair.linked ^= !moved;
                        pair.held = None;
                    }
                    _ => {}
                }
            }
            // Let go in another window.
            if !i.focused || !i.key_down(egui::Key::L) {
                pair.held = None;
            }
        });
    }

    /// The difference kept between the scans goes: they show the same anatomy, as placed. Not
    /// linked, the other scan is brought there this once.
    pub(crate) fn align_again(&mut self) {
        let (active, pose) = (self.in_use(), self.scans.pose);
        self.scans.pair.restart(pose);
        if self.scans.pair.linking() && self.scans.pair.links.place {
            return;
        }
        let to = self.scans.pair.to_other(active, pose);
        if let Some([a, b]) = self.sides() {
            let (mut l, mut o) = if active == 0 { (a, b) } else { (b, a) };
            let own = if l.state.frames.is_some() && o.state.frames.is_none() { Own::Other } else { Own::Lead };
            link_places(&mut l, &mut o, own, to);
        }
    }

    /// Scan 2 is placed as the views are kept, so that there is no difference (one undo step).
    pub(crate) fn offset_as_placement(&mut self) -> Result<String, String> {
        let by = self.scans.pair.apart().ok_or("The scans are not apart")?;
        self.scans.set_pose(DMat4::from_translation(self.scans.pair.offset) * self.scans.pose);
        let pose = self.scans.pose;
        let pair = &mut self.scans.pair;
        (pair.offset, pair.pose, pair.strayed) = (DVec3::ZERO, pose, false);
        Ok(format!("Moved scan 2 by {by:.1} mm, as the views are (Undo in Two scans takes it back)"))
    }

    /// The Linked menu, and how far apart the scans are kept.
    fn link_controls(&mut self, ui: &mut egui::Ui) {
        let amber = Color32::from_rgb(230, 160, 60);
        let pair = &mut self.scans.pair;
        let linking = pair.linking();
        let text = if linking { RichText::new("Linked ▾") } else { RichText::new("Not linked ▾").color(amber) };
        let was = (pair.linked, pair.links);
        ui.menu_button(text, |ui| {
            ui.checkbox(&mut pair.linked, "Linked (L)").on_hover_text("Tap L: on or off. Hold L: only the scan you move moves");
            ui.separator();
            ui.add_enabled_ui(pair.linked, |ui| {
                ui.checkbox(&mut pair.links.place, "Position and scroll").on_hover_text("Both crosshairs at the same anatomy, as scan 2 is placed");
                ui.checkbox(&mut pair.links.zoom, "Zoom and pan").on_hover_text("As many points to a millimetre in both, and the crosshair at the same place in the views (with the position linked)");
                ui.checkbox(&mut pair.links.angle, "Plane angle and slab").on_hover_text("Both cut by the same planes. In 2D one scan shows its own slices, and the other is resliced to them; off: each shows its own slices");
                ui.checkbox(&mut pair.links.window, "Window").on_hover_text("The same centre and width: for two scans of one kind");
            });
        })
        .response
        .on_hover_text("What follows from one scan's views to the other's. Tap L: on or off. Hold L: only the scan you move moves");
        if pair.links != was.1 {
            pair.stood = None;
        }
        let Some(mm) = pair.apart() else { return };
        let mut act = None;
        ui.menu_button(RichText::new(format!("{mm:.1} mm apart ▾")).color(amber), |ui| {
            if ui.button("Align again").on_hover_text("Back to the same anatomy, as scan 2 is placed").clicked() {
                act = Some(false);
            }
            if ui.button("Use as placement").on_hover_text("Move scan 2 so that there is no difference (one undo step of the placement)").clicked() {
                act = Some(true);
            }
        })
        .response
        .on_hover_text("How far apart the scans are kept since one was moved alone");
        match act {
            Some(true) => {
                let r = self.offset_as_placement();
                self.say_result(r);
            }
            Some(false) => self.align_again(),
            None => {}
        }
    }

    // ------------------------------------------------------------------ the toolbar

    /// The toolbar's Side by side button, once two scans are open.
    pub(crate) fn pair_button(&mut self, ui: &mut egui::Ui) {
        if !self.both_open() {
            return;
        }
        let on = self.side_by_side();
        if ui.selectable_label(on, "Side by side").on_hover_text("Each scan in views of its own, scan 1 at the left; or one over the other (B)").clicked() {
            let r = self.set_side_by_side(!on);
            self.say_result(r);
        }
    }

    /// Side by side, a row under the toolbar: which views are shown, and how the scans are linked.
    /// (In a row of its own, so that what it says does not move the views.)
    pub(crate) fn pair_row(&mut self, ui: &mut egui::Ui) {
        if self.side_by_side() {
            ui.horizontal(|ui| {
                self.layout_controls(ui);
                self.vessel_button(ui);
                self.picture_menu(ui);
                ui.separator();
                self.link_controls(ui);
            });
        }
    }

    fn layout_controls(&mut self, ui: &mut egui::Ui) {
        let pair = &self.scans.pair;
        let (mut layout, mut chosen) = (pair.layout, false);
        egui::ComboBox::from_id_salt("segmentation.pair_layout").selected_text(layout.label()).width(90.0).show_ui(ui, |ui| {
            for l in PairLayout::ALL {
                chosen |= ui.selectable_value(&mut layout, l, l.label()).on_hover_text(l.about()).clicked();
            }
        });
        let mut plane = pair.plane;
        if layout.one_plane() {
            for (k, name) in ["A", "S", "C"].into_iter().enumerate() {
                chosen |= ui.selectable_value(&mut plane, k, name).on_hover_text(PLANES[k].label()).clicked();
            }
        }
        if chosen {
            self.show_pair(layout, plane);
        }
    }

    /// Both scans' names at the head of the toolbar, side by side: the one in use is marked. As
    /// wide whatever they are called, so that the views stay where they are.
    pub(crate) fn pair_heading(&mut self, ui: &mut egui::Ui) {
        let (active, mut chosen) = (self.in_use(), false);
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
            let label = ui.add_sized(size, egui::Button::selectable(n == active, text).truncate());
            if label.on_hover_text(about + "\nClick to use it: the tools, the panels and the keys work on it (or click one of its views)").clicked() && n != active {
                chosen = true;
            }
        }
        if chosen {
            let r = self.activate_other();
            self.say_result(r);
        }
    }

    /// The scan, the segments and the point the pointer is on in the scan not in use.
    pub(crate) fn hover_beside(&self) -> Option<(&Arc<LoadedVolume>, Option<&crate::Segmentation>, (Plane, DVec3))> {
        let (n, plane, v) = self.scans.pair.hover.filter(|_| self.side_by_side())?;
        let o = self.scans.other.as_deref().filter(|_| n != self.in_use())?;
        Some((o.volume.as_ref()?, o.seg.as_ref(), (plane, v)))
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
                let plane = kept::PLANE_KEYS.iter().position(|p| *p == plane).unwrap_or(self.scans.pair.plane);
                if let Some(l) = PairLayout::of_key(layout) {
                    self.show_pair(l, plane);
                }
            }
            // seg.link:on|off, or seg.link:position|zoom|angle|window,on|off
            "seg.link" => {
                let (what, on) = arg.rsplit_once(',').unwrap_or(("", arg));
                let (on, pair) = (on != "off", &mut self.scans.pair);
                if !pair.set_link(what, on) {
                    pair.linked = on;
                }
            }
            "seg.align_again" => self.align_again(),
            "seg.offset_as_placement" => {
                let r = self.offset_as_placement();
                self.say_result(r);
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
        format!(" pair={}/{} linked={} apart={:.2} views=[{}]", pair.layout.key(), PLANES[pair.plane].label().to_lowercase(), pair.linking(), pair.offset.length(), rects.collect::<Vec<_>>().join(" "))
    }
}

/// Which scan's own slices both show, if one's.
#[derive(Clone, Copy, PartialEq)]
enum Own {
    Lead,
    Other,
    Neither,
}

/// Have `o` cut by the planes of `l`, which moved (`to`: `l`'s world → `o`'s; `was`: its planes
/// before, unless all is to be worked out anew). In 2D, and in MPR until its planes are turned,
/// they are the slices of one of the two, and the other is resliced to them.
fn link_planes<'a>(l: &mut Side<'a>, o: &mut Side<'a>, linked: bool, to: DMat4, was: Option<Option<[Frame; 3]>>) -> Own {
    if !linked {
        for s in [l, o] {
            if std::mem::take(&mut s.state.resliced) {
                s.state.frames = None;
            }
        }
        return Own::Neither;
    }
    (o.state.mpr, o.state.slab) = (l.state.mpr, l.state.slab);
    let own = match l.state.frames {
        None => Own::Lead,
        Some(_) if !l.state.mpr => if o.state.frames.is_none() { Own::Other } else { Own::Lead },
        Some(f) if o.state.frames.is_none() && was == Some(Some(f)) => Own::Other,
        Some(f) => {
            let f = f.map(|f| crate::scans::carried(f, &to));
            if !same_planes(&f, &grid_frames(o.vol), 1e-5) {
                o.state.frames = Some(f);
                (l.state.resliced, o.state.resliced) = (false, false);
                return Own::Neither;
            }
            Own::Other
        }
    };
    let (s, t, to) = if own == Own::Lead { (l, o, to) } else { (o, l, to.inverse()) };
    let frames = grid_frames(s.vol).map(|f| crate::scans::carried(f, &to));
    // (Voxel on voxel is not enough: turned by 90° or 180° they are, and `t`'s own slices would be
    // of another plane, or upside down.)
    let frames = (!(same_grid(s.vol, t.vol, to) && same_planes(&frames, &grid_frames(t.vol), 1e-3))).then_some(frames);
    (s.state.frames, s.state.resliced) = (None, false);
    (t.state.frames, t.state.resliced) = (frames, frames.is_some() && !t.state.mpr);
    own
}

/// Nearer than this (voxels) a crosshair is where the link put it: it did not move.
const STAYED: f64 = 1e-6;

/// Voxel `v` of `a`, in voxels of `b` (`to`: `a`'s world → `b`'s).
fn carry(a: &LoadedVolume, v: DVec3, b: &LoadedVolume, to: DMat4) -> DVec3 {
    b.geometry.matrix().inverse().transform_point3(to.transform_point3(a.geometry.world(v)))
}

/// Have `o`'s crosshair at the anatomy `l`'s is at, outside `o` where that is. The slices of a scan
/// show the middle of the voxel its crosshair is in: the other scan's goes through that same
/// point, so that both show the same plane. Where in that voxel it was put stays with the scan
/// showing its own slices; for the other, its crosshair as drawn and where it was put.
fn link_places(l: &mut Side, o: &mut Side, own: Own, to: DMat4) -> Option<(DVec3, DVec3)> {
    if own == Own::Other {
        let (at, shown) = (carry(l.vol, l.state.cursor, o.vol, to), o.state.cursor.round());
        for a in (0..3).filter(|&a| (at[a] - shown[a]).abs() > STAYED) {
            o.state.cursor[a] = at[a];
        }
        l.state.cursor = carry(o.vol, o.state.cursor.round(), l.vol, to.inverse());
        return Some((l.state.cursor, carry(o.vol, o.state.cursor, l.vol, to.inverse())));
    }
    o.state.cursor = carry(l.vol, l.state.shown(), o.vol, to);
    (own == Own::Lead).then(|| (o.state.cursor, carry(l.vol, l.state.cursor, o.vol, to)))
}

/// Whether planes `a` are planes `b`, the same way up.
fn same_planes(a: &[Frame; 3], b: &[Frame; 3], within: f64) -> bool {
    a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| a.distance(*b) < within)
}

/// Whether the voxels of `a` lie on those of `b` (`to`: `a`'s world → `b`'s), whichever way
/// they are turned.
fn same_grid(a: &LoadedVolume, b: &LoadedVolume, to: DMat4) -> bool {
    let m = b.geometry.matrix().inverse() * to * a.geometry.matrix();
    let axis = |v: DVec3| v.abs().max_element() > 1.0 - 1e-3 && (v.length() - 1.0).abs() < 1e-3;
    let on = |v: DVec3| {
        let p = m.transform_point3(v);
        p.distance(p.round()) < 0.01
    };
    (0..3).all(|k| axis(m.col(k).truncate())) && on(DVec3::ZERO) && on(DVec3::from_array(a.dims.map(|n| n as f64 - 1.0)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::look::Look;
    use crate::scans::tests::{scan, segment_vessels};
    use egui::{Event, Key, Modifiers, PointerButton};
    use glam::{DMat3, DMat4};

    /// The Volumes tab with an MRI-like scan and a finer one on turned axes, side by side or not,
    /// and what one frame of it drew.
    pub(crate) struct Rig {
        pub ws: SegmentationWorkspace,
        pub ctx: egui::Context,
        pub time: f64,
        pub size: egui::Vec2,
        pub texts: Vec<(String, Pos2)>,
        pub lines: Vec<(Color32, [Pos2; 2])>,
        /// The texts of the last frame of which a part is cut off at the side, and where.
        pub cut: Vec<(String, Rect)>,
    }

    fn cut(s: &egui::Shape, clip: Rect, out: &mut Vec<(String, Rect)>) {
        match s {
            egui::Shape::Text(t) => {
                let r = t.visual_bounding_rect();
                if r.is_positive() && r.intersects(clip) && (r.left() < clip.left() - 1.0 || r.right() > clip.right() + 1.0) {
                    out.push((t.galley.text().to_string(), r));
                }
            }
            egui::Shape::Vec(v) => v.iter().for_each(|s| cut(s, clip, out)),
            _ => {}
        }
    }

    fn texts(s: &egui::Shape, out: &mut Vec<(String, Pos2)>) {
        match s {
            egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect().center())),
            egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
            _ => {}
        }
    }

    impl Rig {
        pub(in crate::pair) fn new(look: Look) -> Self {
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
            let mut rig = Self { ws, ctx, time: 0.0, size: vec2(1440.0, 900.0), texts: Vec::new(), lines: Vec::new(), cut: Vec::new() };
            rig.idle(3);
            rig
        }

        /// With nothing open.
        pub(in crate::pair) fn blank() -> Self {
            let ctx = egui::Context::default();
            let ws = SegmentationWorkspace::new(&ctx, None);
            Self { ws, ctx, time: 0.0, size: vec2(1440.0, 900.0), texts: Vec::new(), lines: Vec::new(), cut: Vec::new() }
        }

        /// Side by side in `layout`, from the first frame.
        pub(in crate::pair) fn paired(layout: PairLayout) -> Self {
            let mut rig = Self::new(Look::Current);
            rig.ws.set_side_by_side(true).unwrap();
            rig.ws.scans.pair.show(layout, 0);
            rig.idle(3);
            rig
        }

        /// A frame as the workspace draws it.
        pub(in crate::pair) fn frame(&mut self, events: Vec<Event>) {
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
            self.cut.clear();
            out.shapes.iter().for_each(|s| cut(&s.shape, s.clip_rect, &mut self.cut));
            self.lines.clear();
            out.shapes.iter().for_each(|s| crate::bench::lines(&s.shape, &mut self.lines));
        }

        pub(in crate::pair) fn idle(&mut self, n: usize) {
            (0..n).for_each(|_| self.frame(vec![]));
        }

        pub(in crate::pair) fn button(&mut self, pos: Pos2, button: PointerButton, pressed: bool) {
            self.frame(vec![Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE }]);
        }

        pub(in crate::pair) fn point(&mut self, p: Pos2) {
            self.frame(vec![Event::PointerMoved(p)]);
        }

        pub(in crate::pair) fn click(&mut self, p: Pos2) {
            self.point(p);
            self.button(p, PointerButton::Primary, true);
            self.button(p, PointerButton::Primary, false);
            self.idle(4);
        }

        pub(in crate::pair) fn key(&mut self, key: Key) {
            let event = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
            self.frame(vec![event(true)]);
            self.frame(vec![event(false)]);
        }

        pub(in crate::pair) fn text(&self, text: &str) -> Pos2 {
            self.texts.iter().find(|t| t.0 == text).unwrap_or_else(|| panic!("no {text:?} in {:?}", self.texts)).1
        }

        /// The texts drawn in scan `n`'s slice views.
        pub(in crate::pair) fn over(&self, n: usize) -> Vec<&str> {
            let views = self.ws.scans.pair.rects[n];
            self.texts.iter().filter(|t| views.iter().any(|r| r.is_positive() && r.contains(t.1))).map(|t| t.0.as_str()).collect()
        }

        pub(in crate::pair) fn view(&self, n: usize, k: usize) -> Rect {
            self.ws.scans.pair.rects[n][k]
        }

        pub(in crate::pair) fn wheel(&mut self, p: Pos2, notches: f32) {
            self.point(p);
            self.frame(vec![Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: vec2(0.0, notches), phase: egui::TouchPhase::Move, modifiers: Modifiers::NONE, source: egui::MouseWheelSource::Wheel }]);
        }

        /// A drag in a few steps, `modifiers` held.
        pub(in crate::pair) fn drag(&mut self, from: Pos2, by: Vec2, button: PointerButton, modifiers: Modifiers) {
            self.point(from);
            self.idle(1);
            let press = |pos, pressed| Event::PointerButton { pos, button, pressed, modifiers };
            let held = |ws: &mut Self, e| ws.frame(if modifiers.is_none() { vec![e] } else { vec![Event::ModifiersChanged(modifiers), e] });
            held(self, press(from, true));
            for k in 1..=5 {
                held(self, Event::PointerMoved(from + by * (k as f32 / 5.0)));
            }
            held(self, press(from + by, false));
            self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        }

        pub(in crate::pair) fn state(&mut self, n: usize) -> &mut ViewState {
            let [a, b] = self.ws.sides().unwrap();
            if n == 0 { a.state } else { b.state }
        }

        /// How far scan 2's crosshair as it is drawn lies from scan 1's (mm).
        pub(in crate::pair) fn apart(&mut self) -> f64 {
            self.ws.apart_now().length()
        }

        pub(in crate::pair) fn stood(&mut self) -> [Stand; 2] {
            self.ws.sides().unwrap().map(|s| Stand::of(s.state, s.views))
        }

        /// Every plane shown is looked at alike in both scans.
        pub(in crate::pair) fn alike(&mut self, what: &str) {
            let rects = self.ws.scans.pair.rects;
            let sides = self.ws.sides().unwrap();
            let looks = [0, 1].map(|n| (0..3).filter(|&k| rects[n][k].is_positive()).map(move |k| (n, k)).collect::<Vec<_>>());
            let mut sides = sides.into_iter();
            let (a, b) = (sides.next().unwrap(), sides.next().unwrap());
            for (&(_, k), _) in looks[0].iter().zip(&looks[1]) {
                let x = a.views[k].sight(a.vol, a.state, rects[0][k]);
                let y = b.views[k].sight(b.vol, b.state, rects[1][k]);
                assert!((x.ppm / y.ppm - 1.0).abs() < 1e-3 && (x.cross - y.cross).length() < 0.05, "{what}, plane {k}: {x:?} {y:?}");
            }
        }
    }

    const L_UP: Event = Event::Key { key: Key::L, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE };
    const L_DOWN: Event = Event::Key { key: Key::L, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE };

    #[test]
    fn scrolling_either_scan_takes_both_to_the_same_plane() {
        for (layout, mpr) in [(PairLayout::Columns, false), (PairLayout::Rows, true), (PairLayout::Plane, false)] {
            let mut rig = Rig::paired(layout);
            // Off the middle of a voxel, as a click leaves it.
            rig.ws.set_mpr(mpr);
            rig.state(0).cursor = DVec3::new(20.3, 31.6, 17.4);
            rig.idle(2);
            assert!(rig.apart() < 1e-6, "{}", rig.apart());
            assert!(rig.state(0).frames.is_none() && rig.state(1).frames.is_some(), "scan 2 is cut by scan 1's slices");
            assert!(rig.state(1).resliced != mpr && rig.state(1).mpr == mpr && rig.state(0).mpr == mpr);
            assert_eq!(rig.over(1).contains(&"Axial · resliced"), !mpr);
            for n in [0, 1] {
                for k in (0..3).filter(|&k| rig.view(n, k).is_positive()).collect::<Vec<_>>() {
                    let axis = [2, 0, 1][k];
                    for notches in [1.0, 1.0, -1.0] {
                        let was = rig.state(0).shown();
                        let at = rig.view(n, k).center() + vec2(30.0, 20.0);
                        rig.wheel(at, notches);
                        rig.idle(1);
                        let by = rig.state(0).shown() - was;
                        assert!((by[axis].abs() - 1.0).abs() < 1e-9 && (by.length() - 1.0).abs() < 1e-9, "scan {} plane {k}: {by}", n + 1);
                        assert!(rig.apart() < 1e-6, "scan {} plane {k}: {} mm", n + 1, rig.apart());
                        rig.alike("scrolled");
                    }
                    // The arrow keys too.
                    let was = rig.state(0).shown();
                    rig.key(Key::ArrowUp);
                    rig.idle(1);
                    assert!((rig.state(0).shown() - was).length() == 1.0 && rig.apart() < 1e-6, "scan {} plane {k}", n + 1);
                    // A click there: both crosshairs, on the slice shown.
                    let was = rig.state(0).shown();
                    let at = rig.view(n, k).center() - vec2(23.0, 11.0);
                    if n == 0 {
                        rig.click(at);
                        assert!(rig.state(0).shown() != was && rig.state(0).shown()[axis] == was[axis] && rig.apart() < 1e-6);
                    }
                }
            }
            assert_eq!(rig.ws.in_use(), 0);
            let stood = rig.stood();
            rig.idle(100);
            assert!(rig.stood() == stood, "they stay where they are");
        }
    }

    #[test]
    fn zoom_pan_and_size_are_the_same_in_both() {
        let mut rig = Rig::paired(PairLayout::Columns);
        rig.alike("at first");
        for n in [1, 0] {
            let at = rig.view(n, 1).center() + vec2(25.0, -14.0);
            rig.drag(at, vec2(40.0, 33.0), PointerButton::Secondary, Modifiers::NONE);
            rig.alike("panned");
            let was = rig.stood()[1 - n].nav[1];
            rig.drag(at, vec2(0.0, -40.0), PointerButton::Middle, Modifiers::NONE);
            assert!(rig.stood()[1 - n].nav[1] != was, "the other followed");
            rig.alike("zoomed");
        }
        assert_eq!(rig.ws.in_use(), 0, "neither makes a scan the one in use");
        rig.size = vec2(1100.0, 700.0);
        rig.idle(3);
        rig.alike("resized");
        for layout in PairLayout::ALL {
            for plane in 0..3 {
                rig.ws.scans.pair.show(layout, plane);
                rig.idle(2);
                rig.alike("another layout");
            }
        }
        // Fit: all of both scans is in the views, and that is 100 % in both.
        rig.ws.scans.pair.show(PairLayout::Columns, 0);
        rig.idle(2);
        let at = rig.text("Fit");
        rig.click(at);
        let rects = rig.ws.scans.pair.rects;
        for k in 0..3 {
            for (n, s) in rig.ws.sides().unwrap().into_iter().enumerate() {
                let look = s.views[k].sight(s.vol, s.state, rects[n][k]);
                let o = s.views[k].outline(s.vol, s.state);
                let r = Rect::from_min_max(rects[n][k].center() + look.cross + o.min.to_vec2() * look.ppm, rects[n][k].center() + look.cross + o.max.to_vec2() * look.ppm);
                assert!(rects[n][k].expand(0.1).contains_rect(r), "scan {} plane {k}: {r:?} in {:?}", n + 1, rects[n][k]);
            }
            for n in [0, 1] {
                assert!((rig.ws.on_side(n, |ws| ws.pair_zoom(k)) - 1.0).abs() < 1e-3);
            }
        }
        rig.alike("fitted");
        // The zoom chosen under a view: of both.
        rig.ws.on_side(1, |ws| ws.set_pair_zoom(2, 2.0));
        rig.idle(2);
        rig.alike("200 %");
        for n in [0, 1] {
            assert!((rig.ws.on_side(n, |ws| ws.pair_zoom(2)) - 2.0).abs() < 1e-3);
        }
    }

    #[test]
    fn mpr_and_2d_are_both_scans() {
        let mut rig = Rig::paired(PairLayout::Columns);
        rig.state(0).cursor = DVec3::new(25.0, 30.0, 18.0);
        rig.idle(2);
        // ⌥ + drag turns the other planes: in both, and that is MPR.
        for n in [0, 1] {
            let at = rig.view(n, 0).center() + vec2(40.0, 5.0);
            rig.ws.on_side(n, |ws| {
                let vol = ws.volume.clone().unwrap();
                let s = ws.state.as_mut().unwrap();
                s.frames = Some(polymix_imaging::mpr::turned(s.frames.unwrap_or_else(|| grid_frames(&vol)), 0, 0.3));
                s.resliced = false;
            });
            rig.point(at);
            rig.idle(1);
            assert!(rig.state(0).mpr && rig.state(1).mpr && rig.state(0).frames.is_some() && rig.state(1).frames.is_some(), "scan {}", n + 1);
            assert!(rig.apart() < 1e-6);
            rig.alike("turned");
            let (to, frames) = (rig.ws.scans.pose, [rig.state(0).frames.unwrap(), rig.state(1).frames.unwrap()]);
            for (a, b) in frames[0].iter().flatten().zip(frames[1].iter().flatten()) {
                assert!(to.transform_vector3(*b).distance(*a) < 1e-9, "the same planes");
            }
            // Back to 2D from the scan in use: its own slices.
            rig.key(Key::M);
            rig.idle(1);
            let (a, b) = (rig.state(0).clone(), rig.state(1).clone());
            assert!(a.frames.is_none() && !a.mpr && !a.resliced && b.resliced && !b.mpr && b.frames.is_some());
            rig.alike("in 2D again");
        }
        // 2D asked for under scan 2's view: then it is scan 2's slices.
        rig.ws.on_side(1, |ws| ws.set_mpr(false));
        rig.idle(1);
        assert!(rig.state(1).frames.is_none() && rig.state(0).resliced && rig.apart() < 1e-6);
        for n in [0, 1] {
            let was = rig.state(1).shown();
            let at = rig.view(n, 0).center();
            rig.wheel(at, 1.0);
            rig.idle(1);
            assert!(((rig.state(1).shown() - was).length() - 1.0).abs() < 1e-9 && rig.apart() < 1e-6, "scan {}", n + 1);
        }
        // Ended: each scan in 2D on its own slices, although nothing was asked of it.
        rig.key(Key::B);
        rig.idle(2);
        for n in [0, 1] {
            let s = rig.state(n);
            assert!(s.frames.is_none() && !s.resliced && !s.mpr, "scan {}", n + 1);
        }
        rig.ws.switch_scan().unwrap();
        rig.idle(2);
        assert!(!rig.ws.in_mpr(), "nor by going to the other");
    }

    #[test]
    fn scans_on_one_grid_are_not_resliced() {
        let mut rig = Rig::new(Look::Current);
        let grid = rig.ws.volume.clone().unwrap();
        let again = LoadedVolume::from_values("later", grid.dims, grid.values.clone(), grid.geometry.clone());
        rig.ws.finish_second(Ok(again), crate::images::tests::source("later"));
        rig.ws.scans.set_pose(DMat4::IDENTITY);
        rig.key(Key::B);
        rig.idle(2);
        assert!(rig.state(0).frames.is_none() && rig.state(1).frames.is_none() && rig.state(0).cursor.round() == rig.state(1).cursor.round());
        let at = rig.view(1, 0).center();
        rig.wheel(at, 1.0);
        rig.idle(1);
        assert!(rig.apart() < 1e-6 && rig.state(1).frames.is_none());
        // Moved by half a slice, one is.
        rig.ws.scans.set_pose(DMat4::from_translation(DVec3::Z * 0.4));
        rig.idle(1);
        assert!(rig.state(0).frames.is_none() && rig.state(1).resliced && rig.apart() < 1e-6);
    }

    #[test]
    fn holding_l_moves_one_scan_alone_and_a_tap_unlinks() {
        let mut rig = Rig::paired(PairLayout::Plane);
        let (first, second) = (rig.view(0, 0).center(), rig.view(1, 0).center());
        let pose = rig.ws.scans.pose;
        let was = rig.stood();
        rig.point(second);
        rig.frame(vec![L_DOWN]);
        // Held, the system repeats it; the wheel turns meanwhile.
        for _ in 0..3 {
            rig.frame(vec![Event::Key { key: Key::L, physical_key: None, pressed: true, repeat: true, modifiers: Modifiers::NONE }]);
            rig.wheel(second, 2.0);
        }
        assert!(rig.stood()[0] == was[0] && rig.stood()[1] != was[1], "scan 2 alone");
        let apart = rig.apart();
        assert!((apart - 6.0 * 0.5).abs() < 1e-6, "{apart}");
        rig.frame(vec![L_UP]);
        rig.idle(2);
        assert!(rig.ws.scans.pair.linked, "held, not tapped");
        assert!((rig.ws.scans.pair.apart().unwrap() - apart).abs() < 1e-6);
        assert!(rig.stood()[0] == was[0], "nothing moved by letting go");
        rig.text("3.0 mm apart ▾");
        // Linked again, and as far apart.
        for p in [first, second] {
            rig.wheel(p, 1.0);
            rig.idle(1);
            assert!((rig.apart() - apart).abs() < 1e-6, "{}", rig.apart());
        }
        // Used as the placement: the same views, no difference, and one undo step.
        let before = rig.stood();
        rig.ws.offset_as_placement().unwrap();
        rig.idle(2);
        assert!(rig.stood() == before && rig.apart() < 1e-6 && rig.ws.scans.pair.apart().is_none());
        assert!(rig.ws.scans.undo_pose() && rig.ws.scans.pose == pose);
        rig.idle(2);
        assert!(rig.apart() < 1e-6 && rig.stood() != before, "undone, they are aligned by the placement before");
        // A tap: on their own, and a difference only once one moved.
        rig.key(Key::L);
        assert!(!rig.ws.scans.pair.linked);
        rig.key(Key::L);
        rig.idle(1);
        assert!(rig.ws.scans.pair.linked && rig.ws.scans.pair.apart().is_none());
        rig.key(Key::L);
        rig.wheel(first, 3.0);
        assert!(rig.apart() > 1.0);
        rig.key(Key::L);
        rig.idle(1);
        assert!(rig.ws.scans.pair.apart().is_some());
        rig.ws.align_again();
        rig.idle(2);
        assert!(rig.apart() < 1e-6 && rig.ws.scans.pair.apart().is_none());
        // A new placement does so by itself, and says so.
        rig.key(Key::L);
        rig.wheel(first, 3.0);
        rig.key(Key::L);
        rig.idle(1);
        rig.ws.scans.set_pose(DMat4::from_translation(DVec3::X) * pose);
        rig.idle(2);
        assert!(rig.apart() < 1e-6 && rig.ws.scans.pair.apart().is_none() && rig.ws.message.as_ref().unwrap().0.contains("aligned"));
        // Let go in another window: no tap.
        rig.frame(vec![L_DOWN]);
        assert!(rig.ws.scans.pair.held.is_some());
        rig.time += 0.1;
        let input = egui::RawInput { time: Some(rig.time), focused: false, screen_rect: Some(Rect::from_min_size(Pos2::ZERO, rig.size)), ..Default::default() };
        let _ = rig.ctx.clone().run_ui(input, |ui| {
            rig.ws.pair_keys(ui.ctx());
        });
        assert!(rig.ws.scans.pair.held.is_none() && rig.ws.scans.pair.linked);
    }

    #[test]
    fn each_link_can_be_off_alone() {
        let at = |rig: &Rig, n| rig.view(n, 0).center();
        // Position: scrolling moves one, zooming both.
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.pair_step("seg.link", "position,off");
        rig.idle(1);
        let was = rig.stood();
        let p = at(&rig, 0);
        rig.wheel(p, 1.0);
        rig.idle(1);
        assert!(rig.stood()[1].cursor == was[1].cursor && rig.stood()[0].cursor != was[0].cursor);
        rig.drag(p, vec2(0.0, -30.0), PointerButton::Middle, Modifiers::NONE);
        assert!(rig.stood()[1].nav != was[1].nav);
        // Zoom: the place still follows.
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.pair_step("seg.link", "zoom,off");
        rig.idle(1);
        let was = rig.stood();
        rig.drag(p, vec2(0.0, -30.0), PointerButton::Middle, Modifiers::NONE);
        rig.wheel(p, 1.0);
        rig.idle(1);
        assert!(rig.stood()[1].nav[0].0 == was[1].nav[0].0 && rig.stood()[1].cursor != was[1].cursor && rig.stood()[0].nav != was[0].nav);
        // Angle: each on its own slices, and MPR its own.
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.pair_step("seg.link", "angle,off");
        rig.idle(1);
        assert!(rig.state(0).frames.is_none() && rig.state(1).frames.is_none() && !rig.state(1).resliced);
        rig.key(Key::M);
        rig.idle(1);
        assert!(rig.state(0).mpr && !rig.state(1).mpr);
        // The window: only when asked.
        rig.state(0).window = (77.0, 33.0);
        rig.idle(1);
        assert_ne!(rig.state(1).window, (77.0, 33.0));
        rig.ws.pair_step("seg.link", "window,on");
        rig.idle(1);
        assert_eq!(rig.state(1).window, (77.0, 33.0));
        // A placement that mirrors scan 2 has no planes to link.
        let mut rig = Rig::paired(PairLayout::Plane);
        let pose = rig.ws.scans.pose * DMat4::from_scale(DVec3::new(-1.0, 1.0, 1.0));
        rig.ws.scans.set_pose(pose);
        rig.idle(1);
        assert!(!rig.ws.scans.pair.links.angle && rig.state(1).frames.is_none() && rig.ws.message.as_ref().unwrap().0.contains("mirrors"));
    }

    #[test]
    fn a_scan_turned_upside_down_on_the_same_voxels_is_resliced() {
        for angle in [180.0f64, 90.0] {
            for mpr in [false, true] {
                let mut rig = Rig::new(Look::Current);
                // The same cube of voxels twice, the second read with a wrong orientation.
                let cube = |name: &str| scan(name, [40; 3], 0.8, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO, DMat4::IDENTITY);
                rig.ws.finish_loading(Ok(cube("one")), false);
                rig.ws.source = Some(crate::images::tests::source("one"));
                rig.ws.finish_second(Ok(cube("other")), crate::images::tests::source("other"));
                let turn = DMat4::from_axis_angle(DVec3::Z, angle.to_radians()) * DMat4::from_axis_angle(DVec3::X, if angle == 90.0 { angle.to_radians() } else { 0.0 });
                rig.ws.scans.set_pose(turn);
                rig.key(Key::B);
                rig.ws.set_mpr(mpr);
                rig.idle(2);
                let own = grid_frames(rig.ws.volume.as_ref().unwrap());
                let f = rig.state(1).frames.expect("not its own slices");
                assert!(rig.state(0).frames.is_none() && rig.state(1).resliced != mpr && rig.apart() < 1e-6);
                for (a, b) in own.iter().flatten().zip(f.iter().flatten()) {
                    assert!(turn.transform_vector3(*b).distance(*a) < 1e-9, "{angle}° {mpr}: the same planes, the same way up");
                }
                // Put right, it shows its own again.
                rig.ws.scans.set_pose(DMat4::IDENTITY);
                rig.idle(2);
                assert!(rig.state(0).frames.is_none() && rig.state(1).frames.is_none() && !rig.state(1).resliced);
            }
        }
    }

    #[test]
    fn a_point_is_matched_where_it_was_clicked() {
        // Scan 2 is the finer one, and shown on the slices of scan 1.
        for k in 0..3 {
            let mut rig = Rig::paired(PairLayout::Columns);
            let p = beside_middle(&rig, 1, k);
            rig.click(p);
            assert!(rig.ws.in_use() == 1 && rig.state(1).frames.is_some());
            let exact = |rig: &mut Rig, what: &str| {
                let map = rig.ws.scans.pair.widgets[1][k].unwrap().1;
                let clicked = rig.state(1).cursor;
                // (Under the pointer when clicked, but for how the view moved with its crosshair.)
                let v = rig.ws.volume.clone().unwrap();
                let point = *rig.ws.scans.points[1].last().unwrap();
                let (at, off) = map.project(v.geometry.matrix().inverse().transform_point3(point));
                let by = point.distance(v.geometry.world(clicked));
                assert!(at.distance(p) < 0.1 && off.abs() < 1e-3, "{what}, plane {k}: {at} for {p}, {off} off; {by} mm from the crosshair");
                by
            };
            rig.ws.add_match_point().unwrap();
            assert!(exact(&mut rig, "added") > 0.05, "the crosshair is drawn in the middle of scan 1's voxel");
            // Not lost by what moves neither: another layout and back, or unlinking them.
            rig.ws.scans.pair.show(PairLayout::Rows, 0);
            rig.idle(2);
            rig.ws.scans.pair.show(PairLayout::Columns, 0);
            rig.idle(2);
            rig.ws.scans.points[1][0] = DVec3::ZERO;
            rig.ws.move_match_point(0).unwrap();
            exact(&mut rig, "after another layout");
            rig.key(Key::L);
            rig.ws.add_match_point().unwrap();
            exact(&mut rig, "not linked");
            // Moved since, it is the crosshair as it is.
            rig.state(1).cursor += DVec3::new(0.3, 0.1, 0.2);
            rig.ws.add_match_point().unwrap();
            let (at, v) = (rig.state(1).cursor, rig.ws.volume.clone().unwrap());
            assert_eq!(*rig.ws.scans.points[1].last().unwrap(), v.geometry.world(at));
        }
    }

    #[test]
    fn how_far_apart_is_true_while_they_are_not_linked() {
        let mut rig = Rig::paired(PairLayout::Plane);
        let (first, second) = (rig.view(0, 0).center(), rig.view(1, 0).center());
        let said = |rig: &Rig| rig.texts.iter().find_map(|t| t.0.strip_suffix(" mm apart ▾").map(|n| n.parse::<f64>().unwrap()));
        rig.key(Key::L);
        rig.idle(1);
        assert!(!rig.ws.scans.pair.linked && said(&rig).is_none());
        for (p, n) in [(second, 6.0), (second, 14.0), (first, 2.0)] {
            rig.wheel(p, n);
            rig.idle(1);
            let apart = rig.apart();
            assert!(apart > 1.0 && (said(&rig).expect("it is said") - apart).abs() < 0.051, "{:?} for {apart}", said(&rig));
        }
        // Used as the placement as it is now; undone, they are apart again, and that is said.
        let (was, apart) = (rig.stood(), rig.apart());
        rig.ws.offset_as_placement().unwrap();
        rig.idle(2);
        assert!(rig.stood() == was && rig.apart() < 1e-6 && said(&rig).is_none() && !rig.ws.scans.pair.linked);
        assert!(rig.ws.scans.undo_pose());
        rig.idle(2);
        assert!((rig.apart() - apart).abs() < 1e-6 && (said(&rig).unwrap() - apart).abs() < 0.051);
        // Aligned again: at once, the scan in use staying, and still not linked.
        rig.ws.align_again();
        rig.idle(2);
        assert!(rig.stood()[0] == was[0] && rig.apart() < 1e-6 && said(&rig).is_none() && !rig.ws.scans.pair.linked);
        // Switched off and on not linked: each where it was left.
        rig.wheel(second, 4.0);
        rig.idle(1);
        rig.key(Key::B);
        rig.key(Key::B);
        rig.idle(2);
        let apart = rig.apart();
        assert!(apart > 1.0 && (said(&rig).expect("it is said") - apart).abs() < 0.051);
        // The same with the position alone not linked.
        rig.key(Key::L);
        rig.ws.align_again();
        rig.ws.pair_step("seg.link", "position,off");
        rig.idle(2);
        assert!(rig.ws.scans.pair.linked && said(&rig).is_none());
        rig.wheel(second, 5.0);
        rig.idle(1);
        assert!((said(&rig).expect("it is said") - rig.apart()).abs() < 0.051 && rig.apart() > 1.0);
        rig.ws.align_again();
        rig.idle(2);
        assert!(rig.apart() < 1e-6 && said(&rig).is_none());
    }

    #[test]
    fn a_landmark_of_the_other_scan_is_taken_hold_of_at_once() {
        for mpr in [false, true] {
            // Its landmark in the axial view of scan 2, away from the crosshair; scan 1 in use.
            let landmark = |right_click_too: bool| {
                let mut rig = Rig::paired(PairLayout::Plane);
                rig.ws.set_mpr(mpr);
                rig.idle(2);
                let p = beside_middle(&rig, 1, 0);
                let v = rig.ws.scans.other.as_ref().unwrap().volume.clone().unwrap();
                let at = v.geometry.world(rig.ws.scans.pair.widgets[1][0].unwrap().1.voxel_at(p));
                rig.ws.scans.points[1] = vec![at];
                if right_click_too {
                    rig.ws.scans.points[0] = vec![DVec3::ZERO];
                }
                rig.idle(2);
                (rig, p, at)
            };
            // Dragged: it moves, and the slices stay.
            let (mut rig, p, at) = landmark(false);
            let (was, map) = (rig.stood(), rig.ws.scans.pair.widgets[1][0].unwrap().1);
            rig.drag(p, vec2(30.0, -20.0), PointerButton::Primary, Modifiers::NONE);
            assert_eq!(rig.ws.in_use(), 1);
            let v = rig.ws.volume.clone().unwrap();
            let to = map.project(v.geometry.matrix().inverse().transform_point3(rig.ws.scans.points[1][0]));
            assert!(rig.stood() == was && to.0.distance(p + vec2(30.0, -20.0)) < 0.5 && to.1.abs() < 1e-3, "{to:?} for {p}, from {at}");
            // Clicked: selected, and the crosshair stays. Backspace deletes it then.
            let (mut rig, p, _) = landmark(false);
            let was = rig.stood();
            rig.click(p);
            assert!(rig.ws.in_use() == 1 && rig.stood() == was);
            rig.key(Key::Backspace);
            assert!(rig.ws.scans.points[1].is_empty());
            // Right-clicked: the pair is deleted, and the scan in use stays.
            let (mut rig, p, _) = landmark(true);
            rig.point(p);
            rig.button(p, PointerButton::Secondary, true);
            rig.button(p, PointerButton::Secondary, false);
            assert!(rig.ws.in_use() == 0 && rig.ws.scans.points.iter().all(Vec::is_empty), "{:?}", rig.ws.scans.points);
        }
        // Seeds of the scan beside are not shown, and stay when something there is right-clicked.
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.effect = crate::effects::Effect::ALL.into_iter().find(|e| e.takes_points());
        rig.idle(1);
        let p = beside_middle(&rig, 1, 0);
        let seed = rig.ws.scans.pair.widgets[1][0].unwrap().1.voxel_at(p);
        rig.ws.scans.other.as_mut().unwrap().markers = vec![seed];
        rig.point(p);
        rig.button(p, PointerButton::Secondary, true);
        rig.button(p, PointerButton::Secondary, false);
        assert_eq!(rig.ws.scans.other.as_ref().unwrap().markers, [seed]);
    }

    #[test]
    fn the_3d_view_is_the_scan_in_use_s_from_the_press_on() {
        let mut rig = Rig::paired(PairLayout::PlaneAnd3d);
        rig.ws.scans.points = [vec![DVec3::new(4.0, -6.0, 3.0)], vec![DVec3::new(-5.0, 2.0, -4.0), DVec3::new(6.0, 5.0, 2.0)]];
        rig.idle(2);
        for n in [1, 0] {
            let p = beside_middle(&rig, n, 0);
            rig.point(p);
            rig.button(p, PointerButton::Primary, true);
            // (The landmarks' numbers lie where the volume it is drawn with puts them.)
            // (Not the smoothing beside its slider, at the top.)
            let numbers = |rig: &Rig| rig.texts.iter().filter(|t| ["1", "2"].contains(&t.0.as_str()) && rig.ws.rects[1].contains(t.1) && t.1.y > rig.ws.rects[1].top() + 60.0).cloned().collect::<Vec<_>>();
            let at_once = numbers(&rig);
            assert!(rig.ws.in_use() == n && at_once.len() == 3, "{at_once:?}");
            rig.idle(1);
            assert_eq!(numbers(&rig), at_once, "scan {}", n + 1);
            rig.button(p, PointerButton::Primary, false);
        }
    }

    #[test]
    fn an_overlay_chosen_side_by_side_leaves_the_blend_on() {
        for on in [[true, false], [false, true], [true, true]] {
            let mut rig = Rig::new(Look::Current);
            rig.ws.scans.look.fade = 0.3;
            rig.key(Key::B);
            rig.idle(1);
            for n in (0..2).filter(|&n| on[n]) {
                let ctx = rig.ctx.clone();
                rig.ws.on_side(n, |ws| {
                    let len = ws.volume.as_ref().unwrap().values.len();
                    let fusion = polymix_imaging::Fusion::new("vesselness", vec![0.0; len], polymix_imaging::ColourMap::Hot);
                    let job = polymix_workspace::jobs::Job::spawn("test", ctx, move |_| Ok(fusion));
                    ws.fusion_job = Some(crate::OverlayLoad { job, cancel: Default::default() });
                });
            }
            for _ in 0..2000 {
                rig.ws.poll_overlays();
                if !rig.ws.overlay_loading() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            rig.idle(1);
            assert!([0, 1].map(|n| rig.state(n).fusion.is_some()) == on && rig.ws.scans.show, "{on:?}");
            rig.key(Key::B);
            rig.idle(2);
            // One over the other, the overlay stands in for the other scan until it is closed.
            assert!(!rig.ws.side_by_side() && rig.ws.scans.show, "{on:?}");
            if on[0] {
                assert_eq!(rig.state(0).fusion.as_ref().unwrap().name, "vesselness");
                rig.ws.close_overlay();
                rig.idle(1);
            }
            let f = rig.state(0).fusion.clone().expect("the other scan");
            assert!(rig.ws.scans.is_ours(&f) && (f.opacity - 0.3).abs() < 1e-6, "{on:?}");
        }
    }

    #[test]
    fn what_an_agent_moves_is_moved_in_both_as_it_answers() {
        let mut rig = Rig::paired(PairLayout::Columns);
        let ctx = rig.ctx.clone();
        let at = rig.state(1).cursor;
        crate::scans::tests::act(&mut rig.ws, &ctx, "go_to", serde_json::json!({"at": [12, 33, 21], "in_voxels": true})).unwrap();
        assert!(rig.state(1).cursor != at && rig.apart() < 1e-6, "before the next frame");
        crate::scans::tests::act(&mut rig.ws, &ctx, "display", serde_json::json!({"mpr": true})).unwrap();
        assert!(rig.state(0).mpr && rig.state(1).mpr);
    }

    #[test]
    fn the_arrow_keys_work_over_a_view_the_scan_does_not_reach() {
        for key in [Key::ArrowUp, Key::ArrowDown] {
            let mut rig = Rig::paired(PairLayout::Plane);
            // Above scan 2, which is placed below scan 1's upper slices.
            let pose = DMat4::from_translation(DVec3::Z * -30.0) * rig.ws.scans.pose;
            rig.ws.scans.set_pose(pose);
            rig.state(0).cursor = DVec3::new(28.0, 26.0, 38.0);
            rig.idle(2);
            assert!(rig.over(1).iter().any(|t| t.starts_with("Scan 2 ends ")), "{:?}", rig.over(1));
            let p = rig.view(1, 0).center();
            rig.point(p);
            rig.idle(1);
            let was = rig.state(0).shown();
            rig.key(key);
            rig.idle(1);
            let now = rig.state(0).shown();
            assert!(now.z < was.z && now.x == was.x && now.y == was.y, "{was} to {now}");
            assert!(!rig.over(1).iter().any(|t| t.starts_with("Scan 2 ends ")), "back in it at once, as with the wheel");
        }
    }

    #[test]
    fn fit_is_each_scan_s_own_while_their_places_are_not_linked() {
        let mut rig = Rig::paired(PairLayout::Columns);
        rig.ws.pair_step("seg.link", "position,off");
        rig.idle(1);
        rig.state(0).cursor = DVec3::new(6.0, 5.0, 30.0);
        rig.state(1).cursor = DVec3::new(60.0, 66.0, 20.0);
        rig.idle(2);
        let q = rig.view(1, 0).center();
        rig.drag(q, vec2(120.0, 60.0), PointerButton::Secondary, Modifiers::NONE);
        let at = rig.text("Fit");
        rig.click(at);
        let rects = rig.ws.scans.pair.rects;
        for k in 0..3 {
            let mut full = false;
            let mut ppm = Vec::new();
            for (n, s) in rig.ws.sides().unwrap().into_iter().enumerate() {
                let r = rects[n][k];
                let (look, o) = (s.views[k].sight(s.vol, s.state, r), s.views[k].outline(s.vol, s.state));
                let middle = look.cross + o.center().to_vec2() * look.ppm;
                assert!(middle.length() < 0.1, "scan {} plane {k}: {middle} off the middle", n + 1);
                let size = o.size() * look.ppm;
                assert!(size.x < r.width() + 0.1 && size.y < r.height() + 0.1);
                full |= (size.x - r.width()).abs() < 0.1 || (size.y - r.height()).abs() < 0.1;
                ppm.push(look.ppm);
            }
            assert!(full && (ppm[0] / ppm[1] - 1.0).abs() < 1e-3, "plane {k}: as large as both go: {ppm:?}");
        }
    }

    #[test]
    fn a_crosshair_outside_a_scan_stays_and_its_view_is_black() {
        for mpr in [false, true] {
            let mut rig = Rig::paired(PairLayout::Columns);
            rig.ws.set_mpr(mpr);
            // In scan 1, to the side of scan 2, whose axial plane still cuts it.
            rig.state(0).cursor = DVec3::new(2.0, 26.0, 20.0);
            rig.idle(2);
            let other = rig.state(1).cursor;
            assert!(other.x < -1.0 || other.y < -1.0 || other.x > 72.0 || other.y > 72.0, "{other}");
            assert!(rig.over(1).iter().any(|t| t.starts_with("Scan 2 ends ")), "{:?}", rig.over(1));
            let (axial, was) = (rig.view(1, 0).center(), rig.state(0).cursor);
            for _ in 0..3 {
                rig.wheel(axial, 1.0);
                rig.idle(1);
            }
            let now = rig.state(0).cursor;
            assert!((now.x - was.x).abs() < 1e-9 && (now.y - was.y).abs() < 1e-9 && (now.z - was.z).abs() == 3.0, "{was} to {now}");
            // It cannot be a point matched there.
            assert!(rig.ws.on_side(1, |ws| ws.add_match_point()).is_err());
            // Scrolled on over scan 1, past the end of scan 2: black there, and back.
            let over = rig.view(0, 1).center();
            assert!(rig.over(1).iter().any(|t| t.starts_with("Scan 2 ends ")));
            for _ in 0..25 {
                rig.wheel(over, 1.0);
            }
            rig.idle(1);
            assert!(!rig.over(1).iter().any(|t| t.starts_with("Scan 2 ends ")), "{:?}", rig.over(1));
            assert!(rig.apart() < 1e-6);
            // Ended with it outside: back in its scan.
            rig.state(0).cursor = DVec3::new(2.0, 26.0, 20.0);
            rig.idle(1);
            rig.key(Key::B);
            rig.idle(1);
            let c = rig.state(1).cursor;
            assert!((0..3).all(|a| (0.0..=71.0).contains(&c[a])), "{c}");
        }
    }

    #[test]
    fn a_placement_with_scale_keeps_each_scan_s_own_millimetres() {
        let mut rig = Rig::paired(PairLayout::Columns);
        let pose = rig.ws.scans.pose * DMat4::from_scale(DVec3::splat(1.2));
        rig.ws.scans.set_pose(pose);
        rig.idle(2);
        rig.alike("scaled");
        let at = rig.view(1, 0).center();
        rig.wheel(at, 1.0);
        rig.idle(1);
        assert!(rig.apart() < 1e-6);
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
            // (A name is drawn six times: itself on its dark outline.)
            let shown = if layout.one_plane() { 6 } else { 18 };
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
                frame_time_ms: None, frame_of_reference: None,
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

    /// How everything over and in the views looks: each view's place on the screen, sight, plane
    /// and window.
    fn seen(rig: &mut Rig) -> Vec<(Rect, Option<Sight>, DVec3, Option<[Frame; 3]>, bool, (f64, f64))> {
        let rects = rig.ws.scans.pair.rects;
        let sides = rig.ws.sides().unwrap();
        let mut out = Vec::new();
        for (n, s) in sides.into_iter().enumerate() {
            for k in 0..3 {
                let r = rects[n][k];
                let sight = r.is_positive().then(|| s.views[k].sight(s.vol, s.state, r));
                out.push((r, sight, s.state.cursor, s.state.frames, s.state.mpr, s.state.window));
            }
        }
        out
    }

    fn labels(rig: &Rig) -> [Vec<u8>; 2] {
        let (a, b) = rig.ws.seg_pair();
        [a.unwrap().labels.clone(), b.unwrap().labels.clone()]
    }

    /// A point of plane `k` of scan `n`'s view over the vessels, away from the crosshair.
    pub(in crate::pair) fn beside_middle(rig: &Rig, n: usize, k: usize) -> Pos2 {
        rig.view(n, k).center() + vec2(37.0, 24.0)
    }

    #[test]
    fn a_press_on_the_other_scan_makes_it_the_one_in_use_and_moves_nothing() {
        for look in [Look::Current, Look::Sections, Look::Stages, Look::Workbench] {
            for layout in PairLayout::ALL {
                let mut rig = Rig::new(look);
                rig.ws.set_side_by_side(true).unwrap();
                rig.ws.scans.pair.show(layout, 0);
                // Names of other lengths, and an overlay on one scan only.
                rig.ws.scans.other.as_mut().unwrap().source.as_mut().unwrap().label = "A cone-beam scan with a long name of its own, twice as long as that".into();
                let n = rig.ws.volume.as_ref().unwrap().values.len();
                rig.ws.state.as_mut().unwrap().fusion = Some(polymix_imaging::Fusion::new("vesselness", vec![0.0; n], polymix_imaging::ColourMap::Hot));
                rig.ws.state.as_mut().unwrap().window = (200.0, 90.0);
                rig.idle(4);
                let was = seen(&mut rig);
                for n in [1, 0] {
                    let p = beside_middle(&rig, n, 0);
                    rig.point(p);
                    rig.button(p, PointerButton::Primary, true);
                    assert_eq!(rig.ws.in_use(), n, "{look:?} {layout:?}: at the press");
                    rig.idle(3);
                    let now = seen(&mut rig);
                    for (a, b) in was.iter().zip(&now) {
                        let same = match (a.1, b.1) {
                            (Some(x), Some(y)) => (x.ppm / y.ppm - 1.0).abs() < 1e-4 && (x.cross - y.cross).length() < 0.01,
                            (x, y) => x == y,
                        };
                        assert!(same && a.0 == b.0 && a.2 == b.2 && a.3 == b.3 && a.4 == b.4 && a.5 == b.5, "{look:?} {layout:?} to scan {}: {a:?}\n{b:?}", n + 1);
                    }
                    // Dragged out of the way before it is let go: no click.
                    rig.point(p + vec2(40.0, 0.0));
                    rig.button(p + vec2(40.0, 0.0), PointerButton::Primary, false);
                }
                assert_eq!(rig.ws.scans.look.fade, 0.5);
                assert!(rig.ws.message.as_ref().is_none_or(|m| !m.1), "{:?}", rig.ws.message);
            }
        }
    }

    #[test]
    fn a_click_or_a_drag_there_works_at_once() {
        // A click moves the crosshair, in both.
        let mut rig = Rig::paired(PairLayout::Plane);
        let p = beside_middle(&rig, 1, 0);
        let was = rig.state(1).cursor;
        rig.click(p);
        assert_eq!(rig.ws.in_use(), 1);
        assert!(rig.state(1).cursor.distance(was) > 3.0 && rig.apart() < 1e-6);
        // Without another click the crosshair is under the pointer, to half a voxel of scan 1's.
        let rect = rig.view(1, 0);
        let [_, b] = rig.ws.sides().unwrap();
        let look = b.views[0].sight(b.vol, b.state, rect);
        assert!((rect.center() + look.cross - p).length() <= 0.8 * look.ppm, "{:?}", rect.center() + look.cross - p);
        // A drag scrolls, both, by scan 1's slices (still those shown).
        let was = rig.state(0).shown();
        let q = beside_middle(&rig, 0, 0);
        rig.drag(q, vec2(0.0, -60.0), PointerButton::Primary, Modifiers::NONE);
        assert_eq!(rig.ws.in_use(), 0);
        assert!(rig.state(0).shown().distance(was) >= 1.0 && rig.apart() < 1e-6);
        // ⌥ + a drag turns the planes of both, from the other scan too.
        for n in [1, 0] {
            let q = beside_middle(&rig, n, 0);
            let was = rig.state(0).frames;
            rig.drag(q, vec2(60.0, 0.0), PointerButton::Primary, Modifiers::ALT);
            assert_eq!(rig.ws.in_use(), n);
            assert!(rig.state(0).mpr && rig.state(1).mpr && rig.state(0).frames != was && rig.apart() < 1e-6, "scan {}", n + 1);
            rig.alike("turned");
        }
    }

    #[test]
    fn a_tool_that_edits_starts_with_the_second_press() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.effect = Some(crate::effects::Effect::Paint);
        rig.idle(2);
        let before = labels(&rig);
        let (p, q) = (beside_middle(&rig, 1, 0), beside_middle(&rig, 0, 0));
        rig.drag(p, vec2(30.0, 10.0), PointerButton::Primary, Modifiers::NONE);
        assert_eq!(rig.ws.in_use(), 1);
        assert!(labels(&rig) == before, "the first press only takes the scan");
        assert!(rig.ws.message.as_ref().unwrap().0.starts_with("Scan 2 in use · press again"), "{:?}", rig.ws.message);
        rig.drag(p, vec2(30.0, 10.0), PointerButton::Primary, Modifiers::NONE);
        let after = labels(&rig);
        assert!(after[0] == before[0] && after[1] != before[1], "then it paints there, and only there");
        // Back: the same.
        rig.drag(q, vec2(30.0, 10.0), PointerButton::Primary, Modifiers::NONE);
        assert!(rig.ws.in_use() == 0 && labels(&rig) == after);
        // A click of flood fill: at its release neither.
        rig.ws.effect = Some(crate::effects::Effect::FloodFill);
        rig.idle(1);
        rig.click(p);
        assert!(rig.ws.in_use() == 1 && rig.ws.running.is_none() && labels(&rig) == after);
        rig.click(p);
        assert!(rig.ws.running.is_some(), "the second click fills");
        rig.ws.running = None;
        // The ends of a centerline: the tool goes along, and its first click only takes the scan.
        rig.ws.effect = None;
        rig.ws.vessels.placing = true;
        rig.idle(1);
        rig.click(q);
        let ends = |rig: &Rig| (rig.ws.vessels.ends.len(), rig.ws.scans.other.as_ref().unwrap().vessels.ends.len());
        assert!(rig.ws.in_use() == 0 && rig.ws.vessels.placing && ends(&rig) == (0, 0), "{:?}", ends(&rig));
        rig.click(q);
        assert_eq!(ends(&rig), (1, 0));
    }

    #[test]
    fn measuring_and_mpr_lines_work_with_the_first_press() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.measure.choose(Some(polymix_imaging::MeasureTool::Ruler));
        rig.idle(2);
        let p = beside_middle(&rig, 1, 0);
        rig.drag(p, vec2(50.0, 20.0), PointerButton::Primary, Modifiers::NONE);
        let made = |rig: &Rig| (rig.ws.measure.items.len(), rig.ws.scans.other.as_ref().unwrap().measure.items.len());
        assert_eq!(rig.ws.in_use(), 1);
        assert_eq!(made(&rig), (1, 0), "one, on scan 2");
        // Dragged from the other scan, with no tool: scan 1 is in use, then back to it.
        rig.ws.measure.choose(None);
        let q = beside_middle(&rig, 0, 0);
        rig.click(q - vec2(90.0, 90.0));
        assert_eq!(rig.ws.in_use(), 0);
        let was = rig.ws.scans.other.as_ref().unwrap().measure.items[0].clone();
        rig.drag(p, vec2(0.0, -30.0), PointerButton::Primary, Modifiers::NONE);
        assert_eq!(rig.ws.in_use(), 1);
        assert!(rig.ws.measure.items[0].points != was.points, "its end was dragged");
        // The lines of MPR, from the other scan: a dot turns them.
        rig.ws.measure.items.clear();
        rig.ws.set_mpr(true);
        rig.idle(3);
        let rect = rig.view(0, 0);
        let [a, _] = rig.ws.sides().unwrap();
        let c = rect.center() + a.views[0].sight(a.vol, a.state, rect).cross;
        assert!(rig.ws.in_use() == 1 && rig.state(0).frames.is_none());
        // (The dots are 84 points from the ends of the lines, which end at the view's edges.)
        rig.drag(pos2(rect.right() - 84.0, c.y), vec2(0.0, 25.0), PointerButton::Primary, Modifiers::NONE);
        assert_eq!(rig.ws.in_use(), 0);
        assert!(rig.state(0).frames.is_some() && rig.state(0).mpr && rig.state(1).mpr && rig.apart() < 1e-6);
        rig.alike("turned by a dot");
    }

    #[test]
    fn only_a_left_press_on_an_image_changes_the_scan_in_use() {
        let mut rig = Rig::paired(PairLayout::PlaneAnd3d);
        let vol = rig.ws.scans.other.as_ref().unwrap().volume.clone().unwrap();
        rig.ws.scans.other.as_mut().unwrap().state.as_mut().unwrap().fusion = Some(polymix_imaging::Fusion::new("vesselness", vec![0.0; vol.values.len()], polymix_imaging::ColourMap::Hot));
        rig.idle(3);
        let p = beside_middle(&rig, 1, 0);
        rig.drag(p, vec2(20.0, 10.0), PointerButton::Secondary, Modifiers::NONE);
        rig.drag(p, vec2(20.0, 10.0), PointerButton::Middle, Modifiers::NONE);
        rig.wheel(p, 2.0);
        // Its bar, the 3D view, and the slider of its overlay.
        let r = rig.view(1, 0);
        rig.click(pos2(r.right() - 20.0, r.bottom() + 10.0));
        let in_3d = rig.ws.rects[1].center();
        rig.click(in_3d);
        assert_eq!(rig.ws.in_use(), 0);
        let opacity = |rig: &Rig| rig.ws.scans.other.as_ref().unwrap().state.as_ref().unwrap().fusion.as_ref().unwrap().opacity;
        let was = opacity(&rig);
        // (Its value stands to the right of the slider.)
        let value = rig.texts.iter().filter(|t| t.0.ends_with(" %") && r.contains(t.1)).map(|t| t.1).next().expect("the slider");
        rig.drag(value - vec2(60.0, 0.0), vec2(-25.0, 0.0), PointerButton::Primary, Modifiers::NONE);
        assert!(opacity(&rig) != was && rig.ws.in_use() == 0, "the slider is that scan's, and does not take it");
        // While something runs it is refused, and said; the views still move.
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let job = polymix_workspace::jobs::Job::spawn("test", rig.ctx.clone(), move |_| {
            let _ = wait.recv();
            anyhow::bail!("done")
        });
        rig.ws.running = Some(crate::Running { what: "Registering".into(), job, bypass: false });
        let was = rig.state(0).shown();
        rig.click(p);
        assert!(rig.ws.in_use() == 0 && rig.ws.message.as_ref().unwrap().0.contains("Registering is running"), "{:?}", rig.ws.message);
        assert!(rig.state(0).shown() != was && rig.apart() < 1e-6, "the click still moves the crosshair");
        rig.ws.running = None;
        drop(go);
        rig.click(p);
        assert_eq!(rig.ws.in_use(), 1);
        // The Move tool stays with its scan.
        rig.ws.scans.move_tool = true;
        let q = beside_middle(&rig, 0, 0);
        rig.click(q);
        assert_eq!(rig.ws.in_use(), 1);
    }

    #[test]
    fn work_in_progress_waits_on_its_scan() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.ws.effect = Some(crate::effects::Effect::Draw);
        rig.idle(2);
        let (p, q) = (beside_middle(&rig, 1, 0), beside_middle(&rig, 0, 0));
        for d in [vec2(0.0, 0.0), vec2(40.0, 0.0), vec2(40.0, 40.0)] {
            rig.click(q + d);
        }
        let drawn = rig.ws.sketch.as_ref().expect("half drawn").points.clone();
        assert!(drawn.len() >= 3);
        rig.click(p);
        assert!(rig.ws.in_use() == 1 && rig.ws.sketch.is_none());
        rig.click(q);
        assert_eq!(rig.ws.in_use(), 0);
        assert_eq!(rig.ws.sketch.as_ref().map(|s| s.points.clone()), Some(drawn), "as it was, without a new point");
    }

    #[test]
    fn the_status_and_the_title_name_the_scan_they_are_of() {
        use polymix_workspace::Workspace;
        let mut rig = Rig::paired(PairLayout::Plane);
        for n in [0, 1] {
            let p = beside_middle(&rig, n, 0);
            rig.point(p);
            rig.idle(2);
            let (_, plane, v) = rig.ws.scans.pair.hover.expect("under the pointer");
            assert_eq!(rig.ws.scans.pair.hover.unwrap().0, n);
            let voxel = format!("voxel {:.0}, {:.0}, {:.0}", v.x.round(), v.y.round(), v.z.round());
            assert!(rig.texts.iter().any(|t| t.0.contains(&voxel) && t.0.contains(plane.label())), "{voxel}: {:?}", rig.texts);
        }
        assert!(rig.ws.title().contains("side by side, scan 1 in use"), "{}", rig.ws.title());
        // The names in the toolbar take a scan too.
        let at = rig.text("2 · CBCT");
        rig.click(at);
        assert!(rig.ws.title().contains("side by side, scan 2 in use"), "{} {:?}", rig.ws.title(), at);
    }

    #[test]
    fn the_views_stay_put_whatever_the_link_says() {
        for look in [Look::Current, Look::Sections, Look::Workbench] {
            let mut rig = Rig::new(look);
            rig.ws.set_side_by_side(true).unwrap();
            rig.idle(4);
            let was = rig.ws.scans.pair.rects;
            let p = rig.view(1, 0).center();
            rig.point(p);
            rig.frame(vec![L_DOWN]);
            assert!(rig.texts.iter().any(|t| t.0.contains("Not linked")), "{look:?}");
            rig.wheel(p, 2.0);
            assert_eq!(rig.ws.scans.pair.rects, was, "{look:?}");
            rig.frame(vec![L_UP]);
            rig.idle(2);
            assert!(rig.texts.iter().any(|t| t.0.contains("mm apart")) && rig.ws.scans.pair.rects == was, "{look:?}");
            // All of the toolbar is there at this width, one over the other too.
            for on in [true, false] {
                rig.ws.set_side_by_side(on).unwrap();
                rig.ws.set_mpr(true);
                rig.idle(3);
                let at = rig.text("Smooth");
                assert!(at.x < rig.size.x - 24.0, "{look:?} {on}: {at}");
            }
        }
    }

    #[test]
    fn the_3d_view_works_as_one_whichever_scan_is_in_use() {
        use polymix_imaging::{Crop3d, CropBox, Cut};
        let mut rig = Rig::paired(PairLayout::PlaneAnd3d);
        let world = |ws: &SegmentationWorkspace| {
            let p = ws.volume.as_ref().unwrap().geometry.world(ws.state.as_ref().unwrap().cursor);
            if ws.in_use() == 0 { p } else { ws.scans.pose.transform_point3(p) }
        };
        let vol = rig.ws.volume.clone().unwrap();
        let whole = CropBox::whole(&vol);
        rig.ws.view3d.crop = Crop3d { bounds: Some(CropBox { half: whole.half * 0.6, ..whole }), cut: Cut::None };
        rig.ws.view3d.planes = false;
        rig.idle(2);
        let rect = rig.ws.rects[1];
        assert!(rect.is_positive());
        let kept = |ws: &SegmentationWorkspace| {
            let b = ws.view3d.crop.bounds.unwrap();
            (if ws.in_use() == 0 { b.centre } else { ws.scans.pose.transform_point3(b.centre) }, b.half)
        };
        let before = kept(&rig.ws);
        // Each scan alone, by the slider of the 3D view, is what a click there finds.
        for fade in [0.0, 1.0] {
            rig.ws.scans.look.fade = fade;
            rig.idle(1);
            let seen = |ws: &mut SegmentationWorkspace| {
                let v = ws.volume.clone().unwrap();
                let p = ws.seen_3d(&v, rect, rect.center()).expect("something is seen");
                let w = v.geometry.world(p.voxel);
                (p.other, if ws.in_use() == 0 { w } else { ws.scans.pose.transform_point3(w) })
            };
            let (other, at) = seen(&mut rig.ws);
            assert_eq!(other, fade > 0.5);
            rig.ws.activate_other().unwrap();
            rig.idle(2);
            let (other, there) = seen(&mut rig.ws);
            assert_eq!(other, fade < 0.5);
            // (Sight goes in steps of half a voxel, from where the volume begins.)
            assert!(at.distance(there) < 0.8, "{at} {there}");
            // The crop came along, at the same place.
            let now = kept(&rig.ws);
            assert!(now.0.distance(before.0) < 1e-6 && now.1.distance(before.1) < 1e-6 && !rig.ws.view3d.planes);
            // A click there takes both scans' slices to it.
            rig.ws.go_to_seen(&rig.ws.volume.clone().unwrap(), rect, rect.center());
            rig.idle(2);
            assert!(world(&rig.ws).distance(at) < 0.8 && rig.apart() < 1e-6);
            rig.ws.activate_other().unwrap();
            rig.idle(2);
        }
    }

    /// The centerline of the vessels of the scan in use.
    pub(in crate::pair) fn centerline(rig: &mut Rig) {
        let ctx = rig.ctx.clone();
        crate::scans::tests::act(&mut rig.ws, &ctx, "centerline", serde_json::json!({"segment": "lumen"})).unwrap();
        for _ in 0..400 {
            polymix_workspace::Workspace::tick(&mut rig.ws, &ctx, true);
            if rig.ws.vessels.result.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(rig.ws.vessels.result.is_some());
    }

    /// Scan 2 has no centerline: used, clicked and dragged in, it goes along scan 1's.
    #[test]
    fn the_vessel_followed_stays_while_the_scan_without_a_centerline_is_used() {
        let mut rig = Rig::paired(PairLayout::Columns);
        centerline(&mut rig);
        rig.ws.show_vessel(true);
        rig.ws.sync_path();
        let long = rig.ws.vessels.path.as_ref().unwrap().path.length();
        rig.ws.go_along(long * 0.4);
        rig.idle(3);
        let across = rig.ws.across().expect("followed");
        // Where along the vessel both scans are, both across it there; the pane shows it.
        let at = |rig: &mut Rig| {
            assert!(rig.apart() < 1e-6 && rig.ws.pane.rects.iter().any(|r| r.0 == "lumen1"), "{:?}", rig.ws.pane.rects);
            let (s, t) = rig.ws.on_side(0, |ws| (ws.vessels.s, ws.vessels.path.as_ref().unwrap().path.at(ws.vessels.s).tangent));
            let (a, b) = (rig.state(0).frames.unwrap(), rig.state(1).frames.unwrap());
            assert!(a[across][2].dot(t).abs() > 1.0 - 1e-9 && rig.ws.scans.pose.transform_vector3(b[across][2]).dot(t).abs() > 1.0 - 1e-9);
            s
        };
        let middle = |rig: &Rig, n: usize| rig.view(n, across).center() + vec2(22.0, 15.0);
        let was = at(&mut rig);
        let p = middle(&rig, 1);
        rig.click(p);
        assert_eq!(rig.ws.in_use(), 1);
        assert!((at(&mut rig) - was).abs() < 1e-6, "a click in the cross-section stays there");
        for n in [1, 0, 1] {
            // (A left drag also makes the scan the one in use. Beside the crosshair, whose lines
            // would be dragged.)
            let (was, p) = (at(&mut rig), rig.view(n, across).center() + vec2(-45.0, 35.0));
            rig.drag(p, vec2(0.0, 24.0), PointerButton::Primary, Modifiers::NONE);
            rig.idle(1);
            assert_eq!(rig.ws.in_use(), n);
            assert!((at(&mut rig) - was).abs() > 0.5, "dragged in scan {}", n + 1);
        }
        for n in [1, 0] {
            let (was, p) = (at(&mut rig), middle(&rig, n));
            rig.wheel(p, 3.0);
            rig.idle(2);
            let then = at(&mut rig);
            assert!((then - was).abs() > 0.5, "wheel over scan {}", n + 1);
            rig.key(Key::ArrowUp);
            rig.idle(2);
            assert!((at(&mut rig) - then).abs() > 0.1, "arrow over scan {}", n + 1);
        }
        assert_eq!(rig.ws.in_use(), 1);
        // Clicked in a view along the vessel, the crosshair is under the pointer still.
        let k = (across + 1) % 3;
        let p = rig.view(1, k).center() + vec2(14.0, 9.0);
        rig.click(p);
        at(&mut rig);
        let rect = rig.view(1, k);
        let look = { let [_, s] = rig.ws.sides().unwrap(); s.views[k].sight(s.vol, s.state, rect) };
        assert!((rect.center() + look.cross).distance(p) < 1.5, "{look:?}");
        // Scan 1 again: nothing moves, and it is followed on.
        let stood = rig.stood();
        rig.ws.activate_other().unwrap();
        rig.idle(3);
        assert!(rig.stood() == stood && rig.ws.across() == Some(across));
        rig.ws.activate_other().unwrap();
        rig.idle(2);
        // 2D ends it, and says so.
        rig.ws.message = None;
        rig.key(Key::M);
        rig.idle(1);
        assert!(rig.ws.vessels_shown().following.is_none() && rig.ws.message.as_ref().is_some_and(|m| m.0.contains("no longer followed")), "{:?}", rig.ws.message);
        // A centerline of its own takes over, and what that means for following is said. (The path
        // chosen, to its narrowest place, is another branch's.)
        rig.ws.on_vessel(|ws| ws.go_along(long * 0.4));
        rig.idle(3);
        at(&mut rig);
        centerline(&mut rig);
        rig.idle(3);
        assert!(rig.ws.leads_vessel() && rig.ws.across().is_none());
        assert!(rig.ws.message.as_ref().is_some_and(|m| m.0.contains("not following the vessel: this scan's centerline does not run here")), "{:?}", rig.ws.message);
    }

    #[test]
    fn a_vessel_is_followed_in_both_scans() {
        let mut rig = Rig::paired(PairLayout::Columns);
        centerline(&mut rig);
        rig.idle(2);
        rig.ws.vessels.align = true;
        rig.ws.sync_path();
        let long = rig.ws.vessels.path.as_ref().unwrap().path.length();
        rig.ws.go_along(long * 0.4);
        rig.idle(3);
        let across = rig.ws.across().expect("followed");
        // Both show the cross-section, at the same place of it.
        let same = |rig: &mut Rig| {
            let (a, b, apart) = (rig.state(0).clone(), rig.state(1).clone(), rig.apart());
            assert!(a.mpr && b.mpr && !a.resliced && !b.resliced && apart < 1e-6, "{apart}");
            let turned = a.frames.unwrap().map(|f| crate::scans::carried(f, &rig.ws.scans.pose.inverse()));
            assert!(same_planes(&turned, &b.frames.unwrap(), 1e-9));
        };
        same(&mut rig);
        // The wheel over either scan's cross-section goes along the vessel.
        for n in [0, 1] {
            let s = rig.ws.vessels.s;
            let p = rig.ws.scans.pair.rects[n][across].center() + vec2(30.0, 25.0);
            rig.wheel(p, -3.0);
            rig.idle(4);
            assert!((rig.ws.vessels.s - s).abs() > 0.5, "scan {}: {s} to {}", n + 1, rig.ws.vessels.s);
            assert!(rig.ws.in_use() == 0 && rig.ws.across() == Some(across));
            let at = rig.ws.vessels.path.as_ref().unwrap().path.at(rig.ws.vessels.s);
            let st = rig.state(0);
            assert!(st.frames.unwrap()[across][2].dot(at.tangent).abs() > 1.0 - 1e-9);
            same(&mut rig);
            // So do the arrow keys.
            let s = rig.ws.vessels.s;
            rig.key(Key::ArrowRight);
            rig.idle(2);
            assert!((rig.ws.vessels.s - s).abs() > 0.1, "scan {}", n + 1);
            same(&mut rig);
        }
        // Without a centerline of its own the other scan is only looked at, and nothing moves; it
        // goes on being followed once the first is in use again.
        let stood = rig.stood();
        rig.ws.activate_other().unwrap();
        rig.idle(2);
        assert!(rig.stood() == stood && rig.ws.across().is_none());
        rig.ws.activate_other().unwrap();
        rig.idle(2);
        assert!(rig.ws.across() == Some(across));
        same(&mut rig);
        // With one, it is followed there from where it stands: nothing moves until it is gone on.
        rig.ws.activate_other().unwrap();
        centerline(&mut rig);
        rig.ws.vessels.pick(0, mm_segment::PathStart::Root).unwrap();
        rig.ws.activate_other().unwrap();
        let s = rig.ws.vessels.s;
        rig.ws.go_along(s);
        rig.idle(3);
        let stood = rig.stood();
        rig.ws.activate_other().unwrap();
        rig.idle(3);
        assert!(rig.stood() == stood);
        let k = rig.ws.across().expect("followed on in scan 2");
        rig.ws.step_along(2.0);
        rig.idle(3);
        let at = rig.ws.vessels.path.as_ref().unwrap().path.at(rig.ws.vessels.s);
        assert!(rig.state(1).frames.unwrap()[k][2].dot(at.tangent).abs() > 1.0 - 1e-9);
        same(&mut rig);
    }

    /// Scan `n` (lent) with a distance level on the screen in its axial view, `up` points above the
    /// middle; where its line is.
    fn ruler(rig: &mut Rig, n: usize, up: f32) -> Pos2 {
        let rect = rig.view(n, 0);
        let ends = [vec2(-60.0, -up), vec2(60.0, -up)].map(|d| rect.center() + d);
        rig.ws.measure.choose(Some(polymix_imaging::MeasureTool::Ruler));
        rig.idle(1);
        for p in ends {
            rig.point(p);
            rig.button(p, PointerButton::Primary, true);
            rig.button(p, PointerButton::Primary, false);
        }
        rig.ws.measure.choose(None);
        rig.idle(2);
        ends[0].lerp(ends[1], 0.25)
    }

    fn right_click(rig: &mut Rig, p: Pos2) {
        rig.point(p);
        rig.button(p, PointerButton::Secondary, true);
        rig.button(p, PointerButton::Secondary, false);
        rig.idle(2);
    }

    #[test]
    fn a_measurement_right_clicked_in_the_other_scan_is_the_one_the_keys_act_on() {
        let mut rig = Rig::paired(PairLayout::Columns);
        ruler(&mut rig, 1, 45.0);
        assert_eq!((rig.ws.in_use(), rig.ws.measure.items.len()), (1, 1));
        let first = ruler(&mut rig, 0, 70.0);
        assert_eq!((rig.ws.in_use(), rig.ws.measure.items.len()), (0, 1));
        let second = rig.view(1, 0).center() + vec2(-30.0, -45.0);
        // One selected in scan 1, then scan 2's right-clicked: Backspace is for that one.
        rig.click(first);
        assert_eq!(rig.ws.measure.selected(), Some(0));
        // (A right drag pans, and changes nothing else.)
        rig.drag(second, vec2(9.0, 9.0), PointerButton::Secondary, Modifiers::NONE);
        rig.drag(second + vec2(9.0, 9.0), vec2(-9.0, -9.0), PointerButton::Secondary, Modifiers::NONE);
        assert_eq!((rig.ws.in_use(), rig.ws.measure.selected()), (0, Some(0)));
        right_click(&mut rig, second);
        assert_eq!((rig.ws.in_use(), rig.ws.measure.selected()), (1, Some(0)), "in use, and selected");
        assert!(rig.ws.scans.other.as_ref().unwrap().measure.selected().is_none());
        rig.text("Delete");
        rig.key(Key::Backspace);
        rig.idle(1);
        assert!(rig.ws.measure.items.is_empty() && rig.ws.scans.other.as_ref().unwrap().measure.items.len() == 1);
        // Esc closes the menu, and leaves the points placed for the effect in the other scan.
        rig.ws.effect = Some(crate::Effect::GuidedVessel);
        rig.idle(1);
        rig.ws.markers = vec![DVec3::splat(12.0), DVec3::splat(20.0)];
        right_click(&mut rig, first);
        assert!(rig.ws.in_use() == 0 && rig.ws.measure.menu_open());
        rig.key(Key::Escape);
        assert!(!rig.ws.measure.menu_open() && rig.ws.scans.other.as_ref().unwrap().markers.len() == 2);
        assert_eq!(rig.ws.effect, Some(crate::Effect::GuidedVessel));
    }

    const GRAPH: &str = "Values along the line";

    #[test]
    fn the_graph_of_a_distance_is_shown_whichever_scan_it_is_in() {
        let mut rig = Rig::paired(PairLayout::Columns);
        let second = ruler(&mut rig, 1, 45.0);
        let first = ruler(&mut rig, 0, 70.0);
        let graph = |rig: &Rig| rig.texts.iter().filter(|t| t.0 == GRAPH).count();
        right_click(&mut rig, second);
        let at = rig.text(GRAPH);
        rig.click(at);
        rig.idle(2);
        assert_eq!((graph(&rig), rig.ws.in_use()), (1, 1));
        // The other scan pressed: it stays.
        let p = rig.view(0, 2).center() + vec2(8.0, 8.0);
        rig.click(p);
        assert_eq!((graph(&rig), rig.ws.in_use()), (1, 0));
        // One opened there takes its place.
        right_click(&mut rig, first);
        rig.ws.measure.show_profile(0);
        rig.idle(2);
        assert!(graph(&rig) >= 1 && rig.ws.measure.profile.open && !rig.ws.scans.other.as_ref().unwrap().measure.profile.open);
    }
}

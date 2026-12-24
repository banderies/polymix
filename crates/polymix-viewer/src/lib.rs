//! The Viewer workspace: several scans in a grid of windows, as in a radiology workstation.
//!
//! - Images are dragged from the study browser into a window, or hung by a protocol
//!   ([`protocol`]). Dropped on the name of the image there, they are laid over it.
//! - Windows are linked: they scroll together through the patient ([`link`]), whatever their
//!   slices, by where their scans lie ([`space`]).
//! - A scan is registered to another ([`register`]); every window that shows the reference
//!   stays as it is.
//!
//! A window shows the plane its image was made in, until another is chosen for it.

mod link;
mod protocol;
mod register;
mod space;
mod window;

use egui::{Align2, Color32, FontId, Key, Modifiers, Pos2, Rect, Sense, Stroke};
use glam::{DMat4, DVec3};
use link::{Links, Went};
use mm_volume::slice::Plane;
use polymix_imaging::image_ref::{header, ImageKey, ImageRef, Marks, StudyRef};
use polymix_imaging::layers::{self, Corner};
use polymix_imaging::{step_slices, take_wheel, Compare, SliceOptions};
use polymix_workspace::style::ACCENT;
use polymix_workspace::Workspace;
use protocol::{Hung, Protocol, Rule, MOST};
use space::{Relation, Space};
use std::collections::{HashSet, VecDeque};
use window::{Images, Window};

pub(crate) const WARN: Color32 = Color32::from_rgb(240, 170, 60);
/// Between the windows.
const GAP: f32 = 3.0;
/// Where a dragged image is laid over the one in the window instead of replacing it.
const CORNER: egui::Vec2 = egui::vec2(260.0, 76.0);

/// How studies are hung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hang {
    /// One study, its series in order.
    Series,
    /// The study beside the one before it.
    Prior,
    /// One of the user's own protocols.
    Kept(usize),
}

/// Scans to open in Volumes: the first, and one placed on it (its world → the first's).
pub struct ToVolumes {
    pub first: ImageRef,
    pub second: Option<(ImageRef, DMat4)>,
}

pub struct ViewerWorkspace {
    rows: usize,
    columns: usize,
    /// Those of the grid first; those of a larger grid used before are kept.
    windows: Vec<Window>,
    active: usize,
    /// The active window fills the grid.
    maximised: bool,
    images: Images,
    space: Space,
    /// What linked windows show (room, mm).
    point: Option<DVec3>,
    links: Links,
    /// The zoom was changed since the windows were fitted: new windows join it.
    zoomed: bool,
    info: bool,
    crosshair: bool,
    smooth: bool,
    /// The study browser is open (drawn by the Browser workspace).
    pub navigator: bool,
    seen: HashSet<ImageKey>,
    protocols: Vec<Protocol>,
    /// How the last studies were hung, and those asked for now.
    hang_by: Hang,
    wants_studies: Option<Hang>,
    /// The studies hung last, newest first (a kept arrangement counts its studies by them).
    studies: Vec<StudyRef>,
    /// The name being typed for an arrangement to keep.
    naming: Option<String>,
    register: register::Register,
    register_dragging: bool,
    dialog_pair: Option<(ImageKey, ImageKey)>,
    to_volumes: Option<ToVolumes>,
    /// The two scans open in Volumes, and the second's placement (its world → the first's).
    volumes_pair: Option<(ImageKey, ImageKey, DMat4)>,
    message: Option<(String, bool)>,
    /// What is under the pointer.
    hover: Option<String>,
    /// L was used to move a window on its own while it was held: it links nothing then.
    held: bool,
    script: VecDeque<String>,
}

/// An image's name with its study's date.
pub(crate) fn title(i: &ImageRef) -> String {
    let date = header(&i.volume, "Study", "Date");
    match date.split_whitespace().next() {
        Some(d) => format!("{} · {d}", i.label),
        None => i.label.clone(),
    }
}

pub(crate) fn say_mm(x: f64) -> String {
    if x < 10.0 { format!("{x:.1} mm") } else { format!("{x:.0} mm") }
}

impl ViewerWorkspace {
    pub fn new(_ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        let st = storage.filter(|_| !polymix_workspace::scripted());
        let get = |k: &str| st.and_then(|s| s.get_string(k));
        let number = |k: &str, or: usize| get(k).and_then(|v| v.parse().ok()).filter(|n| (1..=MOST).contains(n)).unwrap_or(or);
        let on = |k: &str, or: bool| get(k).map_or(or, |v| v == "1");
        let (rows, columns) = (number("viewer.rows", 1), number("viewer.columns", 2));
        let protocols = get("viewer.protocols").and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| Some(v.as_array()?.iter().filter_map(Protocol::from_json).collect())).unwrap_or_default();
        Self {
            rows,
            columns,
            windows: (0..rows * columns).map(|_| Window::default()).collect(),
            active: 0,
            maximised: false,
            images: Images::default(),
            space: Space::default(),
            point: None,
            links: Links { scroll: true, zoom: on("viewer.link_zoom", true), window: on("viewer.link_window", false) },
            zoomed: false,
            info: true,
            crosshair: on("viewer.crosshair", false),
            smooth: true,
            navigator: false,
            seen: HashSet::new(),
            protocols,
            hang_by: Hang::Series,
            wants_studies: None,
            studies: Vec::new(),
            naming: None,
            register: Default::default(),
            register_dragging: false,
            dialog_pair: None,
            to_volumes: None,
            volumes_pair: None,
            message: None,
            hover: None,
            held: false,
            script: VecDeque::new(),
        }
    }

    pub(crate) fn say(&mut self, text: String, warn: bool) {
        self.message = Some((text, warn));
    }

    /// The windows of the grid.
    fn visible(&self) -> std::ops::Range<usize> {
        0..self.rows * self.columns
    }

    pub fn is_empty(&self) -> bool {
        self.windows.iter().all(|w| w.image.is_none())
    }

    // --- Images in windows ---------------------------------------------------------------

    /// Have an image placed among those open.
    fn enter(&mut self, image: ImageRef, near: Option<&ImageKey>) -> ImageKey {
        let open: Vec<_> = self.images.iter().filter_map(|o| Some((o.key.clone(), o.image.volume.geometry.clone()?))).collect();
        self.space.enter(&image.volume, &open, near);
        let key = self.images.add(image);
        self.seen.insert(key.clone());
        key
    }

    /// Show `image` in window `n`, in the plane it was made in.
    pub fn show(&mut self, n: usize, image: ImageRef) {
        self.show_in(n, image, None);
    }

    fn show_in(&mut self, n: usize, image: ImageRef, plane: Option<Plane>) {
        let near = self.windows[self.active].image.clone();
        let plane = plane.or(image.volume.geometry.as_ref().map(link::native_plane)).unwrap_or(Plane::Axial);
        let key = self.enter(image, near.as_ref());
        self.windows[n].show(key, plane);
        self.let_go();
    }

    /// Show `image` in the active window.
    pub fn show_active(&mut self, image: ImageRef) {
        self.show(self.active, image);
    }

    /// Lay `image` over the one in window `n`.
    pub fn lay_over(&mut self, n: usize, image: ImageRef) {
        let Some(base) = self.windows[n].image.clone() else { return self.show(n, image) };
        if image.key() == base {
            return self.say("That image is in the window already".into(), true);
        }
        let key = self.enter(image, Some(&base));
        self.windows[n].uncover();
        self.windows[n].over = Some(key.clone());
        self.active = n;
        self.let_go();
        if self.space.relation(&key, &base) == Relation::Rough {
            self.say("The two are not registered: use Automatic or Move above. The image underneath stays where it is".into(), false);
        }
    }

    fn clear(&mut self, n: usize) {
        self.windows[n].empty();
        self.let_go();
    }

    /// Images no window shows are let go; where they lie is remembered.
    fn let_go(&mut self) {
        let windows = &self.windows;
        self.images.keep(&|k| windows.iter().any(|w| w.shows(k)));
        if self.is_empty() {
            (self.point, self.zoomed) = (None, false);
        }
    }

    fn swap_layers(&mut self, n: usize) {
        let (Some(base), Some(over)) = (self.windows[n].image.clone(), self.windows[n].over.clone()) else { return };
        let fade = self.windows[n].state.as_ref().and_then(|s| s.fusion.as_ref()).map(|f| f.opacity);
        let plane = self.windows[n].plane;
        self.windows[n].show(over, plane);
        self.windows[n].over = Some(base);
        let (mut w, mut point) = (std::mem::take(&mut self.windows[n]), self.point);
        w.prepare(&self.images, &self.space, &mut point);
        if let (Some(f), Some(fade)) = (w.state.as_mut().and_then(|s| s.fusion.as_mut()), fade) {
            f.opacity = 1.0 - fade;
        }
        self.windows[n] = w;
    }

    /// A grid of `rows` × `columns`. One window is the active one, enlarged: the others come
    /// back with a larger grid.
    fn set_grid(&mut self, rows: usize, columns: usize) {
        if (rows, columns) == (1, 1) && self.rows * self.columns > 1 {
            self.maximised = true;
            return;
        }
        (self.rows, self.columns, self.maximised) = (rows.clamp(1, MOST), columns.clamp(1, MOST), false);
        let n = self.rows * self.columns;
        if self.windows.len() < n {
            self.windows.resize_with(n, Window::default);
        }
        self.active = self.active.min(n - 1);
    }

    fn hang_all(&mut self, (rows, columns, hung): (usize, usize, Vec<Option<Hung>>)) {
        (self.rows, self.columns, self.maximised, self.active) = (rows, columns, false, 0);
        self.windows = (0..rows * columns).map(|_| Window::default()).collect();
        (self.point, self.zoomed) = (None, false);
        // (The first image is what the others are placed near.)
        for (n, h) in hung.into_iter().enumerate().take(rows * columns) {
            let Some(h) = h else { continue };
            self.show_in(n, h.image, h.plane);
            if let Some(o) = h.over {
                self.lay_over(n, o);
            }
        }
        self.active = self.windows.iter().position(|w| w.image.is_some()).unwrap_or(0);
        self.let_go();
    }

    /// The studies asked for: of the patient of this image, or of the one selected in Browser.
    pub fn wants_studies(&self) -> Option<Option<ImageKey>> {
        self.wants_studies.map(|_| self.windows[self.active].image.clone().or_else(|| self.images.iter().next().map(|o| o.key.clone())))
    }

    /// Hang `studies` (newest first) as asked, or as the last ones were.
    pub fn hang(&mut self, studies: Vec<StudyRef>) {
        let by = self.wants_studies.take().unwrap_or(self.hang_by);
        self.message = None;
        let Some(first) = studies.first().filter(|s| !s.images.is_empty()) else {
            return self.say("There are no studies to hang: select a patient or an image in the study browser (N)".into(), true);
        };
        let hung = match by {
            Hang::Series => Some(protocol::series_in_order(first)),
            Hang::Prior => protocol::current_and_prior(&studies),
            Hang::Kept(k) => self.protocols.get(k).map(|p| (p.rows, p.columns, p.hang(&studies))),
        };
        let Some(hung) = hung else {
            return self.say("This patient has no earlier study here".into(), true);
        };
        if hung.2.iter().all(|h| h.is_none()) {
            return self.say("None of this protocol's series is in these studies".into(), true);
        }
        let missing = hung.2.iter().filter(|h| h.is_none()).count();
        self.hang_by = by;
        self.studies = studies.clone();
        self.hang_all(hung);
        if matches!(by, Hang::Kept(_)) && missing > 0 {
            let asked = self.protocols.get(if let Hang::Kept(k) = by { k } else { 0 }).map_or(0, |p| p.windows.iter().flatten().count());
            let found = self.windows.iter().filter(|w| w.image.is_some()).count();
            if found < asked {
                self.say(format!("{} of {asked} series were not found: their windows are empty", asked - found), true);
            }
        }
    }

    /// The active image in its three planes.
    fn three_planes(&mut self) {
        let Some(image) = self.windows[self.active].image.as_ref().and_then(|k| self.images.get(k)).map(|o| o.image.clone()) else {
            return self.say("Show an image first".into(), true);
        };
        let hung = [Plane::Axial, Plane::Sagittal, Plane::Coronal].map(|p| Some(Hung { image: image.clone(), plane: Some(p), over: None }));
        self.hang_all((1, 3, hung.to_vec()));
    }

    /// The arrangement on the screen as a protocol.
    fn arrangement(&self, name: String) -> Protocol {
        // Which study an image is of: by its date among those shown, newest first.
        let date = |i: &ImageRef| header(&i.volume, "Study", "Date").to_string();
        let mut dates: Vec<String> = self.studies.iter().flat_map(|s| s.images.first().map(date)).chain(self.images.iter().map(|o| date(&o.image))).collect();
        dates.sort_by(|a, b| b.cmp(a));
        dates.dedup();
        let rule = |k: &ImageKey, plane: Option<Plane>| {
            let i = &self.images.get(k)?.image;
            Some(Rule::of(i, dates.iter().position(|d| *d == date(i)).unwrap_or(0), plane))
        };
        let windows = self
            .visible()
            .map(|n| {
                let w = &self.windows[n];
                let mut r = rule(w.image.as_ref()?, None)?;
                r.shown = Some(w.plane).filter(|p| *p != r.made);
                r.over = w.over.as_ref().and_then(|k| rule(k, None)).map(Box::new);
                Some(r)
            })
            .collect();
        Protocol { name, rows: self.rows, columns: self.columns, windows }
    }

    // --- For the shell -------------------------------------------------------------------

    pub fn marks(&self) -> Marks {
        let of = |w: &Window| [w.image.clone(), w.over.clone()].into_iter().flatten().collect::<Vec<_>>();
        Marks { active: of(&self.windows[self.active]), shown: self.visible().flat_map(|n| of(&self.windows[n])).collect(), seen: self.seen.clone() }
    }

    pub fn active_image(&self) -> Option<ImageKey> {
        self.windows[self.active].image.clone()
    }

    pub fn take_to_volumes(&mut self) -> Option<ToVolumes> {
        self.to_volumes.take()
    }

    pub fn set_volumes_pair(&mut self, pair: Option<(ImageKey, ImageKey, DMat4)>) {
        self.volumes_pair = pair;
    }

    /// Name the images as `shown` gives them from their own names (*Hide identifiers*).
    pub fn name_images(&mut self, shown: &dyn Fn(&str) -> String) {
        for o in self.images.iter_mut() {
            let name = shown(&o.image.volume.name);
            if o.image.label != name {
                o.image.label = name;
            }
        }
        for i in self.studies.iter_mut().flat_map(|s| &mut s.images) {
            i.label = shown(&i.volume.name);
        }
    }

    // --- Moving through the images ---------------------------------------------------------

    /// Window `n` was moved from `before`: the others follow, or with `alone` it keeps the
    /// distance.
    fn went(&mut self, n: usize, clicked: bool, alone: bool) {
        let Some(at) = self.windows[n].at(&self.images, &self.space) else { return };
        if !self.windows[n].linked || !self.links.scroll {
            return;
        }
        let point = *self.point.get_or_insert(at);
        if alone {
            self.windows[n].apart = at - point;
            return;
        }
        let point = at - self.windows[n].apart;
        self.point = Some(point);
        let went = match self.windows[n].slice(&self.images, &self.space) {
            Some((_, normal)) if !clicked => Went::Scrolled(normal),
            _ => Went::Clicked,
        };
        for i in 0..self.windows.len() {
            if i != n {
                self.windows[i].go(&self.images, &self.space, point, went);
            }
        }
    }

    /// Look at the linked windows of the same plane as at window `n`.
    fn share_sight(&mut self, n: usize) {
        for i in self.visible() {
            if i != n {
                self.look_as(i, n);
            }
        }
    }

    /// Look at window `i` as at window `n`, if they are linked and show the same plane.
    fn look_as(&mut self, i: usize, n: usize) -> bool {
        let ready = |w: &Window| w.linked && w.state.is_some() && w.rect.is_positive();
        if !ready(&self.windows[i]) || !ready(&self.windows[n]) || self.windows[i].plane != self.windows[n].plane {
            return false;
        }
        let (Some((v, _)), Some((u, _))) = (self.windows[n].placed_image(&self.images, &self.space), self.windows[i].placed_image(&self.images, &self.space)) else { return false };
        let w = &mut self.windows[n];
        let sight = w.view.sight(&v, w.state.as_ref().expect("ready"), w.rect);
        let w = &mut self.windows[i];
        w.view.look_at(&u, w.state.as_ref().expect("ready"), w.rect, sight);
        true
    }

    fn step(&mut self, n: usize, by: i64, alone: bool) {
        let Some((vol, _)) = self.windows[n].placed_image(&self.images, &self.space) else { return };
        let w = &mut self.windows[n];
        let Some(state) = &mut w.state else { return };
        let before = state.cursor;
        step_slices(&vol, state, w.plane, by);
        if state.cursor != before {
            self.went(n, false, alone);
        }
    }

    fn fit(&mut self) {
        self.windows.iter_mut().for_each(|w| w.view.fit());
        self.zoomed = false;
    }

    fn set_linked(&mut self, n: usize, on: bool) {
        self.windows[n].linked = on;
        if on {
            self.bring_together(n);
        }
    }

    /// Window `n` to where the others are.
    fn bring_together(&mut self, n: usize) {
        self.windows[n].apart = DVec3::ZERO;
        self.windows[n].join_sight = true;
        if let Some(p) = self.point {
            self.windows[n].go(&self.images, &self.space, p, Went::Clicked);
        }
    }

    fn toggle_over(&mut self) {
        if let Some(f) = self.windows[self.active].state.as_mut().and_then(|s| s.fusion.as_mut()) {
            match f.compare {
                Compare::Blend => f.opacity = if f.opacity > 0.5 { 0.0 } else { 1.0 },
                _ => {
                    f.compare = Compare::Toggle;
                    f.showing = !f.showing;
                }
            }
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        // (Let go of while something else had the keyboard, too.)
        let l_up = ctx.input(|i| i.key_released(Key::L));
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let hit = |m: Modifiers, k: Key| ctx.input_mut(|i| i.consume_key(m, k));
        if hit(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) {
            self.space.redo();
        } else if hit(Modifiers::COMMAND, Key::Z) {
            self.space.undo();
        }
        if ctx.input(|i| i.modifiers.command || i.modifiers.ctrl) {
            return;
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        let any = |k: Key| ctx.input_mut(|i| i.consume_key(Modifiers::NONE, k) || i.consume_key(Modifiers::SHIFT, k));
        for (k, (dx, dy)) in [(Key::ArrowUp, (0.0, -1.0)), (Key::ArrowDown, (0.0, 1.0)), (Key::ArrowLeft, (-1.0, 0.0)), (Key::ArrowRight, (1.0, 0.0))] {
            if !any(k) {
                continue;
            }
            if self.register.moving && self.can_move() {
                self.nudge(dx, dy, shift);
            } else if dy != 0.0 {
                self.step(self.active, -dy as i64, shift);
            } else {
                let n = self.rows * self.columns;
                self.active = (self.active + if dx > 0.0 { 1 } else { n - 1 }) % n;
            }
        }
        if l_up && !std::mem::take(&mut self.held) {
            self.set_linked(self.active, !self.windows[self.active].linked);
        }
        if hit(Modifiers::NONE, Key::N) {
            self.navigator = !self.navigator;
        }
        for (k, p) in [(Key::A, Plane::Axial), (Key::S, Plane::Sagittal), (Key::C, Plane::Coronal)] {
            if hit(Modifiers::NONE, k) {
                self.turn(self.active, p);
            }
        }
        for (k, (r, c)) in [(Key::Num1, (1, 1)), (Key::Num2, (1, 2)), (Key::Num3, (1, 3)), (Key::Num4, (2, 2)), (Key::Num6, (2, 3)), (Key::Num8, (2, 4)), (Key::Num9, (3, 3))] {
            if hit(Modifiers::NONE, k) {
                self.set_grid(r, c);
            }
        }
        if hit(Modifiers::NONE, Key::F) {
            self.fit();
        }
        if hit(Modifiers::NONE, Key::Space) {
            self.info = !self.info;
        }
        if hit(Modifiers::NONE, Key::T) {
            self.toggle_over();
        }
        if hit(Modifiers::NONE, Key::R) {
            self.register.open = !self.register.open;
        }
        if hit(Modifiers::NONE, Key::Backspace) || hit(Modifiers::NONE, Key::Delete) {
            if self.windows[self.active].over.is_some() {
                self.windows[self.active].uncover();
                self.let_go();
            } else {
                self.clear(self.active);
            }
        }
        // (Escape while an image is dragged drops it: egui's.)
        if !egui::DragAndDrop::has_any_payload(ctx) && hit(Modifiers::NONE, Key::Escape) {
            if self.register.moving {
                self.register.moving = false;
            } else if self.navigator {
                self.navigator = false;
            } else {
                self.maximised = false;
            }
        }
    }

    fn turn(&mut self, n: usize, plane: Plane) {
        self.windows[n].turn_to(plane);
        if let (Some(p), true) = (self.point, self.windows[n].linked) {
            self.windows[n].go(&self.images, &self.space, p, Went::Clicked);
        }
    }

    // --- Drawing -------------------------------------------------------------------------

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.toggle_value(&mut self.navigator, "Studies").on_hover_text("The study browser: drag an image from it into a window, or onto the name of the image there to lay it over that (N)");
            ui.menu_button(format!("{} × {} ▾", self.rows, self.columns), |ui| self.grid_picker(ui)).response.on_hover_text("How many windows. Keys: 1, 2, 3, 4, 6, 8 and 9");
            self.hang_menu(ui);
            ui.separator();
            ui.menu_button("Linked ▾", |ui| {
                ui.checkbox(&mut self.links.scroll, "Scrolling").on_hover_text("Windows of the same plane scroll together, by the position in the patient; a click brings every window there");
                ui.checkbox(&mut self.links.zoom, "Zoom and pan").on_hover_text("Windows of the same plane, at the same size in millimetres");
                ui.checkbox(&mut self.links.window, "Window / level").on_hover_text("Images of the same kind (modality)");
                ui.separator();
                if ui.button("Bring all together").on_hover_text("Every window linked, none held apart").clicked() {
                    for n in 0..self.windows.len() {
                        self.set_linked(n, true);
                    }
                    ui.close();
                }
            })
            .response
            .on_hover_text("What the windows do together. ⇧ (or L) held: the window under the pointer moves alone, and stays that far apart. L: link or unlink the active window");
            ui.toggle_value(&mut self.register.open, "Register").on_hover_text("Register one scan to another (R). Shown by itself while a window has an overlay");
            ui.separator();
            let active = self.windows[self.active].placed_image(&self.images, &self.space);
            let before = self.windows[self.active].state.as_ref().map(|s| s.window);
            if let (Some((vol, _)), Some(state)) = (active, self.windows[self.active].state.as_mut()) {
                layers::display_controls(ui, "viewer", state, &vol);
                if Some(state.window) != before {
                    self.share_window(self.active);
                }
                ui.separator();
            }
            if ui.button("Fit").on_hover_text("Every image fitted to its window (F)").clicked() {
                self.fit();
            }
            layers::info_button(ui, &mut self.info);
            ui.toggle_value(&mut self.crosshair, "Crosshair").on_hover_text("The shared point in every window");
            ui.toggle_value(&mut self.smooth, "Smooth").on_hover_text("Interpolate between voxels (off: each voxel is a sharp square)");
            let image = self.windows[self.active].image.as_ref().and_then(|k| self.images.get(k)).map(|o| o.image.clone());
            if let Some(first) = image {
                if ui.button("To Volumes").on_hover_text("Open the active window's image in the Volumes tab: segment, measure, see it in 3D").clicked() {
                    self.to_volumes = Some(ToVolumes { first, second: None });
                }
            }
        });
        if self.registering() {
            self.register_ui(ui);
        } else {
            self.register.moving = false;
        }
    }

    /// Windows to choose by pointing: across and down.
    fn grid_picker(&mut self, ui: &mut egui::Ui) {
        let (cell, gap) = (30.0, 4.0);
        let (rect, r) = ui.allocate_exact_size(egui::Vec2::splat(MOST as f32 * (cell + gap)), Sense::click());
        let at = r.hover_pos().map(|p| (((p.y - rect.top()) / (cell + gap)) as usize, ((p.x - rect.left()) / (cell + gap)) as usize)).map(|(y, x)| (y.min(MOST - 1) + 1, x.min(MOST - 1) + 1));
        let lit = at.unwrap_or((self.rows, self.columns));
        for y in 0..MOST {
            for x in 0..MOST {
                let c = Rect::from_min_size(rect.min + egui::vec2(x as f32, y as f32) * (cell + gap), egui::Vec2::splat(cell));
                let on = y < lit.0 && x < lit.1;
                ui.painter().rect(c, 2.0, if on { ACCENT.gamma_multiply(0.6) } else { ui.visuals().extreme_bg_color }, Stroke::new(1.0, ui.visuals().weak_text_color()), egui::StrokeKind::Inside);
            }
        }
        ui.label(format!("{} × {}", lit.0, lit.1));
        if let (true, Some((rows, columns))) = (r.clicked(), at) {
            self.set_grid(rows, columns);
            ui.close();
        }
    }

    fn hang_menu(&mut self, ui: &mut egui::Ui) {
        ui.menu_button("Hang ▾", |ui| {
            if ui.button("One study, series in order").clicked() {
                self.wants_studies = Some(Hang::Series);
                ui.close();
            }
            if ui.button("Newest study and the one before").on_hover_text("Two series or fewer: side by side, a row for each series both have. More: the newest above, the one before below").clicked() {
                self.wants_studies = Some(Hang::Prior);
                ui.close();
            }
            if ui.button("This image in three planes").clicked() {
                self.three_planes();
                ui.close();
            }
            ui.separator();
            let mut drop = None;
            for k in 0..self.protocols.len() {
                ui.horizontal(|ui| {
                    if ui.button(&self.protocols[k].name).on_hover_text("Hang the same series of the studies of the patient shown").clicked() {
                        self.wants_studies = Some(Hang::Kept(k));
                        ui.close();
                    }
                    if ui.small_button("×").on_hover_text("Delete this protocol").clicked() {
                        drop = Some(k);
                    }
                });
            }
            if let Some(k) = drop {
                self.protocols.remove(k);
                self.hang_by = Hang::Series;
            }
            if ui.add_enabled(!self.is_empty(), egui::Button::new("Keep this arrangement…")).on_hover_text("As a protocol of your own: the grid, which series of which study in which plane, and overlays. It finds the same series in other patients").clicked() {
                self.naming = Some(String::new());
                ui.close();
            }
        })
        .response
        .on_hover_text("Hanging protocols: which images go into which windows");
    }

    fn naming_window(&mut self, ctx: &egui::Context) {
        let Some(mut name) = self.naming.take() else { return };
        let (mut keep, mut open) = (false, true);
        egui::Window::new("Keep this arrangement").collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO).open(&mut open).show(ctx, |ui| {
            ui.label("A hanging protocol of your own, in the Hang menu:");
            let r = ui.add(egui::TextEdit::singleline(&mut name).hint_text("Name"));
            if name.is_empty() {
                r.request_focus();
            }
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            let named = !name.trim().is_empty();
            keep = ui.add_enabled(named, egui::Button::new("Keep")).clicked() || (enter && named);
        });
        if keep {
            let p = self.arrangement(name.trim().to_string());
            // (The same name again: the new one takes its place.)
            self.protocols.retain(|q| q.name != p.name);
            self.protocols.push(p);
        } else if open {
            self.naming = Some(name);
        }
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(h) = self.hover.take() {
                ui.label(h);
            } else if let Some((m, warn)) = &self.message {
                if *warn { ui.colored_label(WARN, m) } else { ui.label(m) };
            } else {
                ui.weak(" ");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let bytes = self.images.bytes();
                if bytes > 0 {
                    let size = if bytes < 1_000_000_000 { format!("{:.0} MB", bytes as f64 / 1e6) } else { format!("{:.1} GB", bytes as f64 / 1e9) };
                    ui.weak(format!("{size} of images")).on_hover_text("Memory held by the images in the windows");
                }
                let hint = if self.register.moving { "Move: left drag moves the image · ⇧ + left drag turns it · arrows: nudge · Esc: put Move away" } else { "Wheel, left drag: slices · Click: all windows go there · ⇧: this window alone · Right drag: pan · Middle drag: zoom · Left + right drag: window · Double-click: enlarge" };
                ui.add(egui::Label::new(egui::RichText::new(hint).weak()).truncate());
            });
        });
    }

    fn grid(&mut self, ui: &mut egui::Ui) {
        let full = ui.available_rect_before_wrap();
        ui.allocate_rect(full, Sense::hover());
        let mut point = self.point;
        for n in 0..self.windows.len() {
            let mut w = std::mem::take(&mut self.windows[n]);
            w.prepare(&self.images, &self.space, &mut point);
            self.windows[n] = w;
        }
        self.point = point;
        let size = (full.size() - GAP * egui::vec2(self.columns as f32 - 1.0, self.rows as f32 - 1.0)) / egui::vec2(self.columns as f32, self.rows as f32);
        let shown: Vec<(usize, Rect)> = if self.maximised {
            vec![(self.active, full)]
        } else {
            self.visible().map(|n| (n, Rect::from_min_size(full.min + egui::vec2((n % self.columns) as f32, (n / self.columns) as f32) * (size + egui::Vec2::splat(GAP)), size))).collect()
        };
        for &(n, rect) in &shown {
            self.windows[n].rect = rect.shrink(1.5);
        }
        // Windows with a new image or plane are looked at as the others are.
        if self.zoomed && self.links.zoom {
            for n in self.visible().filter(|&n| self.windows[n].join_sight && self.windows[n].state.is_some()).collect::<Vec<_>>() {
                let from = self.visible().find(|&m| m != n && !self.windows[m].join_sight && self.windows[m].linked && self.windows[m].plane == self.windows[n].plane);
                if let Some(m) = from {
                    self.look_as(n, m);
                }
                self.windows[n].join_sight = false;
            }
        } else {
            self.windows.iter_mut().filter(|w| w.state.is_some()).for_each(|w| w.join_sight = false);
        }
        let lead = self.active;
        let line = self.windows[lead].slice(&self.images, &self.space);
        for &(n, rect) in &shown {
            self.window_ui(ui, n, rect, line);
        }
        self.drops(ui, &shown);
    }

    fn window_ui(&mut self, ui: &mut egui::Ui, n: usize, frame: Rect, line: Option<(DVec3, DVec3)>) {
        let ctx = ui.ctx().clone();
        let rect = self.windows[n].rect;
        let active = n == self.active;
        let dragging = egui::DragAndDrop::has_payload_of_type::<ImageRef>(&ctx);
        // The window pointed at while a button goes down or the wheel turns is the one used.
        let over = ui.rect_contains_pointer(rect);
        let used = over && !dragging && ctx.input(|i| i.pointer.any_pressed() || i.raw.events.iter().any(|e| matches!(e, egui::Event::MouseWheel { .. })));
        if used {
            self.active = n;
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        let l = ctx.input(|i| i.key_down(Key::L));
        let alone = shift || l;
        let colour = if active { ACCENT } else { Color32::from_gray(60) };
        ui.painter().rect_filled(frame, 0.0, colour);
        let Some((vol, pose)) = self.windows[n].placed_image(&self.images, &self.space).filter(|_| self.windows[n].state.is_some()) else {
            return self.waiting(ui, n, rect);
        };
        let moving = self.register.moving && active && self.can_move();
        let mut w = std::mem::take(&mut self.windows[n]);
        let mut state = w.state.take().expect("checked above");
        let (before, sight, window) = (state.cursor, (w.view.nav.zoom, w.view.nav.pan), state.window);
        // ⇧ + wheel comes as a sideways scroll on macOS, which moves no slices.
        if over && shift && !dragging {
            w.rest += take_wheel(&ctx);
            let by = w.rest.trunc();
            w.rest -= by;
            if by != 0.0 {
                step_slices(&vol, &mut state, w.plane, by as i64);
            }
        }
        let opts = SliceOptions { left_drag_scrolls: !moving, crosshair: self.crosshair, smooth: self.smooth, info: self.info, beside: Some("This scan"), ..Default::default() };
        let place = egui::UiBuilder::new().max_rect(rect).id_salt(("viewer.window", n));
        let r = ui.scope_builder(place, |ui| w.view.ui(ui, &vol, &mut state, None, &opts)).inner;
        // A window drag is for the image that shows more.
        if state.window != window {
            if let Some(f) = state.fusion.as_mut().filter(|f| if f.compare == Compare::Toggle { f.showing } else { f.compare == Compare::Blend && f.opacity > 0.5 }) {
                let (c, wide) = (state.window.0 - window.0, state.window.1 / window.1.max(1e-12));
                f.window = (f.window.0 + c * f.window.1 / window.1.max(1e-12), f.window.1 * wide);
                state.window = window;
            }
        }
        if let Some(v) = r.hover_voxel {
            self.hover = Some(reading(&vol, &state, v));
        }
        let (moved, looked, windowed) = (state.cursor != before, sight != (w.view.nav.zoom, w.view.nav.pan), state.window != window);
        let map = r.map;
        let foot = w.view.foot();
        w.state = Some(state);
        self.windows[n] = w;
        self.held |= l && (moved || looked);
        if moved {
            self.went(n, r.clicked_voxel.is_some() && !moving, alone);
            ctx.request_repaint();
        }
        if looked {
            self.zoomed = true;
            if self.links.zoom && self.windows[n].linked && !alone {
                self.share_sight(n);
            }
            ctx.request_repaint();
        }
        if windowed {
            self.share_window(n);
            ctx.request_repaint();
        }
        if moving {
            self.move_drag(n, r.left_drag_voxel, shift);
            if r.left_drag_voxel.is_none() && !ctx.input(|i| i.pointer.primary_down()) {
                self.register_dragging = false;
            }
        }
        if r.double_clicked && !moving {
            self.maximised = !self.maximised && self.rows * self.columns > 1;
        }
        // The active window's slice, where it cuts this one.
        if let (true, true, Some((q, normal))) = (self.info, n != self.active, line) {
            self.reference_line(ui, n, &map, &vol, pose, q, normal);
        }
        self.corner(ui, n, rect, foot);
        r.response.context_menu(|ui| self.window_menu(ui, n));
    }

    /// Where the plane through `q` with this normal (room) cuts window `n`.
    #[allow(clippy::too_many_arguments)]
    fn reference_line(&self, ui: &egui::Ui, n: usize, map: &polymix_imaging::ViewMap, vol: &mm_volume::load::LoadedVolume, pose: DMat4, q: DVec3, normal: DVec3) {
        let (Some(k), Some(lead)) = (&self.windows[n].image, &self.windows[self.active].image) else { return };
        // (It would say something that is not known.)
        if self.space.relation(k, lead) == Relation::Rough || link::same_way(normal, link::normal(vol, pose, self.windows[n].plane)) || map.gap > 0.0 {
            return;
        }
        let to_room = link::to_room(vol, pose);
        let far = |p: Pos2| (to_room.transform_point3(map.voxel_at(p)) - q).dot(normal) as f32;
        let r = map.rect;
        if let Some([a, b]) = zero_line(r, far(r.left_top()), far(r.right_top()), far(r.left_bottom())) {
            let colour = polymix_imaging::plane_colour(self.windows[self.active].plane).lerp_to_gamma(Color32::WHITE, 0.25);
            ui.painter_at(r).line_segment([a, b], Stroke::new(1.0, colour));
        }
    }

    /// A window without a picture: empty, being read, or not readable.
    fn waiting(&mut self, ui: &mut egui::Ui, n: usize, rect: Rect) {
        ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
        let r = ui.interact(rect, ui.scope_id().with(("viewer.empty", n)), Sense::click());
        if r.clicked() {
            self.active = n;
        }
        let grey = Color32::from_gray(140);
        let say = |text: String| {
            let galley = ui.painter().layout(text, FontId::proportional(13.0), grey, rect.width() - 24.0);
            ui.painter().galley(rect.center() - galley.size() * 0.5, galley, grey);
        };
        let Some(k) = self.windows[n].image.clone() else {
            say(if self.navigator { "Drag an image here".into() } else { "Empty — N opens the study browser".into() });
            return;
        };
        let Some(o) = self.images.get(&k) else { return };
        let name = title(&o.image);
        match (&o.error, self.images.progress(&k)) {
            (Some(e), _) => say(format!("{name}\n\nCannot be shown: {e}")),
            (None, Some(p)) => {
                say(format!("{name}\n\nLoading… {:.0} %", p * 100.0));
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            }
            _ => {}
        }
        self.buttons(ui, n, rect);
        r.context_menu(|ui| {
            if ui.button("Close").clicked() {
                self.clear(n);
                ui.close();
            }
        });
    }

    /// The names in the top left corner (the first can be dragged to another window), the
    /// opacity slider, and the buttons at the right.
    fn corner(&mut self, ui: &mut egui::Ui, n: usize, rect: Rect, foot: f32) {
        self.buttons(ui, n, rect);
        let w = &self.windows[n];
        let (Some(image), over) = (w.image.as_ref().and_then(|k| self.images.get(k)), w.over.as_ref().and_then(|k| self.images.get(k))) else { return };
        let mut fade = w.state.as_ref().and_then(|s| s.fusion.as_ref()).filter(|f| f.compare == Compare::Blend).map(|f| f.opacity);
        let mut names = Vec::new();
        if self.info {
            names.push((title(&image.image), 1.0 - fade.unwrap_or(0.0)));
            if let Some(o) = over {
                let state = if o.error.is_some() { " · cannot be shown" } else if o.loaded.is_none() { " · loading…" } else { "" };
                names.push((format!("+ {}{state}", title(&o.image)), fade.unwrap_or(1.0)));
            }
        }
        let image = image.image.clone();
        let covers = layers::corner_covers(ui.painter(), rect, &Corner { names: &names, fade: None, foot, pictured: false });
        let changed = layers::view_corner(ui, &format!("viewer.{n}"), rect, Corner { names: &names, fade: fade.as_mut(), foot, pictured: false });
        if let (true, Some(v)) = (changed, fade) {
            if let Some(f) = self.windows[n].state.as_mut().and_then(|s| s.fusion.as_mut()) {
                f.opacity = v;
            }
            self.active = n;
            ui.ctx().request_repaint();
        }
        if let Some(name) = covers.first() {
            let r = ui.interact(*name, ui.scope_id().with(("viewer.name", n)), Sense::click_and_drag());
            if r.drag_started_by(egui::PointerButton::Primary) {
                egui::DragAndDrop::set_payload(ui.ctx(), ImageRef { from: Some(n), ..image.clone() });
            }
            if r.clicked() {
                self.active = n;
            }
            r.on_hover_cursor(egui::CursorIcon::Grab).on_hover_text(format!("{}\nDrag it to another window: the two change places. Drop an image here to lay it over this one", title(&image)));
        }
    }

    /// The planes, the link and what it says, at the top right.
    fn buttons(&mut self, ui: &mut egui::Ui, n: usize, rect: Rect) {
        if !self.info || rect.width() < 130.0 {
            return;
        }
        let row = Rect::from_min_size(rect.right_top() + egui::vec2(-126.0, 3.0), egui::vec2(122.0, 20.0));
        let small = |t: &str, c: Color32| egui::Button::new(egui::RichText::new(t).size(12.0).color(c)).fill(Color32::from_black_alpha(130)).min_size(egui::vec2(18.0, 18.0));
        let (on, off) = (Color32::from_gray(235), Color32::from_gray(120));
        ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::right_to_left(egui::Align::Center)).id_salt(("viewer.buttons", n)), |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.spacing_mut().button_padding = egui::vec2(3.0, 1.0);
            if ui.add(small("×", off)).on_hover_text("Close this image").clicked() {
                self.clear(n);
                return;
            }
            let linked = self.windows[n].linked;
            if ui.add(small(if linked { "L" } else { "–" }, if linked { ACCENT } else { WARN })).on_hover_text(if linked { "Linked with the others: click to let it go its own way (L)" } else { "Not linked: click to bring it to the others (L)" }).clicked() {
                self.set_linked(n, !linked);
            }
            for (t, p) in [("C", Plane::Coronal), ("S", Plane::Sagittal), ("A", Plane::Axial)] {
                if ui.add(small(t, if self.windows[n].plane == p { on } else { off })).on_hover_text(p.label()).clicked() {
                    self.turn(n, p);
                }
            }
        });
        // How it lies to the active window's image: said where it matters.
        let mut below = rect.right_top() + egui::vec2(-6.0, 26.0);
        let over = self.windows[n].over.as_ref().zip(self.windows[n].image.as_ref()).filter(|(o, b)| self.space.relation(o, b) == Relation::Rough).map(|_| ("overlay not registered".to_string(), true));
        for (text, warn) in self.lies(n).into_iter().chain(over) {
            let c = if warn { WARN } else { Color32::from_gray(170) };
            let r = ui.painter().text(below, Align2::RIGHT_TOP, text, FontId::proportional(11.5), c);
            below.y = r.bottom() + 1.0;
        }
        if self.windows[n].apart.length() > 0.05 && self.windows[n].linked {
            let row = Rect::from_min_size(below + egui::vec2(-150.0, 0.0), egui::vec2(150.0, 20.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::right_to_left(egui::Align::Center)).id_salt(("viewer.apart", n)), |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.add(small("Together", on)).on_hover_text("Back to where the others are").clicked() {
                    self.bring_together(n);
                }
                if ui.add(small("Use as placement", on)).on_hover_text("This is how the scans lie: take it as this scan's placement (⌘Z takes it back)").clicked() {
                    self.place_as_held(n);
                }
            });
        }
    }

    fn window_menu(&mut self, ui: &mut egui::Ui, n: usize) {
        for p in [Plane::Axial, Plane::Sagittal, Plane::Coronal] {
            if ui.selectable_label(self.windows[n].plane == p, p.label()).clicked() {
                self.turn(n, p);
                ui.close();
            }
        }
        ui.separator();
        if let Some((vol, _)) = self.windows[n].placed_image(&self.images, &self.space) {
            let before = self.windows[n].state.as_ref().map(|s| s.window);
            if let Some(state) = self.windows[n].state.as_mut() {
                ui.menu_button("Window", |ui| layers::window_menu(ui, state, &vol));
            }
            if self.windows[n].state.as_ref().map(|s| s.window) != before {
                self.share_window(n);
            }
        }
        if self.windows[n].over.is_some() {
            if ui.button("Swap the two images").on_hover_text("The one over the other goes underneath").clicked() {
                self.swap_layers(n);
                ui.close();
            }
            if ui.button("Take the overlay off").clicked() {
                self.windows[n].uncover();
                self.let_go();
                ui.close();
            }
        }
        if ui.button("Close").clicked() {
            self.clear(n);
            ui.close();
        }
    }

    /// Images of the same kind get window `n`'s window / level, when that is linked.
    fn share_window(&mut self, n: usize) {
        if !self.links.window || !self.windows[n].linked {
            return;
        }
        let kind = |w: &Window| w.image.as_ref().and_then(|k| self.images.get(k)).map(|o| header(&o.image.volume, "Series", "Modality").to_string());
        let (Some(window), of) = (self.windows[n].state.as_ref().map(|s| s.window), kind(&self.windows[n])) else { return };
        let same: Vec<usize> = (0..self.windows.len()).filter(|&i| i != n && self.windows[i].linked && kind(&self.windows[i]) == of).collect();
        for i in same {
            if let Some(s) = &mut self.windows[i].state {
                s.window = window;
            }
        }
    }

    /// Where a dragged image would go, and where it is dropped.
    fn drops(&mut self, ui: &egui::Ui, shown: &[(usize, Rect)]) {
        let ctx = ui.ctx();
        let Some(image) = egui::DragAndDrop::payload::<ImageRef>(ctx) else { return };
        let Some(p) = ctx.input(|i| i.pointer.latest_pos()) else { return };
        let target = shown.iter().find(|(_, r)| r.contains(p)).map(|s| s.0);
        let painter = ui.painter();
        for &(n, _) in shown {
            let w = &self.windows[n];
            let corner = overlay_corner(w.rect);
            if w.image.is_none() {
                if target == Some(n) {
                    painter.rect(w.rect, 0.0, ACCENT.gamma_multiply(0.15), Stroke::new(2.0, ACCENT), egui::StrokeKind::Inside);
                }
                continue;
            }
            let on_corner = target == Some(n) && corner.contains(p);
            let (whole, part) = (target == Some(n) && !on_corner, on_corner);
            if whole {
                painter.rect(w.rect, 0.0, ACCENT.gamma_multiply(0.15), Stroke::new(2.0, ACCENT), egui::StrokeKind::Inside);
                let text = if image.from.is_some() { "Change places" } else { "Replace" };
                painter.text(w.rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(20.0), Color32::WHITE);
            }
            painter.rect(corner, 4.0, if part { ACCENT.lerp_to_gamma(Color32::BLACK, 0.45) } else { Color32::from_black_alpha(225) }, Stroke::new(if part { 2.5 } else { 1.0 }, ACCENT), egui::StrokeKind::Inside);
            painter.text(corner.center(), Align2::CENTER_CENTER, "Lay over this image", FontId::proportional(13.0), Color32::WHITE);
        }
        if image.from.is_some() {
            painter.text(p + egui::vec2(14.0, 6.0), Align2::LEFT_TOP, title(&image), FontId::proportional(12.0), Color32::WHITE);
        }
        ctx.request_repaint();
        if !ctx.input(|i| i.pointer.any_released()) {
            return;
        }
        egui::DragAndDrop::clear_payload(ctx);
        let Some(n) = target else { return };
        self.message = None;
        let has_image = self.windows[n].image.is_some();
        match image.from {
            Some(from) if from == n => {}
            _ if has_image && overlay_corner(self.windows[n].rect).contains(p) => self.lay_over(n, (*image).clone()),
            Some(from) => {
                self.windows.swap(from, n);
                self.active = n;
            }
            None => {
                self.show(n, (*image).clone());
                self.active = n;
            }
        }
    }

    fn run_script_step(&mut self, step: &str) {
        let (cmd, arg) = step.split_once(':').unwrap_or((step, ""));
        match cmd {
            "view.studies" => self.navigator = arg != "off",
            "view.grid" => {
                if let Some((Ok(r), Ok(c))) = arg.split_once('x').map(|(r, c)| (r.parse(), c.parse())) {
                    self.set_grid(r, c);
                }
            }
            "view.hang" => match arg {
                "series" => self.wants_studies = Some(Hang::Series),
                "prior" => self.wants_studies = Some(Hang::Prior),
                "planes" => self.three_planes(),
                _ => log::warn!("bad step {step}"),
            },
            "view.print" => {
                for n in self.visible() {
                    let w = &self.windows[n];
                    let name = |k: &Option<ImageKey>| k.as_ref().and_then(|k| self.images.get(k)).map_or("-".into(), |o| title(&o.image));
                    if let Some(k) = &w.over {
                        println!("[viewer] {n} over: {:.4}", self.space.pose(k));
                    }
                    println!("[viewer] {n}{} {} + {} {} at {:?} apart {:.1} {:?}", if n == self.active { "*" } else { "" }, name(&w.image), name(&w.over), w.plane.label(), w.at(&self.images, &self.space).map(|p| (p * 10.0).round() / 10.0), w.apart.length(), self.lies(n));
                }
            }
            _ => log::warn!("unknown viewer step {step}"),
        }
    }
}

/// The values at voxel `v` and where that is, for the status bar.
fn reading(vol: &mm_volume::load::LoadedVolume, state: &polymix_imaging::ViewState, v: DVec3) -> String {
    let inside = |v: DVec3, d: [usize; 3]| (0..3).all(|a| v[a] >= 0.0 && (v[a] as usize) < d[a]);
    let say = |x: f32| if x.fract() == 0.0 { format!("{x:.0}") } else { format!("{x:.3}") };
    let at = v.round();
    let mut out = String::new();
    if inside(at, vol.dims) {
        let w = vol.geometry.world(at);
        out = format!("value {} · R {:.1}  A {:.1}  S {:.1} mm", say(vol.get(at.x as usize, at.y as usize, at.z as usize)), w.x, w.y, w.z);
    }
    if let Some(p) = state.fusion.as_ref().and_then(|f| f.placed.as_ref()) {
        let u = p.to_voxel.transform_point3(v).round();
        if inside(u, p.volume.dims) {
            out += &format!(" · over it: {}", say(p.volume.get(u.x as usize, u.y as usize, u.z as usize)));
        }
    }
    out
}

/// The part of a window where a dropped image is laid over the one there: its name's corner.
fn overlay_corner(rect: Rect) -> Rect {
    Rect::from_min_size(rect.min, CORNER.min(rect.size() * egui::vec2(0.55, 0.4))).shrink(3.0)
}

/// Where a linear function is zero in `r`, by its values at three corners.
fn zero_line(r: Rect, lt: f32, rt: f32, lb: f32) -> Option<[Pos2; 2]> {
    let (dx, dy) = (rt - lt, lb - lt);
    let rb = rt + lb - lt;
    let corners = [(r.left_top(), lt), (r.right_top(), rt), (r.right_bottom(), rb), (r.left_bottom(), lb)];
    if dx.abs().max(dy.abs()) < 1e-6 {
        return None;
    }
    let mut ends = Vec::new();
    for k in 0..4 {
        let ((p, a), (q, b)) = (corners[k], corners[(k + 1) % 4]);
        if (a <= 0.0) != (b <= 0.0) {
            ends.push(p + (q - p) * (a / (a - b)));
        }
    }
    (ends.len() == 2).then(|| [ends[0], ends[1]])
}

impl Workspace for ViewerWorkspace {
    fn name(&self) -> &'static str {
        "Viewer"
    }

    fn tick(&mut self, ctx: &egui::Context, active: bool) {
        let front = self.windows[self.active].image.clone();
        self.images.tick(ctx, &|k| front.as_ref() == Some(k));
        self.poll_register();
        self.dialog_answers(ctx);
        if active && !self.images.busy() && self.register.running.is_none() {
            if let Some(step) = self.script.pop_front() {
                self.run_script_step(&step);
                ctx.request_repaint();
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let flag = |b: bool| if b { "1" } else { "0" }.to_string();
        storage.set_string("viewer.rows", self.rows.to_string());
        storage.set_string("viewer.columns", self.columns.to_string());
        storage.set_string("viewer.link_zoom", flag(self.links.zoom));
        storage.set_string("viewer.link_window", flag(self.links.window));
        storage.set_string("viewer.crosshair", flag(self.crosshair));
        storage.set_string("viewer.protocols", serde_json::Value::Array(self.protocols.iter().map(Protocol::to_json).collect()).to_string());
    }

    fn script_push(&mut self, step: String) {
        self.script.push_back(step);
    }

    fn script_idle(&self) -> bool {
        self.script.is_empty() && !self.images.busy() && self.register.running.is_none() && self.wants_studies.is_none()
    }
}

impl ViewerWorkspace {
    fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.keys(&ctx);
        egui::Panel::top("viewer.toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("viewer.status").show(ui, |ui| self.status(ui));
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::from_gray(20))).show(ui, |ui| self.grid(ui));
        self.naming_window(&ctx);
    }
}

#[cfg(test)]
mod tests;

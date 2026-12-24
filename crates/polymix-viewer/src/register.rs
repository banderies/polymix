//! Registering one scan to another in the Viewer.
//!
//! One is moved and the other is the reference, which stays where it is with every window that
//! shows it. In a window with an overlay the image underneath is the reference, unless the user
//! chooses otherwise.

use crate::space::{How, Relation, Rough};
use crate::{say_mm, ViewerWorkspace, WARN};
use glam::{DMat4, DVec3};
use mm_image::{ImageFit, ImagePair, ImageParams, Measure};
use polymix_imaging::image_ref::ImageKey;
use polymix_workspace::file_dialog;
use polymix_workspace::jobs::{with_progress, Job};

const SAVE: &str = "viewer.save_tfm";
const LOAD: &str = "viewer.load_tfm";
/// How far an arrow key moves the image with Move (mm), and with ⇧.
const NUDGE: [f64; 2] = [0.5, 5.0];
/// Another placement that scores this share of the best one, this far away (mm), leaves doubt.
const RIVAL: (f64, f64) = (0.9, 3.0);

pub(crate) struct Running {
    job: Job<ImageFit>,
    moving: ImageKey,
    reference: ImageKey,
    alone: bool,
    measure: Measure,
}

pub(crate) struct Register {
    pub open: bool,
    /// The scan moved and the one it is registered to.
    pub pair: Option<(ImageKey, ImageKey)>,
    /// What the pair was proposed for: another active window, or other images in it, propose
    /// their own.
    proposed_for: Option<(usize, Option<ImageKey>, Option<ImageKey>)>,
    /// The user chose the pair: it stays when another window is used, unless that has an overlay.
    pub chosen: bool,
    /// Move the scan without the others of its frame of reference.
    pub alone: bool,
    /// Left drags in the active window move the image.
    pub moving: bool,
    pub measure: Measure,
    /// Look for the fit far from where the scan lies now.
    pub search: bool,
    pub running: Option<Running>,
    /// The point the drag was at (world of the image underneath).
    drag: Option<DVec3>,
}

impl Default for Register {
    fn default() -> Self {
        Self { open: false, pair: None, proposed_for: None, chosen: false, alone: false, moving: false, measure: Measure::MutualInformation, search: true, running: None, drag: None }
    }
}

/// `step` turned about `centre` around `normal`, from one point to another.
fn turn(centre: DVec3, normal: DVec3, from: DVec3, to: DVec3) -> Option<DMat4> {
    let flat = |p: DVec3| (p - centre) - normal * (p - centre).dot(normal);
    let (a, b) = (flat(from), flat(to));
    if a.length() < 1.0 || b.length() < 1.0 {
        return None;
    }
    let angle = normal.dot(a.cross(b)).atan2(a.dot(b));
    Some(DMat4::from_translation(centre) * DMat4::from_axis_angle(normal, angle) * DMat4::from_translation(-centre))
}

impl ViewerWorkspace {
    /// The registration row is shown: it was asked for, or a window has an overlay. (Whichever
    /// window is active: the windows must not move when another is clicked.)
    pub(crate) fn registering(&self) -> bool {
        self.register.open || self.visible().any(|n| self.windows[n].over.is_some())
    }

    /// The window the row is about: the active one, or if that has no overlay, one that does.
    fn registered_window(&self) -> usize {
        let over = |&n: &usize| self.windows[n].over.is_some();
        Some(self.active).filter(over).or_else(|| self.visible().find(over)).unwrap_or(self.active)
    }

    /// Propose what to register to what, when another window or image became the active one.
    pub(crate) fn propose_pair(&mut self) {
        let n = self.registered_window();
        let w = &self.windows[n];
        let now = (n, w.image.clone(), w.over.clone());
        let open = self.register.pair.as_ref().is_some_and(|(a, b)| self.images.get(a).is_some() && self.images.get(b).is_some());
        let same = self.register.proposed_for.as_ref() == Some(&now);
        // (Without a pair: another image may have been opened since.)
        if open && (same || (self.register.chosen && w.over.is_none())) {
            return;
        }
        self.register.chosen = false;
        self.register.pair = match (&w.image, &w.over) {
            (Some(base), Some(over)) => Some((over.clone(), base.clone())),
            (Some(image), None) => {
                // The first other scan that is not of its frame of reference, or any.
                let others: Vec<&ImageKey> = self.visible().filter_map(|n| self.windows[n].image.as_ref()).filter(|k| *k != image).collect();
                others.iter().find(|k| self.space.relation(k, image) != Relation::Same).or(others.first()).map(|k| (image.clone(), (*k).clone()))
            }
            _ => None,
        };
        self.register.search = self.register.pair.as_ref().is_none_or(|(a, b)| self.space.relation(a, b) == Relation::Rough);
        (self.register.alone, self.register.moving, self.register.drag) = (false, false, None);
        self.register.proposed_for = Some(now);
    }

    fn name_of(&self, k: &ImageKey) -> String {
        self.images.get(k).map_or_else(String::new, |o| crate::title(&o.image))
    }

    /// The open images that move with `k` when its frame does.
    fn along_with(&self, k: &ImageKey) -> Vec<String> {
        let f = self.space.frame_of(k);
        self.images.iter().filter(|o| o.key != *k && f.is_some() && self.space.frame_of(&o.key) == f).map(|o| crate::title(&o.image)).collect()
    }

    /// Place `moving` on `reference`; its windows are held no farther from the others.
    pub(crate) fn place(&mut self, moving: &ImageKey, reference: &ImageKey, pose: DMat4, how: How, alone: bool, new_step: bool) {
        self.space.register(moving, reference, pose, how, alone, new_step);
        let f = self.space.frame_of(moving);
        for w in &mut self.windows {
            if w.image.as_ref().is_some_and(|k| self.space.frame_of(k) == f) {
                w.apart = DVec3::ZERO;
            }
        }
    }

    pub(crate) fn start_register(&mut self, ctx: &egui::Context) -> Result<(), String> {
        let (m, r) = self.register.pair.clone().ok_or("Choose what to register to what")?;
        if m == r {
            return Err("Choose another reference: a scan cannot be registered to itself".into());
        }
        let (Some(mv), Some(rv)) = (self.images.volume(&m), self.images.volume(&r)) else { return Err("Wait for both images to load".into()) };
        let (start, measure, search) = (self.space.between(&m, &r), self.register.measure, self.register.search);
        let job = Job::spawn("Registering", ctx.clone(), move |progress| {
            let pair = with_progress(progress, 0.0, 0.2, |p| ImagePair::new(&rv, &mv, p))?;
            with_progress(progress, 0.2, 0.8, |p| pair.register(measure, start, &ImageParams { search, ..Default::default() }, p))
        });
        self.register.running = Some(Running { job, moving: m, reference: r, alone: self.register.alone, measure });
        Ok(())
    }

    pub(crate) fn poll_register(&mut self) {
        let Some(result) = self.register.running.as_ref().and_then(|r| r.job.poll()) else { return };
        let r = self.register.running.take().expect("just polled");
        match result {
            Ok(fit) => {
                let (m, to) = (self.name_of(&r.moving), self.name_of(&r.reference));
                self.place(&r.moving, &r.reference, fit.pose, How::Images(r.measure.label()), r.alone, true);
                let mut doubt = String::new();
                if let Some(o) = fit.rival.filter(|o| o.share > RIVAL.0 && o.apart_mm > RIVAL.1) {
                    doubt += &format!(" Another placement, {:.0} mm away, fits nearly as well.", o.apart_mm);
                }
                if fit.overlap < 0.6 {
                    doubt += &format!(" Only {:.0} % of the smaller scan lies in the other.", fit.overlap * 100.0);
                }
                let warn = !doubt.is_empty();
                self.say(format!("Registered {m} to {to}.{doubt} Check it with the slider; ⌘Z takes it back."), warn);
                self.register.search = false;
            }
            Err(e) if e.to_string() == "cancelled" => {}
            Err(e) => self.say(format!("Registration failed: {e:#}"), true),
        }
    }

    /// Move's drag in window `n` (`at`: voxel of its image under the pointer; `None`: let go).
    pub(crate) fn move_drag(&mut self, n: usize, at: Option<DVec3>, turning: bool) {
        let (Some(at), Some((base, _))) = (at, self.windows[n].placed_image(&self.images, &self.space)) else {
            self.register.drag = None;
            return;
        };
        let at = base.geometry.world(at);
        // (The step is remembered at the first movement, not at the press.)
        let Some(from) = self.register.drag.filter(|f| *f != at) else {
            self.register.drag.get_or_insert(at);
            return;
        };
        let first = !self.register_dragging;
        let step = if turning {
            let c = self.windows[n].state.as_ref().map_or(from, |s| base.geometry.world(s.cursor));
            let normal = crate::link::normal(&base, DMat4::IDENTITY, self.windows[n].plane);
            turn(c, normal, from, at)
        } else {
            Some(DMat4::from_translation(at - from))
        };
        if let Some(step) = step {
            self.register_dragging = true;
            self.step_overlay(n, step, first);
        }
        self.register.drag = Some(at);
    }

    /// The picture over window `n`'s image moves by `step` (world of the image underneath) as
    /// seen there, whichever of the two is the one registered.
    fn step_overlay(&mut self, n: usize, step: DMat4, new_step: bool) {
        let (Some(base), Some(over)) = (self.windows[n].image.clone(), self.windows[n].over.clone()) else { return };
        let to = step * self.space.between(&over, &base);
        let alone = self.register.alone;
        match &self.register.pair {
            Some((m, _)) if *m == base => self.place(&base, &over, to.inverse(), How::ByHand, alone, new_step),
            _ => self.place(&over, &base, to, How::ByHand, alone, new_step),
        }
    }

    /// An arrow key with Move on.
    pub(crate) fn nudge(&mut self, across: f64, down: f64, far: bool) {
        let n = self.active;
        let Some((base, _)) = self.windows[n].placed_image(&self.images, &self.space) else { return };
        let a = mm_volume::slice::plane_axes(&base.geometry, self.windows[n].plane);
        let dirs = base.geometry.directions();
        let sign = |flip: bool| if flip { -1.0 } else { 1.0 };
        let by = (dirs[a.across] * sign(a.flip_across) * across + dirs[a.down] * sign(a.flip_down) * down) * NUDGE[far as usize];
        self.step_overlay(n, DMat4::from_translation(by), true);
    }

    /// Move is for the active window's two images.
    pub(crate) fn can_move(&self) -> bool {
        let w = &self.windows[self.active];
        w.over.is_some() && w.state.as_ref().is_some_and(|s| s.fusion.is_some()) && self.register.pair.as_ref().is_some_and(|(a, b)| w.shows(a) && w.shows(b))
    }

    /// Take the distance a window is held from the others as its scan's placement on the
    /// reference.
    pub(crate) fn place_as_held(&mut self, n: usize) {
        let (Some(k), apart) = (self.windows[n].image.clone(), self.windows[n].apart) else { return };
        let reference = self.register.pair.as_ref().filter(|(m, r)| *m == k && *r != k).map(|(_, r)| r.clone()).or_else(|| {
            let others: Vec<ImageKey> = self.visible().filter(|&i| i != n && self.windows[i].linked).filter_map(|i| self.windows[i].image.clone()).filter(|o| *o != k).collect();
            others.iter().find(|o| self.space.relation(o, &k) != Relation::Same).or(others.first()).cloned()
        });
        let Some(reference) = reference else { return self.say("There is no other scan to place it on".into(), true) };
        let to = self.space.pose(&reference).inverse() * DMat4::from_translation(-apart) * self.space.pose(&k);
        self.place(&k, &reference, to, How::ByHand, self.register.alone && self.register.pair.as_ref().is_some_and(|(m, _)| *m == k), true);
        self.say(format!("Placed {} on {} as it was held", self.name_of(&k), self.name_of(&reference)), false);
    }

    /// The row under the toolbar.
    pub(crate) fn register_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.propose_pair();
        let n = self.registered_window();
        // The overlay: how it is shown.
        if let Some(f) = self.windows[n].state.as_mut().and_then(|s| s.fusion.as_mut()) {
            if !polymix_imaging::layers::fusion_controls(ui, "viewer", f) {
                self.windows[n].uncover();
                self.let_go();
            }
        }
        let names: Vec<(ImageKey, String)> = self.images.iter().map(|o| (o.key.clone(), crate::title(&o.image))).collect();
        ui.horizontal_wrapped(|ui| {
            let Some((mut m, mut r)) = self.register.pair.clone() else {
                ui.weak("Register: show two different scans, in two windows or one over the other");
                return;
            };
            let choose = |ui: &mut egui::Ui, id: &str, k: &mut ImageKey, tip: &str| {
                let now = names.iter().find(|n| n.0 == *k).map_or("", |n| n.1.as_str());
                egui::ComboBox::from_id_salt(("viewer.register", id)).selected_text(now).width(190.0).truncate().show_ui(ui, |ui| {
                    for (key, name) in &names {
                        ui.selectable_value(k, key.clone(), name);
                    }
                })
                .response
                .on_hover_text(tip);
            };
            ui.label(egui::RichText::new("Register").strong());
            choose(ui, "moving", &mut m, "The scan that is moved");
            ui.label("to");
            choose(ui, "reference", &mut r, "The reference: it stays where it is, with every window that shows it");
            if ui.small_button("⇄").on_hover_text("The other way round: move the reference instead").clicked() {
                std::mem::swap(&mut m, &mut r);
            }
            if self.register.pair.as_ref() != Some(&(m.clone(), r.clone())) {
                self.register.search = self.space.relation(&m, &r) == Relation::Rough;
                (self.register.alone, self.register.moving) = (false, false);
                self.register.pair = Some((m.clone(), r.clone()));
                self.register.chosen = true;
            }
            ui.separator();
            // What moves along.
            let along = self.along_with(&m);
            if self.space.moves_together(&m, &r) && !along.is_empty() {
                let mut whole = !self.register.alone;
                ui.checkbox(&mut whole, format!("with {} more of its examination", along.len())).on_hover_text(format!("They have the same frame of reference, so they move together:\n{}\nOff: this scan alone is moved", along.join("\n")));
                self.register.alone = !whole;
            }
            if let Some(run) = &self.register.running {
                ui.add(egui::ProgressBar::new(run.job.progress()).desired_width(140.0).text("Registering…"));
                if ui.button("Cancel").clicked() {
                    self.register.running = None;
                }
            } else {
                let ready = m != r && self.images.volume(&m).is_some() && self.images.volume(&r).is_some();
                if ui.add_enabled(ready, egui::Button::new("Automatic")).on_hover_text("Register by the images (shift and turn), in the background").clicked() {
                    if let Err(e) = self.start_register(&ctx) {
                        self.say(e, true);
                    }
                }
                egui::ComboBox::from_id_salt("viewer.measure").selected_text(self.register.measure.label()).width(130.0).show_ui(ui, |ui| {
                    for x in Measure::ALL {
                        ui.selectable_value(&mut self.register.measure, x, x.label());
                    }
                })
                .response
                .on_hover_text("How the fit is measured. Mutual information: scans of different kinds. Correlation: of the same kind. Edges, or Bright vessels: where those two fail");
                ui.checkbox(&mut self.register.search, "Search").on_hover_text("Also look far from where the scan lies now. Off: refine where it lies");
            }
            let can = self.can_move();
            self.register.moving &= can;
            ui.add_enabled_ui(can, |ui| {
                ui.toggle_value(&mut self.register.moving, "Move")
                    .on_hover_text("In this window: left drag moves the image over the other, ⇧ + left drag turns it about the crosshair, arrow keys nudge it 0.5 mm (⇧: 5 mm). Esc puts Move away")
                    .on_disabled_hover_text("Lay one over the other first: drop it on the other's name");
            });
            if ui.add_enabled(self.space.can_undo(), egui::Button::new("↶").small()).on_hover_text("Undo the last placement (⌘Z)").clicked() {
                self.space.undo();
            }
            if ui.add_enabled(self.space.can_redo(), egui::Button::new("↷").small()).on_hover_text("Redo (⇧⌘Z)").clicked() {
                self.space.redo();
            }
            ui.menu_button("More ▾", |ui| self.register_menu(ui, &m, &r));
            // How they lie now: last, so that nothing moves when it changes.
            match self.space.relation(&m, &r) {
                _ if m == r => ui.colored_label(WARN, "the same scan"),
                Relation::Same => ui.weak("aligned by the scanner").on_hover_text("They have the same frame of reference: registering moves this scan alone, out of it"),
                Relation::Registered => {
                    let how = self.space.frame_of(&m).and_then(|f| self.space.frame(f).parent.clone()).map_or_else(|| "through another scan".to_string(), |(_, h)| match h {
                        How::Images(by) => format!("by the images ({})", by.to_lowercase()),
                        How::ByHand => "by hand".into(),
                        How::Given(by) => by,
                    });
                    ui.weak(format!("registered {how}"))
                }
                Relation::Rough => {
                    let rough = [&m, &r].into_iter().filter_map(|k| self.space.frame_of(k)).find_map(|f| self.space.frame(f).rough);
                    let tip = if rough == Some(Rough::Centres) { "They lie centre on centre: the scanners' positions do not overlap" } else { "They lie as their scanners put them, which differs from one examination to the next" };
                    ui.colored_label(WARN, "≈ not registered").on_hover_text(tip)
                }
            };
        });
    }

    fn register_menu(&mut self, ui: &mut egui::Ui, m: &ImageKey, r: &ImageKey) {
        let ctx = ui.ctx().clone();
        let volume = self.images.get(m).map(|o| o.image.volume.clone());
        if let Some(v) = volume.filter(|v| self.space.home(v).is_some()) {
            if ui.button("Back with its examination").on_hover_text("It was moved alone: put it back where its frame of reference has it").clicked() {
                self.space.rejoin(&v);
                ui.close();
            }
        }
        if ui.button("Reset").on_hover_text("Where it was when it was opened, not registered").clicked() {
            self.space.reset(m);
            ui.close();
        }
        ui.separator();
        if ui.button("Save transform…").on_hover_text("An ITK .tfm with the reference fixed (also for 3D Slicer, and Volumes' Two scans). The Viewer forgets placements when Polymix quits").clicked() {
            let safe = |s: String| s.chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { '_' }).collect::<String>();
            let mut d = file_dialog::FileDialog::new().set_title("Save the placement").set_file_name(format!("{} to {}.tfm", safe(self.name_of(m)), safe(self.name_of(r)))).add_filter("ITK transform (.tfm)", &["tfm"]);
            if let Some(dir) = self.images.get(m).and_then(|o| o.image.save_dir.clone()) {
                d = d.set_directory(dir);
            }
            self.dialog_pair = Some((m.clone(), r.clone()));
            file_dialog::save_file(&ctx, SAVE, d);
            ui.close();
        }
        if ui.button("Load transform…").on_hover_text("A .tfm made with the reference fixed").clicked() {
            self.dialog_pair = Some((m.clone(), r.clone()));
            file_dialog::pick_file(&ctx, LOAD, file_dialog::FileDialog::new().set_title("Placement").add_filter("ITK transform (.tfm)", &["tfm", "txt"]));
            ui.close();
        }
        ui.separator();
        let both = self.images.get(m).zip(self.images.get(r)).map(|(a, b)| (a.image.clone(), b.image.clone()));
        if ui.button("Open both in Volumes").on_hover_text("As its two scans, placed as here: to register them by segmented surfaces or centerlines, where the images alone do not do (MRI with cone-beam CT)").clicked() {
            if let Some((a, b)) = both {
                self.to_volumes = Some(crate::ToVolumes { first: b, second: Some((a, self.space.between(m, r))) });
            }
            ui.close();
        }
        let given = self.volumes_pair.as_ref().and_then(|(first, second, pose)| if (first, second) == (r, m) { Some(*pose) } else if (first, second) == (m, r) { Some(pose.inverse()) } else { None });
        if ui.add_enabled(given.is_some(), egui::Button::new("Take the placement from Volumes")).on_hover_text("As these two scans are placed in the Volumes tab now").on_disabled_hover_text("Volumes does not have these two scans open").clicked() {
            if let Some(pose) = given {
                self.place(m, r, pose, How::Given("in the Volumes tab".into()), self.register.alone, true);
            }
            ui.close();
        }
    }

    pub(crate) fn dialog_answers(&mut self, ctx: &egui::Context) {
        if let Some(path) = file_dialog::take(ctx, SAVE) {
            if let Some((m, r)) = self.dialog_pair.take() {
                self.save_transform(&path, &m, &r);
            }
        }
        if let Some(path) = file_dialog::take(ctx, LOAD) {
            if let Some((m, r)) = self.dialog_pair.take() {
                self.load_transform(&path, &m, &r);
            }
        }
    }

    pub(crate) fn save_transform(&mut self, path: &std::path::Path, m: &ImageKey, r: &ImageKey) {
        let t = mm_image::Transform { matrix: self.space.between(m, r).inverse() };
        match mm_image::write_itk_transform(path, &t) {
            Ok(()) => self.say(format!("Saved {}", path.file_name().unwrap_or_default().to_string_lossy()), false),
            Err(e) => self.say(format!("Saving the transform: {e:#}"), true),
        }
    }

    pub(crate) fn load_transform(&mut self, path: &std::path::Path, m: &ImageKey, r: &ImageKey) {
        match mm_image::read_itk_transform(path) {
            Ok(t) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                self.place(m, r, t.matrix.inverse(), How::Given("from a file".into()), self.register.alone, true);
                self.say(format!("Placed {} by {name}", self.name_of(m)), false);
            }
            Err(e) => self.say(format!("Reading the transform: {e:#}"), true),
        }
    }

    /// What window `n` says of how it lies to the active one's image, and whether to mind it.
    pub(crate) fn lies(&self, n: usize) -> Option<(String, bool)> {
        let w = &self.windows[n];
        let k = w.image.as_ref()?;
        if !w.linked {
            return Some(("not linked".into(), true));
        }
        if w.apart.length() > 0.05 {
            return Some((format!("held {} apart", say_mm(w.apart.length())), true));
        }
        let lead = self.windows[self.active].image.as_ref().filter(|l| *l != k)?;
        Some(match self.space.relation(k, lead) {
            Relation::Same => return None,
            Relation::Registered => ("registered".into(), false),
            Relation::Rough => ("≈ not registered".into(), true),
        })
    }
}

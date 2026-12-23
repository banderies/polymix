//! Pictures of the views, saved in the image's own folder or copied: the *Picture* menu, the
//! camera on each view, the P key, scripts and agents. How one is taken is in
//! [`polymix_imaging::snapshot`]; here is which view, of which scan, under which name.

use crate::{SegmentationWorkspace, Source, PLANES};
use egui::{Context, Rect};
use polymix_imaging::snapshot::{self, How, Request, Shown, Snapshots, Taken, Target};
use polymix_workspace::agent::Args;
use polymix_workspace::{file_dialog, pictures};
use std::path::PathBuf;

const DIALOG: &str = "segmentation.picture";
/// The 3D view's number; slice view k of scan n (0 or 1) is `3 n + k`. (`k` alone while one scan
/// is in the views.)
const IN_3D: usize = 6;
/// The vessel view's: the pane under the others, without its bar.
pub(crate) const VESSEL: usize = 7;

/// Takes patients' names out of a text (*Hide identifiers*).
pub(crate) type Mask = std::sync::Arc<dyn Fn(&str) -> String + Send + Sync>;

pub(crate) struct Pictures {
    pub snaps: Snapshots,
    /// Waits for the name chosen in Save as….
    asking: Option<Request>,
    /// What became of the last one.
    pub last: Option<Result<Taken, String>>,
    /// For the texts typed at measurements, and whether identifiers are hidden now.
    pub mask: Mask,
    pub hiding: bool,
}

impl Default for Pictures {
    fn default() -> Self {
        Self { snaps: Snapshots::default(), asking: None, last: None, mask: std::sync::Arc::new(|s| s.to_string()), hiding: false }
    }
}

impl SegmentationWorkspace {
    /// How texts typed in the images are shown: `mask` takes the patients' names out of them, and
    /// with `hiding` *Hide identifiers* is on. (Every frame, from the Browser workspace.)
    pub fn set_name_mask(&mut self, mask: Mask, hiding: bool) {
        (self.pictures.mask, self.pictures.hiding) = (mask, hiding);
    }

    /// Whether the views are being drawn for a picture.
    pub(crate) fn pictured(&self) -> bool {
        self.pictures.snaps.capturing()
    }

    /// Whether what is written and drawn over the images shows: as Space has it, or as the picture
    /// being taken is to have it.
    pub(crate) fn info_shown(&self) -> bool {
        self.pictures.snaps.info(self.info)
    }

    /// Whether the corners of the views are to be gone through: also for a picture of the images
    /// alone, in which nothing is there but the slider's place still takes the mouse.
    pub(crate) fn corners_shown(&self) -> bool {
        self.info || self.info_shown()
    }

    /// A picture of the images alone is being taken: not even what is being drawn shows.
    pub(crate) fn images_alone(&self) -> bool {
        self.pictured() && !self.info_shown()
    }

    /// The views on the screen, by their numbers.
    fn picture_views(&self) -> Vec<(usize, Rect)> {
        if self.volume.is_none() || self.state.is_none() {
            return Vec::new();
        }
        let slices: Vec<(usize, Rect)> = if self.side_by_side() {
            self.scans.pair.rects.iter().flatten().copied().enumerate().collect()
        } else {
            [0, 2, 3].map(|at| self.rects[at]).into_iter().enumerate().collect()
        };
        slices.into_iter().chain([(IN_3D, self.rects[1]), (VESSEL, self.pane.view)]).filter(|(_, r)| r.is_positive()).collect()
    }

    /// What a view is called ("scan 2 sagittal", "3D", "vessel").
    fn picture_name(&self, view: usize) -> String {
        match view {
            IN_3D => return "3D".into(),
            VESSEL => return "vessel".into(),
            _ => {}
        }
        let plane = PLANES[view % 3].label().to_lowercase();
        if self.side_by_side() { format!("scan {} {plane}", view / 3 + 1) } else { plane }
    }

    /// The scan a picture is of, for its name and folder: the one in the view (of the vessel:
    /// whose centerline it is); of all views side by side, scan 1.
    fn picture_source(&self, view: Option<usize>) -> Option<&Source> {
        let used = self.scans.editing_second as usize;
        let n = match view {
            Some(v) if v < IN_3D && self.side_by_side() => v / 3,
            None if self.side_by_side() => 0,
            Some(VESSEL) => self.vessel_scan(),
            _ => used,
        };
        if n == used { self.source.as_ref() } else { self.scans.other.as_ref()?.source.as_ref() }
    }

    /// Where a picture goes by itself: in the image's own folder, or nowhere when it has none.
    fn picture_path(&self, view: Option<usize>) -> Option<PathBuf> {
        let s = self.picture_source(view)?;
        Some(pictures::path(s.save_dir.as_ref()?, &s.label, &self.picture_suffix(view)))
    }

    fn picture_suffix(&self, view: Option<usize>) -> String {
        match view {
            None if self.side_by_side() => " side by side".into(),
            None => " views".into(),
            Some(IN_3D) => " 3D".into(),
            Some(VESSEL) => " vessel".into(),
            Some(v) => format!(" {}", PLANES[v % 3].label().to_lowercase()),
        }
    }

    /// Take a picture of `view` (`None`: all of them) for the user.
    fn take_picture(&mut self, ctx: &Context, view: Option<usize>, how: How) {
        let shown = self.picture_views();
        // (All there is may be one view.)
        let view = view.or(if let [(v, _)] = shown[..] { Some(v) } else { None });
        if shown.is_empty() || view.is_some_and(|v| shown.iter().all(|s| s.0 != v)) {
            return;
        }
        let what = view.map_or_else(|| "the views".into(), |v| format!("the {} view", self.picture_name(v)));
        let overlays = self.pictures.snaps.choice.alone.then_some(false);
        let subject = self.picture_subject();
        let request = |target, place: &str| Request { views: view.into_iter().collect(), overlays, target, what: what.clone(), place: place.into(), subject, agent: false };
        let path = self.picture_path(view);
        match (how, path) {
            (How::Copy, _) => self.pictures.snaps.ask(request(Target::Clipboard, "")),
            (How::Save, Some(path)) => self.pictures.snaps.ask(request(Target::File { path, overwrite: false }, " in the image's folder")),
            _ => {
                // (The panel asks before a file is replaced.)
                let name = pictures::name(self.picture_source(view).map_or("", |s| &s.label), &self.picture_suffix(view));
                self.pictures.asking = Some(request(Target::File { path: PathBuf::from(&name), overwrite: true }, ""));
                // (A test has nobody to answer it.)
                if !cfg!(test) {
                    let dialog = file_dialog::FileDialog::new().set_title("Save picture").set_file_name(name).add_filter("Picture (.png)", &["png"]);
                    file_dialog::save_file(ctx, DIALOG, dialog);
                }
            }
        }
    }

    /// Where Save as… said a picture is to go.
    pub(crate) fn picture_dialog_answers(&mut self, ctx: &Context) {
        if let Some(p) = file_dialog::take(ctx, DIALOG) {
            self.picture_to(p);
        }
    }

    fn picture_to(&mut self, path: PathBuf) {
        if let Some(r) = self.pictures.asking.take() {
            let path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) { path } else { PathBuf::from(format!("{}.png", path.display())) };
            self.pictures.snaps.ask(Request { target: Target::File { path, overwrite: true }, ..r });
        }
    }

    /// The *Picture* menu, for the toolbar.
    pub(crate) fn picture_menu(&mut self, ui: &mut egui::Ui) {
        let views: Vec<(usize, String)> = self.picture_views().into_iter().map(|(v, _)| (v, self.picture_name(v))).collect();
        if let Some(how) = snapshot::menu(ui, &views, &mut self.pictures.snaps.choice) {
            self.take_picture(ui.ctx(), self.pictures.snaps.choice.view, how);
        }
    }

    /// The camera at the right end of the bar `rect` under slice view `k` of the scan the
    /// workspace holds now. The rest of the bar.
    pub(crate) fn picture_button(&mut self, ui: &mut egui::Ui, k: usize, rect: Rect) -> Rect {
        let (rest, at) = rect.split_left_right_at_x(rect.right() - 26.0);
        let view = if self.side_by_side() { 3 * self.scans.editing_second as usize + k } else { k };
        if let Some(copy) = Self::picture_camera(ui, view, at.shrink2(egui::vec2(2.0, 1.0))) {
            self.take_picture(ui.ctx(), Some(view), if copy { How::Copy } else { How::Save });
        }
        rest
    }

    /// The camera of `view` in `at`: whether it was clicked, and with Shift (to copy).
    pub(crate) fn picture_camera(ui: &mut egui::Ui, view: usize, at: Rect) -> Option<bool> {
        let place = egui::UiBuilder::new().scope_id(egui::Id::unique(("segmentation.picture", view))).max_rect(at);
        ui.scope_builder(place, |ui| {
            ui.spacing_mut().interact_size.y = at.height() - 2.0;
            snapshot::button(ui)
        })
        .inner
    }

    /// P: a picture of the view under the pointer, or of all of them; with Shift it is copied.
    pub(crate) fn picture_keys(&mut self, ctx: &Context) {
        if let Some(copy) = snapshot::key(ctx) {
            let view = snapshot::pointed(ctx, self.picture_views());
            self.take_picture(ctx, view, if copy { How::Copy } else { How::Save });
        }
    }

    /// The views were drawn: go on with the picture being taken.
    pub(crate) fn drive_pictures(&mut self, ctx: &Context) {
        if let Some(copy) = self.view3d.picture.take() {
            self.take_picture(ctx, Some(IN_3D), if copy { How::Copy } else { How::Save });
        }
        if let Some(copy) = self.pane.picture.take() {
            self.take_picture(ctx, Some(VESSEL), if copy { How::Copy } else { How::Save });
        }
        if !self.pictures.snaps.busy() {
            return;
        }
        // (Side by side, thick slabs that follow are coarse until they have stood still.)
        let still = |view| match view {
            IN_3D => self.view3d.still(),
            // (Always drawn in full.)
            VESSEL => true,
            _ => !self.side_by_side() || self.drawn_in_full(ctx, view / 3, view % 3),
        };
        let shown: Vec<Shown> = self.picture_views().into_iter().map(|(view, rect)| Shown { view, rect, still: still(view) }).collect();
        let subject = self.picture_subject();
        self.pictures.snaps.drive(ctx, subject, &shown, pictures::agent_allowed(self.pictures.hiding));
    }

    /// Stands for the images in the views, and how they share them.
    fn picture_subject(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        let other = self.scans.other.as_deref();
        let [this, other] = [(self.volume.as_ref(), self.source.as_ref()), (other.and_then(|o| o.volume.as_ref()), other.and_then(|o| o.source.as_ref()))]
            // (Its name too: another image may be read to where one was that is closed.)
            .map(|(v, s)| (v.map(|v| std::sync::Arc::as_ptr(v) as usize), s.map(|s| (&s.name, &s.first_file))));
        // (Side by side each stays where it is, whichever is worked on.)
        let pair = if self.side_by_side() && self.scans.editing_second { [other, this] } else { [this, other] };
        (pair, self.side_by_side()).hash(&mut h);
        h.finish()
    }

    /// Say what became of the picture asked for. (Every frame, with the tab shown or not.)
    pub(crate) fn tick_pictures(&mut self, ctx: &Context) {
        let Some((request, r)) = self.pictures.snaps.tick(ctx) else { return };
        let who = if request.agent { "Agent: " } else { "" };
        self.pictures.last = Some(r.clone());
        match r {
            Ok(t) => self.say(format!("{who}{}", t.said), false),
            Err(e) => {
                log::warn!("picture: {e}");
                self.say(format!("{who}{e}"), true);
            }
        }
    }

    /// The word a picture of the 3D view cropped needs, where the controls that say so were.
    pub(crate) fn picture_note_3d(&self, ui: &egui::Ui, rect: Rect) {
        if self.pictured() && self.info_shown() && self.view3d.crop.is_on() {
            ui.painter_at(rect).text(rect.left_top() + egui::vec2(8.0, 6.0), egui::Align2::LEFT_TOP, "Cropped", egui::FontId::proportional(13.0), egui::Color32::from_gray(200));
        }
    }

    // ------------------------------------------------------------------ scripts and agents

    /// The view called `key` (of `scan` 1 or 2, side by side); `None` for all of them.
    fn picture_view(&self, key: &str, scan: Option<usize>) -> Result<Option<usize>, String> {
        let shown = self.picture_views();
        if shown.is_empty() {
            return Err("There is no image in the views".into());
        }
        let view = match key {
            "all" => return Ok(None),
            "3d" => IN_3D,
            "vessel" if shown.iter().all(|s| s.0 != VESSEL) => {
                return Err("The vessel view is not on the screen, or shows no vessel (vessel_view show, centerline)".into());
            }
            "vessel" => VESSEL,
            _ => {
                let k = PLANES.iter().position(|p| p.label().eq_ignore_ascii_case(key)).ok_or("view is axial, sagittal, coronal, 3d, vessel or all")?;
                let n = match scan {
                    _ if !self.side_by_side() => 0,
                    None => self.scans.editing_second as usize,
                    Some(n @ 1..=2) => n - 1,
                    Some(_) => return Err("scan is 1 or 2".into()),
                };
                3 * n + k
            }
        };
        if shown.iter().all(|s| s.0 != view) {
            return Err(format!("The {} view is not on the screen", self.picture_name(view)));
        }
        Ok(Some(view))
    }

    /// `seg.picture:<axial|sagittal|coronal|3d|vessel|all>[,alone][,scan1|scan2],<path|folder|clipboard>`
    /// (folder: where Save puts it).
    pub(crate) fn picture_step(&mut self, arg: &str, ctx: &Context) {
        let words: Vec<&str> = arg.split(',').map(str::trim).collect();
        let scan = words.iter().find_map(|w| w.strip_prefix("scan")).and_then(|n| n.parse().ok());
        let to = words.last().copied().unwrap_or_default();
        let r = self.picture_view(words[0], scan).and_then(|view| {
            let path = PathBuf::from(to);
            let target = match to {
                "clipboard" => Target::Clipboard,
                "folder" => Target::File { path: self.picture_path(view).ok_or("The image has no folder")?, overwrite: false },
                _ if path.is_absolute() => Target::File { path, overwrite: true },
                _ => return Err(format!("Where to put the picture? ({to})")),
            };
            let subject = self.picture_subject();
            self.pictures.snaps.ask(Request { views: view.into_iter().collect(), overlays: words.contains(&"alone").then_some(false), target, what: "the picture".into(), place: String::new(), subject, agent: false });
            ctx.request_repaint();
            Ok(())
        });
        if let Err(e) = r {
            log::warn!("seg.picture: {e}");
            self.say(e, true);
        }
    }

    /// The agents' action `picture`.
    pub(crate) fn picture_act(&mut self, a: &Args, ctx: &Context) -> Result<String, String> {
        pictures::agent_allowed(self.pictures.hiding)?;
        let view = self.picture_view(a.opt_str("view").unwrap_or("all"), a.opt_usize("scan"))?;
        let target = pictures::agent_target(a, self.picture_path(view))?.map_or(Target::Clipboard, |(path, overwrite)| Target::File { path, overwrite });
        let what = view.map_or_else(|| "the views".into(), |v| format!("the {} view", self.picture_name(v)));
        self.pictures.last = None;
        let subject = self.picture_subject();
        self.pictures.snaps.ask(Request { views: view.into_iter().collect(), overlays: a.opt_bool("overlays"), target, what: what.clone(), place: String::new(), subject, agent: true });
        ctx.request_repaint();
        Ok(format!("Taking a picture of {what}: app_wait, then segmentation_state (last_picture)"))
    }

    pub(crate) fn picture_state(&self) -> serde_json::Value {
        pictures::state(self.pictures.last.as_ref().map(|r| r.as_ref().map(|t| (t.file.as_deref(), t.size)).map_err(String::as_str)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::Look;
    use crate::pair::PairLayout;
    use egui::{pos2, vec2, Color32, Event, Key, Modifiers, PointerButton, Pos2, Shape};
    use glam::DVec3;
    use mm_volume::slice::Plane;
    use polymix_imaging::MeasureTool;
    use std::sync::Arc;

    const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2 { x: 1500.0, y: 900.0 } };

    /// The Volumes tab with two scans of the same vessels, drawn frame by frame, whose window's
    /// pictures the test gives.
    struct Rig {
        ws: SegmentationWorkspace,
        ctx: Context,
        time: f64,
        dirs: [PathBuf; 2],
        shapes: Vec<egui::epaint::ClippedShape>,
        /// What was over each part of the vessel view in the last picture taken.
        parts: Vec<(String, Vec<String>)>,
        asked: Vec<egui::ScreenshotCallback>,
        copied: Vec<egui::ColorImage>,
        /// Give each picture asked for in the next frame, as the window does.
        gives: bool,
        modifiers: Modifiers,
        /// Seconds from one frame to the next.
        step: f64,
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.dirs[0].parent().unwrap());
        }
    }

    impl Rig {
        fn new(look: Look) -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!("polymix-pictures-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
            let dirs = [root.join("Smith Jane one"), root.join("Smith Jane two")];
            let ctx = Context::default();
            let (mut ws, _) = crate::images::tests::two(&ctx);
            ws.look.look = look;
            // The names as Hide identifiers gives them, and the folders the scans are in.
            let sources = [ws.source.as_mut(), ws.scans.other.as_mut().and_then(|o| o.source.as_mut())];
            for (s, (label, dir)) in sources.into_iter().zip([("\u{2022}\u{2022}\u{2022} T1", &dirs[0]), ("\u{2022}\u{2022}\u{2022} CBCT", &dirs[1])]) {
                let s = s.expect("a scan");
                (s.name, s.label, s.save_dir) = ("Smith Jane".into(), label.into(), Some(dir.clone()));
            }
            ws.set_name_mask(Arc::new(|s| s.replace("Smith", "\u{2022}\u{2022}\u{2022}")), true);
            // Something of everything that is drawn over the images.
            ws.on_side(0, note_at_the_crosshair);
            ws.on_side(1, note_at_the_crosshair);
            let mut rig = Self { ws, ctx, time: 0.0, dirs, shapes: Vec::new(), parts: Vec::new(), asked: Vec::new(), copied: Vec::new(), gives: true, modifiers: Modifiers::NONE, step: 0.1 };
            rig.idle(4);
            rig
        }

        fn paired(layout: PairLayout) -> Self {
            let mut rig = Self::new(Look::Current);
            rig.ws.set_side_by_side(true).unwrap();
            rig.ws.scans.pair.show(layout, 0);
            // (Each in its own planes, where a distance can be drawn at its crosshair.)
            rig.ws.scans.pair.links.angle = false;
            rig.idle(4);
            for n in [0, 1] {
                rig.ws.on_side(n, |ws| {
                    (ws.measure.items, ws.markers) = (Vec::new(), Vec::new());
                    note_at_the_crosshair(ws);
                });
            }
            rig.idle(2);
            rig
        }

        /// The vessels of scan 1 segmented, with a centerline and a narrowing measured on it, and
        /// the vessel view open.
        fn vessel(mut self) -> Self {
            crate::scans::tests::segment_vessels(&mut self.ws);
            let ctx = self.ctx.clone();
            crate::scans::tests::act(&mut self.ws, &ctx, "centerline", serde_json::json!({"segment": "lumen"})).unwrap();
            self.ws.vessels.pick(0, mm_segment::PathStart::Root).unwrap();
            self.ws.sync_path();
            let length = self.ws.vessels.path.as_ref().unwrap().path.length();
            self.ws.add_mark(crate::vessel_marks::Kind::Narrowing, &[length * 0.5, length * 0.25, length * 0.75]).unwrap();
            self.ws.go_along(length * 0.4);
            self.ws.show_vessel(true);
            self.idle(4);
            self
        }

        fn part(&self, name: &str) -> Rect {
            self.ws.pane.rects.iter().find(|r| r.0 == name).unwrap_or_else(|| panic!("no {name} in {:?}", self.ws.pane.rects)).1
        }

        fn frame(&mut self, mut events: Vec<Event>) {
            self.time += self.step;
            events.insert(0, Event::ModifiersChanged(self.modifiers));
            let input = egui::RawInput { time: Some(self.time), screen_rect: Some(SCREEN), events, ..Default::default() };
            let (ctx, ws) = (self.ctx.clone(), &mut self.ws);
            let mut out = ctx.run_ui(input, |ui| {
                ws.tick_pictures(ui.ctx());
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
            if self.gives {
                for a in self.asked.drain(..) {
                    // (Each pixel says where in the window it is.)
                    let (w, h) = (SCREEN.width() as usize, SCREEN.height() as usize);
                    a.complete(Arc::new(egui::ColorImage::new([w, h], (0..w * h).map(|i| Color32::from_rgb((i % w / 8) as u8, (i / w / 4) as u8, 0)).collect())));
                }
            }
            for v in out.viewport_output.values_mut() {
                self.asked.extend(v.commands.drain(..).filter_map(|c| if let egui::ViewportCommand::Screenshot(s) = c { Some(s) } else { None }));
            }
            self.copied.extend(std::mem::take(&mut out.platform_output.commands).into_iter().filter_map(|c| if let egui::OutputCommand::CopyImage(i) = c { Some(i) } else { None }));
            self.shapes = std::mem::take(&mut out.shapes);
            out.drop_without_applying_deltas();
        }

        fn idle(&mut self, n: usize) {
            (0..n).for_each(|_| self.frame(vec![]));
        }

        fn key(&mut self, key: Key) {
            for pressed in [true, false] {
                self.frame(vec![Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: self.modifiers }]);
            }
        }

        fn click(&mut self, p: Pos2) {
            let press = |pressed, modifiers| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers };
            for e in [Event::PointerMoved(p), press(true, self.modifiers), press(false, self.modifiers)] {
                self.frame(vec![e]);
            }
        }

        fn texts(&self) -> Vec<(String, Rect)> {
            fn add(s: &Shape, out: &mut Vec<(String, Rect)>) {
                match s {
                    Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
                    Shape::Vec(v) => v.iter().for_each(|s| add(s, out)),
                    _ => {}
                }
            }
            let mut out = Vec::new();
            self.shapes.iter().for_each(|s| add(&s.shape, &mut out));
            out
        }

        fn find(&self, text: &str) -> Pos2 {
            // (The last: a menu is over the views.)
            self.texts().iter().rev().find(|t| t.0 == text).unwrap_or_else(|| panic!("no {text:?} in {:?}", self.texts())).1.center()
        }

        /// What is drawn over the image in `view`: all shapes there but the black behind it and
        /// the image itself.
        fn over(&self, view: Rect) -> Vec<String> {
            fn add(s: &Shape, view: Rect, out: &mut Vec<String>) {
                match s {
                    Shape::Noop => {}
                    Shape::Vec(v) => v.iter().for_each(|s| add(s, view, out)),
                    Shape::Rect(r) if r.stroke.is_empty() && r.rect.width() > 100.0 && r.rect.height() > 100.0 => {}
                    Shape::Text(t) => out.push(t.galley.text().to_string()),
                    Shape::Mesh(_) => {}
                    s if s.visual_bounding_rect().intersects(view) => out.push(format!("{s:?}").chars().take(60).collect()),
                    _ => {}
                }
            }
            let mut out = Vec::new();
            for s in self.shapes.iter().filter(|s| view.expand(1.0).contains_rect(s.clip_rect)) {
                add(&s.shape, view, &mut out);
            }
            out.retain(|t| t != "The 3D view needs the GPU renderer");
            out
        }

        /// Frames until the picture asked for is there, and the views in the frame it was taken
        /// in: what was over each.
        fn take(&mut self) -> Vec<(usize, Vec<String>)> {
            let mut over = Vec::new();
            for _ in 0..400 {
                self.idle(1);
                if !self.asked.is_empty() {
                    // (The window's picture is of the next frame.)
                    self.idle(1);
                    over = self.ws.picture_views().into_iter().map(|(v, r)| (v, self.over(r))).collect();
                    self.parts = self.ws.pane.rects.iter().skip(1).map(|(name, r)| (name.clone(), self.over(*r))).collect();
                }
                if !self.ws.pictures.snaps.busy() {
                    return over;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("no picture: {:?}", self.ws.message)
        }

        fn files(&self, n: usize) -> Vec<String> {
            let mut names: Vec<_> = std::fs::read_dir(self.dirs[n].join(pictures::FOLDER)).map(|d| d.map(|f| f.unwrap().file_name().into_string().unwrap()).collect()).unwrap_or_default();
            names.sort();
            names
        }

        fn rect(&self, view: usize) -> Rect {
            self.ws.picture_views().iter().find(|v| v.0 == view).expect("on the screen").1
        }

        fn said(&self) -> &str {
            self.ws.message.as_ref().map_or("", |m| &m.0)
        }
    }

    /// A distance with a patient's name typed at it, and a point placed, at the crosshair.
    fn note_at_the_crosshair(ws: &mut SegmentationWorkspace) {
        let (vol, c) = (ws.volume.clone().unwrap(), ws.state.as_ref().unwrap().cursor.round());
        for (plane, by, k) in [(Plane::Axial, DVec3::X, c.z), (Plane::Sagittal, DVec3::Y, c.x), (Plane::Coronal, DVec3::Z, c.y)] {
            let mut m = polymix_imaging::measure::measure(&vol, MeasureTool::Ruler, plane, k as usize, vec![c - by * 6.0, c + by * 6.0]);
            m.note = "Smith stenosis".into();
            ws.measure.items.push(m);
        }
        ws.markers.push(c);
    }

    fn size(r: Rect) -> [usize; 2] {
        [(r.max.x.round() - r.min.x.round()) as usize, (r.max.y.round() - r.min.y.round()) as usize]
    }

    #[test]
    fn the_images_alone_have_nothing_over_them_and_the_views_are_as_before() {
        for mpr in [false, true] {
            let mut r = Rig::new(Look::Current);
            r.ws.set_mpr(mpr);
            // The wipe's line between two images.
            r.ws.scans.look.compare = polymix_imaging::Compare::Wipe;
            r.idle(4);
            // An outline half drawn, and a point placed.
            r.ws.effect = Some(crate::Effect::Draw);
            r.idle(2);
            for by in [vec2(-60.0, -50.0), vec2(60.0, -50.0), vec2(0.0, 0.0)] {
                r.click(r.rect(0).center() + by);
                r.idle(5);
            }
            assert_eq!(r.ws.sketch.as_ref().map_or(0, |s| s.points.len()), 3);
            r.ws.markers.push(r.ws.state.as_ref().unwrap().cursor);
            r.idle(2);
            let (before, rects) = (r.over(r.rect(0)), r.ws.rects);
            assert!(before.len() > 12 && before.iter().any(|t| t.contains("\u{2022}\u{2022}\u{2022} stenosis")), "{before:?}");
            r.ws.pictures.snaps.choice.alone = true;
            r.modifiers = Modifiers::SHIFT;
            r.key(Key::P);
            let over = r.take();
            assert_eq!(over.iter().map(|o| o.0).collect::<Vec<_>>(), [0, 1, 2, IN_3D]);
            for (v, over) in over {
                assert!(over.is_empty(), "MPR {mpr}, view {v}: {over:?}");
            }
            assert!(r.ws.info && r.ws.rects == rects, "nothing moved, and Info is on");
            assert_eq!((r.copied.len(), r.copied[0].size), (1, size(rects[0])));
            assert_eq!(r.said(), format!("Copied the axial view · {} × {} pixels", size(rects[0])[0], size(rects[0])[1]));
            r.modifiers = Modifiers::NONE;
            r.idle(3);
            assert_eq!(r.over(r.rect(0)).len(), before.len(), "as before");
            // As shown, with Space on the images alone: the same.
            r.ws.pictures.snaps.choice.alone = false;
            r.ws.info = false;
            r.modifiers = Modifiers::SHIFT;
            r.key(Key::P);
            let texts = r.take().into_iter().flat_map(|o| o.1).filter(|t| t.contains("stenosis") || t.contains(" mm")).count();
            assert_eq!((texts, r.copied.len()), (0, 2));
        }
    }

    #[test]
    fn a_picture_as_shown_has_the_texts_but_nothing_for_the_mouse() {
        let mut r = Rig::new(Look::Current);
        r.ws.view3d.crop.bounds = Some(polymix_imaging::CropBox::whole(r.ws.volume.as_ref().unwrap()));
        r.idle(4);
        let at = r.rect(0).center();
        r.frame(vec![Event::PointerMoved(at)]);
        r.key(Key::P);
        let over = r.take();
        let axial = &over[0].1;
        for text in ["Axial", "1 · \u{2022}\u{2022}\u{2022} T1", "2 · \u{2022}\u{2022}\u{2022} CBCT", "R", "\u{2022}\u{2022}\u{2022} stenosis: 9.60 mm"] {
            assert!(axial.iter().any(|t| t == text), "{text}: {axial:?}");
        }
        assert!(!axial.iter().any(|t| t.ends_with(" %")), "no slider: {axial:?}");
        assert!(over.iter().all(|o| o.1.iter().all(|t| !t.contains("Smith"))));
        let in_3d = &over.last().unwrap().1;
        assert!(in_3d.iter().any(|t| t == "Cropped") && !in_3d.iter().any(|t| t == "Planes" || t.starts_with("Cropped ")), "{in_3d:?}");
        // In the image's own folder, without the folder in what is said or a name in the file's.
        assert_eq!(r.files(0), ["___ T1 axial.png"]);
        assert!(r.said().starts_with("Saved ___ T1 axial.png in the image's folder · "), "{}", r.said());
        let read = crate::picture::tests::read(&r.dirs[0].join(pictures::FOLDER).join("___ T1 axial.png"));
        assert_eq!(read, size(r.rect(0)));
        r.key(Key::P);
        r.take();
        assert_eq!(r.files(0), ["___ T1 axial 2.png", "___ T1 axial.png"]);
        assert!(r.copied.is_empty());
    }

    /// A PNG file's width and height.
    fn read(path: &std::path::Path) -> [usize; 2] {
        let b = std::fs::read(path).unwrap();
        assert_eq!(&b[..4], b"\x89PNG");
        [16, 20].map(|at| u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize)
    }

    #[test]
    fn side_by_side_each_scans_picture_goes_to_its_own_folder() {
        for layout in [PairLayout::Plane, PairLayout::PlaneAnd3d, PairLayout::Columns, PairLayout::Rows] {
            let mut r = Rig::paired(layout);
            let second = r.rect(3);
            r.frame(vec![Event::PointerMoved(second.center())]);
            r.key(Key::P);
            let over = r.take();
            let theirs = &over.iter().find(|o| o.0 == 3).unwrap().1;
            assert!(theirs.iter().any(|t| t.contains("CBCT")) && theirs.iter().any(|t| t.contains("stenosis")), "{layout:?}: {theirs:?}");
            assert!(over.iter().flat_map(|o| &o.1).all(|t| !t.contains("Smith") && !t.ends_with(" %")), "{layout:?}: {over:?}");
            assert_eq!((r.files(0).len(), r.files(1)), (0, vec!["___ CBCT axial.png".to_string()]), "{layout:?}");
            assert!(!r.ws.scans.editing_second, "the scan in use stays");
            // All of them: the images alone, both scans', and the one picture under scan 1's name.
            r.frame(vec![Event::PointerMoved(pos2(5.0, 5.0))]);
            r.ws.pictures.snaps.choice.alone = true;
            r.key(Key::P);
            for (v, over) in r.take() {
                assert!(over.is_empty(), "{layout:?}, view {v}: {over:?}");
            }
            assert_eq!(r.files(0), ["___ T1 side by side.png"], "{layout:?}");
            let all = r.ws.picture_views().iter().fold(Rect::NOTHING, |a, v| a.union(v.1));
            assert_eq!(read(&r.dirs[0].join(pictures::FOLDER).join("___ T1 side by side.png")), size(all), "{layout:?}");
        }
    }

    #[test]
    fn there_is_one_picture_menu_in_every_look_and_layout() {
        for look in Look::ALL {
            let mut r = Rig::new(look);
            for paired in [false, true] {
                r.ws.set_side_by_side(paired).unwrap();
                r.idle(3);
                assert_eq!(r.texts().iter().filter(|t| t.0 == "      ▾").count(), 1, "{look:?}, paired {paired}");
            }
        }
    }

    #[test]
    fn the_menu_stays_open_while_choosing_and_the_cameras_are_on_the_views() {
        for look in Look::ALL {
            let mut r = Rig::new(look);
            let rects = r.ws.rects;
            // (The text of the camera is its arrow.)
            let arrow = r.texts().iter().find(|t| t.0 == "      ▾").expect("the Picture menu").1.center();
            r.click(arrow);
            r.idle(3);
            r.click(r.find("Sagittal"));
            r.idle(2);
            r.click(r.find("Image alone"));
            r.idle(2);
            assert_eq!(r.ws.pictures.snaps.choice, snapshot::Choice { view: Some(1), alone: true }, "{look:?}");
            r.click(r.find("Copy"));
            for (v, over) in r.take() {
                assert!(over.is_empty(), "{look:?}, view {v}: {over:?}");
            }
            assert_eq!((r.copied.len(), r.copied[0].size), (1, size(rects[2])), "{look:?}: {}", r.said());
            // The pixels are that view's.
            assert_eq!(r.copied[0].pixels[0], Color32::from_rgb((rects[2].min.x.round() / 8.0) as u8, (rects[2].min.y.round() / 4.0) as u8, 0));
            r.idle(3);
            assert_eq!(r.ws.rects, rects, "{look:?}: the views have not moved");
            // The camera under the coronal view, with Shift. (Drawn over its bar, not under it.)
            let camera = r.rect(2).right_bottom() + vec2(-13.0, 11.0);
            let last = |is: &dyn Fn(&Shape) -> bool| r.shapes.iter().rposition(|s| is(&s.shape) && s.shape.visual_bounding_rect().contains(camera));
            assert!(last(&|s| matches!(s, Shape::Circle(_))) > last(&|s| matches!(s, Shape::Rect(b) if b.rect.width() > 100.0)), "{look:?}");
            r.modifiers = Modifiers::SHIFT;
            r.click(camera);
            r.take();
            assert_eq!((r.copied.len(), r.copied[1].size), (2, size(rects[3])), "{look:?}: {}", r.said());
            // And the one in the 3D view.
            let crop = r.texts().into_iter().find(|t| t.0 == "Crop ▾").expect("the 3D view's controls").1;
            r.modifiers = Modifiers::NONE;
            r.click(crop.right_center() + vec2(22.0, 0.0));
            r.take();
            assert_eq!(r.files(0), ["___ T1 3D.png"], "{look:?}: {}", r.said());
        }
    }

    #[test]
    fn an_image_without_a_folder_asks_where_and_nothing_is_written() {
        let mut r = Rig::new(Look::Current);
        r.ws.source.as_mut().unwrap().save_dir = None;
        r.ws.maximized = Some(1);
        r.idle(3);
        r.key(Key::P);
        r.idle(5);
        assert!(!r.ws.pictures.snaps.busy() && r.files(0).is_empty());
        assert!(matches!(&r.ws.pictures.asking, Some(Request { target: Target::File { path, .. }, .. }) if path == &PathBuf::from("___ T1 3D.png")), "the one view there is");
        let to = r.dirs[0].parent().unwrap().join("chosen");
        r.ws.picture_to(to.join("mine"));
        r.take();
        assert_eq!(read(&to.join("mine.png")), size(r.ws.rects[1]));
    }

    #[test]
    fn save_as_does_not_put_another_image_under_the_first_ones_name() {
        let mut r = Rig::new(Look::Current);
        let ctx = r.ctx.clone();
        r.ws.take_picture(&ctx, Some(0), How::SaveAs);
        r.idle(2);
        assert!(!r.ws.pictures.snaps.busy());
        // While the panel is open the other scan comes into the views.
        r.ws.switch_scan().unwrap();
        r.idle(2);
        let to = r.dirs[0].parent().unwrap().join("chosen");
        r.ws.picture_to(to.join("T1 axial.png"));
        r.take();
        assert!(r.said().contains("image changed") && !to.exists(), "{}", r.said());
    }

    #[test]
    fn the_marks_of_a_graph_are_in_the_picture_but_not_its_window() {
        for paired in [false, true] {
            let mut r = if paired { Rig::paired(PairLayout::Columns) } else { Rig::new(Look::Current) };
            r.ws.measure.show_profile(0);
            // (Its lowest value and its highest: an edge on both sides or not, the letters show.)
            r.ws.profile_step("seg.profile.edge", "50,bright");
            r.idle(3);
            let window = |r: &Rig| r.texts().iter().any(|t| t.0 == "Copy values");
            assert!(window(&r));
            r.ws.pictures.snaps.ask(Request { views: vec![0], overlays: None, target: Target::Clipboard, what: String::new(), place: String::new(), subject: r.ws.picture_subject(), agent: false });
            r.gives = false;
            r.idle(5);
            assert!(r.ws.pictured() && !window(&r), "paired {paired}");
            // (The letter at the line's end on its shadow. An A is also where the patient's front is.)
            let over = r.over(r.rect(0));
            assert_eq!(over.iter().filter(|t| *t == "B").count(), 2, "paired {paired}: {over:?}");
            r.gives = true;
            r.take();
            assert_eq!(r.copied.len(), 1);
            r.idle(3);
            assert!(window(&r), "it is back");
        }
    }

    #[test]
    fn clicks_on_what_is_not_drawn_in_a_picture_do_not_reach_the_views() {
        let mut r = Rig::new(Look::Current);
        r.ws.scans.look.compare = polymix_imaging::Compare::Blend;
        // (The image reaches under the slider.)
        r.ws.views[0].nav.zoom = 3.0;
        r.idle(3);
        r.gives = false;
        let camera = r.texts().into_iter().find(|t| t.0 == "Crop ▾").expect("the 3D view's controls").1.right_center() + vec2(22.0, 0.0);
        let value = r.texts().into_iter().filter(|t| t.0.ends_with(" %") && r.rect(0).contains_rect(t.1)).map(|t| t.1).next().expect("the slider's value");
        let slider = value.left_center() - vec2(40.0, 0.0);
        let state = |r: &Rig| (r.ws.state.as_ref().unwrap().cursor, r.ws.scans.look.fade, r.ws.maximized, r.ws.view3d.mode);
        let before = state(&r);
        for alone in [false, true] {
            r.ws.pictures.snaps.choice.alone = alone;
            // A double click on the camera, the second while the controls are away.
            r.step = 0.02;
            r.click(camera);
            assert!(r.ws.pictured());
            r.idle(1);
            r.click(camera);
            assert!(r.ws.pictured() && state(&r) == before, "alone {alone}: {:?}, before {before:?}", state(&r));
            r.step = 0.1;
            r.idle(5);
            r.click(slider);
            r.idle(1);
            assert!(r.ws.pictured() && state(&r) == before, "alone {alone}: {:?}, before {before:?}", state(&r));
            r.gives = true;
            r.take();
            r.gives = false;
            r.idle(6);
        }
        assert_eq!(r.files(0), ["___ T1 3D 2.png", "___ T1 3D.png"], "one for each double click");
        // A click elsewhere in the 3D view does as ever once it is over.
        r.click(slider);
        assert_ne!(state(&r).1, before.1);
    }

    #[test]
    fn what_was_said_is_masked_once_identifiers_are_hidden() {
        for look in Look::ALL {
            let mut r = Rig::new(look);
            let hide = r.ws.pictures.mask.clone();
            r.ws.set_name_mask(Arc::new(|s| s.to_string()), false);
            r.ws.source.as_mut().unwrap().label = "Smith T1".into();
            r.key(Key::P);
            r.take();
            r.idle(2);
            assert!(r.texts().iter().any(|t| t.0.contains("Saved Smith T1")), "{look:?}: {}", r.said());
            r.ws.set_name_mask(hide, true);
            r.ws.source.as_mut().unwrap().label = "\u{2022}\u{2022}\u{2022} T1".into();
            r.idle(2);
            assert!(r.texts().iter().any(|t| t.0.contains("Saved \u{2022}\u{2022}\u{2022} T1")) && r.texts().iter().all(|t| !t.0.contains("Smith")), "{look:?}");
        }
    }

    #[test]
    fn no_image_no_picture_and_another_tab_shown_is_told() {
        let ctx = Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.take_picture(&ctx, None, How::Copy);
        assert!(!ws.pictures.snaps.busy());
        // The scans switched over while it is taken: another image.
        let mut r = Rig::new(Look::Current);
        r.gives = false;
        r.key(Key::P);
        r.idle(1);
        r.ws.switch_scan().unwrap();
        r.idle(2);
        assert!(r.said().contains("image changed") && !r.ws.pictured(), "{}", r.said());
    }

    #[test]
    fn agents_take_pictures_only_while_names_are_hidden() {
        let mut r = Rig::paired(PairLayout::Columns);
        let act = |r: &mut Rig, args: serde_json::Value| match crate::agent::act(&mut r.ws, "picture", &args, &r.ctx.clone()) {
            polymix_workspace::agent::AgentReply::Now(a) => a,
            _ => panic!("answered at once"),
        };
        let mask: Mask = Arc::new(|s| s.to_string());
        r.ws.set_name_mask(mask.clone(), false);
        assert!(act(&mut r, serde_json::json!({})).unwrap_err().contains("Hide identifiers"));
        r.ws.set_name_mask(mask, true);
        assert!(act(&mut r, serde_json::json!({"view": "sagittal", "scan": 3})).is_err());
        assert!(act(&mut r, serde_json::json!({"view": "axial", "path": "a.png"})).unwrap_err().contains("absolute"));
        act(&mut r, serde_json::json!({"view": "sagittal", "scan": 2, "overlays": false})).unwrap();
        assert!(!polymix_workspace::Workspace::script_idle(&r.ws), "app_wait waits for it");
        assert!(r.take().iter().all(|o| o.1.is_empty()));
        assert_eq!(r.files(1), ["___ CBCT sagittal.png"]);
        let [w, h] = size(r.rect(4));
        assert_eq!(r.ws.picture_state(), serde_json::json!({"file": "___ CBCT sagittal.png", "copied": false, "width": w, "height": h}));
        assert!(r.said().starts_with("Agent: Saved "), "{}", r.said());
        // Identifiers shown again before it is taken: none.
        act(&mut r, serde_json::json!({"view": "sagittal", "scan": 2})).unwrap();
        r.idle(2);
        let mask = r.ws.pictures.mask.clone();
        r.ws.set_name_mask(mask.clone(), false);
        r.take();
        assert_eq!(r.files(1).len(), 1);
        assert!(r.ws.picture_state()["error"].as_str().is_some_and(|e| e.contains("Hide identifiers")), "{}", r.ws.picture_state());
        r.ws.set_name_mask(mask, true);
        r.ws.set_side_by_side(false).unwrap();
        r.ws.maximized = Some(0);
        r.idle(3);
        assert!(act(&mut r, serde_json::json!({"view": "coronal"})).unwrap_err().contains("not on the screen"));
    }

    /// What is written in the graph itself: its scale and the vessel's length.
    fn scale(text: &str) -> bool {
        text.parse::<f64>().is_ok() || text.ends_with(" mm along")
    }

    #[test]
    fn the_vessel_view_is_pictured_as_the_slices_are() {
        for (paired, both, full) in [(false, false, false), (false, true, false), (false, false, true), (true, false, false), (true, true, false), (true, true, true)] {
            let what = format!("paired {paired}, both {both}, full {full}");
            let mut r = if paired { Rig::paired(PairLayout::Columns) } else { Rig::new(Look::Current) }.vessel();
            r.ws.pane.both = both;
            if full {
                r.ws.fill_vessel(true);
            }
            r.idle(4);
            let (view, pane) = (r.rect(VESSEL), r.part("pane"));
            assert!(pane.contains_rect(view) && view.top() >= pane.top() + crate::mpr::BAR && view.bottom() == pane.bottom(), "{what}: without its bar");
            assert_eq!(r.ws.picture_views().len() == 1, full, "{what}");
            // Something is read under the pointer in the graph, and there is a slider.
            let read = |t: &String| t.contains(" mm: ");
            let slider = |t: &String| t.ends_with(" %");
            r.frame(vec![Event::PointerMoved(r.part("graph").center())]);
            r.idle(2);
            assert!(r.over(r.part("graph")).iter().any(read), "{what}: {:?}", r.over(r.part("graph")));
            assert_eq!(r.over(r.part("lumen1")).iter().any(slider), !both, "{what}");
            r.key(Key::P);
            r.take();
            assert_eq!((r.files(0), r.files(1).len()), (vec!["___ T1 vessel.png".to_string()], 0), "{what}: {}", r.said());
            assert_eq!(crate::picture::tests::read(&r.dirs[0].join(pictures::FOLDER).join("___ T1 vessel.png")), size(view), "{what}");
            let all: Vec<&String> = r.parts.iter().flat_map(|p| &p.1).collect();
            assert!(all.iter().all(|t| !t.contains("Smith") && !read(t) && !slider(t)), "{what}: {all:?}");
            // (With the result of the narrowing selected over them.)
            assert_eq!(r.parts.len(), if both { 6 } else { 4 }, "{what}");
            for (name, over) in &r.parts {
                let has = |t: &str| over.iter().any(|o| o.contains(t));
                assert!(has("N"), "{what}, {name}: the narrowing: {over:?}");
                if name == "result" {
                    assert!(has(" % by diameter"), "{what}: {over:?}");
                }
                if ["graph", "result"].contains(&name.as_str()) {
                    continue;
                }
                let scan = if name.ends_with('2') { "2 · \u{2022}\u{2022}\u{2022} CBCT" } else { "1 · \u{2022}\u{2022}\u{2022} T1" };
                assert!(has(scan) && has("W ") && over.iter().any(|t| t.starts_with("LineSegment")), "{what}, {name}: {over:?}");
                assert_eq!(has("⌀"), name == "lumen1", "{what}, {name}: {over:?}");
            }
            // The images alone, with a wipe's divider that is not to show either: the diameters stay.
            r.ws.scans.look.compare = polymix_imaging::Compare::Wipe;
            r.idle(2);
            let before: Vec<usize> = r.ws.pane.rects.iter().map(|p| r.over(p.1).len()).collect();
            r.ws.pictures.snaps.choice.alone = true;
            r.modifiers = Modifiers::SHIFT;
            r.key(Key::P);
            r.take();
            assert_eq!((r.copied.len(), r.copied[0].size), (1, size(view)), "{what}: {}", r.said());
            assert!(r.said().starts_with("Copied the vessel view · "), "{}", r.said());
            for (name, over) in &r.parts {
                if name == "graph" {
                    assert!(over.iter().any(|t| t.starts_with("Path")) && over.iter().any(|t| scale(t)), "{what}: the graph: {over:?}");
                    assert!(over.iter().all(|t| scale(t) || !t.starts_with("LineSegment") && t.len() > 3), "{what}: no line, no letter: {over:?}");
                } else {
                    assert!(over.is_empty(), "{what}, {name}: {over:?}");
                }
            }
            r.modifiers = Modifiers::NONE;
            r.idle(3);
            assert_eq!(r.ws.pane.rects.iter().map(|p| r.over(p.1).len()).collect::<Vec<_>>(), before, "{what}: as before");
        }
    }

    #[test]
    fn all_views_take_the_vessel_along_while_it_is_open() {
        for paired in [false, true] {
            let mut r = if paired { Rig::paired(PairLayout::Columns) } else { Rig::new(Look::Current) }.vessel();
            r.frame(vec![Event::PointerMoved(pos2(5.0, 5.0))]);
            r.modifiers = Modifiers::SHIFT;
            r.key(Key::P);
            assert_eq!(r.take().last().unwrap().0, VESSEL);
            let all = r.ws.picture_views().iter().fold(Rect::NOTHING, |a, v| a.union(v.1));
            assert!(all.bottom() == r.rect(VESSEL).bottom());
            assert_eq!(r.copied[0].size, size(all), "paired {paired}");
            // Nothing of its bar: black between the views.
            let at = pos2(r.part("pane").center().x, r.rect(VESSEL).top() - 10.0) - all.min.to_vec2();
            assert_eq!(r.copied[0].pixels[at.y as usize * r.copied[0].size[0] + at.x as usize], Color32::BLACK);
            // Without a vessel in it there is nothing to picture, nor when it is closed.
            r.ws.vessels.result = None;
            r.idle(3);
            assert!(r.ws.pane.show && r.ws.picture_views().iter().all(|v| v.0 != VESSEL));
            r.ws.show_vessel(false);
            r.idle(2);
            assert!(r.ws.picture_views().iter().all(|v| v.0 != VESSEL));
        }
    }

    #[test]
    fn the_vessel_view_is_in_the_menu_and_has_a_camera() {
        for look in Look::ALL {
            let mut r = Rig::new(look).vessel();
            let view = r.rect(VESSEL);
            let arrow = r.texts().iter().find(|t| t.0 == "      ▾").expect("the Picture menu").1.center();
            r.click(arrow);
            r.idle(3);
            // (The toolbar's button of that name is before it.)
            r.click(r.find("Vessel"));
            r.idle(2);
            assert_eq!(r.ws.pictures.snaps.choice.view, Some(VESSEL), "{look:?}");
            r.click(r.find("Copy"));
            r.take();
            assert_eq!((r.copied.len(), r.copied[0].size), (1, size(view)), "{look:?}: {}", r.said());
            r.idle(3);
            // The camera, left of the bar's ×; a double click is one picture.
            let close = r.texts().into_iter().filter(|t| t.0 == "×" && r.part("pane").contains_rect(t.1)).map(|t| t.1.center()).next().expect("its ×");
            r.step = 0.02;
            r.click(close - vec2(25.0, 0.0));
            r.click(close - vec2(25.0, 0.0));
            r.step = 0.1;
            r.take();
            assert_eq!(r.files(0), ["___ T1 vessel.png"], "{look:?}: {}", r.said());
            assert!(r.ws.pane.show && r.rect(VESSEL) == view);
        }
    }

    #[test]
    fn a_click_on_the_vessel_views_slider_does_nothing_while_it_is_pictured() {
        for paired in [false, true] {
            let mut r = if paired { Rig::paired(PairLayout::Columns) } else { Rig::new(Look::Current) }.vessel();
            r.ws.scans.look.compare = polymix_imaging::Compare::Blend;
            r.idle(3);
            let lumen = r.part("lumen1");
            let slider = r.texts().into_iter().find(|t| t.0.ends_with(" %") && lumen.contains_rect(t.1)).expect("the slider's value").1.left_center() - vec2(40.0, 0.0);
            let state = |r: &Rig| (r.ws.vessels.s, r.ws.scans.look.fade, r.ws.state.as_ref().unwrap().cursor);
            let before = state(&r);
            for alone in [false, true] {
                r.ws.pictures.snaps.choice.alone = alone;
                r.gives = false;
                r.frame(vec![Event::PointerMoved(lumen.center())]);
                r.key(Key::P);
                r.idle(2);
                r.click(slider);
                r.idle(1);
                assert!(r.ws.pictured() && state(&r) == before, "paired {paired}, alone {alone}: {:?}, before {before:?}", state(&r));
                r.gives = true;
                r.take();
                r.idle(3);
            }
            r.click(slider);
            assert!(state(&r).1 != before.1 && state(&r).0 == before.0, "then it slides again");
        }
    }

    #[test]
    fn agents_picture_the_vessel_view_while_it_is_open() {
        let mut r = Rig::paired(PairLayout::Columns).vessel();
        let act = |r: &mut Rig| {
            let args = serde_json::json!({"view": "vessel", "overlays": false});
            crate::agent::actions().into_iter().find(|a| a.name == "picture").unwrap().check(&args).unwrap();
            match crate::agent::act(&mut r.ws, "picture", &args, &r.ctx.clone()) {
                polymix_workspace::agent::AgentReply::Now(a) => a,
                _ => panic!("answered at once"),
            }
        };
        act(&mut r).unwrap();
        r.take();
        assert_eq!(r.ws.picture_state()["file"], "___ T1 vessel.png");
        // Scan 2 in use, which has none: still scan 1's, under its name.
        r.ws.switch_scan().unwrap();
        r.idle(2);
        act(&mut r).unwrap();
        r.take();
        assert!(r.files(1).is_empty() && r.files(0).len() == 2, "{:?}", r.files(0));
        // Of scan 2's centerline: that scan's.
        let mut r = r.vessel();
        act(&mut r).unwrap();
        r.take();
        assert_eq!(r.files(1), ["___ CBCT vessel.png"], "{}", r.said());
        // The same for a script.
        let (to, ctx) = (r.dirs[0].parent().unwrap().join("mine.png"), r.ctx.clone());
        r.ws.picture_step(&format!("vessel,{}", to.display()), &ctx);
        r.take();
        assert_eq!(read(&to), size(r.rect(VESSEL)));
        r.ws.show_vessel(false);
        r.idle(2);
        assert!(act(&mut r).unwrap_err().contains("vessel view"));
    }
}

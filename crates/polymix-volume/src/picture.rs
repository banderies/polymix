//! Pictures of the viewer's views, saved in the image's own folder or copied: the *Picture* menu,
//! the P key, scripts and agents. How one is taken is in [`polymix_imaging::snapshot`].

use crate::viewer::Viewer;
use egui::{Context, Rect};
use polymix_imaging::snapshot::{self, How, Request, Shown, Snapshots, Taken, Target};
use polymix_imaging::PLANES;
use polymix_workspace::agent::Args;
use polymix_workspace::{file_dialog, pictures};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const DIALOG: &str = "volume.viewer.picture";
/// How long it is said what became of a picture.
const SAID: Duration = Duration::from_secs(8);

#[derive(Default)]
pub struct Pictures {
    pub snaps: Snapshots,
    /// Where the views were drawn last.
    pub rects: Vec<Rect>,
    /// The folder of the image shown (none: it was added in no folder that is still listed).
    pub home: Option<PathBuf>,
    /// Waits for the name chosen in Save as….
    asking: Option<Request>,
    /// What became of the last one.
    pub last: Option<Result<Taken, String>>,
    said: Option<(Instant, String, bool)>,
    /// *Hide identifiers* is on: agents may have pictures.
    pub hiding: bool,
}

impl Pictures {
    fn views(&self) -> impl Iterator<Item = (usize, Rect)> + '_ {
        self.rects.iter().copied().enumerate().filter(|(_, r)| r.is_positive())
    }

    /// The *Picture* menu, for the toolbar.
    pub fn menu(&mut self, ui: &mut egui::Ui) -> Option<How> {
        let views: Vec<(usize, String)> = self.views().map(|(k, _)| (k, plane(k))).collect();
        snapshot::menu(ui, &views, &mut self.snaps.choice)
    }

    /// Say over the views (`area`) what became of the last picture: a line of its own would move
    /// them. (Not into the next picture.) `mask`: it may name a file saved before identifiers were
    /// hidden.
    pub fn say(&mut self, ui: &egui::Ui, area: Rect, mask: &dyn Fn(&str) -> String) {
        let Some((since, text, error)) = self.said.as_ref().filter(|_| !self.snaps.capturing()) else { return };
        let Some(left) = SAID.checked_sub(since.elapsed()) else {
            self.said = None;
            return;
        };
        ui.ctx().request_repaint_after(left);
        let painter = ui.painter_at(area);
        let colour = if *error { egui::Color32::from_rgb(255, 180, 80) } else { egui::Color32::from_gray(225) };
        let text = painter.layout_no_wrap(mask(text), egui::FontId::proportional(13.0), colour);
        let at = Rect::from_center_size(area.center_bottom() - egui::vec2(0.0, 46.0), text.size());
        painter.rect_filled(at.expand2(egui::vec2(9.0, 5.0)), 4.0, egui::Color32::from_black_alpha(215));
        painter.galley(at.min, text, colour);
    }

    /// After the views were drawn. `image` stands for the image in them ([`Viewer::subject`]).
    pub fn drive(&mut self, ctx: &Context, image: u64) {
        if self.snaps.busy() {
            let shown: Vec<Shown> = self.views().map(|(view, rect)| Shown { view, rect, still: true }).collect();
            self.snaps.drive(ctx, image, &shown, pictures::agent_allowed(self.hiding));
        }
    }

    /// Save as… said where the picture is to go.
    fn answered(&mut self, path: PathBuf) {
        if let Some(r) = self.asking.take() {
            let path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) { path } else { PathBuf::from(format!("{}.png", path.display())) };
            self.snaps.ask(Request { target: Target::File { path, overwrite: true }, ..r });
        }
    }

    /// Every frame, with the viewer shown or not.
    pub fn tick(&mut self, ctx: &Context) {
        if let Some(path) = file_dialog::take(ctx, DIALOG) {
            self.answered(path);
        }
        let Some((_, r)) = self.snaps.tick(ctx) else { return };
        self.last = Some(r.clone());
        self.said = Some(match r {
            Ok(t) => (Instant::now(), t.said, false),
            Err(e) => {
                log::warn!("picture: {e}");
                (Instant::now(), e, true)
            }
        });
    }
}

fn plane(k: usize) -> String {
    PLANES[k].label().to_lowercase()
}

fn suffix(view: Option<usize>) -> String {
    view.map_or_else(|| " views".into(), |k| format!(" {}", plane(k)))
}

impl Viewer {
    /// P: a picture of the view under the pointer, or of all three; with Shift it is copied.
    /// `label`: the image's name as it is shown.
    pub(crate) fn picture_keys(&mut self, ctx: &Context, label: &str) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if let Some(copy) = snapshot::key(ctx) {
            let view = snapshot::pointed(ctx, self.pictures.views());
            self.take_picture(ctx, label, view, if copy { How::Copy } else { How::Save });
        }
    }

    /// Stands for the image shown: another may be read to where one was that is closed.
    pub(crate) fn subject(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        (self.volume.as_ref().map(|(_, v)| std::sync::Arc::as_ptr(v) as usize), self.name()).hash(&mut h);
        h.finish()
    }

    pub(crate) fn take_picture(&mut self, ctx: &Context, label: &str, view: Option<usize>, how: How) {
        let subject = self.subject();
        let p = &mut self.pictures;
        if p.views().next().is_none() {
            return;
        }
        let what = view.map_or_else(|| "the views".into(), |k| format!("the {} view", plane(k)));
        let request = |target, place: &str| Request { views: view.into_iter().collect(), overlays: p.snaps.choice.alone.then_some(false), target, what: what.clone(), place: place.into(), subject, agent: false };
        match (how, &p.home) {
            (How::Copy, _) => p.snaps.ask(request(Target::Clipboard, "")),
            (How::Save, Some(dir)) => p.snaps.ask(request(Target::File { path: pictures::path(dir, label, &suffix(view)), overwrite: false }, " in the image's folder")),
            _ => {
                let name = pictures::name(label, &suffix(view));
                // (The panel asks before a file is replaced.)
                p.asking = Some(request(Target::File { path: PathBuf::from(&name), overwrite: true }, ""));
                // (A test has nobody to answer it.)
                if !cfg!(test) {
                    let dialog = file_dialog::FileDialog::new().set_title("Save picture").set_file_name(name).add_filter("Picture (.png)", &["png"]);
                    file_dialog::save_file(ctx, DIALOG, dialog);
                }
            }
        }
    }

    fn picture_view(&self, key: &str) -> Result<Option<usize>, String> {
        if !self.open || self.volume.is_none() || self.pictures.views().next().is_none() {
            return Err("The viewer shows no image: open it (viewer, open: true) with an image selected, then app_wait".into());
        }
        if key == "all" {
            return Ok(None);
        }
        PLANES.iter().position(|p| p.label().eq_ignore_ascii_case(key)).map(Some).ok_or_else(|| "view is axial, sagittal, coronal or all".into())
    }

    /// `vol.picture:<axial|sagittal|coronal|all>[,alone],<path|folder|clipboard>` (folder: where
    /// Save puts it).
    pub(crate) fn picture_step(&mut self, arg: &str, label: &str) -> Result<(), String> {
        let words: Vec<&str> = arg.split(',').map(str::trim).collect();
        let view = self.picture_view(words[0])?;
        let to = words.last().copied().unwrap_or_default();
        let target = match to {
            "clipboard" => Target::Clipboard,
            "folder" => Target::File { path: pictures::path(self.pictures.home.as_ref().ok_or("The image has no folder")?, label, &suffix(view)), overwrite: false },
            _ if to.starts_with('/') => Target::File { path: to.into(), overwrite: true },
            _ => return Err(format!("Where to put the picture? ({to})")),
        };
        let subject = self.subject();
        self.pictures.snaps.ask(Request { views: view.into_iter().collect(), overlays: words.contains(&"alone").then_some(false), target, what: "the picture".into(), place: String::new(), subject, agent: false });
        Ok(())
    }

    /// The agents' action `picture`.
    pub(crate) fn picture_act(&mut self, a: &Args, label: &str) -> Result<String, String> {
        let view = self.picture_view(a.opt_str("view").unwrap_or("all"))?;
        let own = self.pictures.home.as_ref().map(|dir| pictures::path(dir, label, &suffix(view)));
        let target = pictures::agent_target(a, own)?.map_or(Target::Clipboard, |(path, overwrite)| Target::File { path, overwrite });
        let what = view.map_or_else(|| "the views".into(), |k| format!("the {} view", plane(k)));
        self.pictures.last = None;
        let subject = self.subject();
        self.pictures.snaps.ask(Request { views: view.into_iter().collect(), overlays: a.opt_bool("overlays"), target, what: what.clone(), place: String::new(), subject, agent: true });
        Ok(format!("Taking a picture of {what}: app_wait, then volume_catalog (viewer.last_picture)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Color32, Event, Key, Pos2, Shape};
    use glam::DVec3;
    use mm_volume::geometry::Geometry;
    use mm_volume::load::LoadedVolume;
    use std::sync::Arc;

    const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2 { x: 1200.0, y: 600.0 } };

    /// The viewer, whose window's pictures come with the next frame.
    struct Rig {
        ctx: Context,
        v: Viewer,
        asked: Vec<egui::ScreenshotCallback>,
        copied: Vec<egui::ColorImage>,
        texts: Vec<(String, Rect)>,
        /// Identifiers are hidden.
        mask: bool,
    }

    impl Rig {
        fn frame(&mut self, events: Vec<Event>) {
            let time = self.ctx.input(|i| i.time) + 0.12;
            let (ctx, v, mask) = (self.ctx.clone(), &mut self.v, self.mask);
            let mut out = ctx.run_ui(egui::RawInput { time: Some(time), screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| {
                v.pictures.tick(ui.ctx());
                v.ui_with(ui, "Selected", &[], &|s| if mask { s.replace("Smith", "•••") } else { s.into() });
            });
            let (w, h) = (SCREEN.width() as usize, SCREEN.height() as usize);
            self.asked.drain(..).for_each(|a| a.complete(Arc::new(egui::ColorImage::new([w, h], vec![Color32::GRAY; w * h]))));
            for o in out.viewport_output.values_mut() {
                self.asked.extend(o.commands.drain(..).filter_map(|c| if let egui::ViewportCommand::Screenshot(s) = c { Some(s) } else { None }));
            }
            self.copied.extend(std::mem::take(&mut out.platform_output.commands).into_iter().filter_map(|c| if let egui::OutputCommand::CopyImage(i) = c { Some(i) } else { None }));
            fn add(s: &Shape, texts: &mut Vec<(String, Rect)>) {
                match s {
                    Shape::Text(t) => texts.push((t.galley.text().to_string(), t.visual_bounding_rect())),
                    Shape::Vec(v) => v.iter().for_each(|s| add(s, texts)),
                    _ => {}
                }
            }
            self.texts.clear();
            out.shapes.iter().for_each(|s| add(&s.shape, &mut self.texts));
            out.drop_without_applying_deltas();
        }

        /// The texts over the views in the frame the picture was taken in.
        fn take(&mut self) -> Vec<String> {
            let mut over = Vec::new();
            for _ in 0..400 {
                self.frame(vec![]);
                if !self.asked.is_empty() {
                    self.frame(vec![]);
                    let views: Vec<Rect> = self.v.pictures.views().map(|v| v.1).collect();
                    over = self.texts.iter().filter(|t| views.iter().any(|r| r.intersects(t.1))).map(|t| t.0.clone()).collect();
                }
                if !self.v.pictures.snaps.busy() {
                    return over;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            panic!("no picture")
        }

        fn key(&mut self, modifiers: egui::Modifiers) {
            self.frame(vec![Event::ModifiersChanged(modifiers), Event::Key { key: Key::P, physical_key: None, pressed: true, repeat: false, modifiers }]);
            self.frame(vec![Event::ModifiersChanged(egui::Modifiers::NONE), Event::Key { key: Key::P, physical_key: None, pressed: false, repeat: false, modifiers }]);
        }
    }

    fn ramp() -> Arc<LoadedVolume> {
        let g = Geometry::from_axes([20, 20, 20, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        Arc::new(LoadedVolume::from_values("ramp", [20; 3], (0..8000).map(|k| (k % 20) as f32).collect(), g))
    }

    fn rig(v: Viewer) -> Rig {
        let mut r = Rig { ctx: Context::default(), v, asked: Vec::new(), copied: Vec::new(), texts: Vec::new(), mask: true };
        (0..3).for_each(|_| r.frame(vec![]));
        r
    }

    #[test]
    fn a_picture_is_never_another_images_nor_an_agents_with_names() {
        let root = std::env::temp_dir().join(format!("polymix-viewer-pictures-b-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut r = rig(Viewer::showing(3, ramp(), "Smith T1.nii.gz"));
        r.v.pictures.home = Some(root.clone());
        // Save as…: another image is there when the panel is answered.
        let ctx = r.ctx.clone();
        r.v.take_picture(&ctx, "••• T1.nii.gz", None, How::SaveAs);
        let pictures = std::mem::take(&mut r.v.pictures);
        r.v = Viewer::showing(4, ramp(), "Other.nii.gz");
        r.v.pictures = pictures;
        r.frame(vec![]);
        r.v.pictures.answered(root.join("T1 views.png"));
        r.take();
        assert!(matches!(&r.v.pictures.last, Some(Err(e)) if e.contains("image changed")) && !root.exists(), "{:?}", r.v.pictures.last);
        // An agent's, with identifiers shown before it is taken: told where the agent reads.
        r.v.pictures.hiding = true;
        r.v.picture_act(&Args(&serde_json::json!({})), "Other").unwrap();
        assert!(r.v.pictures.last.is_none());
        r.frame(vec![]);
        r.v.pictures.hiding = false;
        r.take();
        assert!(matches!(&r.v.pictures.last, Some(Err(e)) if e.contains("Hide identifiers")) && !root.exists());
        // What was said while names showed is masked afterwards.
        r.mask = false;
        r.v.take_picture(&ctx, "Smith T1", None, How::Save);
        r.take();
        r.frame(vec![]);
        assert!(r.texts.iter().any(|t| t.0.starts_with("Saved Smith T1 views.png")), "{:?}", r.texts);
        r.mask = true;
        r.frame(vec![]);
        assert!(r.texts.iter().any(|t| t.0.starts_with("Saved ••• T1 views.png")) && r.texts.iter().all(|t| !t.0.contains("Smith")), "{:?}", r.texts);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_marks_of_a_graph_are_in_the_viewers_picture() {
        let vol = ramp();
        let mut v = Viewer::showing(3, vol.clone(), "T1");
        let mut m = polymix_imaging::measure::measure(&vol, polymix_imaging::MeasureTool::Ruler, mm_volume::slice::Plane::Axial, 10, vec![DVec3::new(3.0, 10.0, 10.0), DVec3::new(15.0, 10.0, 10.0)]);
        m.everywhere = true;
        v.measure.items.push(m);
        v.measure.show_profile(0);
        let mut r = rig(v);
        assert!(r.texts.iter().any(|t| t.0 == "Copy values"));
        r.v.picture_step("axial,clipboard", "T1").unwrap();
        let over = r.take();
        assert!(over.iter().filter(|t| *t == "B").count() == 2 && !over.iter().any(|t| t == "Copy values"), "{over:?}");
    }

    #[test]
    fn the_viewer_is_pictured_under_the_name_of_the_image_shown() {
        let vol = ramp();
        let mut v = Viewer::showing(3, vol.clone(), "Smith T1.nii.gz");
        let mut m = polymix_imaging::measure::measure(&vol, polymix_imaging::MeasureTool::Ruler, mm_volume::slice::Plane::Axial, 10, vec![DVec3::new(3.0, 10.0, 10.0), DVec3::new(15.0, 10.0, 10.0)]);
        m.note = "Smith aneurysm".into();
        m.everywhere = true;
        v.measure.items.push(m);
        let root = std::env::temp_dir().join(format!("polymix-viewer-pictures-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        v.pictures.home = Some(root.clone());
        let mut r = rig(v);
        let rects = r.v.pictures.rects.clone();
        // All three: the pointer is over none.
        r.key(egui::Modifiers::NONE);
        let over = r.take();
        assert!(over.iter().any(|t| t.contains("••• aneurysm: 12.00 mm")) && over.iter().any(|t| t == "••• T1.nii.gz") && over.iter().all(|t| !t.contains("Smith")), "{over:?}");
        assert!(root.join("Polymix pictures/___ T1 views.png").is_file());
        r.frame(vec![]);
        assert_eq!(r.v.pictures.rects, rects, "what is said of it moves nothing");
        assert!(r.texts.iter().any(|t| t.0.starts_with("Saved ___ T1 views.png in the image's folder")), "{:?}", r.texts);
        // One, copied, the image alone.
        r.v.pictures.snaps.choice.alone = true;
        r.frame(vec![Event::PointerMoved(rects[1].center())]);
        r.key(egui::Modifiers::SHIFT);
        assert_eq!(r.take(), Vec::<String>::new());
        assert_eq!(r.copied.len(), 1);
        assert!((r.copied[0].size[0] as f32 - rects[1].width()).abs() <= 1.0);
        // The scripts' and the agents' way in; the folder is gone: a path has to be given.
        let args = |v: serde_json::Value, viewer: &mut Viewer| viewer.picture_act(&Args(&v), "•••");
        assert!(args(serde_json::json!({"view": "3d"}), &mut r.v).is_err());
        r.v.pictures.home = None;
        assert!(args(serde_json::json!({}), &mut r.v).unwrap_err().contains("give a path"));
        r.v.picture_step(&format!("coronal,alone,{}", root.join("a.png").display()), "•••").unwrap();
        r.take();
        assert_eq!(r.v.pictures.last.clone().and_then(|t| t.ok()?.file).as_deref(), Some("a.png"));
        // Without a folder P asks where.
        r.key(egui::Modifiers::NONE);
        assert!(r.v.pictures.asking.is_some() && !r.v.pictures.snaps.busy());
        let _ = std::fs::remove_dir_all(&root);
    }
}

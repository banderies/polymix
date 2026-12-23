//! Pictures of the views, saved as PNG files or copied: what is on the screen there, at the
//! screen's own pixels, without the buttons and sliders over it.
//!
//! The window is asked for a picture of itself and the views are cut out of it, since the 3D view
//! is only ever drawn there. For the few frames that takes, the views are drawn as the picture is
//! to have them ([`Snapshots::capturing`], [`Snapshots::info`]).

use egui::containers::menu::{MenuButton, MenuConfig};
use egui::{Color32, ColorImage, Order, Pos2, Rect};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Frames the views must have been drawn for the picture, and at rest, before it is taken: a menu
/// that was open is gone by then, and the 3D view is drawn in full.
const SETTLED: u32 = 3;
/// A picture not taken by then never comes (the window is covered, or another tab is shown).
const PATIENCE: Duration = Duration::from_secs(5);

/// Where a picture goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// This file, or (without `overwrite`) the first free one with a number after its name.
    File { path: PathBuf, overwrite: bool },
    Clipboard,
}

/// A picture asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The views wanted, as numbered for [`Snapshots::drive`]; none: every view shown.
    pub views: Vec<usize>,
    /// With what is written and drawn over the images; `None`: as the views show it now.
    pub overlays: Option<bool>,
    pub target: Target,
    /// What it shows ("the axial view"), and where its file goes (" in the image's folder"), for
    /// the message.
    pub what: String,
    pub place: String,
    /// Stands for the images in the views when it was asked for ([`Snapshots::drive`]): with others
    /// in them it is not taken, since its file is named after these.
    pub subject: u64,
    /// Asked for by an agent.
    pub agent: bool,
}

/// A view on the screen: its number, where it is, and whether it is at rest (the 3D view is drawn
/// coarser while it moves).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub view: usize,
    pub rect: Rect,
    pub still: bool,
}

/// A picture taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Taken {
    /// The file's name (none: it was copied).
    pub file: Option<String>,
    /// Its size in pixels.
    pub size: [usize; 2],
    pub said: String,
}

/// What the *Picture* menu is set to (the buttons on the views and the keys take the rest from
/// it too).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    /// The view, as numbered for [`Snapshots::drive`]; `None`: all of them.
    pub view: Option<usize>,
    /// The images alone, without what is written and drawn over them.
    pub alone: bool,
}

/// What to do with a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Save,
    Copy,
    SaveAs,
}

const ABOUT: &str = "A picture of the views as they are on the screen, without the buttons over them (P: the view under the pointer · ⇧P: copy it)";
const ABOUT_ALONE: &str = "Nothing written or drawn over the images. The segments' colours stay: set their opacity to 0 to leave them out";

/// The *Picture* menu, for a toolbar: what to take of the views shown (`views`: their numbers and
/// names; none: there is no image), and what to do with it.
pub fn menu(ui: &mut egui::Ui, views: &[(usize, String)], choice: &mut Choice) -> Option<How> {
    // (A camera, for which the toolbars have room.)
    let button = egui::Button::new("      ▾");
    let mut how = None;
    let (r, colour) = if views.is_empty() {
        (ui.add_enabled(false, button), ui.visuals().weak_text_color())
    } else {
        // (It stays open while what to take is chosen.)
        let config = MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        let (r, _) = MenuButton::from_button(button).config(config).ui(ui, |ui| how = choices(ui, views, choice));
        let colour = ui.style().interact(&r).text_color();
        (r, colour)
    };
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, !views.is_empty(), "Picture"));
    camera(ui.painter(), r.rect.left_center() + egui::vec2(12.0, 0.5), colour);
    r.on_hover_text(ABOUT);
    how
}

/// What is in the *Picture* menu.
fn choices(ui: &mut egui::Ui, views: &[(usize, String)], choice: &mut Choice) -> Option<How> {
    // (One not shown now cannot be taken.)
    choice.view = choice.view.filter(|v| views.iter().any(|(n, _)| n == v));
    ui.radio_value(&mut choice.view, None, "All views");
    for (n, name) in views {
        ui.radio_value(&mut choice.view, Some(*n), capital(name));
    }
    ui.separator();
    ui.radio_value(&mut choice.alone, false, "As shown").on_hover_text("With the names, the crosshair, the measurements and all else that is over the images now (Space hides it)");
    ui.radio_value(&mut choice.alone, true, "Image alone").on_hover_text(ABOUT_ALONE);
    ui.separator();
    let hows = [(How::Save, "Save", "As a PNG file, in the folder “Polymix pictures” beside the image"), (How::Copy, "Copy", "To paste into a document or a message"), (How::SaveAs, "Save as…", "Choose where")];
    let how = hows.into_iter().find(|(_, label, about)| ui.button(*label).on_hover_text(*about).clicked()).map(|h| h.0);
    if how.is_some() {
        ui.close();
    }
    how
}

fn capital(name: &str) -> String {
    let mut c = name.chars();
    c.next().map_or_else(String::new, |first| first.to_uppercase().chain(c).collect())
}

/// The camera on a view: whether it was clicked, and with Shift (to copy).
pub fn button(ui: &mut egui::Ui) -> Option<bool> {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(22.0, ui.spacing().interact_size.y), egui::Sense::click());
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), "Picture of this view"));
    let look = ui.style().interact(&r);
    ui.painter().rect_filled(rect, look.corner_radius, look.weak_bg_fill);
    camera(ui.painter(), rect.center() + egui::vec2(0.0, 0.5), look.text_color());
    let r = r.on_hover_text("Save a picture of this view (P) · ⇧ + click: copy it · The camera in the toolbar has more");
    // (A double click is one picture.)
    (r.clicked() && !r.double_clicked() && !r.triple_clicked()).then(|| ui.input(|i| i.modifiers.shift))
}

/// A small camera about `at`.
fn camera(painter: &egui::Painter, at: Pos2, colour: Color32) {
    let line = egui::Stroke::new(1.3, colour);
    painter.rect_stroke(Rect::from_center_size(at, egui::vec2(13.0, 9.0)), 1.5, line, egui::StrokeKind::Middle);
    painter.circle_stroke(at, 2.3, line);
    painter.rect_filled(Rect::from_center_size(at - egui::vec2(0.0, 5.8), egui::vec2(5.0, 1.6)), 0.0, colour);
}

/// Whether P was pressed, for a picture of the view under the pointer, and with Shift (to copy).
/// Held down, it is one picture.
pub fn key(ctx: &egui::Context) -> Option<bool> {
    use egui::{Event, Key, Modifiers};
    let mut asked = None;
    ctx.input_mut(|i| {
        i.events.retain(|e| match e {
            Event::Key { key: Key::P, pressed: true, repeat, modifiers, .. } if modifiers.matches_logically(Modifiers::NONE) || modifiers.matches_logically(Modifiers::SHIFT) => {
                if !repeat {
                    asked = Some(modifiers.shift);
                }
                false
            }
            _ => true,
        })
    });
    asked
}

/// The view under the pointer, with nothing over it there.
pub fn pointed(ctx: &egui::Context, shown: impl IntoIterator<Item = (usize, Rect)>) -> Option<usize> {
    let p = ctx.input(|i| i.pointer.latest_pos())?;
    let bare = ctx.layer_id_at(p).is_none_or(|l| l.order == Order::Background);
    shown.into_iter().find(|(_, r)| bare && r.is_positive() && r.contains(p)).map(|(view, _)| view)
}

/// Where a frame drawn for a picture is noted, for what is drawn over the whole window.
fn noted() -> egui::Id {
    egui::Id::unique("polymix.picture")
}

/// Whether this frame is for a picture of the views: what points things out in the window is not
/// to be drawn.
pub fn taking(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<u64>(noted())) == Some(ctx.cumulative_frame_nr())
}

/// At the end of a frame of the window: no tooltip shows in a frame for a picture. (One stays open
/// while the pointer rests on its button, and would lie over the views until it moved.)
pub fn without_tooltips(ctx: &egui::Context) {
    if !taking(ctx) {
        return;
    }
    let shown = ctx.memory(|m| m.areas().visible_layer_ids());
    ctx.graphics_mut(|g| {
        for layer in shown.into_iter().filter(|l| l.order == Order::Tooltip) {
            *g.entry(layer) = Default::default();
        }
    });
}

/// The window's picture, once it is there.
type Got = Arc<Mutex<Option<Arc<ColorImage>>>>;

enum Stage {
    /// The views are drawn as wanted, for so many frames now.
    Settling { frames: u32 },
    /// The window was asked for its picture, with the views there.
    Asked { rects: Vec<Rect>, ppp: f32, screen: Rect, got: Got },
    /// The file is being written.
    Writing { size: [usize; 2], done: mpsc::Receiver<std::io::Result<PathBuf>> },
}

struct Capture {
    request: Request,
    stage: Stage,
    since: Instant,
    /// The last frame the views were drawn in.
    drawn: Option<u64>,
    /// What keeps it waiting.
    waits: &'static str,
    /// Asked for once more: the window changed while its picture was made.
    again: bool,
    /// Why it is not to be taken any more. (Told at the next tick.)
    ended: Option<String>,
}

const NOT_SHOWN: &str = "The window has to be visible, with the view in it, to take a picture";
const COVERED: &str = "Something covers the views: close it to take a picture";
const MOVING: &str = "The 3D view has to be at rest to take a picture";
const REPLACED: &str = "The image changed before its picture was taken";
const CHANGED: &str = "The window changed while the picture was taken: try again";

/// The pictures being taken of one workspace's views: one after the other.
pub struct Snapshots {
    pub choice: Choice,
    queue: VecDeque<Request>,
    now: Option<Capture>,
    patience: Duration,
}

impl Default for Snapshots {
    fn default() -> Self {
        Self { choice: Choice::default(), queue: VecDeque::new(), now: None, patience: PATIENCE }
    }
}

impl Snapshots {
    /// Take a picture. (One already waiting for the same views is not taken twice.)
    pub fn ask(&mut self, request: Request) {
        let taken_now = self.capturing() && self.now.as_ref().is_some_and(|c| c.request == request);
        if !taken_now && !self.queue.contains(&request) {
            self.queue.push_back(request);
        }
        self.begin();
    }

    fn begin(&mut self) {
        if self.now.is_none() {
            self.now = self.queue.pop_front().map(|request| Capture { request, stage: Stage::Settling { frames: 0 }, since: Instant::now(), drawn: None, waits: NOT_SHOWN, again: false, ended: None });
        }
    }

    /// Whether the views are to be drawn for a picture: no buttons, sliders or handles, nothing
    /// under the pointer.
    pub fn capturing(&self) -> bool {
        self.now.as_ref().is_some_and(|c| !matches!(c.stage, Stage::Writing { .. }))
    }

    /// Whether what is written and drawn over the images is to be shown; `shown`: whether it is
    /// otherwise.
    pub fn info(&self, shown: bool) -> bool {
        self.now.as_ref().filter(|_| self.capturing()).and_then(|c| c.request.overlays).unwrap_or(shown)
    }

    /// A picture is being taken or written.
    pub fn busy(&self) -> bool {
        self.now.is_some()
    }

    /// After the views were drawn in a frame: `shown` are those on the screen, and `subject` stands
    /// for the images in them (a picture is of what was there when it was asked for). `agents`:
    /// whether agents may have pictures now, asked again in every frame up to the one taken.
    pub fn drive(&mut self, ctx: &egui::Context, subject: u64, shown: &[Shown], agents: Result<(), String>) {
        let frame = ctx.cumulative_frame_nr();
        let Some(c) = self.now.as_mut() else { return };
        if matches!(c.stage, Stage::Writing { .. }) {
            return;
        }
        ctx.request_repaint();
        ctx.data_mut(|d| d.insert_temp(noted(), frame));
        if c.request.subject != subject {
            c.ended = Some(REPLACED.into());
        } else if let (true, Err(why)) = (c.request.agent, agents) {
            c.ended = Some(why);
        }
        if c.ended.is_some() {
            return;
        }
        let again = c.drawn == Some(frame);
        c.drawn = Some(frame);
        let rects = wanted(&c.request.views, shown);
        let fault = fault(ctx, &rects, shown, &c.request.views);
        match &mut c.stage {
            Stage::Settling { frames } => match fault {
                Some(why) => (*frames, c.waits) = (0, why),
                None => {
                    *frames += !again as u32;
                    if *frames >= SETTLED {
                        c.waits = NOT_SHOWN;
                        c.stage = Stage::Asked { rects, ppp: ctx.pixels_per_point(), screen: ctx.viewport_rect(), got: ask_window(ctx) };
                    }
                }
            },
            Stage::Asked { rects: were, ppp, screen, .. } => {
                let same = *were == rects && *ppp == ctx.pixels_per_point() && *screen == ctx.viewport_rect();
                if let Some(why) = fault.or((!same).then_some(CHANGED)) {
                    // (This one may show it: wait until it is as wanted again, and ask anew.)
                    c.waits = why;
                    c.stage = Stage::Settling { frames: 0 };
                }
            }
            Stage::Writing { .. } => {}
        }
    }

    /// Once a frame, whether the views are shown or not: what became of a picture, if anything.
    pub fn tick(&mut self, ctx: &egui::Context) -> Option<(Request, Result<Taken, String>)> {
        let out = self.step(ctx).and_then(|r| Some((self.now.take()?.request, r)));
        self.begin();
        if self.busy() {
            if self.capturing() {
                // (A hidden window is not drawn otherwise.)
                ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
            }
            ctx.request_repaint_after(Duration::from_millis(20));
        }
        out
    }

    fn step(&mut self, ctx: &egui::Context) -> Option<Result<Taken, String>> {
        let c = self.now.as_mut()?;
        if let Stage::Writing { size, done } = &c.stage {
            return match done.try_recv() {
                Ok(Ok(path)) => Some(Ok(taken(&c.request, Some(&path), *size))),
                Ok(Err(e)) => Some(Err(format!("Could not save the picture: {e}"))),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("Could not save the picture".into())),
            };
        }
        if let Some(why) = c.ended.take() {
            return Some(Err(why));
        }
        // A frame without the views: another tab was shown.
        if c.drawn.is_some_and(|d| ctx.cumulative_frame_nr() > d + 1) {
            (c.waits, c.drawn) = (NOT_SHOWN, None);
            c.stage = Stage::Settling { frames: 0 };
        }
        let image = match &c.stage {
            Stage::Asked { got, .. } => got.lock().unwrap_or_else(|e| e.into_inner()).take(),
            _ => None,
        };
        if let (Some(img), Stage::Asked { rects, ppp, screen, .. }) = (image, &c.stage) {
            let cut = if fits(&img, *screen, *ppp) { crop(&img, rects, *ppp) } else { Err(CHANGED.into()) };
            return match cut {
                Ok(img) => c.deliver(ctx, img),
                Err(e) if c.again => Some(Err(e)),
                Err(_) => {
                    c.again = true;
                    c.stage = Stage::Settling { frames: 0 };
                    None
                }
            };
        }
        (c.since.elapsed() >= self.patience).then(|| Err(c.waits.into()))
    }
}

impl Capture {
    /// The picture is there: copy it, or have it written.
    fn deliver(&mut self, ctx: &egui::Context, img: ColorImage) -> Option<Result<Taken, String>> {
        let size = img.size;
        match self.request.target.clone() {
            Target::Clipboard => {
                ctx.copy_image(img);
                Some(Ok(taken(&self.request, None, size)))
            }
            Target::File { path, overwrite } => {
                let (tell, done) = mpsc::channel();
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    // (Nobody listens once the workspace is gone.)
                    let _ = tell.send(write(&path, overwrite, &img));
                    ctx.request_repaint();
                });
                self.stage = Stage::Writing { size, done };
                None
            }
        }
    }
}

fn taken(r: &Request, path: Option<&Path>, size: [usize; 2]) -> Taken {
    let file = path.map(|p| p.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()));
    let what = file.as_ref().map_or_else(|| format!("Copied {}", r.what), |f| format!("Saved {f}{}", r.place));
    Taken { said: format!("{what} · {} × {} pixels", size[0], size[1]), file, size }
}

fn ask_window(ctx: &egui::Context) -> Got {
    let got = Got::default();
    let (into, wake) = (got.clone(), ctx.clone());
    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
        *into.lock().unwrap_or_else(|e| e.into_inner()) = Some(img);
        wake.request_repaint();
    })));
    got
}

/// Where the views asked for are.
fn wanted(views: &[usize], shown: &[Shown]) -> Vec<Rect> {
    shown.iter().filter(|s| s.rect.is_positive() && (views.is_empty() || views.contains(&s.view))).map(|s| s.rect).collect()
}

/// Why a picture of the views in `rects` would not be the one wanted.
fn fault(ctx: &egui::Context, rects: &[Rect], shown: &[Shown], views: &[usize]) -> Option<&'static str> {
    if rects.is_empty() || (!views.is_empty() && rects.len() < views.len()) {
        Some(NOT_SHOWN)
    } else if covered(ctx, rects) {
        Some(COVERED)
    } else if shown.iter().any(|s| !s.still && rects.contains(&s.rect)) {
        Some(MOVING)
    } else {
        None
    }
}

/// Whether a menu or a window lies over any of `rects`. (Tooltips are left out of the frame:
/// [`without_tooltips`].)
fn covered(ctx: &egui::Context, rects: &[Rect]) -> bool {
    ctx.memory(|m| {
        let over = m.areas().visible_layer_ids().into_iter().filter(|l| !matches!(l.order, Order::Background | Order::Tooltip));
        over.filter_map(|l| m.area_rect(l.id)).any(|a| rects.iter().any(|r| r.intersect(a).is_positive()))
    })
}

/// Whether `img` is the whole window as it was asked for.
fn fits(img: &ColorImage, screen: Rect, ppp: f32) -> bool {
    let size = screen.size() * ppp;
    (img.size[0] as f32 - size.x).abs() <= 1.0 && (img.size[1] as f32 - size.y).abs() <= 1.0
}

/// The parts of the window's picture in `rects` (points), as they lie, on black.
pub fn crop(img: &ColorImage, rects: &[Rect], ppp: f32) -> Result<ColorImage, String> {
    let [w, h] = img.size;
    let pixel = |p: Pos2| [(p.x * ppp).round().clamp(0.0, w as f32) as usize, (p.y * ppp).round().clamp(0.0, h as f32) as usize];
    let parts: Vec<_> = rects.iter().map(|r| (pixel(r.min), pixel(r.max))).filter(|(a, b)| b[0] > a[0] && b[1] > a[1]).collect();
    if parts.is_empty() {
        return Err("The view is too small for a picture".into());
    }
    let lo = [0, 1].map(|i| parts.iter().map(|(a, _)| a[i]).min().unwrap_or(0));
    let hi = [0, 1].map(|i| parts.iter().map(|(_, b)| b[i]).max().unwrap_or(0));
    let size = [hi[0] - lo[0], hi[1] - lo[1]];
    let mut out = vec![Color32::BLACK; size[0] * size[1]];
    for (a, b) in parts {
        for y in a[1]..b[1] {
            let to = (y - lo[1]) * size[0] + a[0] - lo[0];
            for (o, i) in out[to..to + b[0] - a[0]].iter_mut().zip(&img.pixels[y * w + a[0]..y * w + b[0]]) {
                // (The window may be see-through where nothing was painted.)
                *o = Color32::from_rgb(i.r(), i.g(), i.b());
            }
        }
    }
    Ok(ColorImage::new(size, out))
}

/// `path`, or while there is such a file already, the same with a number after its name.
fn free(path: &Path) -> PathBuf {
    let stem = path.file_stem().map_or_else(|| "picture".into(), |s| s.to_string_lossy());
    let ext = path.extension().map_or_else(String::new, |e| format!(".{}", e.to_string_lossy()));
    let numbered = (2u32..).map(|n| path.with_file_name(format!("{stem} {n}{ext}")));
    std::iter::once(path.to_path_buf()).chain(numbered).find(|p| !p.exists()).expect("a free name")
}

/// Write `img` to `path` whole or not at all, its folder made when it is not there. The file
/// written.
fn write(path: &Path, overwrite: bool, img: &ColorImage) -> std::io::Result<PathBuf> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = path.with_file_name(format!(".polymix picture {}.part", std::process::id()));
    let done = save_png(&part, img).and_then(|()| {
        let path = if overwrite { path.to_path_buf() } else { free(path) };
        std::fs::rename(&part, &path).map(|()| path)
    });
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done
}

/// Write a picture as a PNG file.
pub fn save_png(path: &Path, img: &ColorImage) -> std::io::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(&mut file, img.size[0] as u32, img.size[1] as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
    w.write_image_data(&bytes)?;
    w.finish()?;
    std::io::Write::flush(&mut file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2};

    /// An image whose pixels say where they are.
    fn image(w: usize, h: usize) -> ColorImage {
        ColorImage::new([w, h], (0..w * h).map(|i| Color32::from_rgb((i % w) as u8, (i / w) as u8, 200)).collect())
    }

    #[test]
    fn a_view_is_cut_out_at_the_screens_pixels() {
        for ppp in [1.0f32, 1.5, 2.0] {
            let img = image((100.0 * ppp) as usize, (80.0 * ppp) as usize);
            let r = Rect::from_min_max(pos2(10.0, 20.0), pos2(51.0, 61.0));
            let cut = crop(&img, &[r], ppp).unwrap();
            let px = |v: f32| (v * ppp).round() as usize;
            assert_eq!(cut.size, [px(51.0) - px(10.0), px(61.0) - px(20.0)]);
            assert_eq!(cut.pixels[0], Color32::from_rgb(px(10.0) as u8, px(20.0) as u8, 200));
            assert_eq!(*cut.pixels.last().unwrap(), Color32::from_rgb(px(51.0) as u8 - 1, px(61.0) as u8 - 1, 200));
        }
    }

    #[test]
    fn several_views_keep_their_places_with_black_between() {
        let views = [Rect::from_min_size(pos2(10.0, 10.0), vec2(20.0, 30.0)), Rect::from_min_size(pos2(40.0, 10.0), vec2(20.0, 20.0))];
        let cut = crop(&image(100, 80), &views, 1.0).unwrap();
        assert_eq!(cut.size, [50, 30]);
        let at = |x: usize, y: usize| cut.pixels[y * 50 + x];
        assert_eq!((at(0, 0), at(30, 0)), (Color32::from_rgb(10, 10, 200), Color32::from_rgb(40, 10, 200)));
        assert_eq!((at(25, 5), at(35, 25)), (Color32::BLACK, Color32::BLACK));
        // (Past the window's edge there is nothing.)
        assert_eq!(crop(&image(100, 80), &[Rect::from_min_size(pos2(90.0, 70.0), vec2(50.0, 50.0))], 1.0).unwrap().size, [10, 10]);
        assert!(crop(&image(100, 80), &[Rect::NOTHING], 1.0).is_err());
    }

    const SIZE: egui::Vec2 = vec2(300.0, 200.0);
    const VIEW: Shown = Shown { view: 2, rect: Rect { min: pos2(20.0, 30.0), max: pos2(120.0, 90.0) }, still: true };

    /// A window with views in it, whose pictures the test gives when it likes.
    struct Window {
        ctx: egui::Context,
        s: Snapshots,
        asked: Vec<egui::ScreenshotCallback>,
        copied: Vec<ColorImage>,
        said: Vec<Result<Taken, String>>,
        /// Whether agents may have pictures.
        agents: Result<(), String>,
        events: Vec<egui::Event>,
        texts: Vec<String>,
    }

    impl Window {
        fn new() -> Self {
            Self { ctx: egui::Context::default(), s: Snapshots::default(), asked: Vec::new(), copied: Vec::new(), said: Vec::new(), agents: Ok(()), events: Vec::new(), texts: Vec::new() }
        }

        fn frame(&mut self, shown: &[Shown]) {
            self.frame_with(shown, |_| {});
        }

        fn frame_with(&mut self, shown: &[Shown], over: impl Fn(&egui::Context)) {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SIZE)), events: std::mem::take(&mut self.events), ..Default::default() };
            let ctx = self.ctx.clone();
            let mut out = ctx.run_ui(input, |ui| {
                self.said.extend(self.s.tick(ui.ctx()).map(|t| t.1));
                over(ui.ctx());
                if !shown.is_empty() {
                    self.s.drive(ui.ctx(), 7, shown, self.agents.clone());
                }
                without_tooltips(ui.ctx());
            });
            for v in out.viewport_output.values_mut() {
                self.asked.extend(v.commands.drain(..).filter_map(|c| if let egui::ViewportCommand::Screenshot(s) = c { Some(s) } else { None }));
            }
            self.copied.extend(std::mem::take(&mut out.platform_output.commands).into_iter().filter_map(|c| if let egui::OutputCommand::CopyImage(i) = c { Some(i) } else { None }));
            self.texts = out.shapes.iter().filter_map(|s| if let egui::Shape::Text(t) = &s.shape { Some(t.galley.text().to_string()) } else { None }).collect();
            out.drop_without_applying_deltas();
        }

        /// The window's picture is there.
        fn give(&mut self) {
            self.asked.pop().expect("a picture of the window was asked for").complete(Arc::new(image(SIZE.x as usize, SIZE.y as usize)));
        }

        fn until_said(&mut self) -> Result<Taken, String> {
            for _ in 0..400 {
                self.frame(&[VIEW]);
                if let Some(r) = self.said.pop() {
                    return r;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("nothing became of the picture")
        }
    }

    fn copy(views: &[usize], overlays: Option<bool>) -> Request {
        Request { views: views.to_vec(), overlays, target: Target::Clipboard, what: "the axial view".into(), place: String::new(), subject: 7, agent: false }
    }

    #[test]
    fn a_picture_is_taken_once_the_views_are_at_rest_and_the_views_are_as_before() {
        let mut w = Window::new();
        w.s.ask(copy(&[2], Some(false)));
        assert!(w.s.capturing() && !w.s.info(true) && !w.s.info(false));
        let moving = Shown { still: false, ..VIEW };
        for _ in 0..6 {
            w.frame(&[moving]);
        }
        assert!(w.asked.is_empty(), "not while it moves");
        // (A view that is not in the picture may move.)
        let other = Shown { view: 1, rect: Rect::from_min_size(pos2(150.0, 30.0), vec2(80.0, 60.0)), still: false };
        w.frame(&[VIEW, other]);
        w.frame(&[VIEW, other]);
        assert!(w.asked.is_empty());
        w.frame(&[VIEW, other]);
        assert_eq!(w.asked.len(), 1);
        w.frame(&[VIEW, other]);
        assert!(w.s.capturing(), "drawn for the picture until it is there");
        w.give();
        w.frame(&[VIEW, other]);
        assert!(!w.s.busy() && w.s.info(true) && !w.s.info(false));
        assert_eq!(w.said, [Ok(Taken { file: None, size: [100, 60], said: "Copied the axial view · 100 × 60 pixels".into() })]);
        assert_eq!((w.copied.len(), w.copied[0].size), (1, [100, 60]));
        assert_eq!(w.copied[0].pixels[0], Color32::from_rgb(20, 30, 200));
    }

    #[test]
    fn one_that_cannot_be_taken_says_why_and_the_next_has_its_turn() {
        let mut w = Window::new();
        w.s.patience = Duration::from_millis(40);
        w.s.ask(copy(&[2], None));
        w.s.ask(copy(&[], None));
        w.s.ask(copy(&[], None));
        // Another tab is shown.
        w.frame(&[]);
        std::thread::sleep(Duration::from_millis(50));
        w.frame(&[]);
        assert_eq!(w.said, [Err(NOT_SHOWN.into())]);
        assert!(w.s.busy(), "the second one waits (and only one of the same)");
        // A window lies over the view.
        let over = |ctx: &egui::Context| {
            egui::Window::new("over").fixed_pos(pos2(60.0, 40.0)).show(ctx, |ui| ui.label("A window"));
        };
        for _ in 0..5 {
            w.frame_with(&[VIEW], over);
        }
        assert!(w.asked.is_empty());
        std::thread::sleep(Duration::from_millis(50));
        w.frame_with(&[VIEW], over);
        assert_eq!(w.said.pop(), Some(Err(COVERED.into())));
        assert!(!w.s.busy() && !w.s.capturing());
    }

    #[test]
    fn a_picture_made_while_something_came_over_the_view_is_not_used() {
        let mut w = Window::new();
        w.s.ask(copy(&[2], None));
        for _ in 0..3 {
            w.frame(&[VIEW]);
        }
        // (Its first frame only measures it.)
        for _ in 0..2 {
            w.frame_with(&[VIEW], |ctx| {
                egui::Area::new(egui::Id::unique("menu")).fixed_pos(pos2(60.0, 40.0)).show(ctx, |ui| ui.label("A menu"));
            });
        }
        w.give();
        w.frame(&[VIEW]);
        assert!(w.said.is_empty() && w.copied.is_empty());
        for _ in 0..6 {
            w.frame(&[VIEW]);
        }
        w.give();
        w.frame(&[VIEW]);
        assert_eq!(w.copied.len(), 1);
        // The same when the tab was left meanwhile.
        w.s.ask(copy(&[2], None));
        for _ in 0..3 {
            w.frame(&[VIEW]);
        }
        w.frame(&[]);
        w.give();
        w.frame(&[VIEW]);
        assert_eq!((w.copied.len(), w.s.capturing()), (1, true));
    }

    #[test]
    fn a_window_of_another_size_is_tried_once_more() {
        let mut w = Window::new();
        w.s.ask(copy(&[], None));
        for turn in 0..2 {
            for _ in 0..3 {
                w.frame(&[VIEW]);
            }
            w.asked.pop().expect("asked").complete(Arc::new(image(250, 200)));
            w.frame(&[VIEW]);
            assert_eq!(w.said.len(), turn);
        }
        assert_eq!(w.said, [Err(CHANGED.into())]);
        assert!(!w.s.busy() && w.copied.is_empty());
    }

    #[test]
    fn another_image_in_the_views_ends_it() {
        let mut w = Window::new();
        w.s.ask(copy(&[], None));
        w.frame(&[VIEW]);
        let ctx = w.ctx.clone();
        w.s.drive(&ctx, 8, &[VIEW], Ok(()));
        w.frame(&[]);
        assert!(w.said[0].as_ref().is_err_and(|e| e.contains("image changed")), "{:?}", w.said);
    }

    #[test]
    fn a_picture_is_of_the_image_it_was_asked_for() {
        // (Another came while its file's name was chosen, or while it waited for its turn.)
        let mut w = Window::new();
        w.s.ask(Request { subject: 6, ..copy(&[2], None) });
        w.s.ask(copy(&[2], None));
        w.frame(&[VIEW]);
        w.frame(&[VIEW]);
        assert_eq!(w.said, [Err(REPLACED.into())]);
        assert!(w.asked.is_empty() && w.s.capturing(), "the next one is of the image there");
    }

    #[test]
    fn an_agents_picture_is_given_up_when_names_show_before_it_is_taken() {
        let mut w = Window::new();
        let agents = Request { agent: true, ..copy(&[2], None) };
        w.s.ask(agents.clone());
        (0..3).for_each(|_| w.frame(&[VIEW]));
        assert_eq!(w.asked.len(), 1);
        w.agents = Err("names show".into());
        w.frame(&[VIEW]);
        w.give();
        w.frame(&[VIEW]);
        assert_eq!((w.said.pop(), w.copied.len()), (Some(Err("names show".into())), 0));
        // The user's are not held back.
        w.s.ask(copy(&[2], None));
        (0..3).for_each(|_| w.frame(&[VIEW]));
        w.give();
        w.frame(&[VIEW]);
        assert_eq!(w.copied.len(), 1);
    }

    #[test]
    fn p_held_down_is_one_picture_and_other_keys_with_it_are_left() {
        let ctx = egui::Context::default();
        use egui::Modifiers as M;
        let ev = |pressed, repeat, modifiers| egui::Event::Key { key: egui::Key::P, physical_key: None, pressed, repeat, modifiers };
        let press = |repeat, modifiers| {
            let mut got = (None, false);
            let out = ctx.run_ui(egui::RawInput { events: vec![ev(true, repeat, modifiers)], ..Default::default() }, |ui| got = (key(ui.ctx()), ui.input(|i| i.key_pressed(egui::Key::P))));
            out.drop_without_applying_deltas();
            got
        };
        let let_go = || ctx.run_ui(egui::RawInput { events: vec![ev(false, false, M::NONE)], ..Default::default() }, |_| {}).drop_without_applying_deltas();
        assert_eq!(press(false, M::COMMAND), (None, true), "⌘P is another key");
        let_go();
        assert_eq!(press(false, M::NONE), (Some(false), false));
        assert_eq!(press(true, M::NONE), (None, false), "held");
        let_go();
        assert_eq!(press(false, M::SHIFT), (Some(true), false));
        // Pressed again before the first is taken: the same picture.
        let mut w = Window::new();
        w.s.ask(copy(&[2], None));
        w.frame(&[VIEW]);
        w.s.ask(copy(&[2], None));
        assert!(w.s.queue.is_empty());
    }

    #[test]
    fn a_tooltip_over_the_view_is_left_out_of_its_picture() {
        let mut w = Window::new();
        let button = |ctx: &egui::Context| {
            egui::Area::new(egui::Id::unique("bar")).order(Order::Background).fixed_pos(pos2(20.0, 5.0)).show(ctx, |ui| {
                ui.button("Crosshair").on_hover_text("What it does");
            });
        };
        w.ctx.all_styles_mut(|s| s.interaction.tooltip_delay = 0.0);
        let shows = |w: &Window| w.texts.iter().any(|t| t == "What it does");
        w.events = vec![egui::Event::PointerMoved(pos2(40.0, 14.0))];
        for _ in 0..20 {
            w.frame_with(&[VIEW], button);
        }
        assert!(shows(&w), "{:?}", w.texts);
        w.s.ask(copy(&[2], None));
        for _ in 0..4 {
            w.frame_with(&[VIEW], button);
            assert!(!shows(&w));
        }
        w.give();
        w.frame_with(&[VIEW], button);
        assert_eq!(w.copied.len(), 1, "{:?}", w.said);
        w.frame_with(&[VIEW], button);
        assert!(shows(&w), "it comes back");
    }

    #[test]
    fn files_are_numbered_and_never_written_over_unless_told() {
        let dir = std::env::temp_dir().join(format!("polymix-snapshot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("Pictures").join("T1 axial.png");
        let ask = |w: &mut Window, overwrite| {
            w.s.ask(Request { target: Target::File { path: path.clone(), overwrite }, place: " in the image's folder".into(), ..copy(&[2], None) });
            for _ in 0..3 {
                w.frame(&[VIEW]);
            }
            w.give();
            w.until_said().unwrap()
        };
        let mut w = Window::new();
        let first = ask(&mut w, false);
        assert_eq!(first.said, "Saved T1 axial.png in the image's folder · 100 × 60 pixels");
        let read = image::open(&path).unwrap().to_rgba8();
        assert_eq!((read.dimensions(), read.get_pixel(3, 4).0), ((100, 60), [23, 34, 200, 255]));
        assert_eq!(ask(&mut w, false).file.as_deref(), Some("T1 axial 2.png"));
        assert_eq!(ask(&mut w, true).file.as_deref(), Some("T1 axial.png"));
        let mut names: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["T1 axial 2.png", "T1 axial.png"], "nothing left behind");
        // A folder that cannot be made is told.
        w.s.ask(Request { target: Target::File { path: path.join("in a file.png"), overwrite: false }, ..copy(&[2], None) });
        for _ in 0..3 {
            w.frame(&[VIEW]);
        }
        w.give();
        assert!(w.until_said().is_err_and(|e| e.starts_with("Could not save the picture")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

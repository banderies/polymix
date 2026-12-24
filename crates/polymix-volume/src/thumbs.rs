//! The Browser's thumbnail view: a card with a slice for every image under a study (or a
//! folder), whose slices can be scrolled through in place.
//!
//! Only cards in sight are read, a few at a time, and only the slice shown (of a compressed
//! file, what comes before it is decompressed too); what is kept is a small picture. The image
//! being scrolled through is the one held open: its open file, or for a compressed file its
//! voxels, until another is scrolled or it is out of sight.

use mm_volume::load::volume_count;
use mm_volume::model::{Catalog, Volume, Voxels};
use mm_volume::scan::in_the_cloud;
use mm_volume::slice::{dicom_slice_from, file_slice, load_raw_at, open_dicom, raw_slice, read_raw_slice, slice_count, to_grey8, to_rgb8, DicomFile, SliceImage, VolumeData};
use polymix_imaging::nav::{DRAG_PER_SLICE, SCROLL_PER_SLICE};
use polymix_workspace::jobs::Job;
use polymix_workspace::style::ACCENT;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Side of a card's picture, in points.
const SIDE: f32 = 140.0;
/// Longest side of the picture kept, in pixels (sharp on a display with 2 pixels per point).
const PIXELS: usize = 280;
/// Thumbnails read at the same time.
const JOBS: usize = 3;
/// Pictures kept; beyond that, those not seen for longest go.
const KEPT: usize = 400;
/// Largest compressed volume held in memory while it is scrolled (voxels, 4 bytes each); a
/// larger one is decompressed up to the slice each time.
const MAX_HELD_VOXELS: usize = 150_000_000;
/// After the list was scrolled, how long (seconds) the wheel stays the list's although the
/// selected card has come under the pointer.
const LIST_KEEPS_WHEEL: f64 = 0.3;

/// What is held of the image being scrolled through.
#[derive(Clone)]
enum Held {
    Voxels(Arc<VolumeData>),
    File(PathBuf, Arc<DicomFile>),
}

struct Read {
    picture: egui::ColorImage,
    /// Width and height in millimetres.
    mm: egui::Vec2,
    held: Option<Held>,
}

struct Thumb {
    /// The slice wanted (of a clip of one slice, the frame), and how many there are.
    at: usize,
    count: usize,
    /// The slice whose picture this is.
    picture: Option<(usize, egui::TextureHandle, egui::Vec2)>,
    /// Why a slice has no picture.
    error: Option<(usize, String)>,
    /// The frame it was last in sight.
    seen: u64,
}

impl Thumb {
    fn new(v: &Volume) -> Self {
        let slices = slice_count(v);
        let count = if slices > 1 { slices } else { slices * volume_count(v).max(1) };
        // The middle slice, as the preview starts with; the first frame of a clip.
        let at = if slices > 1 { slices / 2 } else { 0 };
        let error = match &v.voxels {
            Voxels::Unsupported(why) => Some(format!("Pixels not readable yet: {why}")),
            _ if count == 0 => Some("No slices".to_string()),
            _ => None,
        };
        Self { at, count, picture: None, error: error.map(|e| (at, e)), seen: 0 }
    }

    fn wants_reading(&self) -> bool {
        self.picture.as_ref().is_none_or(|p| p.0 != self.at) && self.error.as_ref().is_none_or(|e| e.0 != self.at)
    }
}

/// What a card says.
pub struct Card {
    pub title: String,
    pub line: String,
    pub selected: bool,
    pub warn: bool,
    /// A left drag carries the image away (the study browser) instead of scrolling it.
    pub carried: bool,
    pub mark: Option<Mark>,
}

/// Where an image is shown (the study browser).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// In the active window.
    Active,
    /// In another window.
    Shown,
    /// It was before.
    Seen,
}

/// Thumbnails by volume number in the catalog.
#[derive(Default)]
pub struct Thumbs {
    made: HashMap<usize, Thumb>,
    jobs: Vec<(usize, usize, Job<Read>)>,
    /// The image being scrolled through, and what is held of it.
    scrolled: Option<(usize, Option<Held>)>,
    /// Drag and scroll not yet turned into whole slices.
    rest: f32,
    /// The wheel went to a card this frame.
    wheel_taken: bool,
    /// When (UI seconds) the list was last scrolled.
    list_scrolled: Option<f64>,
    frame: u64,
}

impl Thumbs {
    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The catalog changed: `index` gives an old image's number in the new one, if it is there
    /// unchanged.
    pub fn catalog_changed_with(&mut self, index: &dyn Fn(usize) -> Option<usize>) {
        self.made = std::mem::take(&mut self.made).into_iter().filter_map(|(k, t)| Some((index(k)?, t))).collect();
        // Those being read are asked for again when next in sight.
        self.jobs.clear();
        self.scrolled = None;
    }

    /// Nothing is held while the thumbnails are not shown.
    pub fn out_of_sight(&mut self) {
        self.scrolled = None;
    }

    /// Why volume `k` has no picture. (May name its file.)
    pub fn error(&self, k: usize) -> Option<&str> {
        let t = self.made.get(&k)?;
        t.error.as_ref().filter(|e| e.0 == t.at).map(|e| e.1.as_str())
    }

    /// The slice volume `k`'s picture is of.
    #[cfg(test)]
    pub fn shown(&self, k: usize) -> Option<usize> {
        Some(self.made.get(&k)?.picture.as_ref()?.0)
    }

    /// The picture of volume `k` as it is now, with its width and height in millimetres.
    pub fn picture(&self, k: usize) -> Option<(egui::TextureId, egui::Vec2)> {
        self.made.get(&k)?.picture.as_ref().map(|p| (p.1.id(), p.2))
    }

    /// Take in what has been read.
    pub fn tick(&mut self, ctx: &egui::Context) {
        let mut done = Vec::new();
        self.jobs.retain(|(k, at, job)| match job.poll() {
            Some(r) => {
                done.push((*k, *at, r));
                false
            }
            None => true,
        });
        for (k, at, r) in done {
            let Some(t) = self.made.get_mut(&k) else { continue };
            match r {
                Ok(read) => {
                    // The texture is replaced, not changed: the one drawn may be in use.
                    t.picture = Some((at, ctx.load_texture("volume.thumb", read.picture, egui::TextureOptions::LINEAR), read.mm));
                    t.error = None;
                    if let (Some((s, held)), Some(new)) = (&mut self.scrolled, read.held) {
                        if *s == k {
                            *held = Some(new);
                        }
                    }
                }
                Err(e) => t.error = Some((at, format!("{e:#}"))),
            }
        }
    }

    /// Before the cards are drawn.
    pub fn begin(&mut self) {
        self.wheel_taken = false;
        if let Some((k, _)) = &self.scrolled {
            // Scrolled out of sight, folded away or filtered out.
            if self.made.get(k).is_none_or(|t| t.seen != self.frame) {
                self.scrolled = None;
            }
        }
        self.frame += 1;
    }

    /// After the cards are drawn.
    pub fn end(&mut self, ctx: &egui::Context) {
        let (now, wheel) = ctx.input(|i| (i.time, i.raw.events.iter().any(|e| matches!(e, egui::Event::MouseWheel { .. }))));
        if wheel && !self.wheel_taken {
            self.list_scrolled = Some(now);
        }
        if self.made.len() > KEPT {
            let mut seen: Vec<u64> = self.made.values().map(|t| t.seen).collect();
            seen.sort_unstable_by(|a, b| b.cmp(a));
            // Those in sight stay, however many.
            let oldest = seen[KEPT - 1].min(self.frame - 1);
            self.made.retain(|_, t| t.seen > oldest || t.seen == self.frame);
        }
    }

    /// Draw volume `k`'s card, reading its slice if it is in sight and not read yet.
    pub fn card(&mut self, ui: &mut egui::Ui, c: &Arc<Catalog>, k: usize, card: &Card) -> egui::Response {
        let small = egui::TextStyle::Small.resolve(ui.style());
        let row = ui.fonts_mut(|f| f.row_height(&small));
        let pad = 4.0;
        let size = egui::vec2(SIDE + 2.0 * pad, SIDE + 3.0 * row + 3.0 * pad);
        let (rect, r) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), card.selected, format!("{}   {}", card.title, card.line)));
        if !ui.is_rect_visible(rect) {
            return r;
        }
        let v = &c.volumes[k];
        let frame = self.frame;
        let t = self.made.entry(k).or_insert_with(|| Thumb::new(v));
        t.seen = frame;
        let count = t.count;
        let by = self.scroll(ui, &r, card.selected, !card.carried);
        let t = self.made.get_mut(&k).expect("made above");
        if by != 0 && count > 1 {
            t.at = (t.at as i64 + by as i64).clamp(0, count as i64 - 1) as usize;
            if self.scrolled.as_ref().is_none_or(|s| s.0 != k) {
                self.scrolled = Some((k, None));
            }
        }
        let (at, wants) = (t.at, t.wants_reading());
        // The one being scrolled does not wait for the others.
        let scrolled = self.scrolled.as_ref().filter(|s| s.0 == k);
        if wants && !self.jobs.iter().any(|j| j.0 == k) && (scrolled.is_some() || self.jobs.len() < JOBS) {
            let (c, hold, held) = (c.clone(), scrolled.is_some(), scrolled.and_then(|s| s.1.clone()));
            self.jobs.push((k, at, Job::spawn("Reading thumbnail", ui.ctx().clone(), move |_| read(&c.volumes[k], at, hold, held))));
        }

        let t = &self.made[&k];
        let visuals = ui.visuals();
        let painter = ui.painter_at(rect);
        if card.selected {
            painter.rect_filled(rect, 4.0, visuals.selection.bg_fill);
        } else if r.hovered() {
            painter.rect_filled(rect, 4.0, visuals.widgets.hovered.weak_bg_fill);
        }
        let view = egui::Rect::from_min_size(rect.min + egui::vec2(pad, pad), egui::Vec2::splat(SIDE));
        painter.rect_filled(view, 2.0, egui::Color32::BLACK);
        let grey = egui::Color32::from_gray(150);
        if let Some((_, texture, mm)) = &t.picture {
            let scale = (SIDE / mm.x.max(1e-6)).min(SIDE / mm.y.max(1e-6));
            let shown = egui::Rect::from_center_size(view.center(), *mm * scale);
            painter.image(texture.id(), shown, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
        }
        if t.error.as_ref().is_some_and(|e| e.0 == t.at) {
            painter.rect_filled(view, 2.0, egui::Color32::BLACK);
            painter.text(view.center(), egui::Align2::CENTER_CENTER, "No picture", small.clone(), grey);
        } else if t.picture.is_none() {
            painter.text(view.center(), egui::Align2::CENTER_CENTER, "Loading…", small.clone(), grey);
        }
        // Where in the stack: while it is pointed at or scrolled.
        if count > 1 && (r.hovered() || r.dragged()) {
            let text = painter.layout_no_wrap(format!("{} / {count}", t.at + 1), small.clone(), egui::Color32::WHITE);
            let place = egui::Rect::from_min_size(view.right_top() + egui::vec2(-text.size().x - 7.0, 3.0), text.size() + egui::vec2(4.0, 0.0));
            painter.rect_filled(place, 2.0, egui::Color32::from_black_alpha(150));
            painter.galley(place.min + egui::vec2(2.0, 0.0), text, egui::Color32::WHITE);
            let x = view.left() + SIDE * (t.at + 1) as f32 / count as f32;
            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(view.left(), view.bottom() - 3.0), egui::pos2(x, view.bottom())), 0.0, ACCENT);
        }
        let strong = visuals.strong_text_color();
        let weak = if card.selected { strong } else { visuals.weak_text_color() };
        let elided = |text: &str, color, rows| {
            let mut job = egui::text::LayoutJob::single_section(text.to_string(), egui::TextFormat { font_id: small.clone(), color, ..Default::default() });
            job.wrap = egui::text::TextWrapping { max_width: SIDE, max_rows: rows, break_anywhere: false, ..Default::default() };
            painter.layout_job(job)
        };
        // A series' number stays on the line of its description, however long a word that is.
        let title = elided(&card.title.replacen("  ", "\u{a0}\u{a0}", 1), strong, 2);
        let below = view.bottom() + pad;
        let line = elided(&card.line, weak, 1);
        let line_at = egui::pos2(view.left(), below + title.size().y);
        painter.galley(egui::pos2(view.left(), below), title, strong);
        painter.galley(line_at, line, weak);
        if card.warn {
            painter.text(view.left_top() + egui::vec2(3.0, 2.0), egui::Align2::LEFT_TOP, "⚠", egui::TextStyle::Body.resolve(ui.style()), crate::WARN);
        }
        match card.mark {
            Some(Mark::Active) => {
                painter.rect_stroke(view, 2.0, egui::Stroke::new(2.0, ACCENT), egui::StrokeKind::Inside);
            }
            Some(m) => {
                let (p, s) = (view.right_bottom() - egui::vec2(1.0, 4.0), 14.0);
                let colour = if m == Mark::Shown { ACCENT } else { grey };
                painter.add(egui::Shape::convex_polygon(vec![p, p - egui::vec2(s, 0.0), p - egui::vec2(0.0, s)], colour, egui::Stroke::NONE));
            }
            None => {}
        }
        r
    }

    /// Slices to move by: a left drag up or down on any card, as in every image view; the wheel
    /// over the selected card (over the others it scrolls the list).
    fn scroll(&mut self, ui: &egui::Ui, r: &egui::Response, selected: bool, drags: bool) -> i32 {
        let mut points = 0.0;
        let mut per_slice = DRAG_PER_SLICE;
        if r.drag_started_by(egui::PointerButton::Primary) {
            self.rest = 0.0;
        }
        if drags && r.dragged_by(egui::PointerButton::Primary) {
            points = -ui.input(|i| i.pointer.delta().y);
        } else if selected && r.hovered() {
            let (now, zooms, events) = ui.input(|i| (i.time, i.modifiers.command || i.modifiers.ctrl, i.raw.events.clone()));
            if zooms || self.list_scrolled.is_some_and(|t| now - t < LIST_KEEPS_WHEEL) {
                return 0;
            }
            per_slice = SCROLL_PER_SLICE;
            for e in &events {
                if let egui::Event::MouseWheel { unit, delta, .. } = e {
                    self.wheel_taken = true;
                    if delta.y != 0.0 {
                        points += match unit {
                            egui::MouseWheelUnit::Point => delta.y,
                            _ => delta.y.signum() * SCROLL_PER_SLICE * delta.y.abs().round().max(1.0),
                        };
                    }
                }
            }
            ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
        }
        if points == 0.0 {
            return 0;
        }
        self.rest += points;
        let n = (self.rest / per_slice).trunc();
        self.rest -= n * per_slice;
        n as i32
    }
}

/// Read slice `at` of `v` (of a clip of one slice, frame `at`) as a small picture. With `hold`
/// also what makes the next one quick; `held` is that of the last one.
fn read(v: &Volume, at: usize, hold: bool, held: Option<Held>) -> anyhow::Result<Read> {
    let there = |file: &std::path::Path| if in_the_cloud(file) { Err(anyhow::anyhow!("In the cloud, not downloaded: select it to load it")) } else { Ok(()) };
    let (t, k) = if slice_count(v) > 1 { (0, at) } else { (at, 0) };
    let (slice, held) = match &v.voxels {
        Voxels::Raw { file, gzip, .. } => match held {
            Some(Held::Voxels(data)) => (raw_slice(v, &data, k)?, None),
            _ => {
                there(file)?;
                let voxels = v.geometry.as_ref().map_or(0, |g| g.dims[..3].iter().product::<usize>());
                if hold && *gzip && t == 0 && slice_count(v) > 1 && voxels <= MAX_HELD_VOXELS {
                    let data = Arc::new(load_raw_at(v, t, MAX_HELD_VOXELS)?);
                    (raw_slice(v, &data, k)?, Some(Held::Voxels(data)))
                } else {
                    (read_raw_slice(v, t, k)?, None)
                }
            }
        },
        // The slices (or frames) of the first volume come first.
        Voxels::Dicom { slices } => {
            let path = &slices.get(at).ok_or_else(|| anyhow::anyhow!("slice out of range"))?.0;
            let file = match held {
                Some(Held::File(p, file)) if p == *path => file,
                _ => {
                    there(path)?;
                    Arc::new(open_dicom(path)?)
                }
            };
            (dicom_slice_from(&file, v, at)?, hold.then(|| Held::File(path.clone(), file)))
        }
        Voxels::Images { slices } => {
            slices.get(at).map_or(Ok(()), |s| there(&s.0))?;
            (file_slice(v, at)?, None)
        }
        Voxels::Unsupported(why) => anyhow::bail!("Pixels not readable yet: {why}"),
    };
    let mm = egui::vec2((slice.width as f64 * slice.mm_per_pixel[0]) as f32, (slice.height as f64 * slice.mm_per_pixel[1]) as f32);
    Ok(Read { picture: small_picture(&slice), mm, held })
}

/// The slice in its automatic window, at most [`PIXELS`] on a side: each pixel the mean of those
/// it stands for.
fn small_picture(s: &SliceImage) -> egui::ColorImage {
    let (rgb, channels) = match to_rgb8(s, s.auto_window) {
        Some(rgb) => (rgb, 3),
        None => (to_grey8(s, s.auto_window), 1),
    };
    let scale = (PIXELS as f64 / s.width.max(s.height).max(1) as f64).min(1.0);
    let small = |n: usize| ((n as f64 * scale).round() as usize).clamp(1, n.max(1));
    let (w, h) = (small(s.width), small(s.height));
    let mut out = Vec::with_capacity(w * h * channels);
    for y in 0..h {
        let rows = y * s.height / h..(y + 1) * s.height / h;
        for x in 0..w {
            let columns = x * s.width / w..(x + 1) * s.width / w;
            let n = (rows.len() * columns.len()).max(1) as u32;
            for ch in 0..channels {
                let sum: u32 = rows.clone().map(|j| columns.clone().map(|i| rgb[(j * s.width + i) * channels + ch] as u32).sum::<u32>()).sum();
                out.push(((sum + n / 2) / n) as u8);
            }
        }
    }
    if channels == 3 { egui::ColorImage::from_rgb([w, h], &out) } else { egui::ColorImage::from_gray([w, h], &out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_pictures_average_what_they_leave_out() {
        // 560 × 280, black left half and white right half with one grey row in two.
        let (w, h) = (2 * PIXELS, PIXELS);
        let values = (0..w * h).map(|i| if i % w < w / 2 { 0.0 } else if (i % w) % 2 == 0 { 255.0 } else { 155.0 }).collect();
        let mut s = SliceImage { width: w, height: h, values, mm_per_pixel: [1.0; 2], invert: false, auto_window: (127.5, 255.0), rgb: None };
        let p = small_picture(&s);
        assert_eq!(p.size, [PIXELS, PIXELS / 2]);
        assert_eq!((p.pixels[0], p.pixels[PIXELS - 1]), (egui::Color32::BLACK, egui::Color32::from_gray(205)));
        // Colours stay colours; a small slice stays as it is.
        (s.width, s.height, s.values) = (2, 1, vec![0.0; 2]);
        s.rgb = Some(vec![[255, 0, 0], [0, 0, 255]]);
        let p = small_picture(&s);
        assert_eq!((p.size, p.pixels), ([2, 1], vec![egui::Color32::RED, egui::Color32::BLUE]));
    }

    #[test]
    fn the_least_lately_seen_pictures_go() {
        let ctx = egui::Context::default();
        let mut t = Thumbs::default();
        for k in 0..KEPT + 50 {
            t.begin();
            t.made.insert(k, Thumb { at: 0, count: 1, picture: None, error: None, seen: t.frame });
            t.end(&ctx);
        }
        assert!((KEPT - 1..=KEPT).contains(&t.made.len()), "{}", t.made.len());
        assert!(t.made.contains_key(&(KEPT + 49)) && !t.made.contains_key(&0));
    }
}

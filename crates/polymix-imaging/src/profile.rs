//! The values of the images along a distance drawn in the slice views, as graphs in a window
//! over them: one per image, stacked over the same millimetres, each with a value axis of its
//! own (an MRI's values and a CT's cannot share one). When asked, how wide the structure on the
//! line is at a level the user sets: each image has a base, a peak and a share of the way
//! between them, and nothing is worked out until they are switched on.

use crate::measure::{MeasureTool, Measurement, Measurements};
use crate::oblique::{placed_value, values_at};
use crate::slice_view::{on_plane, within, ViewMap};
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke};
use glam::{DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use std::sync::Arc;

/// Most values taken along a line, however long it is.
const MOST: usize = 20_000;

/// Lines of the first and of the second image's graph.
pub const FIRST: Color32 = Color32::from_rgb(80, 170, 235);
pub const SECOND: Color32 = Color32::from_rgb(240, 150, 70);

/// Where an image's values are.
#[derive(Clone)]
pub enum Values {
    Volume(Arc<LoadedVolume>),
    /// On the grid of the image in the views.
    OnGrid(Arc<Vec<f32>>),
}

/// An image to graph along the line.
#[derive(Clone)]
pub struct ProfileImage {
    /// As shown (identifiers masked when hidden).
    pub label: String,
    /// "HU", or nothing where the values have no unit.
    pub unit: &'static str,
    /// Which image it is, for the levels set for it: they are not used for another.
    pub key: String,
    pub values: Values,
    /// Voxel coordinates of the image in the views → this one's.
    pub to_voxel: DMat4,
    pub colour: Color32,
}

impl ProfileImage {
    /// The image in the views itself.
    pub fn own(label: impl Into<String>, unit: &'static str, vol: Arc<LoadedVolume>) -> Self {
        Self { label: label.into(), unit, key: vol.name.clone(), values: Values::Volume(vol), to_voxel: DMat4::IDENTITY, colour: FIRST }
    }

    /// The image shown over it, one of `choices`.
    pub fn over(f: &crate::Fusion, choices: &[(mm_volume::model::Volume, String)]) -> Self {
        let (values, to_voxel) = match &f.placed {
            Some(p) => (Values::Volume(p.volume.clone()), p.to_voxel),
            None => (Values::OnGrid(f.values.clone()), DMat4::IDENTITY),
        };
        let key = format!("overlay {}", if f.source.is_empty() { &f.name } else { &f.source });
        let unit = choices.iter().find(|(v, _)| v.name == f.source).map_or("", |(v, _)| Self::unit_of(v));
        Self { label: f.name.clone(), unit, key, values, to_voxel, colour: SECOND }
    }

    /// "HU" for a CT, going by the file's own header; nothing otherwise.
    pub fn unit_of(image: &mm_volume::model::Volume) -> &'static str {
        if image.fields.iter().any(|f| f.name == "Modality" && f.value.trim() == "CT") { "HU" } else { "" }
    }

    fn spacing(&self, vol: &LoadedVolume) -> [f64; 3] {
        match &self.values {
            Values::Volume(v) => v.geometry.spacing,
            Values::OnGrid(_) => vol.geometry.spacing,
        }
    }

    /// Its value at voxel coordinates `v` of the image in the views, whose grid is `dims`.
    fn at(&self, dims: [usize; 3], v: DVec3) -> f32 {
        let p = self.to_voxel.transform_point3(v);
        match &self.values {
            Values::Volume(vol) => placed_value(vol, p, true),
            Values::OnGrid(values) => values_at(dims, values, p),
        }
    }
}

/// An image's values at even steps along a line, first end to last; NaN outside the image.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub length_mm: f64,
    pub step_mm: f64,
    pub samples: Vec<f32>,
}

impl Profile {
    fn mm(&self, k: usize) -> f64 {
        k as f64 * self.step_mm
    }

    /// The lowest and highest value on the line.
    pub fn range(&self) -> Option<(f64, f64)> {
        let finite = self.samples.iter().filter(|x| x.is_finite());
        let (lo, hi) = finite.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        (lo <= hi).then_some((lo as f64, hi as f64))
    }

    /// The value `mm` along the line.
    fn value(&self, mm: f64) -> f32 {
        let last = self.samples.len() - 1;
        let x = if self.step_mm > 0.0 { (mm / self.step_mm).clamp(0.0, last as f64) } else { 0.0 };
        let k = (x.floor() as usize).min(last.saturating_sub(1));
        let (a, b, f) = (self.samples[k], self.samples[(k + 1).min(last)], (x - k as f64) as f32);
        if f < 1e-4 { a } else if f > 1.0 - 1e-4 { b } else { a + (b - a) * f }
    }
}

/// The `images`' values from `a` to `b` (voxel coordinates of `vol`, the image in the views),
/// all at the same places: at least two to a voxel of the finest of them, between the voxels in
/// a straight line, with no smoothing and no slab.
pub fn profiles(vol: &LoadedVolume, images: &[ProfileImage], a: DVec3, b: DVec3) -> Vec<Profile> {
    let length_mm = (vol.geometry.world(b) - vol.geometry.world(a)).length();
    let finest = images.iter().flat_map(|i| i.spacing(vol)).filter(|s| *s > 0.0).fold(f64::INFINITY, f64::min);
    let n = if finest.is_finite() { ((length_mm / (0.5 * finest)).ceil() as usize).saturating_add(1).clamp(2, MOST) } else { 2 };
    let step_mm = length_mm / (n - 1) as f64;
    images.iter().map(|i| Profile { length_mm, step_mm, samples: (0..n).map(|k| i.at(vol.dims, a.lerp(b, k as f64 / (n - 1) as f64))).collect() }).collect()
}

/// The level a structure's width is measured at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeSetting {
    /// The low and the high value: around a bright structure and in it, or in a dark one and
    /// around it.
    pub base: f64,
    pub peak: f64,
    /// The share of the way from what is around the structure to the structure.
    pub percent: f64,
    /// The structure is darker than what is around it.
    pub dark: bool,
}

impl EdgeSetting {
    /// Halfway between the lowest and the highest value on the line.
    pub fn from_line(p: &Profile) -> Option<Self> {
        let (base, peak) = p.range()?;
        Some(Self { base, peak, percent: 50.0, dark: false })
    }

    pub fn level(&self) -> f64 {
        let way = self.percent / 100.0 * (self.peak - self.base);
        if self.dark { self.peak - way } else { self.base + way }
    }

    pub fn valid(&self) -> bool {
        self.base.is_finite() && self.peak.is_finite() && self.percent > 0.0 && self.percent < 100.0
    }
}

/// Where the values cross the level either side of the structure (`None`: they do not before the
/// line or the image ends).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Width {
    pub from_mm: Option<f64>,
    pub to_mm: Option<f64>,
}

impl Width {
    pub fn mm(&self) -> Option<f64> {
        Some(self.to_mm? - self.from_mm?)
    }

    /// The width, or which edge is missing.
    pub fn text(&self, e: &EdgeSetting) -> String {
        match (self.from_mm, self.to_mm) {
            (Some(a), Some(b)) => format!("{:.2} mm at {:.0}%", b - a, e.percent),
            (None, Some(_)) => "No edge on the A side".into(),
            (Some(_), None) => "No edge on the B side".into(),
            (None, None) => "No edges on this line".into(),
        }
    }
}

/// The width at the level of `e` of the structure that holds the line's highest value (its
/// lowest, for a dark one): from there out each way to where the values cross the level.
pub fn width(p: &Profile, e: &EdgeSetting) -> Width {
    let level = e.level() as f32;
    let in_it = |x: f32| if e.dark { x <= level } else { x >= level };
    let better = |a: f32, b: f32| if e.dark { a < b } else { a > b };
    let mut top: Option<usize> = None;
    for (k, &x) in p.samples.iter().enumerate() {
        if x.is_finite() && in_it(x) && top.is_none_or(|t| better(x, p.samples[t])) {
            top = Some(k);
        }
    }
    let Some(top) = top.filter(|_| e.valid()) else { return Width::default() };
    // From one sample in it to the next out of it.
    let edge = |inside: usize, out: usize| -> Option<f64> {
        let (a, b) = (p.samples[inside], p.samples[out]);
        b.is_finite().then(|| p.mm(inside) + (p.mm(out) - p.mm(inside)) * ((level - a) / (b - a)) as f64)
    };
    let from_mm = (0..top).rev().find(|&k| !in_it(p.samples[k])).and_then(|k| edge(k + 1, k));
    let to_mm = (top + 1..p.samples.len()).find(|&k| !in_it(p.samples[k])).and_then(|k| edge(k - 1, k));
    Width { from_mm, to_mm }
}

/// The window with the graphs, and the distance it is for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProfileUi {
    pub open: bool,
    /// An index into the measurements; `None`: the next distance drawn.
    pub item: Option<usize>,
}

impl ProfileUi {
    /// Distance `k` was drawn or dragged: while the window is open, it shows that one.
    pub(crate) fn follow(&mut self, k: usize, tool: MeasureTool) {
        if self.open && tool == MeasureTool::Ruler {
            self.item = Some(k);
        }
    }

    /// Measurement `k` was deleted.
    pub(crate) fn removed(&mut self, k: usize) {
        self.item = self.item.filter(|p| *p != k).map(|p| p - (p > k) as usize);
    }
}

/// What the window's button and menu items are called.
pub(crate) const TITLE: &str = "Values along the line";
pub(crate) const ABOUT: &str = "A graph of the image's values along this distance, and of the other scan's or the image shown over it";
const ABOUT_WIDTH: &str = "How wide the structure on the line is where the values cross a level between Base and Peak. For structures about as narrow as the image's blur, the width at half height is wider than the structure. With several on the line, the one with the highest value (the lowest, for Dark) is measured";

impl Measurement {
    /// The level set for the image `key` ([`ProfileImage::key`]).
    pub fn edge(&self, key: &str) -> Option<EdgeSetting> {
        self.edges.iter().find(|(k, _)| k == key).map(|(_, e)| *e)
    }

    pub fn set_edge(&mut self, key: &str, set: Option<EdgeSetting>) {
        self.edges.retain(|(k, _)| k != key);
        self.edges.extend(set.map(|e| (key.to_string(), e)));
    }
}

impl Measurements {
    /// Open the graphs for distance `k`.
    pub fn show_profile(&mut self, k: usize) {
        if self.items.get(k).is_some_and(|m| m.tool == MeasureTool::Ruler) {
            self.profile = ProfileUi { open: true, item: Some(k) };
            self.was_used();
        }
    }

    /// The distance graphed, while the window is open.
    pub fn profiled(&self) -> Option<usize> {
        self.profile.item.filter(|&k| self.profile.open && self.items.get(k).is_some_and(|m| m.tool == MeasureTool::Ruler))
    }

    /// Open or close the graphs from the toolbar's menu: for the distance selected or drawn
    /// last, or else with the tool that draws one in hand.
    pub(crate) fn toggle_profile(&mut self) {
        if self.profile.open {
            self.profile.open = false;
            return;
        }
        let rulers = |k: &usize| self.items.get(*k).is_some_and(|m| m.tool == MeasureTool::Ruler);
        let item = self.selected().filter(rulers).or_else(|| (0..self.items.len()).rev().find(rulers));
        self.profile = ProfileUi { open: true, item };
        self.was_used();
        if item.is_none() {
            self.choose(Some(MeasureTool::Ruler));
        }
    }

    /// The window with the `images`' values along the distance graphed (the first is the one in
    /// the views, `vol`), and its marks on the line in the slice views `maps`; over them, after
    /// they are drawn. Returns the place clicked in a graph, in the volume.
    ///
    /// (A picture of the views has the marks alone: [`Self::profile_marks`].)
    pub fn profile_ui(&mut self, ui: &egui::Ui, vol: &LoadedVolume, maps: &[ViewMap], images: &[ProfileImage]) -> Option<DVec3> {
        if self.hidden || !self.profile.open {
            return None;
        }
        let item = self.profiled();
        let (mut open, mut seen) = (true, Seen::default());
        let corner = ui.max_rect().right_top();
        egui::Window::new(TITLE).id(egui::Id::NULL.with("measure.profile")).open(&mut open).default_pos(pos2((corner.x - 470.0).max(20.0), corner.y + 36.0)).default_size(vec2(430.0, 320.0)).collapsible(false).fade_in(false).show(ui.ctx(), |ui| {
            match item {
                Some(k) => seen = graphs(ui, vol, &mut self.items[k], images),
                None => {
                    ui.label("Draw a distance");
                    ui.weak("The values along it are shown here.");
                }
            }
        });
        self.profile.open = open;
        let k = item?;
        let m = &self.items[k];
        paint_marks(ui, vol, maps, m, &seen);
        let (a, b) = (m.points[0], m.points[1]);
        let v = a.lerp(b, seen.clicked?);
        ui.ctx().request_repaint();
        // (Where the image has a value the place is in it, but for the outer half of its last
        // voxels: brought in without leaving a turned plane.)
        let on_line = (0..=64).map(|k| a.lerp(b, k as f64 / 64.0)).find(|p| within(vol, *p) == *p);
        Some(match (m.frame, on_line) {
            (Some(f), Some(from)) => on_plane(vol, from, f[2], v),
            _ => within(vol, v),
        })
    }

    /// The marks alone that the graphs of the `images` leave on the line in the slice views: the
    /// ends' letters and the edges found. For a picture of the views, without the window and what
    /// is under the pointer in it.
    pub fn profile_marks(&self, ui: &egui::Ui, vol: &LoadedVolume, maps: &[ViewMap], images: &[ProfileImage]) {
        let Some(m) = self.profiled().filter(|_| !self.hidden && self.profile.open).map(|k| &self.items[k]) else { return };
        let lines = profiles(vol, images, m.points[0], m.points[1]);
        let widths: Vec<_> = images.iter().zip(&lines).filter_map(|(i, line)| Some((i.colour, width(line, &m.edge(&i.key)?)))).collect();
        paint_marks(ui, vol, maps, m, &Seen { edges: edges(&widths, &lines), ..Default::default() });
    }
}

/// What the graphs show that the slice views show too: shares of the way along the line.
#[derive(Default)]
struct Seen {
    hover: Option<f64>,
    /// Clicked, where the image in the views has a value.
    clicked: Option<f64>,
    edges: Vec<(f64, Color32)>,
}

/// The ends' letters, the place under the pointer in a graph and the edges found, on the line in
/// the views showing it.
fn paint_marks(ui: &egui::Ui, vol: &LoadedVolume, maps: &[ViewMap], m: &Measurement, seen: &Seen) {
    for map in maps {
        let Some(off) = m.off_plane(vol, map) else { continue };
        let fade = |c: Color32| if off <= 0.5 { c } else { c.gamma_multiply(0.4) };
        let painter = ui.painter_at(map.rect);
        let (a, b) = (map.project(m.points[0]).0, map.project(m.points[1]).0);
        let along = (b - a).normalized();
        for (p, letter, out) in [(a, "A", -along), (b, "B", along)] {
            let at = p + out * 12.0;
            painter.text(at + vec2(1.0, 1.0), Align2::CENTER_CENTER, letter, FontId::proportional(12.0), fade(Color32::BLACK));
            painter.text(at, Align2::CENTER_CENTER, letter, FontId::proportional(12.0), fade(Color32::WHITE));
        }
        let across = along.rot90() * 6.0;
        for &(t, colour) in &seen.edges {
            let p = a.lerp(b, t as f32);
            painter.line_segment([p - across, p + across], Stroke::new(4.0, fade(Color32::BLACK)));
            painter.line_segment([p - across, p + across], Stroke::new(2.0, fade(colour)));
        }
        if let Some(t) = seen.hover {
            painter.circle(a.lerp(b, t as f32), 4.0, fade(Color32::WHITE), Stroke::new(1.0, fade(Color32::BLACK)));
        }
    }
}

/// The edges of the `widths` found on the `lines`, each in its image's colour.
fn edges(widths: &[(Color32, Width)], lines: &[Profile]) -> Vec<(f64, Color32)> {
    let length = lines.first().map_or(0.0, |l| l.length_mm);
    widths.iter().flat_map(|(c, w)| [w.from_mm, w.to_mm].into_iter().flatten().map(|mm| (share(mm, length), *c))).collect()
}

/// How far `mm` is along a line of `length`.
fn share(mm: f64, length: f64) -> f64 {
    if length > 0.0 { mm / length } else { 0.0 }
}

/// The window's inside for the distance `m`.
fn graphs(ui: &mut egui::Ui, vol: &LoadedVolume, m: &mut Measurement, images: &[ProfileImage]) -> Seen {
    let lines = profiles(vol, images, m.points[0], m.points[1]);
    header(ui, m, images, &lines);
    let sets: Vec<Option<EdgeSetting>> = images.iter().map(|i| m.edge(&i.key)).collect();
    let on = sets.iter().flatten().count();
    let length = lines.first().map_or(0.0, |l| l.length_mm);
    // The rows of text take what they need; the graphs share the rest of the window.
    let text = 24.0 * images.len() as f32 + 28.0 * on as f32 + 22.0 * (on > 1) as u8 as f32 + 44.0;
    let height = ((ui.available_height() - text) / images.len().max(1) as f32).clamp(80.0, 600.0);
    let mut plots = Vec::new();
    let mut widths = Vec::new();
    for ((image, line), mut set) in images.iter().zip(&lines).zip(sets) {
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
            ui.painter().hline(r.x_range(), r.center().y, Stroke::new(3.0, image.colour));
            ui.add(egui::Label::new(egui::RichText::new(&image.label).strong()).truncate());
            if !image.unit.is_empty() {
                ui.weak(image.unit);
            }
            if let Some(e) = &set {
                ui.strong(width(line, e).text(e)).on_hover_text(ABOUT_WIDTH);
            }
        });
        if let Some(e) = set.as_mut() {
            let was = *e;
            edge_row(ui, &image.key, e, line);
            if *e != was {
                m.set_edge(&image.key, Some(*e));
                ui.ctx().request_repaint();
            }
            widths.push((image.colour, width(line, e)));
        }
        plots.push(Plot::new(ui, line, set, image, height));
    }
    if let [(_, a), (_, b)] = widths[..] {
        if let (Some(a), Some(b)) = (a.mm(), b.mm()) {
            ui.label(format!("difference {:+.2} mm", b - a)).on_hover_text("The second image's width less the first's");
        }
    }
    ui.weak("Interpolated between voxels; the slab is not used");
    let hover = plots.iter().find_map(|p| p.under_pointer());
    let clicked = plots.iter().any(|p| p.response.clicked()).then_some(hover).flatten().filter(|mm| lines[0].value(*mm).is_finite());
    for (p, line) in plots.iter().zip(&lines) {
        p.paint(ui, line, hover);
    }
    let share = |mm: f64| share(mm, length);
    Seen { hover: hover.map(share), clicked: clicked.map(share), edges: edges(&widths, &lines) }
}

/// The switch for the widths, the line's length and *Copy values*.
fn header(ui: &mut egui::Ui, m: &mut Measurement, images: &[ProfileImage], lines: &[Profile]) {
    ui.horizontal(|ui| {
        let have = images.iter().filter(|i| m.edge(&i.key).is_some()).count();
        let (mut all, some) = (have > 0 && have == images.len(), have > 0 && have < images.len());
        if ui.add(egui::Checkbox::new(&mut all, "Width at a level").indeterminate(some)).on_hover_text(ABOUT_WIDTH).changed() {
            for (i, line) in images.iter().zip(lines) {
                let set = m.edge(&i.key).or_else(|| EdgeSetting::from_line(line)).filter(|_| have < images.len());
                m.set_edge(&i.key, set);
            }
        }
        if ui.button("Copy values").on_hover_text("As a table for a spreadsheet: the distance along the line, and each image's value there").clicked() {
            ui.ctx().copy_text(table(images, lines));
        }
        ui.weak(format!("{:.1} mm", lines.first().map_or(0.0, |l| l.length_mm)));
    });
}

/// The level's settings for one image.
fn edge_row(ui: &mut egui::Ui, key: &str, e: &mut EdgeSetting, line: &Profile) {
    ui.push_id(("profile.edge", key), |ui| {
        ui.horizontal(|ui| {
            let span = line.range().map_or(1.0, |(lo, hi)| hi - lo).max(1e-3);
            let digits = (3.0 - span.log10().floor()).clamp(0.0, 6.0) as usize;
            for (name, x, about) in [("Base", &mut e.base, "The low value"), ("Peak", &mut e.peak, "The high value")] {
                ui.label(name).on_hover_text(about);
                ui.add(egui::DragValue::new(x).speed(span / 300.0).max_decimals(digits));
            }
            ui.add(egui::DragValue::new(&mut e.percent).range(1.0..=99.0).speed(0.2).max_decimals(0).suffix(" %")).on_hover_text("How far from what is around the structure (0) to the structure (100)");
            ui.selectable_value(&mut e.dark, false, "Bright").on_hover_text("The structure is brighter than what is around it");
            ui.selectable_value(&mut e.dark, true, "Dark").on_hover_text("The structure is darker than what is around it");
            if ui.button("From the line").on_hover_text("Base and Peak: the lowest and highest value on this line now").clicked() {
                if let Some((lo, hi)) = line.range() {
                    (e.base, e.peak) = (lo, hi);
                }
            }
        });
    });
}

/// The values as tab-separated text: the distance, then a column per image (empty outside it).
pub fn table(images: &[ProfileImage], lines: &[Profile]) -> String {
    let mut out = String::from("mm");
    for i in images {
        out += &format!("\t{}", i.label);
        if !i.unit.is_empty() {
            out += &format!(" ({})", i.unit);
        }
    }
    out.push('\n');
    for k in 0..lines.first().map_or(0, |l| l.samples.len()) {
        out += &format!("{:.3}", lines[0].mm(k));
        for l in lines {
            let x = l.samples[k];
            out += &if x.is_finite() { format!("\t{x}") } else { "\t".into() };
        }
        out.push('\n');
    }
    out
}

/// Round numbers between `lo` and `hi`, about `n` of them, and how many decimals they need.
fn ticks(lo: f64, hi: f64, n: f64) -> (Vec<f64>, usize) {
    let raw = (hi - lo) / n;
    if !(raw > 0.0 && raw.is_finite()) {
        return (Vec::new(), 0);
    }
    let ten = 10f64.powf(raw.log10().floor());
    let at = |step: f64| {
        let first = (lo / step).ceil() as i64;
        (first..first + 200).map(|k| k as f64 * step).take_while(|x| *x <= hi + step * 1e-6).collect::<Vec<_>>()
    };
    // The largest steps that leave enough of them.
    let step = ten * [10.0, 5.0, 2.0, 1.0].into_iter().find(|m| at(ten * m).len() as f64 >= (0.7 * n).round().max(2.0)).unwrap_or(1.0);
    (at(step), (-step.log10().floor()).max(0.0) as usize)
}

/// One image's graph.
struct Plot {
    response: egui::Response,
    inner: Rect,
    length: f64,
    /// Lowest and highest value of the value axis.
    values: (f64, f64),
    set: Option<EdgeSetting>,
    colour: Color32,
    unit: &'static str,
}

impl Plot {
    /// Its place in the window.
    fn new(ui: &mut egui::Ui, line: &Profile, set: Option<EdgeSetting>, image: &ProfileImage, height: f32) -> Self {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width().max(200.0), height), Sense::click());
        let (lo, hi) = line.range().unwrap_or((0.0, 1.0));
        let level = set.map(|e| e.level()).filter(|x| x.is_finite());
        let (lo, hi) = (level.map_or(lo, |x| lo.min(x)), level.map_or(hi, |x| hi.max(x)));
        let pad = if hi > lo { (hi - lo) * 0.06 } else { 1.0 };
        let inner = Rect::from_min_max(rect.min + vec2(48.0, 6.0), rect.max - vec2(12.0, 16.0));
        Self { response, inner, length: line.length_mm, values: (lo - pad, hi + pad), set, colour: image.colour, unit: image.unit }
    }

    fn at(&self, mm: f64, value: f64) -> Pos2 {
        let (lo, hi) = self.values;
        let x = if self.length > 0.0 { mm / self.length } else { 0.0 };
        pos2(self.inner.left() + x as f32 * self.inner.width(), self.inner.bottom() - ((value - lo) / (hi - lo)) as f32 * self.inner.height())
    }

    /// How far along the line the pointer is over it.
    fn under_pointer(&self) -> Option<f64> {
        let p = self.response.hover_pos()?;
        Some(((p.x - self.inner.left()) / self.inner.width()).clamp(0.0, 1.0) as f64 * self.length)
    }

    fn paint(&self, ui: &egui::Ui, line: &Profile, hover: Option<f64>) {
        let painter = ui.painter_at(self.response.rect);
        let (strong, weak) = (ui.visuals().text_color(), ui.visuals().weak_text_color());
        let font = FontId::proportional(10.0);
        let grid = Stroke::new(1.0, weak.gamma_multiply(0.25));
        painter.rect_filled(self.response.rect, 2.0, ui.visuals().extreme_bg_color);
        let (at, digits) = ticks(self.values.0, self.values.1, (self.inner.height() / 25.0).max(2.0) as f64);
        for v in at {
            let y = self.at(0.0, v).y;
            painter.hline(self.inner.x_range(), y, grid);
            painter.text(pos2(self.inner.left() - 4.0, y), Align2::RIGHT_CENTER, format!("{v:.digits$}"), font.clone(), weak);
        }
        let (at, digits) = ticks(0.0, self.length, (self.inner.width() / 60.0).max(1.0) as f64);
        for mm in at {
            let x = self.at(mm, 0.0).x;
            painter.vline(x, self.inner.y_range(), grid);
            // (The ends have their letters.)
            if x > self.inner.left() + 12.0 && x < self.inner.right() - 30.0 {
                painter.text(pos2(x, self.inner.bottom() + 2.0), Align2::CENTER_TOP, format!("{mm:.digits$}"), font.clone(), weak);
            }
        }
        painter.text(pos2(self.inner.left(), self.inner.bottom() + 2.0), Align2::CENTER_TOP, "A", font.clone(), strong);
        painter.text(pos2(self.inner.right(), self.inner.bottom() + 2.0), Align2::CENTER_TOP, "B", font.clone(), strong);
        painter.text(pos2(self.inner.right() - 8.0, self.inner.bottom() + 2.0), Align2::RIGHT_TOP, "mm", font.clone(), weak);
        // The line, broken where the image ends.
        for run in line.samples.iter().enumerate().collect::<Vec<_>>().split(|(_, x)| !x.is_finite()).filter(|r| r.len() > 1) {
            painter.add(Shape::line(run.iter().map(|(k, x)| self.at(line.mm(*k), **x as f64)).collect(), Stroke::new(2.0, self.colour)));
        }
        if let Some(e) = &self.set {
            let y = self.at(0.0, e.level()).y;
            painter.extend(Shape::dashed_line(&[pos2(self.inner.left(), y), pos2(self.inner.right(), y)], Stroke::new(1.0, strong.gamma_multiply(0.7)), 5.0, 4.0));
            let w = width(line, e);
            for mm in [w.from_mm, w.to_mm].into_iter().flatten() {
                painter.circle(self.at(mm, e.level()), 4.0, self.colour, Stroke::new(2.0, ui.visuals().extreme_bg_color));
            }
        }
        if let Some(mm) = hover {
            let value = line.value(mm);
            let x = self.at(mm, 0.0).x;
            painter.vline(x, self.inner.y_range(), Stroke::new(1.0, weak));
            if value.is_finite() {
                painter.circle(self.at(mm, value as f64), 4.0, self.colour, Stroke::new(2.0, ui.visuals().extreme_bg_color));
            }
            let digits = ticks(self.values.0, self.values.1, 100.0).1;
            let value = if value.is_finite() { format!("{value:.digits$} {}", self.unit) } else { "outside the image".into() };
            let left = x < self.inner.center().x;
            let galley = painter.layout_no_wrap(format!("{mm:.2} mm: {}", value.trim_end()), FontId::proportional(11.0), strong);
            let at = pos2(if left { x + 8.0 } else { x - 8.0 - galley.size().x }, self.inner.top() + 2.0);
            painter.rect_filled(Rect::from_min_size(at, galley.size()).expand(3.0), 3.0, ui.visuals().extreme_bg_color.gamma_multiply(0.85));
            painter.galley(at, galley, strong);
        }
    }
}

/// A small graph, for the button that opens them.
pub(crate) fn graph_icon(painter: &egui::Painter, r: Rect, colour: Color32) {
    let at = |x: f32, y: f32| pos2(r.left() + x * r.width(), r.top() + y * r.height());
    let s = Stroke::new(1.0, colour);
    painter.add(Shape::line(vec![at(0.0, 0.0), at(0.0, 1.0), at(1.0, 1.0)], s));
    painter.add(Shape::line(vec![at(0.12, 0.8), at(0.35, 0.75), at(0.45, 0.2), at(0.65, 0.2), at(0.75, 0.75), at(1.0, 0.8)], Stroke::new(1.5, colour)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SliceOptions, SliceView, ViewState};
    use mm_volume::geometry::Geometry;
    use mm_volume::slice::Plane;

    /// A volume whose voxels hold `f` of their place (RAS mm).
    fn volume(dims: [usize; 3], g: Geometry, f: impl Fn(DVec3) -> f64) -> Arc<LoadedVolume> {
        let n = dims.iter().product::<usize>();
        let at = |k: usize| DVec3::new((k % dims[0]) as f64, (k / dims[0] % dims[1]) as f64, (k / (dims[0] * dims[1])) as f64);
        let values = (0..n).map(|k| f(g.world(at(k))) as f32).collect();
        Arc::new(LoadedVolume::from_values("t", dims, values, g))
    }

    fn straight(dims: [usize; 3], spacing: [f64; 3]) -> Geometry {
        Geometry::from_axes([dims[0], dims[1], dims[2], 1], spacing, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO)
    }

    fn one(vol: &Arc<LoadedVolume>, a: DVec3, b: DVec3) -> Profile {
        profiles(vol, &[ProfileImage::own("t", "", vol.clone())], a, b).remove(0)
    }

    /// A line 40 mm along x through a structure around x = 20 mm.
    fn across(f: impl Fn(f64) -> f64) -> Profile {
        let dims = [401, 3, 3];
        one(&volume(dims, straight(dims, [0.1, 1.0, 1.0]), |p| f(p.x - 20.0)), DVec3::new(0.0, 1.0, 1.0), DVec3::new(400.0, 1.0, 1.0))
    }

    #[test]
    fn a_ramp_is_read_exactly_along_any_line() {
        let r = glam::DMat3::from_euler(glam::EulerRot::XYZ, 0.3, -0.5, 0.8);
        let turned = Geometry::from_axes([30, 24, 18, 1], [0.7, 0.9, 1.6], [r.x_axis, r.y_axis, r.z_axis], DVec3::new(-12.0, 5.0, 40.0));
        let ramp = |p: DVec3| 3.0 * p.x - 2.0 * p.y + 5.0 * p.z + 7.0;
        let vol = volume([30, 24, 18], turned, ramp);
        for (a, b) in [([2.0, 3.0, 1.0], [27.5, 20.2, 15.7]), ([1.0, 1.0, 1.0], [1.0, 22.0, 1.0]), ([28.0, 2.0, 16.0], [0.0, 23.0, 0.0])] {
            let (a, b) = (DVec3::from(a), DVec3::from(b));
            let p = one(&vol, a, b);
            let (wa, wb) = (vol.geometry.world(a), vol.geometry.world(b));
            assert!((p.length_mm - wa.distance(wb)).abs() < 1e-9);
            assert!(p.step_mm <= 0.35 + 1e-9, "half the finest voxel: {}", p.step_mm);
            for (k, x) in p.samples.iter().enumerate() {
                let w = wa.lerp(wb, p.mm(k) / p.length_mm);
                assert!((*x as f64 - ramp(w)).abs() < 1e-3, "{x} at {w}");
            }
        }
    }

    #[test]
    fn a_tube_and_a_blurred_one_are_as_wide_as_they_are() {
        let p = across(|x| if x.abs() <= 2.0 { 800.0 } else { 40.0 });
        let e = EdgeSetting::from_line(&p).unwrap();
        assert_eq!((e.base, e.peak, e.percent, e.dark), (40.0, 800.0, 50.0, false));
        let w = width(&p, &e).mm().unwrap();
        assert!((w - 4.0).abs() <= 0.1 + 1e-6, "{w}");
        let sigma = 1.5;
        let p = across(|x| 1000.0 * (-x * x / (2.0 * sigma * sigma)).exp());
        let w = width(&p, &EdgeSetting::from_line(&p).unwrap());
        assert!((w.mm().unwrap() - 2.3548 * sigma).abs() < 0.01, "{w:?}");
        assert!((w.from_mm.unwrap() + w.to_mm.unwrap() - 40.0).abs() < 1e-3, "about its middle: {w:?}");
    }

    /// The share means the same for a dark structure as for a bright one: the way from what is
    /// around it to it.
    #[test]
    fn dark_mirrors_bright_at_every_share() {
        let bump = |x: f64| 1000.0 * (-x * x / 4.0).exp();
        let (bright, dark) = (across(bump), across(|x| 1000.0 - bump(x)));
        let mut before = f64::INFINITY;
        for percent in [10.0, 30.0, 50.0, 70.0, 90.0] {
            let b = width(&bright, &EdgeSetting { base: 0.0, peak: 1000.0, percent, dark: false }).mm().unwrap();
            let d = width(&dark, &EdgeSetting { base: 0.0, peak: 1000.0, percent, dark: true }).mm().unwrap();
            assert!((b - d).abs() < 1e-3, "{b} and {d} at {percent}");
            assert!(b < before, "narrower the nearer the structure's own value");
            before = b;
        }
    }

    #[test]
    fn no_width_without_an_edge_on_both_sides() {
        let p = across(|x| if x > 5.0 { 100.0 } else { 0.0 });
        let e = EdgeSetting::from_line(&p).unwrap();
        let w = width(&p, &e);
        assert!(w.from_mm.is_some() && w.to_mm.is_none() && w.mm().is_none());
        assert_eq!(w.text(&e), "No edge on the B side");
        // The line leaves the image before the structure ends.
        let dims = [20, 20, 20];
        let vol = volume(dims, straight(dims, [1.0; 3]), |p| if p.x > 14.0 { 100.0 } else { 0.0 });
        let p = one(&vol, DVec3::new(5.0, 10.0, 10.0), DVec3::new(30.0, 10.0, 10.0));
        let out = p.samples.iter().filter(|x| x.is_nan()).count() as f64 * p.step_mm;
        assert!((out - 10.5).abs() <= p.step_mm, "{out}");
        assert!(p.value(20.0).is_nan() && p.value(3.0) == 0.0);
        let w = width(&p, &EdgeSetting::from_line(&p).unwrap());
        assert!(w.from_mm.is_some() && w.to_mm.is_none(), "{w:?}");
        // Nothing on the line reaches the level.
        let high = EdgeSetting { base: 0.0, peak: 1e6, percent: 50.0, dark: false };
        assert_eq!(width(&p, &high), Width::default());
        assert_eq!(width(&p, &high).text(&high), "No edges on this line");
        // Nothing of the image on it.
        let p = one(&vol, DVec3::new(50.0, 10.0, 10.0), DVec3::new(60.0, 10.0, 10.0));
        assert!(EdgeSetting::from_line(&p).is_none());
        // A line without length.
        let p = one(&vol, DVec3::splat(4.0), DVec3::splat(4.0));
        assert!(p.samples.len() == 2 && p.length_mm == 0.0 && p.value(0.0) == 0.0);
    }

    /// The same tube in two scans, the second turned and shifted: found at the same place.
    #[test]
    fn a_placed_scan_is_read_at_the_same_anatomy() {
        let tube = |p: DVec3| 500.0 * (-((p.x - 16.0).powi(2) + (p.y - 15.0).powi(2)) / 8.0).exp();
        let dims = [64, 60, 20];
        let first = volume(dims, straight(dims, [0.5, 0.5, 1.0]), tube);
        // Scan 2's world → scan 1's.
        let pose = DMat4::from_translation(DVec3::new(5.0, -3.0, 2.0)) * DMat4::from_rotation_z(10f64.to_radians());
        let g = Geometry::from_axes([80, 80, 30, 1], [0.45, 0.5, 0.8], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-6.0, -6.0, -2.0));
        let second = volume([80, 80, 30], g, |p| 0.3 * tube(pose.transform_point3(p)) + 50.0);
        let to_voxel = second.geometry.matrix().inverse() * pose.inverse() * first.geometry.matrix();
        let images = [ProfileImage::own("a", "", first.clone()), ProfileImage { key: "b".into(), to_voxel, ..ProfileImage::own("b", "HU", second) }];
        let lines = profiles(&first, &images, DVec3::new(10.0, 30.0, 8.0), DVec3::new(56.0, 32.0, 8.0));
        assert_eq!(lines[0].samples.len(), lines[1].samples.len());
        let w = [0, 1].map(|k| width(&lines[k], &EdgeSetting::from_line(&lines[k]).unwrap()));
        assert!((w[0].mm().unwrap() - w[1].mm().unwrap()).abs() < 0.06, "{w:?}");
        assert!((w[0].from_mm.unwrap() - w[1].from_mm.unwrap()).abs() < 0.05, "{w:?}");
        // As a table: a column each.
        let t = table(&images, &lines);
        let rows: Vec<&str> = t.lines().collect();
        assert_eq!((rows[0], rows.len()), ("mm\ta\tb (HU)", lines[0].samples.len() + 1));
        assert!(rows.iter().all(|r| r.split('\t').count() == 3));
    }

    #[test]
    fn round_numbers_on_the_axes() {
        assert_eq!(ticks(-3.0, 98.0, 3.0), (vec![0.0, 50.0], 0));
        assert_eq!(ticks(2.8, 43.8, 2.0), (vec![20.0, 40.0], 0));
        assert_eq!(ticks(0.0, 1.0, 5.0), (vec![0.0, 0.2, 0.4, 0.6000000000000001, 0.8, 1.0], 1));
        assert!(ticks(1.0, 1.0, 3.0).0.is_empty());
    }

    /// The axial view of an image with a bright band in the middle, its distances and the
    /// window with their graphs.
    struct Bench {
        ctx: egui::Context,
        vol: Arc<LoadedVolume>,
        images: Vec<ProfileImage>,
        state: ViewState,
        view: SliceView,
        m: Measurements,
        map: Option<ViewMap>,
        went: Option<DVec3>,
        texts: Vec<(String, Rect)>,
        copied: Option<String>,
    }

    impl Bench {
        fn new() -> Self {
            let dims = [40, 40, 10];
            let vol = volume(dims, straight(dims, [1.0; 3]), |p| if (p.x - 20.0).abs() < 3.0 { 900.0 } else { 100.0 });
            let images = vec![ProfileImage::own("the MR", "", vol.clone())];
            Self { ctx: egui::Context::default(), state: ViewState::new(&vol), vol, images, view: SliceView::new(Plane::Axial), m: Measurements::default(), map: None, went: None, texts: Vec::new(), copied: None }
        }

        fn frame(&mut self, events: Vec<egui::Event>) {
            let time = self.ctx.input(|i| i.time) + 0.15;
            let input = egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1100.0, 700.0))), events, ..Default::default() };
            let ctx = self.ctx.clone();
            let out = ctx.run_ui(input, |ui| {
                self.m.delete_key(ui.ctx());
                let left = self.m.takes_left(ui.ctx(), &self.vol, true);
                let opts = SliceOptions { left_drag_scrolls: !left, ..Default::default() };
                // (The window has room beside the view.)
                let view = Rect::from_min_size(Pos2::ZERO, vec2(600.0, 700.0));
                let r = ui.scope_builder(egui::UiBuilder::new().max_rect(view), |ui| self.view.ui(ui, &self.vol, &mut self.state, None, &opts)).inner;
                self.map = Some(r.map);
                self.m.input(&self.vol, &[(Plane::Axial, r)]);
                let maps = [self.map.unwrap()];
                self.m.paint(ui, &self.vol, &maps, ui.ctx().pointer_hover_pos(), &str::to_string);
                self.went = self.went.or(self.m.profile_ui(ui, &self.vol, &maps, &self.images));
            });
            self.texts.clear();
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut self.texts));
            self.copied = out.platform_output.commands.into_iter().find_map(|c| if let egui::OutputCommand::CopyText(t) = c { Some(t) } else { None });
        }

        fn settle(&mut self) {
            self.frame(vec![]);
            self.frame(vec![]);
        }

        fn at(&self, x: f64, y: f64) -> Pos2 {
            self.map.unwrap().project(DVec3::new(x, y, self.state.cursor.z)).0
        }

        fn drag(&mut self, button: egui::PointerButton, a: Pos2, b: Pos2) {
            let press = |pos, pressed| egui::Event::PointerButton { pos, button, pressed, modifiers: Default::default() };
            for e in [egui::Event::PointerMoved(a), press(a, true), egui::Event::PointerMoved(b), press(b, false)] {
                self.frame(vec![e]);
            }
            self.settle();
        }

        fn shows(&self, text: &str) -> bool {
            self.texts.iter().any(|t| t.0.contains(text))
        }

        fn click_on(&mut self, text: &str) {
            let at = self.texts.iter().find(|t| t.0.starts_with(text)).unwrap_or_else(|| panic!("no “{text}” in {:?}", self.texts)).1.center();
            self.drag(egui::PointerButton::Primary, at, at);
        }

        fn draw(&mut self, a: (f64, f64), b: (f64, f64)) {
            self.m.choose(Some(MeasureTool::Ruler));
            self.settle();
            self.drag(egui::PointerButton::Primary, self.at(a.0, a.1), self.at(b.0, b.1));
            self.m.choose(None);
            self.settle();
        }
    }

    fn texts(s: &Shape, out: &mut Vec<(String, Rect)>) {
        match s {
            Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
            Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
            _ => {}
        }
    }

    #[test]
    fn the_window_opens_from_a_right_click_and_follows_the_distance_dragged() {
        let mut b = Bench::new();
        b.settle();
        b.draw((8.0, 10.0), (32.0, 10.0));
        b.draw((8.0, 30.0), (32.0, 30.0));
        assert_eq!((b.m.items.len(), b.m.profiled()), (2, None));
        assert!(!b.shows("Copy values"));
        let on = b.at(12.0, 10.0);
        b.drag(egui::PointerButton::Secondary, on, on);
        b.click_on(TITLE);
        assert_eq!(b.m.profiled(), Some(0));
        assert!(b.shows("Copy values") && b.shows("the MR") && b.shows("24.0 mm"));
        // The ends' letters stand in the view (on a shadow), and under the graph.
        assert_eq!(b.texts.iter().filter(|t| t.0 == "B").count(), 3);
        // Another one dragged: it is graphed from the first movement on.
        let (from, to) = (b.at(32.0, 30.0), b.at(36.0, 30.0));
        let press = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        b.frame(vec![egui::Event::PointerMoved(from)]);
        b.frame(vec![press(from, true)]);
        assert_eq!(b.m.profiled(), Some(0), "a press alone does not change it");
        b.frame(vec![egui::Event::PointerMoved(to)]);
        assert_eq!(b.m.profiled(), Some(1));
        assert!(b.shows("28.0 mm"), "{:?}", b.texts);
        b.frame(vec![press(to, false)]);
        // A new one drawn takes its place.
        b.draw((10.0, 20.0), (30.0, 20.0));
        assert_eq!(b.m.profiled(), Some(2));
        // Deleting one before it keeps it; deleting it leaves the window waiting for the next.
        b.m.remove(0);
        assert_eq!(b.m.profiled(), Some(1));
        b.m.show_profile(0);
        b.m.remove(1);
        assert_eq!(b.m.profiled(), Some(0));
        b.m.remove(0);
        b.settle();
        assert!(b.m.profile.open && b.m.profiled().is_none() && b.shows("Draw a distance"));
        b.draw((10.0, 20.0), (30.0, 20.0));
        assert_eq!(b.m.profiled(), Some(0));
        // Hidden with everything over the images, and back.
        b.m.hidden = true;
        b.settle();
        assert!(!b.shows("Copy values"));
        b.m.hidden = false;
        b.settle();
        assert!(b.shows("Copy values"));
        b.m.clear();
        assert!(b.m.profiled().is_none());
    }

    #[test]
    fn a_width_only_when_asked_and_a_click_goes_there() {
        let mut b = Bench::new();
        b.settle();
        b.draw((8.0, 10.0), (32.0, 10.0));
        b.m.show_profile(0);
        b.settle();
        assert!(!b.shows("at 50%") && !b.shows("From the line"));
        assert!(b.m.items[0].edges.is_empty());
        b.click_on("Width at a level");
        let e = b.m.items[0].edge("t").expect("set for this image");
        assert_eq!((e.base, e.peak, e.percent, e.dark), (100.0, 900.0, 50.0, false));
        assert!(b.shows("5.00 mm at 50%") || b.shows("6.00 mm at 50%"), "{:?}", b.texts);
        // Base and peak stay the user's when the line moves.
        b.m.items[0].set_edge("t", Some(EdgeSetting { base: 0.0, ..e }));
        let (from, to) = (b.at(32.0, 10.0), b.at(35.0, 10.0));
        b.drag(egui::PointerButton::Primary, from, to);
        assert_eq!(b.m.items[0].edge("t").unwrap().base, 0.0);
        b.click_on("From the line");
        assert_eq!(b.m.items[0].edge("t").unwrap(), e);
        // A second image has a graph of its own, and no width until it is asked for.
        let second = ProfileImage { key: "scan 2".into(), ..ProfileImage::own("the CT", "HU", b.vol.clone()) };
        b.images.push(second);
        b.settle();
        assert!(b.shows("the CT") && b.shows("HU") && !b.shows("difference"));
        b.click_on("Width at a level");
        assert!(b.shows("difference +0.00 mm"), "{:?}", b.texts);
        // Another image in its place: the levels set for that one are not used.
        b.images[1].key = "another".into();
        b.settle();
        assert!(!b.shows("difference") && b.m.items[0].edges.len() == 2);
        // The table.
        b.click_on("Copy values");
        b.images.truncate(1);
        b.settle();
        // A click in the graph: its place, in the volume.
        b.went = None;
        let a = b.texts.iter().filter(|t| t.0 == "A").max_by(|p, q| p.1.min.x.total_cmp(&q.1.min.x)).unwrap().1.center();
        let z = b.texts.iter().filter(|t| t.0 == "B").max_by(|p, q| p.1.min.x.total_cmp(&q.1.min.x)).unwrap().1.center();
        let middle = a.lerp(z, 0.5) - vec2(0.0, 40.0);
        b.drag(egui::PointerButton::Primary, middle, middle);
        let went = b.went.expect("goes there");
        let half = b.m.items[0].points[0].lerp(b.m.items[0].points[1], 0.5);
        assert!(went.distance(half) < 0.2, "{went} and {half}");
        // And its value at the pointer.
        assert!(b.shows("mm: 900") || b.shows("mm: 100"), "{:?}", b.texts);
    }

    #[test]
    fn a_picture_has_the_letters_and_the_edges_without_the_window() {
        let mut b = Bench::new();
        b.settle();
        b.draw((8.0, 10.0), (32.0, 10.0));
        b.m.show_profile(0);
        b.settle();
        b.click_on("Width at a level");
        let maps = [b.map.unwrap()];
        let marks = |b: &Bench| {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1100.0, 700.0))), ..Default::default() };
            let out = egui::Context::default().run_ui(input, |ui| b.m.profile_marks(ui, &b.vol, &maps, &b.images));
            let mut found = Vec::new();
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut found));
            let ticks = out.shapes.iter().filter(|s| matches!(&s.shape, Shape::LineSegment { stroke, .. } if stroke.color == b.images[0].colour)).count();
            out.drop_without_applying_deltas();
            (found.into_iter().map(|t| t.0).collect::<Vec<_>>(), ticks)
        };
        assert_eq!(marks(&b), (["A", "A", "B", "B"].map(String::from).to_vec(), 2), "each letter on its shadow");
        b.m.hidden = true;
        assert_eq!(marks(&b), (vec![], 0));
        (b.m.hidden, b.m.profile.open) = (false, false);
        assert_eq!(marks(&b), (vec![], 0));
    }

    #[test]
    fn the_values_are_copied_as_a_table() {
        let mut b = Bench::new();
        b.settle();
        b.draw((8.0, 10.0), (32.0, 10.0));
        b.m.show_profile(0);
        b.settle();
        let at = b.texts.iter().find(|t| t.0 == "Copy values").unwrap().1.center();
        let press = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        b.frame(vec![egui::Event::PointerMoved(at)]);
        b.frame(vec![press(true)]);
        b.frame(vec![press(false)]);
        let t = b.copied.clone().expect("copied");
        assert!(t.starts_with("mm\tthe MR\n0.000\t100\n"), "{t}");
    }
}

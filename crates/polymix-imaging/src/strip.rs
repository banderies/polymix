//! An image read along a vessel: a picture whose columns follow its centerline.
//!
//! [`StripGrid::lumen`] straightens the vessel: the centerline is a level line in the middle,
//! its start at the left, and every column is the image along a line across the vessel there.
//! Both ways have one scale, so diameters are true; along the picture, only distances on the
//! centerline are (on the inside of a bend the image is stretched, and past
//! [`VesselGeom::bends`] it repeats itself).
//!
//! [`StripGrid::curved`] shows its course instead, stretched: a straight line of one direction is
//! swept along the centerline, and the surface it makes is unrolled. Every length on that
//! surface is true, so the centerline is as long in the picture as it is.
//!
//! [`StripView`] shows such a picture with the colours, slab, second image and labels of the
//! slice views ([`crate::slice_view`]) and their mouse controls ([`Nav`]), except that the left
//! button and the wheel move along the vessel.

use crate::histogram;
use crate::layers::{ColourMap, Compare, Fusion, FusionLook, Slab, SlabMode};
use crate::nav::Nav;
use crate::oblique::{combine, direction_letter, nearest, placed_value, values_at};
use crate::slice_view::{colour_cost, for_rows, second_id, take_wheel, volume_id, LabelOverlay, Level, Outline, Palette, Second, VolumeId};
use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use glam::{DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Most pixels of a picture: more is finer than any image it is read from needs.
const PIXELS: f64 = 2.0e6;
/// Most pixels of a picture along either side (less where the graphics card takes less).
pub const SIDE: usize = 4096;
/// What reading one value between the voxels costs, in the units of
/// [`crate::slice_view::for_rows`].
const SAMPLE_COST: usize = 20;
/// Turn about the vessel for a notch of the wheel, and for a point of ⌥ + drag, in degrees.
const TURN_PER_NOTCH: f32 = 5.0;
const TURN_PER_POINT: f32 = 0.5;

/// A vessel's line with the directions carried along it, every `step` mm from its start.
#[derive(Clone, Debug, Default)]
pub struct VesselGeom {
    /// The centre, the direction along the vessel, down in a picture that is not turned, and
    /// the first × the second; RAS, mm.
    pub frames: Vec<[DVec3; 4]>,
    pub step: f64,
}

impl VesselGeom {
    pub fn length(&self) -> f64 {
        self.frames.len().saturating_sub(1) as f64 * self.step
    }

    /// The sample before `s` mm, and how far it is on to the next (0–1).
    fn sample(&self, s: f64) -> (usize, f64) {
        let last = self.frames.len().saturating_sub(1);
        let x = (s / self.step.max(1e-9)).clamp(0.0, last as f64);
        let i = (x as usize).min(last.saturating_sub(1));
        (i, x - i as f64)
    }

    /// The centre `s` mm from the start, the direction across the vessel that `turn` (radians)
    /// has downwards, and the one through the picture.
    fn at(&self, s: f64, turn: f64) -> [DVec3; 3] {
        let (i, f) = self.sample(s);
        let (a, b) = (self.frames[i], self.frames[(i + 1).min(self.frames.len() - 1)]);
        // (Samples half a voxel apart: between them the directions hardly change.)
        let mix = |k: usize| a[k].lerp(b[k], f);
        let along = mix(1).normalize_or(a[1]);
        let down = mix(2) * turn.cos() + mix(3) * turn.sin();
        let down = (down - along * along.dot(down)).normalize_or(a[2]);
        [mix(0), down, along.cross(down)]
    }

    /// Where the straightened picture starts to repeat itself on the inside of bends: lines of
    /// (mm along, mm down), within half of `across_mm` of the vessel. Beyond them the lines
    /// across the vessel have already crossed those before.
    pub fn bends(&self, turn: f64, across_mm: f64) -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
        let mut last: Option<f64> = None;
        for (i, w) in self.frames.windows(2).enumerate() {
            let s = (i as f64 + 0.5) * self.step;
            let down = w[0][2] * turn.cos() + w[0][3] * turn.sin();
            let bend = (w[1][1] - w[0][1]).dot(down) / self.step;
            let at = Some(1.0 / bend).filter(|w| w.is_finite() && w.abs() < 0.5 * across_mm);
            match (at, last) {
                // (On the same side of the vessel.)
                (Some(w), Some(l)) if w * l > 0.0 => out.last_mut().expect("a line begun").push([s, w]),
                (Some(w), _) => out.push(vec![[s, w]]),
                (None, _) => {}
            }
            last = at;
        }
        out.retain(|l| l.len() > 1);
        out
    }
}

/// Where the pixels of a picture along a vessel lie in the patient.
#[derive(Clone, Debug)]
pub struct StripGrid {
    /// Per column: its middle, the direction down it and the one through the picture (unit);
    /// RAS, mm.
    pub columns: Arc<Vec<[DVec3; 3]>>,
    pub rows: usize,
    /// Pixel size, mm, both ways.
    pub px: f64,
    /// The top edge, mm down from the middle.
    pub top: f64,
    /// Another for every other grid.
    pub id: u64,
}

/// The pixel size, columns and rows of a picture of `along` × `across` mm of an image whose
/// smallest voxel is `smallest` mm: half a voxel, or as much more as keeps it from having too
/// many pixels (at most `side` along either side).
fn pixels(along: f64, across: f64, smallest: f64, side: usize) -> (f64, usize, usize) {
    let most = side.clamp(1, SIDE) as f64;
    let px = (0.5 * smallest).max(along / most).max(across / most).max((along * across / PIXELS).sqrt()).max(1e-6);
    let n = |mm: f64| (mm / px - 1e-9).ceil().clamp(1.0, most) as usize;
    (px, n(along), n(across))
}

impl StripGrid {
    fn new(columns: Vec<[DVec3; 3]>, rows: usize, px: f64) -> Self {
        let top = -0.5 * rows as f64 * px;
        let mut h = DefaultHasher::new();
        columns.iter().flatten().for_each(|v| v.to_array().map(f64::to_bits).hash(&mut h));
        (rows, px.to_bits()).hash(&mut h);
        Self { columns: Arc::new(columns), rows, px, top, id: h.finish() }
    }

    /// The vessel straightened, `across_mm` wide, turned by `turn` (radians) about itself; of
    /// at most `side` pixels each way. `None` for a line without length.
    pub fn lumen(path: &VesselGeom, turn: f64, across_mm: f64, smallest: f64, side: usize) -> Option<Self> {
        let length = path.length();
        if !(length > 0.0 && across_mm > 0.0) {
            return None;
        }
        let (px, n, rows) = pixels(length, across_mm, smallest, side);
        let columns = (0..n).map(|i| path.at((i as f64 + 0.5) * px, turn)).collect();
        Some(Self::new(columns, rows, px))
    }

    /// The vessel's course unrolled flat, with half of `across_mm` more above and below it, and
    /// where its centerline runs in the picture. `turn` (radians) turns the direction shown
    /// upright about the line from the path's start to the point farthest from it: at 0 the
    /// head is up, or the front.
    pub fn curved(path: &VesselGeom, turn: f64, across_mm: f64, smallest: f64, side: usize) -> Option<(Self, Track)> {
        let points: Vec<DVec3> = path.frames.iter().map(|f| f[0]).collect();
        let first = *points.first()?;
        let far = points.iter().map(|p| *p - first).max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))?;
        if !(far.length() > 0.0 && across_mm > 0.0) {
            return None;
        }
        let axis = far.normalize();
        let level = -head_or_front(axis);
        let down = (level * turn.cos() + axis.cross(level) * turn.sin()).normalize();
        let (low, high) = points.iter().map(|p| p.dot(down)).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
        let middle = 0.5 * (low + high);
        // Along the picture: how far the line has gone, but for what it went up or down.
        let mut at = vec![[0.0, 0.0, first.dot(down) - middle]];
        for (i, w) in points.windows(2).enumerate() {
            let d = w[1] - w[0];
            let along = at[i][1] + (d - down * d.dot(down)).length();
            at.push([(i + 1) as f64 * path.step, along, w[1].dot(down) - middle]);
        }
        let (px, n, rows) = pixels(at.last()?[1], high - low + across_mm, smallest, side);
        let through = |i: usize| (points[i + 1] - points[i]).cross(down).try_normalize();
        // (Where it goes straight up or down, as beside it.)
        let mut last = (0..points.len() - 1).find_map(through)?;
        let mut i = 0;
        let columns = (0..n)
            .map(|k| {
                let x = (k as f64 + 0.5) * px;
                while i + 2 < at.len() && at[i + 1][1] <= x {
                    i += 1;
                }
                let gone = at[i + 1][1] - at[i][1];
                let p = points[i].lerp(points[i + 1], if gone > 0.0 { ((x - at[i][1]) / gone).clamp(0.0, 1.0) } else { 0.5 });
                last = through(i).unwrap_or(last);
                [p + down * (middle - p.dot(down)), down, last]
            })
            .collect();
        Some((Self::new(columns, rows, px), Track { at }))
    }

    pub fn size(&self) -> [usize; 2] {
        [self.columns.len(), self.rows]
    }

    /// Its size in mm.
    fn content(&self) -> Vec2 {
        Vec2::new((self.columns.len() as f64 * self.px) as f32, (self.rows as f64 * self.px) as f32)
    }

    fn column(&self, along_mm: f64) -> [DVec3; 3] {
        self.columns[((along_mm / self.px).max(0.0) as usize).min(self.columns.len() - 1)]
    }

    /// The point (RAS) shown `along_mm` from the left edge (in the column there) and `down_mm`
    /// from the middle.
    pub fn world(&self, along_mm: f64, down_mm: f64) -> DVec3 {
        let [c, down, _] = self.column(along_mm);
        c + down * down_mm
    }

    /// The patient's directions at the top and the bottom of the picture `along_mm` from its
    /// left edge.
    pub fn letters(&self, along_mm: f64) -> [&'static str; 2] {
        let down = self.column(along_mm)[1];
        [direction_letter(-down), direction_letter(down)]
    }

    /// How far `p` (RAS) lies from the column `along_mm` from the left edge: down it, and
    /// through the picture, mm.
    pub fn off(&self, along_mm: f64, p: DVec3) -> (f64, f64) {
        let [c, down, through] = self.column(along_mm);
        ((p - c).dot(down), (p - c).dot(through))
    }

    /// `value` at every pixel, given the voxel coordinates `to_voxel` puts it at: `steps`
    /// samples on each side through the picture combined as `mode`.
    fn sample(&self, to_voxel: &DMat4, steps: i64, mode: SlabMode, value: impl Fn(DVec3) -> f32 + Sync) -> Vec<f32> {
        let columns = self.in_voxels(to_voxel);
        let mut out = vec![f32::NAN; columns.len() * self.rows];
        for_rows(&mut out, columns.len(), SAMPLE_COST * (2 * steps as usize + 1), |y, row| {
            let down = self.top + (y as f64 + 0.5) * self.px;
            for (o, [c, d, n]) in row.iter_mut().zip(&columns) {
                let p = *c + *d * down;
                *o = if steps == 0 { value(p) } else { combine((-steps..=steps).map(|k| value(p + *n * (k as f64 * self.px))), mode) };
            }
        });
        out
    }

    /// The label of the voxel nearest every pixel; 0 outside.
    fn sample_labels(&self, to_voxel: &DMat4, dims: [usize; 3], labels: &[u8]) -> Vec<u8> {
        let columns = self.in_voxels(to_voxel);
        let mut out = vec![0; columns.len() * self.rows];
        for_rows(&mut out, columns.len(), SAMPLE_COST / 2, |y, row| {
            let down = self.top + (y as f64 + 0.5) * self.px;
            for (o, [c, d, _]) in row.iter_mut().zip(&columns) {
                let v = (*c + *d * down).round();
                if (0..3).all(|a| v[a] >= 0.0 && v[a] < dims[a] as f64) {
                    *o = labels[(v.z as usize * dims[1] + v.y as usize) * dims[0] + v.x as usize];
                }
            }
        });
        out
    }

    fn in_voxels(&self, to_voxel: &DMat4) -> Vec<[DVec3; 3]> {
        self.columns.iter().map(|[c, d, n]| [to_voxel.transform_point3(*c), to_voxel.transform_vector3(*d), to_voxel.transform_vector3(*n)]).collect()
    }
}

/// The direction toward the head as far as it goes square to `along`, or toward the front where
/// `along` runs nearly up or down: how the vessels' sections are held too.
fn head_or_front(along: DVec3) -> DVec3 {
    let s = DVec3::Z - along * along.z;
    let u = if s.length() > 0.3 { s } else { DVec3::Y - along * along.y };
    u.normalize_or(along.any_orthonormal_vector())
}

/// Where the centerline runs in the picture of its course ([`StripGrid::curved`]).
#[derive(Clone, Debug)]
pub struct Track {
    /// From sample to sample: the distance along the vessel, along the picture (it never goes
    /// back) and down from its middle, mm.
    pub at: Vec<[f64; 3]>,
}

impl Track {
    /// The point `s` mm along the vessel: (mm along the picture, mm down).
    pub fn of_s(&self, s: f64) -> (f64, f64) {
        let i = self.at.partition_point(|a| a[0] < s).clamp(1, self.at.len() - 1);
        let (a, b) = (self.at[i - 1], self.at[i]);
        let f = ((s - a[0]) / (b[0] - a[0]).max(1e-12)).clamp(0.0, 1.0);
        (a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)
    }

    /// The distance along the vessel shown `along_mm` from the picture's left edge; where the
    /// line goes straight up or down there, the middle of that stretch.
    pub fn s_at(&self, along_mm: f64) -> f64 {
        let (lo, hi) = (self.at.partition_point(|a| a[1] < along_mm - 1e-6), self.at.partition_point(|a| a[1] <= along_mm + 1e-6));
        if hi > lo {
            return 0.5 * (self.at[lo][0] + self.at[hi - 1][0]);
        }
        let i = lo.clamp(1, self.at.len() - 1);
        let (a, b) = (self.at[i - 1], self.at[i]);
        a[0] + (b[0] - a[0]) * ((along_mm - a[1]) / (b[1] - a[1]).max(1e-12)).clamp(0.0, 1.0)
    }
}

/// Where a picture along a vessel was drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripMap {
    /// The view.
    pub rect: Rect,
    /// The whole picture (more than the view shows, zoomed in).
    pub image: Rect,
    pub px: f64,
    pub size: [usize; 2],
    pub top: f64,
}

impl StripMap {
    /// Where the point `along_mm` from the picture's left edge and `down_mm` from its middle is
    /// on the screen.
    pub fn screen(&self, along_mm: f64, down_mm: f64) -> Pos2 {
        let k = self.points_per_mm() as f64;
        Pos2::new(self.image.min.x + (along_mm * k) as f32, self.image.min.y + ((down_mm - self.top) * k) as f32)
    }

    /// The other way: (mm along, mm down).
    pub fn at(&self, p: Pos2) -> (f64, f64) {
        let k = self.points_per_mm() as f64;
        ((p.x - self.image.min.x) as f64 / k, (p.y - self.image.min.y) as f64 / k + self.top)
    }

    /// One scale, both ways.
    pub fn points_per_mm(&self) -> f32 {
        self.image.width() / (self.size[0] as f64 * self.px) as f32
    }
}

/// What a picture along a vessel is of.
pub struct StripImage<'a> {
    pub vol: &'a LoadedVolume,
    /// The grid's millimetres → the voxels of `vol`.
    pub to_voxel: DMat4,
    pub window: (f64, f64),
    pub colour_map: ColourMap,
    pub slab: Slab,
    pub smooth: bool,
    pub fusion: Option<&'a Fusion>,
    pub labels: Option<&'a LabelOverlay<'a>>,
    /// The divider of a wipe is drawn, as in the slice views ([`crate::SliceOptions::info`]).
    pub info: bool,
    /// The histogram shows while the window is dragged ([`crate::SliceOptions::chrome`]).
    pub chrome: bool,
}

/// A matrix as something to compare.
type Bits = [u64; 16];

fn bits(m: &DMat4) -> Bits {
    m.to_cols_array().map(f64::to_bits)
}

/// Which samples: of which values, read how, on which grid, in what slab, between the voxels
/// or not.
type Samples = (VolumeId, Bits, u64, i64, SlabMode, bool);

/// What the texture shows.
#[derive(Clone, Debug, PartialEq)]
struct Shown {
    values: Samples,
    second: Option<Samples>,
    labels: Option<Labels>,
    window: (f64, f64),
    colour_map: ColourMap,
    /// The second image's colours (not itself: it would be kept in memory).
    fusion: Option<FusionLook>,
    colours: Vec<Color32>,
    opacity: u32,
}

/// Which labels (their address and version), read how, on which grid.
type Labels = (usize, u64, Bits, u64);

/// What the user did over a picture this frame.
pub struct StripResponse {
    pub response: egui::Response,
    pub map: StripMap,
    /// The left button is held: the place it is at, mm along (within the picture).
    pub scrub: Option<f64>,
    /// It was pressed in this frame.
    pub pressed: bool,
    /// The press that moved along turned into a window / level drag: back to where it was.
    pub undone: bool,
    /// The wheel, in slices (positive = on; fractions of one too).
    pub scroll: f32,
    /// Turned about the vessel by this many degrees.
    pub turn: f32,
    /// Window / level drag, in points ([`crate::drag_window`]).
    pub window: Option<Vec2>,
    pub double_clicked: bool,
    /// Zoomed or panned.
    pub moved: bool,
}

/// A picture along a vessel on the screen, and what it was last read from: a change of the
/// window or the fader colours it anew, a change of the second image's place reads that one
/// alone.
#[derive(Default)]
pub struct StripView {
    pub nav: Nav,
    texture: Option<egui::TextureHandle>,
    values_of: Option<Samples>,
    values: Vec<f32>,
    second_of: Option<Samples>,
    second: Vec<f32>,
    labels_of: Option<Labels>,
    labels: Vec<u8>,
    shown: Option<Shown>,
    /// The left button went down here, and nothing else since.
    scrubbing: bool,
    /// How often the values, the second image's and the labels were read.
    reads: [usize; 3],
}

impl StripView {
    /// Show the picture of `img` on `grid` in the space left in `ui`.
    pub fn ui(&mut self, ui: &mut egui::Ui, grid: &StripGrid, img: &StripImage) -> StripResponse {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let turn_wheel = response.hovered() && ui.input(|i| i.modifiers.shift && !i.modifiers.command && !i.modifiers.ctrl);
        let mut turn = if turn_wheel { take_wheel(ui.ctx()) * TURN_PER_NOTCH } else { 0.0 };
        let ev = self.nav.handle(ui, &response);
        if let Some((a, b)) = ev.rotate {
            // (The side of the vessel toward the viewer follows the hand.)
            turn += (a.y - b.y) * TURN_PER_POINT;
        }
        let map = self.map(grid, rect);
        let (pressed, undone) = self.press(ui, &response);
        let along = |p: Pos2| map.at(p).0.clamp(0.0, grid.columns.len() as f64 * grid.px);
        // (A click that came and went between two frames too.)
        let at = if self.scrubbing || (response.clicked() && !ui.input(|i| i.modifiers.alt)) { response.interact_pointer_pos() } else { None };
        self.update(ui.ctx(), grid, img);
        self.paint(ui, &map, img);
        let key = (volume_id(img.vol), img.vol.range.0.to_bits(), img.vol.range.1.to_bits());
        if img.chrome {
            histogram::show(ui, response.id, rect, rect.bottom() - 24.0, key, &img.vol.values, img.window, img.vol.invert, self.nav.windowing());
        }
        StripResponse {
            map,
            scrub: at.map(along),
            pressed,
            undone,
            scroll: ev.wheel,
            turn,
            window: ev.window,
            double_clicked: ev.double_clicked,
            moved: ev.moved,
            response,
        }
    }

    /// Where the picture is drawn in `rect`.
    pub fn map(&self, grid: &StripGrid, rect: Rect) -> StripMap {
        StripMap { rect, image: self.nav.image_rect(rect, grid.content()), px: grid.px, size: grid.size(), top: grid.top }
    }

    /// Follow the left button: whether it was pressed for moving along just now, and whether
    /// that has just become another gesture.
    fn press(&mut self, ui: &egui::Ui, r: &egui::Response) -> (bool, bool) {
        let (pressed, primary, others, alt) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down(), i.modifiers.alt));
        let was = self.scrubbing;
        if pressed && r.is_pointer_button_down_on() && !others && !alt {
            self.scrubbing = true;
        }
        self.scrubbing &= primary && !others;
        (self.scrubbing && !was, was && primary && others)
    }

    /// Read what changed since the last frame, and colour the picture where anything did.
    fn update(&mut self, ctx: &egui::Context, grid: &StripGrid, img: &StripImage) {
        let steps = if img.slab.mode == SlabMode::Off { 0 } else { (0.5 * img.slab.mm / grid.px).round().max(0.0) as i64 };
        let (vol, mode) = (img.vol, img.slab.mode);
        let samples = |of: VolumeId, m: &DMat4| (of, bits(m), grid.id, steps, mode, img.smooth);
        let of = samples(volume_id(vol), &img.to_voxel);
        if self.values_of != Some(of) {
            self.values = grid.sample(&img.to_voxel, steps, mode, |v| placed_value(vol, v, img.smooth));
            self.values_of = Some(of);
            self.reads[0] += 1;
        }
        let fusion = img.fusion.filter(|f| f.placed.is_some() || f.on_grid_of(vol));
        let second = fusion.map(|f| match &f.placed {
            Some(p) => samples(second_id(f, vol), &(p.to_voxel * img.to_voxel)),
            None => samples(second_id(f, vol), &img.to_voxel),
        });
        if let Some((f, of)) = fusion.zip(second).filter(|(_, of)| self.second_of != Some(*of)) {
            self.second = match &f.placed {
                Some(p) => grid.sample(&(p.to_voxel * img.to_voxel), steps, mode, |v| placed_value(&p.volume, v, img.smooth)),
                None if img.smooth => grid.sample(&img.to_voxel, steps, mode, |v| values_at(vol.dims, &f.values, v)),
                None => grid.sample(&img.to_voxel, steps, mode, |v| nearest(vol.dims, &f.values, v)),
            };
            self.second_of = Some(of);
            self.reads[1] += 1;
        }
        let overlay = img.labels.filter(|o| o.labels.len() == vol.dims.iter().product::<usize>());
        let labels = overlay.map(|o| (o.labels.as_ptr() as usize, o.version, bits(&img.to_voxel), grid.id));
        if let Some((o, of)) = overlay.zip(labels).filter(|(_, of)| self.labels_of != Some(*of)) {
            self.labels = grid.sample_labels(&img.to_voxel, vol.dims, o.labels);
            self.labels_of = Some(of);
            self.reads[2] += 1;
        }
        let shown = Shown {
            values: of,
            second,
            labels,
            window: img.window,
            colour_map: img.colour_map,
            fusion: fusion.map(Fusion::look),
            colours: overlay.map_or(Vec::new(), |o| o.colours.to_vec()),
            opacity: overlay.map_or(0, |o| o.opacity.to_bits()),
        };
        if self.shown.as_ref() == Some(&shown) && self.texture.is_some() {
            return;
        }
        let image = egui::ColorImage::new(grid.size(), self.colours(grid.size(), img, fusion, overlay));
        let options = if img.smooth { egui::TextureOptions::LINEAR } else { egui::TextureOptions::NEAREST };
        match &mut self.texture {
            Some(t) => t.set(image, options),
            None => self.texture = Some(ctx.load_texture("strip", image, options)),
        }
        self.shown = Some(shown);
    }

    /// The picture's colours, as the slice views have them.
    fn colours(&self, size: [usize; 2], img: &StripImage, fusion: Option<&Fusion>, overlay: Option<&LabelOverlay>) -> Vec<Color32> {
        let [w, h] = size;
        let palette = Palette {
            level: Level::new(img.window, img.vol.invert),
            lut: img.colour_map.lut(),
            second: fusion.map(|f| Second {
                values: &self.second,
                level: Level::new(f.window, false),
                lut: f.colour_map.lut(),
                compare: f.compare,
                opacity: f.opacity.clamp(0.0, 1.0),
                divider: divider(f, w),
                showing: f.showing,
            }),
        };
        let outline = overlay.map(|o| Outline { labels: &self.labels, colours: o.colours, fill: o.opacity.clamp(0.0, 1.0), size });
        let mut out = vec![Color32::BLACK; w * h];
        for_rows(&mut out, w, colour_cost(fusion.is_some()) + 1, |y, row| {
            palette.row(y, 0..w, &self.values[y * w..][..w], row);
            if let Some(o) = &outline {
                let base = row.to_vec();
                o.row(y, &base, row);
            }
        });
        out
    }

    fn paint(&self, ui: &egui::Ui, map: &StripMap, img: &StripImage) {
        let painter = ui.painter_at(map.rect);
        painter.rect_filled(map.rect, 0.0, Color32::BLACK);
        if let Some(t) = &self.texture {
            painter.image(t.id(), map.image, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        if let Some(f) = img.fusion.filter(|f| img.info && f.compare == Compare::Wipe) {
            let x = map.image.min.x + map.image.width() * (divider(f, map.size[0]) as f32 / map.size[0] as f32);
            painter.vline(x, map.image.y_range(), Stroke::new(1.5, Color32::from_rgb(255, 230, 120)));
        }
    }

    /// Let go of all that was read, keeping the zoom and pan.
    pub fn let_go(&mut self) {
        *self = Self { nav: std::mem::take(&mut self.nav), reads: self.reads, ..Self::default() };
    }

    /// The values read last, row by row (NaN outside the image), and the labels.
    pub fn read(&self) -> (&[f32], &[u8]) {
        (&self.values, &self.labels)
    }

    /// How often the image, the second image and the labels were read so far.
    pub fn reads(&self) -> [usize; 3] {
        self.reads
    }
}

/// Wipe: the first column of the second image, of `w`.
fn divider(f: &Fusion, w: usize) -> usize {
    (f.wipe.clamp(0.0, 1.0) * w as f32).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DMat3;
    use mm_volume::geometry::Geometry;

    /// A volume of `dims` voxels whose value at each is `f` of its place (RAS).
    fn volume(dims: [usize; 3], spacing: [f64; 3], axes: [DVec3; 3], middle: DVec3, f: impl Fn(DVec3) -> f32) -> LoadedVolume {
        let half = (0..3).fold(DVec3::ZERO, |a, k| a + axes[k] * (spacing[k] * (dims[k] - 1) as f64 * 0.5));
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], spacing, axes, middle - half);
        let values = (0..dims.iter().product()).map(|n| f(g.world(DVec3::new((n % dims[0]) as f64, (n / dims[0] % dims[1]) as f64, (n / dims[0] / dims[1]) as f64)))).collect();
        LoadedVolume::from_values("t", dims, values, g)
    }

    /// A line through `place(s)` (`s` the distance along it), its directions carried along by
    /// projection from sample to sample; down at the start: away from the head or the front.
    fn along(length: f64, place: impl Fn(f64) -> DVec3) -> VesselGeom {
        let n = (length / 0.25).ceil() as usize;
        let step = length / n as f64;
        let tangent = |s: f64| (place((s + 1e-4).min(length)) - place((s - 1e-4).max(0.0))).normalize();
        let mut u = -head_or_front(tangent(0.0));
        let frames = (0..=n)
            .map(|i| {
                let (c, t) = (place(i as f64 * step), tangent(i as f64 * step));
                u = (u - t * t.dot(u)).normalize();
                [c, t, u, t.cross(u)]
            })
            .collect();
        VesselGeom { frames, step }
    }

    fn straight(from: DVec3, to: DVec3) -> VesselGeom {
        let d = (to - from).normalize();
        along((to - from).length(), |s| from + d * s)
    }

    /// A quarter of a circle of radius 20 in the axial plane.
    fn bend() -> VesselGeom {
        along(20.0 * std::f64::consts::FRAC_PI_2, |s| DVec3::new((s / 20.0).cos(), (s / 20.0).sin(), 0.0) * 20.0 - DVec3::new(10.0, 10.0, 0.0))
    }

    /// How far `p` is from the line of [`bend`].
    fn from_bend(p: DVec3) -> f32 {
        let q = p + DVec3::new(10.0, 10.0, 0.0);
        ((q.truncate().length() - 20.0).powi(2) + q.z * q.z).sqrt() as f32
    }

    const RAS: [DVec3; 3] = [DVec3::X, DVec3::Y, DVec3::Z];

    fn image(vol: &LoadedVolume) -> StripImage<'_> {
        StripImage { vol, to_voxel: vol.geometry.matrix().inverse(), window: (5.0, 10.0), colour_map: ColourMap::Grey, slab: Slab::default(), smooth: true, fusion: None, labels: None, info: true, chrome: true }
    }

    /// Read `img` on `grid`: its values.
    fn read(grid: &StripGrid, img: &StripImage) -> Vec<f32> {
        let mut v = StripView::default();
        v.update(&egui::Context::default(), grid, img);
        v.values
    }

    #[test]
    fn a_bent_tube_is_straightened_to_its_true_width() {
        let vol = volume([64, 64, 40], [0.7; 3], RAS, DVec3::ZERO, from_bend);
        let path = bend();
        for turn in [0.0, 0.8, 2.0] {
            let g = StripGrid::lumen(&path, turn, 10.0, 0.7, SIDE).unwrap();
            let [w, h] = g.size();
            assert!((w as f64 * g.px - path.length()).abs() <= g.px && (h as f64 * g.px - 10.0).abs() <= g.px);
            let values = read(&g, &image(&vol));
            for x in 0..w {
                let mut wide = 0;
                for y in 0..h {
                    let off = (g.top + (y as f64 + 0.5) * g.px).abs();
                    let v = values[y * w + x] as f64;
                    // (On the axis itself the distance has a corner, which the voxels round.)
                    assert!((v - off).abs() < 0.3 * 0.7 || off < 0.7 && (v - off).abs() < 0.7, "turn {turn} column {x}: {v} at {off}");
                    wide += (v < 3.0) as usize;
                }
                assert!((wide as f64 * g.px - 6.0).abs() < 0.5, "{} mm wide at {x}", wide as f64 * g.px);
            }
        }
    }

    #[test]
    fn any_grid_gives_the_same_picture() {
        let f = |p: DVec3| (p.x * 0.3).sin() as f32 * 3.0 + (p.y * 0.25).cos() as f32 * 2.0 + p.z as f32 * 0.2;
        let path = bend();
        let of = |v: &LoadedVolume| read(&StripGrid::lumen(&path, 0.4, 8.0, 0.5, SIDE).unwrap(), &image(v));
        let first = of(&volume([90, 90, 60], [0.5; 3], RAS, DVec3::ZERO, f));
        let r = DMat3::from_axis_angle(DVec3::new(1.0, 2.0, 0.5).normalize(), 0.6);
        let others = [
            volume([60, 90, 30], [0.8, 0.5, 1.2], [-DVec3::X, DVec3::Y, -DVec3::Z], DVec3::ZERO, f),
            volume([60, 60, 90], [0.8; 3], [DVec3::Y, DVec3::Z, DVec3::X], DVec3::ZERO, f),
            volume([110, 110, 110], [0.5; 3], [r.x_axis, r.y_axis, r.z_axis], DVec3::ZERO, f),
        ];
        for o in &others {
            let values = of(o);
            assert!(first.iter().zip(&values).all(|(a, b)| (a - b).abs() < 0.12), "{}", first.iter().zip(&values).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
        }
    }

    /// A coil, and a line that swings to one side and back to the other as it goes on.
    fn courses() -> [VesselGeom; 2] {
        let k = (12.0f64 * 12.0 + 4.0 * 4.0).sqrt();
        let s_curve = |s: f64| {
            let (r, half) = (8.0, 8.0 * std::f64::consts::PI);
            let turned = |a: f64| DVec3::new(r - r * a.cos(), r * a.sin() * 0.6, r * a.sin() * 0.8);
            if s <= half { turned(s / r) } else { DVec3::new(2.0 * r, 0.0, 0.0) + turned((s - half) / r) * DVec3::new(1.0, -1.0, -1.0) }
        };
        [along(60.0, |s| DVec3::new(12.0 * (s / k).cos(), 12.0 * (s / k).sin(), 4.0 * s / k)), along(16.0 * std::f64::consts::PI, s_curve)]
    }

    #[test]
    fn the_course_unrolled_keeps_every_length() {
        for (n, path) in courses().iter().enumerate() {
            for turn in [0.0f64, 37.0, 90.0] {
                let (g, track) = StripGrid::curved(path, turn.to_radians(), 10.0, 0.5, SIDE).unwrap();
                let long: f64 = track.at.windows(2).map(|w| (w[1][1] - w[0][1]).hypot(w[1][2] - w[0][2])).sum();
                let chords: f64 = path.frames.windows(2).map(|w| w[1][0].distance(w[0][0])).sum();
                assert!((long / chords - 1.0).abs() < 1e-9 && (long / path.length() - 1.0).abs() < 1e-3, "{n} {turn}: {long} of {}", path.length());
                assert!(track.at.windows(2).all(|w| w[1][1] >= w[0][1]), "it never goes back");
                let [w, h] = g.size();
                assert!((w as f64 * g.px - track.at.last().unwrap()[1]).abs() <= g.px + 1e-9);
                for i in 0..=40 {
                    let s = path.length() * i as f64 / 40.0;
                    let (x, y) = track.of_s(s);
                    // The line is where the picture says, with half of what is shown across beside it.
                    assert!(g.world(x, y).distance(path.at(s, 0.0)[0]) < 1.2 * g.px, "{n} {turn} at {s}: {} mm off", g.world(x, y).distance(path.at(s, 0.0)[0]));
                    assert!(y.abs() + 5.0 <= 0.5 * h as f64 * g.px + 1e-6);
                    let back = track.of_s(track.s_at(x));
                    assert!((back.0 - x).abs() < 1e-3, "{n} {turn} at {s}");
                }
                // Two neighbouring columns are a pixel apart in the patient, at every height
                // (where the surface is not creased).
                let apart: Vec<f64> = g.columns.windows(2).map(|c| c[0][0].distance(c[1][0])).collect();
                assert!(apart.iter().all(|d| *d <= g.px * 1.001) && apart.iter().filter(|d| **d > 0.95 * g.px).count() * 10 > apart.len() * 9, "{n} {turn}");
            }
        }
    }

    #[test]
    fn a_line_straight_up_is_one_place_along_the_course() {
        // 10 mm to the front, 6 mm toward the feet, 10 mm on.
        let path = along(26.0, |s| if s < 10.0 { DVec3::Y * s } else if s < 16.0 { DVec3::new(0.0, 10.0, 10.0 - s) } else { DVec3::new(0.0, s - 6.0, -6.0) });
        // The farthest point is the end: down is square to the way there.
        let (_, track) = StripGrid::curved(&path, 0.0, 10.0, 0.5, SIDE).unwrap();
        assert!((track.at.last().unwrap()[1].hypot(track.at.last().unwrap()[2] - track.at[0][2]) - path.at(26.0, 0.0)[0].distance(path.at(0.0, 0.0)[0])).abs() < 1e-6);
        // A line that stands still in the picture gives its middle.
        let still = Track { at: vec![[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 1.0], [3.0, 1.0, 2.0], [4.0, 2.0, 2.0]] };
        assert_eq!((still.s_at(0.5), still.s_at(1.0), still.s_at(1.5), still.s_at(-3.0), still.s_at(9.0)), (0.5, 2.0, 3.5, 0.0, 4.0));
        assert_eq!((still.of_s(2.5), still.of_s(-1.0), still.of_s(9.0)), ((1.0, 1.5), (0.0, 0.0), (2.0, 2.0)));
    }

    #[test]
    fn a_line_that_doubles_back_has_every_place_in_the_picture() {
        let vol = volume([80, 80, 40], [0.6; 3], RAS, DVec3::ZERO, |p| p.x as f32);
        // Out along x, round, and back 6 mm beside it.
        let turn = 3.0 * std::f64::consts::PI;
        let path = along(24.0 + turn, |s| {
            if s < 12.0 {
                DVec3::new(s - 6.0, -3.0, 0.0)
            } else if s < 12.0 + turn {
                let a = (s - 12.0) / 3.0;
                DVec3::new(6.0 + 3.0 * a.sin(), -3.0 * a.cos(), 0.0)
            } else {
                DVec3::new(6.0 - (s - 12.0 - turn), 3.0, 0.0)
            }
        });
        for turn in [0.0, 0.7, 1.5] {
            let (g, track) = StripGrid::curved(&path, turn, 8.0, 0.6, SIDE).unwrap();
            assert!(read(&g, &image(&vol)).iter().all(|v| v.is_finite()), "inside the image everywhere");
            for i in 0..=30 {
                let s = path.length() * i as f64 / 30.0;
                let (x, y) = track.of_s(s);
                assert!(g.world(x, y).distance(path.at(s, 0.0)[0]) < 1.0, "{turn} {s}");
            }
        }
    }

    #[test]
    fn a_straight_vessel_looks_the_same_both_ways() {
        let vol = volume([60, 60, 60], [0.7; 3], RAS, DVec3::ZERO, |p| (p.x * 0.5).sin() as f32 + p.y as f32 * 0.3 + (p.z * 0.4).cos() as f32);
        for (a, b) in [(DVec3::new(-12.0, 2.0, 1.0), DVec3::new(12.0, -3.0, 5.0)), (DVec3::new(1.0, 2.0, 12.0), DVec3::new(-1.0, 0.0, -12.0))] {
            let path = straight(a, b);
            for turn in [0.0, 0.9] {
                let (g, _) = StripGrid::curved(&path, turn, 8.0, 0.7, SIDE).unwrap();
                let l = StripGrid::lumen(&path, turn, 8.0, 0.7, SIDE).unwrap();
                assert_eq!((g.size(), g.letters(3.0)), (l.size(), l.letters(3.0)));
                let (x, y) = (read(&g, &image(&vol)), read(&l, &image(&vol)));
                assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-3), "{turn}");
            }
        }
    }

    #[test]
    fn a_bead_beside_the_course_is_where_the_picture_says() {
        let path = &courses()[0];
        let (g, track) = StripGrid::curved(path, 0.6, 14.0, 0.5, SIDE).unwrap();
        let (x, y) = track.of_s(22.0);
        let bead = g.world(x, y + 4.0);
        let vol = volume([90, 90, 60], [0.5; 3], RAS, DVec3::new(0.0, 0.0, 4.0), |p| (-p.distance_squared(bead)).exp() as f32);
        let values = read(&g, &image(&vol));
        let k = (0..values.len()).max_by(|a, b| values[*a].max(0.0).total_cmp(&values[*b].max(0.0))).unwrap();
        let w = g.size()[0];
        let (px, py) = (((k % w) as f64 + 0.5) * g.px, g.top + ((k / w) as f64 + 0.5) * g.px);
        assert!((px - x).abs() < 0.6 && (py - y - 4.0).abs() < 0.6, "{px} {py} for {x} {}", y + 4.0);
        assert!(g.world(px, py).distance(bead) < 0.7);
    }

    #[test]
    fn half_a_turn_is_upside_down() {
        let vol = volume([80, 80, 60], [0.5; 3], RAS, DVec3::ZERO, |p| (p.x + 2.0 * p.y - 3.0 * p.z) as f32);
        let g = |turn: f64| StripGrid::lumen(&bend(), turn, 8.0, 0.5, SIDE).unwrap();
        let (a, b) = (read(&g(0.3), &image(&vol)), read(&g(0.3 + std::f64::consts::PI), &image(&vol)));
        let w = g(0.3).size()[0];
        let upside_down: Vec<f32> = b.chunks(w).rev().flatten().copied().collect();
        assert!(a.iter().zip(&upside_down).all(|(a, b)| (a - b).abs() < 1e-3));
    }

    #[test]
    fn the_head_is_up_or_the_front() {
        let of = |to: DVec3| StripGrid::lumen(&straight(DVec3::ZERO, to), 0.0, 10.0, 1.0, SIDE).unwrap().letters(5.0);
        assert_eq!(of(DVec3::new(-30.0, 0.0, 0.0)), ["S", "I"], "running to the patient's left");
        assert_eq!(of(DVec3::new(30.0, 0.0, 0.0)), ["S", "I"]);
        assert_eq!(of(DVec3::new(0.0, 0.0, 30.0)), ["A", "P"], "running to the head");
        assert_eq!(of(DVec3::new(0.0, 0.0, -30.0)), ["A", "P"]);
        let g = StripGrid::lumen(&straight(DVec3::ZERO, DVec3::new(-30.0, 0.0, 0.0)), 0.0, 10.0, 1.0, SIDE).unwrap();
        assert!(g.world(5.0, -4.0).z > 3.9, "what is drawn above the vessel is above it");
        assert!((g.off(5.0, g.world(5.0, 2.0)).0 - 2.0).abs() < 1e-9);
    }

    #[test]
    fn one_scale_both_ways_and_back() {
        let g = StripGrid::lumen(&bend(), 0.0, 12.0, 0.5, SIDE).unwrap();
        for (size, zoom) in [([900.0, 100.0], 1.0), ([200.0, 600.0], 3.7), ([640.0, 170.0], 0.4)] {
            let mut v = StripView::default();
            (v.nav.zoom, v.nav.pan) = (zoom, Vec2::new(13.0, -7.0));
            let m = v.map(&g, Rect::from_min_size(Pos2::new(40.0, 30.0), size.into()));
            let (a, b) = (m.screen(3.0, -2.0), m.screen(4.0, -1.0));
            assert!((b.x - a.x - m.points_per_mm()).abs() < 1e-2 && (b.y - a.y - m.points_per_mm()).abs() < 1e-2, "{a:?} {b:?}");
            let (s, d) = m.at(m.screen(7.25, 3.5));
            assert!((s - 7.25).abs() < 1e-3 && (d - 3.5).abs() < 1e-3);
            assert!((m.screen(0.0, 0.0).y - m.image.center().y).abs() < 1e-2, "the vessel in the middle");
        }
        // Seen whole at first.
        let view = Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 200.0));
        assert!(view.expand(0.01).contains_rect(StripView::default().map(&g, view).image));
    }

    #[test]
    fn long_vessels_keep_to_the_pixels_there_may_be() {
        let g = StripGrid::lumen(&straight(DVec3::ZERO, DVec3::new(400.0, 0.0, 0.0)), 0.0, 200.0, 0.1, SIDE).unwrap();
        assert!(g.size()[0] <= SIDE && g.size()[0] * g.size()[1] <= 2_010_000, "{:?}", g.size());
        assert!((g.size()[0] as f64 * g.px - 400.0).abs() < 2.0 * g.px && (g.size()[1] as f64 * g.px - 200.0).abs() < 2.0 * g.px);
        assert!(StripGrid::lumen(&bend(), 0.0, 10.0, 0.01, 512).unwrap().size()[0] <= 512);
        assert!(StripGrid::lumen(&VesselGeom::default(), 0.0, 10.0, 0.5, SIDE).is_none());
    }

    #[test]
    fn a_second_image_is_read_where_it_is_placed() {
        let f = |p: DVec3| (100.0 + p.x * 3.0 + p.y - 2.0 * p.z) as f32;
        let first = volume([80, 80, 60], [0.5; 3], RAS, DVec3::ZERO, f);
        // The same thing in an image taken with the patient turned and moved.
        let pose = DMat4::from_translation(DVec3::new(4.0, -3.0, 8.0)) * DMat4::from_axis_angle(DVec3::new(0.3, 1.0, 0.2).normalize(), 0.5);
        let back = pose.inverse();
        let turned = volume([70, 70, 30], [0.6, 0.6, 0.6], RAS, pose.transform_point3(DVec3::ZERO), |p| f(back.transform_point3(p)));
        let to_voxel = turned.geometry.matrix().inverse() * pose * first.geometry.matrix();
        let mut fusion = Fusion::placed("two", Arc::new(turned), to_voxel, ColourMap::Grey);
        (fusion.opacity, fusion.window) = (1.0, (100.0, 200.0));
        let g = StripGrid::lumen(&bend(), 0.0, 24.0, 0.5, SIDE).unwrap();
        let mut v = StripView::default();
        let img = StripImage { fusion: Some(&fusion), window: (100.0, 200.0), ..image(&first) };
        v.update(&egui::Context::default(), &g, &img);
        // (Not on the last half voxel around either image, where nothing lies beyond to go by.)
        let within = |vol: &LoadedVolume, v: DVec3| (0..3).all(|a| v[a] >= 0.0 && v[a] <= vol.dims[a] as f64 - 1.0);
        let w = g.size()[0];
        let both: Vec<usize> = (0..v.values.len())
            .filter(|p| {
                let at = first.geometry.matrix().inverse().transform_point3(g.world(((p % w) as f64 + 0.5) * g.px, g.top + ((p / w) as f64 + 0.5) * g.px));
                within(&first, at) && within(&fusion.placed.as_ref().unwrap().volume, to_voxel.transform_point3(at))
            })
            .collect();
        assert!(both.len() > v.values.len() / 2, "{} of {}", both.len(), v.values.len());
        assert!(both.iter().all(|&p| (v.values[p] - v.second[p]).abs() < 0.05));
        let colours = v.colours(g.size(), &img, Some(&fusion), None);
        let outside: Vec<usize> = (0..v.second.len()).filter(|&p| v.second[p].is_nan()).collect();
        assert!(!outside.is_empty() && outside.iter().all(|&p| colours[p] == Color32::BLACK), "black where it ends");
        // One on the first image's grid.
        let same = Fusion::new("three", first.values.iter().map(|x| x * 2.0).collect(), ColourMap::Grey);
        for smooth in [true, false] {
            v.update(&egui::Context::default(), &g, &StripImage { fusion: Some(&same), smooth, ..image(&first) });
            assert!(v.values.iter().zip(&v.second).all(|(a, b)| (a * 2.0 - b).abs() < 1e-3 || a.is_nan() && b.is_nan()));
        }
    }

    #[test]
    fn a_slab_shows_what_lies_beside_the_plane() {
        // A bright line 2 mm in front of a vessel running to the left.
        let vol = volume([80, 40, 40], [0.5; 3], RAS, DVec3::ZERO, |p| if (p.y - 2.0).abs() < 0.3 && p.z.abs() < 0.3 { 100.0 } else { 0.0 });
        let g = StripGrid::lumen(&straight(DVec3::new(15.0, 0.0, 0.0), DVec3::new(-15.0, 0.0, 0.0)), 0.0, 10.0, 0.5, SIDE).unwrap();
        let brightest = |slab: Slab| read(&g, &StripImage { slab, ..image(&vol) }).into_iter().fold(0.0, f32::max);
        assert_eq!(brightest(Slab::default()), 0.0);
        assert!(brightest(Slab { mode: SlabMode::Max, mm: 5.0 }) > 90.0);
        assert_eq!(brightest(Slab { mode: SlabMode::Max, mm: 2.0 }), 0.0, "a thinner one does not reach it");
    }

    #[test]
    fn only_what_changed_is_read_again() {
        let vol = volume([60, 60, 40], [0.7; 3], RAS, DVec3::ZERO, from_bend);
        let labels: Vec<u8> = vol.values.iter().map(|v| (*v < 3.0) as u8).collect();
        let colours = [Color32::TRANSPARENT, Color32::RED];
        let mut overlay = LabelOverlay { labels: &labels, colours: &colours, opacity: 0.5, version: 1 };
        let mut fusion = Fusion::placed("two", Arc::new(vol.clone()), DMat4::IDENTITY, ColourMap::Hot);
        let (ctx, mut v) = (egui::Context::default(), StripView::default());
        let g = StripGrid::lumen(&bend(), 0.0, 10.0, 0.7, SIDE).unwrap();
        let reads = |v: &mut StripView, g: &StripGrid, window: (f64, f64), f: &Fusion, o: &LabelOverlay| {
            v.update(&ctx, g, &StripImage { fusion: Some(f), labels: Some(o), window, ..image(&vol) });
            v.reads()
        };
        assert_eq!(reads(&mut v, &g, (5.0, 10.0), &fusion, &overlay), [1, 1, 1]);
        fusion.opacity = 0.8;
        overlay.opacity = 0.1;
        assert_eq!(reads(&mut v, &g, (3.0, 7.0), &fusion, &overlay), [1, 1, 1], "colours alone");
        fusion.placed.as_mut().unwrap().to_voxel = DMat4::from_translation(DVec3::X);
        assert_eq!(reads(&mut v, &g, (3.0, 7.0), &fusion, &overlay), [1, 2, 1], "the second image moved");
        overlay.version = 2;
        assert_eq!(reads(&mut v, &g, (3.0, 7.0), &fusion, &overlay), [1, 2, 2]);
        // The same grid made again is the same.
        let again = StripGrid::lumen(&bend(), 0.0, 10.0, 0.7, SIDE).unwrap();
        assert_eq!(reads(&mut v, &again, (3.0, 7.0), &fusion, &overlay), [1, 2, 2]);
        let turned = StripGrid::lumen(&bend(), 0.1, 10.0, 0.7, SIDE).unwrap();
        assert_eq!(reads(&mut v, &turned, (3.0, 7.0), &fusion, &overlay), [2, 3, 3]);
        // The label's outline is where the tube's wall is: 3 mm from the middle.
        let [w, h] = turned.size();
        let wide = (0..h).filter(|y| v.read().1[y * w + w / 2] == 1).count() as f64 * turned.px;
        assert!((wide - 6.0).abs() < 1.0, "{wide}");
    }

    /// Another image lying where `vol` lay, all 7: as loading one of its size often gives.
    fn in_its_place(mut vol: LoadedVolume) -> LoadedVolume {
        let (at, mut values) = (vol.values.as_ptr(), std::mem::take(&mut vol.values));
        values.fill(7.0);
        let new = LoadedVolume::from_values("another", vol.dims, values, vol.geometry.clone());
        assert_eq!(new.values.as_ptr(), at);
        new
    }

    #[test]
    fn an_image_put_where_another_was_is_read_anew_and_none_is_kept() {
        let first = volume([60, 60, 40], [0.7; 3], RAS, DVec3::ZERO, from_bend);
        let mut fusion = Fusion::placed("two", Arc::new(first.clone()), DMat4::IDENTITY, ColourMap::Hot);
        let mut same = Fusion::new("three", first.values.clone(), ColourMap::Hot);
        let (ctx, mut v) = (egui::Context::default(), StripView::default());
        let g = StripGrid::lumen(&bend(), 0.0, 10.0, 0.7, SIDE).unwrap();
        let sevens = |values: &[f32]| values.iter().all(|v| *v == 7.0);
        v.update(&ctx, &g, &StripImage { fusion: Some(&fusion), ..image(&first) });
        assert!(!sevens(&v.values) && !sevens(&v.second));
        // The second image, placed: nothing here holds the old one.
        let old = Arc::try_unwrap(fusion.placed.take().unwrap().volume).expect("held by the picture");
        fusion.placed = Fusion::placed("two", Arc::new(in_its_place(old)), DMat4::IDENTITY, ColourMap::Hot).placed;
        v.update(&ctx, &g, &StripImage { fusion: Some(&fusion), ..image(&first) });
        assert!(sevens(&v.second));
        // One on the first image's grid.
        v.update(&ctx, &g, &StripImage { fusion: Some(&same), ..image(&first) });
        assert!(!sevens(&v.second));
        let (at, mut values) = (same.values.as_ptr(), Arc::try_unwrap(same.values).expect("held by the picture"));
        values.fill(7.0);
        same = Fusion::new("four", values, ColourMap::Hot);
        assert_eq!(same.values.as_ptr(), at);
        v.update(&ctx, &g, &StripImage { fusion: Some(&same), ..image(&first) });
        assert!(sevens(&v.second));
        // The image itself.
        let first = in_its_place(first);
        v.update(&ctx, &g, &image(&first));
        assert!(sevens(&v.values));
        v.nav.zoom = 3.0;
        v.let_go();
        assert!(v.read().0.is_empty() && v.nav.zoom == 3.0);
    }

    #[test]
    fn past_the_middle_of_a_bend_the_picture_repeats_itself() {
        // The bend's middle is 20 mm from the vessel, on the side it turns to: in its plane,
        // which is across the picture at a quarter turn.
        assert!(bend().bends(0.0, 60.0).is_empty(), "seen from above, no line across the vessel meets another");
        let lines = bend().bends(std::f64::consts::FRAC_PI_2, 60.0);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].iter().all(|[_, w]| (w.abs() - 20.0).abs() < 0.1), "{:?}", lines[0][5]);
        let w = lines[0][5][1];
        let g = StripGrid::lumen(&bend(), std::f64::consts::FRAC_PI_2, 60.0, 0.5, SIDE).unwrap();
        assert!((g.world(5.0, w) - g.world(20.0, w)).length() < 0.3, "one point, there");
        assert!(bend().bends(std::f64::consts::FRAC_PI_2, 30.0).is_empty(), "not in the picture");
    }

    /// One frame of `v` alone in a window of 600 × 200.
    fn frame(ctx: &egui::Context, v: &mut StripView, g: &StripGrid, img: &StripImage, mut events: Vec<egui::Event>, modifiers: egui::Modifiers) -> StripResponse {
        let mut out = None;
        events.insert(0, egui::Event::ModifiersChanged(modifiers));
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 200.0))), events, ..Default::default() };
        let _ = ctx.run_ui(input, |ui| out = Some(v.ui(ui, g, img)));
        out.unwrap()
    }

    fn button(at: Pos2, button: egui::PointerButton, pressed: bool, modifiers: egui::Modifiers) -> Vec<egui::Event> {
        vec![egui::Event::PointerMoved(at), egui::Event::PointerButton { pos: at, button, pressed, modifiers }]
    }

    #[test]
    fn the_left_button_and_the_wheel_go_along_and_the_rest_is_as_in_the_slices() {
        use egui::{Modifiers, PointerButton::*};
        let vol = volume([60, 60, 40], [0.7; 3], RAS, DVec3::ZERO, from_bend);
        let g = StripGrid::lumen(&bend(), 0.0, 10.0, 0.7, SIDE).unwrap();
        let (ctx, mut v, img) = (egui::Context::default(), StripView::default(), image(&vol));
        let none = Modifiers::default();
        let go = |v: &mut StripView, e: Vec<egui::Event>, m: Modifiers| frame(&ctx, v, &g, &img, e, m);
        go(&mut v, vec![], none);
        let map = go(&mut v, vec![egui::Event::PointerMoved(Pos2::new(300.0, 100.0))], none).map;
        // A press goes there at once, and a drag on from it.
        let (a, b) = (map.screen(10.0, 1.0), map.screen(20.0, 0.0));
        let r = go(&mut v, button(a, Primary, true, none), none);
        assert!(r.pressed && (r.scrub.unwrap() - 10.0).abs() < 1e-2);
        let r = go(&mut v, vec![egui::Event::PointerMoved(b)], none);
        assert!(!r.pressed && (r.scrub.unwrap() - 20.0).abs() < 1e-2);
        let r = go(&mut v, vec![egui::Event::PointerMoved(Pos2::new(3000.0, 0.0))], none);
        assert!((r.scrub.unwrap() - g.columns.len() as f64 * g.px).abs() < 1e-6, "no farther than the end");
        // The right button too: window / level, and back to where it was.
        let r = go(&mut v, button(b, Secondary, true, none), none);
        assert!(r.undone && r.scrub.is_none());
        let r = go(&mut v, vec![egui::Event::PointerMoved(b + Vec2::new(9.0, 4.0))], none);
        assert!(!r.undone && r.scrub.is_none() && r.window == Some(Vec2::new(9.0, 4.0)));
        go(&mut v, button(b, Secondary, false, none), none);
        let r = go(&mut v, vec![egui::Event::PointerMoved(a)], none);
        assert!(r.scrub.is_none(), "until the left one is let go too");
        go(&mut v, button(a, Primary, false, none), none);
        // Wheel: along; with shift: about; with ⌘: closer.
        let wheel = |y: f32, modifiers| vec![egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: Vec2::new(0.0, y), phase: egui::TouchPhase::Move, modifiers, source: egui::MouseWheelSource::Wheel }];
        let r = go(&mut v, wheel(2.0, none), none);
        assert_eq!((r.scroll, r.turn), (2.0, 0.0));
        let r = go(&mut v, wheel(1.0, Modifiers::SHIFT), Modifiers::SHIFT);
        assert_eq!((r.scroll, r.turn), (0.0, 5.0));
        // ⌥ + drag upwards turns it, and does not go along.
        let r = go(&mut v, button(a, Primary, true, Modifiers::ALT), Modifiers::ALT);
        assert!(r.scrub.is_none());
        go(&mut v, vec![egui::Event::PointerMoved(a - Vec2::new(0.0, 20.0))], Modifiers::ALT);
        let r = go(&mut v, vec![egui::Event::PointerMoved(a - Vec2::new(0.0, 30.0))], Modifiers::ALT);
        assert_eq!((r.turn, r.scrub), (5.0, None));
        go(&mut v, button(a, Primary, false, Modifiers::ALT), Modifiers::ALT);
        // Right drag: pan.
        go(&mut v, button(a, Secondary, true, none), none);
        go(&mut v, vec![egui::Event::PointerMoved(a + Vec2::new(30.0, 10.0))], none);
        let r = go(&mut v, button(a + Vec2::new(30.0, 10.0), Secondary, false, none), none);
        assert!((r.map.screen(10.0, 1.0) - a - Vec2::new(30.0, 10.0)).length() < 0.01 && r.scrub.is_none());
        // A click that came and went within a frame.
        let at = r.map.screen(12.0, 0.0);
        let r = go(&mut v, [button(at, Primary, true, none), button(at, Primary, false, none)].concat(), none);
        assert!((r.scrub.unwrap() - 12.0).abs() < 1e-2 && r.response.clicked());
    }
}

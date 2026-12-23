//! Measurements and annotations in the slice views, with the tools Visage 7 has for them:
//! distances, angles, regions of interest (circle, ellipse, freehand, sphere, point) with the
//! image's values in them, and arrows, texts and circles that only point something out.
//!
//! A line or a circle is drawn by dragging, or by clicking its two ends; the freehand regions
//! by dragging round them. What is drawn lies on the view's slice (or on the oblique plane it
//! shows) and is drawn there; its ends can be dragged, and a right click on it has the rest
//! (show it on all slices, its text, delete).

use crate::oblique::{Frame, ObliqueGrid};
use crate::slice_view::{SliceResponse, ViewMap};
use egui::{pos2, vec2, Color32, FontId, Pos2, Rect, Shape, Stroke, Vec2};
use glam::DVec3;
use mm_volume::load::LoadedVolume;
use mm_volume::slice::{plane_axes, Plane};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeasureTool {
    #[default]
    Ruler,
    Perpendicular,
    Vertical,
    Ratio,
    Angle,
    TwoLines,
    Cobb,
    Region,
    Ellipse,
    Freehand,
    Point,
    Sphere,
    Freehand3d,
    Arrow,
    Text,
    Circle,
}

/// The tools as the menu lists them.
const GROUPS: [(&str, &[MeasureTool]); 4] = [
    ("Distances", &[MeasureTool::Ruler, MeasureTool::Perpendicular, MeasureTool::Vertical, MeasureTool::Ratio]),
    ("Angles", &[MeasureTool::Angle, MeasureTool::TwoLines, MeasureTool::Cobb]),
    ("Regions of interest", &[MeasureTool::Region, MeasureTool::Ellipse, MeasureTool::Freehand, MeasureTool::Point, MeasureTool::Sphere, MeasureTool::Freehand3d]),
    ("Annotations", &[MeasureTool::Arrow, MeasureTool::Text, MeasureTool::Circle]),
];

/// Those with a button of their own.
const BUTTONS: [MeasureTool; 5] = [MeasureTool::Ruler, MeasureTool::Angle, MeasureTool::Region, MeasureTool::Ellipse, MeasureTool::Arrow];

impl MeasureTool {
    pub const ALL: [MeasureTool; 16] = [
        MeasureTool::Ruler,
        MeasureTool::Perpendicular,
        MeasureTool::Vertical,
        MeasureTool::Ratio,
        MeasureTool::Angle,
        MeasureTool::TwoLines,
        MeasureTool::Cobb,
        MeasureTool::Region,
        MeasureTool::Ellipse,
        MeasureTool::Freehand,
        MeasureTool::Point,
        MeasureTool::Sphere,
        MeasureTool::Freehand3d,
        MeasureTool::Arrow,
        MeasureTool::Text,
        MeasureTool::Circle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MeasureTool::Ruler => "Distance",
            MeasureTool::Perpendicular => "Perpendicular distance",
            MeasureTool::Vertical => "Vertical distance",
            MeasureTool::Ratio => "Distance ratio",
            MeasureTool::Angle => "Angle",
            MeasureTool::TwoLines => "Angle (two lines)",
            MeasureTool::Cobb => "Cobb's angle",
            MeasureTool::Region => "Circular ROI",
            MeasureTool::Ellipse => "Elliptic ROI",
            MeasureTool::Freehand => "Freehand ROI",
            MeasureTool::Point => "Point ROI",
            MeasureTool::Sphere => "Spherical ROI",
            MeasureTool::Freehand3d => "Freehand 3D ROI",
            MeasureTool::Arrow => "Arrow",
            MeasureTool::Text => "Text",
            MeasureTool::Circle => "Circle annotation",
        }
    }

    /// Its name in projects and for agents.
    pub fn key(self) -> &'static str {
        match self {
            MeasureTool::Ruler => "ruler",
            MeasureTool::Perpendicular => "perpendicular",
            MeasureTool::Vertical => "vertical",
            MeasureTool::Ratio => "ratio",
            MeasureTool::Angle => "angle",
            MeasureTool::TwoLines => "angle_two_lines",
            MeasureTool::Cobb => "cobb",
            MeasureTool::Region => "region",
            MeasureTool::Ellipse => "ellipse",
            MeasureTool::Freehand => "freehand",
            MeasureTool::Point => "point",
            MeasureTool::Sphere => "sphere",
            MeasureTool::Freehand3d => "freehand_3d",
            MeasureTool::Arrow => "arrow",
            MeasureTool::Text => "text",
            MeasureTool::Circle => "circle",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            MeasureTool::Ruler => "Drag from one end to the other in a slice view (or click both)",
            MeasureTool::Perpendicular => "Drag a line, then a second one: it is kept at a right angle to the first (a lesion's long and short axis)",
            MeasureTool::Vertical => "Drag or click two points: their distance straight down the view",
            MeasureTool::Ratio => "Drag two lines: the first's length over the second's",
            MeasureTool::Angle => "Drag one leg to the vertex, then click the end of the other (or click all three points)",
            MeasureTool::TwoLines => "Drag two lines, which need not meet: the acute and the obtuse angle between them",
            MeasureTool::Cobb => "Drag two lines (e.g. along two vertebral end plates): the acute angle between them. Each further line is measured with the one before; Esc ends",
            MeasureTool::Region => "Drag from the centre outwards: area, and the image's mean, SD, min and max in the circle. Right-click one to give the next its size (then a click places it)",
            MeasureTool::Ellipse => "Drag from the centre outwards: area, and the image's mean, SD, min and max in the ellipse",
            MeasureTool::Freehand => "Drag round the region: area, and the image's mean, SD, min and max in it",
            MeasureTool::Point => "Click a point: the image's value there",
            MeasureTool::Sphere => "Drag from the centre outwards: volume, and the image's mean, SD, min and max in the ball (it shows in every slice that cuts it)",
            MeasureTool::Freehand3d => "Drag round the region in one slice, scroll, drag round it in the next: volume and values over every slice drawn on. Esc ends it",
            MeasureTool::Arrow => "Press where the arrow points to, and drag away from it",
            MeasureTool::Text => "Click where the text goes, or drag away from what it is about for an arrow with a text",
            MeasureTool::Circle => "Drag from the centre outwards: a circle to point something out, with a text if you like (nothing is measured)",
        }
    }

    /// Points that make one: for the freehand regions the fewest, for a text one, or two with
    /// an arrow.
    pub fn points(self) -> usize {
        match self {
            MeasureTool::Point | MeasureTool::Text => 1,
            MeasureTool::Angle | MeasureTool::Freehand | MeasureTool::Freehand3d => 3,
            MeasureTool::Perpendicular | MeasureTool::Ratio | MeasureTool::TwoLines | MeasureTool::Cobb => 4,
            _ => 2,
        }
    }

    /// Whether `n` points make one.
    pub fn takes(self, n: usize) -> bool {
        match self {
            MeasureTool::Freehand | MeasureTool::Freehand3d => n >= 3,
            MeasureTool::Text => n == 1 || n == 2,
            _ => n == self.points(),
        }
    }

    /// Drawn round with the button held.
    fn freehand(self) -> bool {
        matches!(self, MeasureTool::Freehand | MeasureTool::Freehand3d)
    }

    /// Its first point is a centre, which moves the whole.
    fn centred(self) -> bool {
        matches!(self, MeasureTool::Region | MeasureTool::Ellipse | MeasureTool::Sphere | MeasureTool::Circle)
    }

    /// Two lines of two points each.
    fn two_lines(self) -> bool {
        self.points() == 4
    }

    /// Flat, so not drawn on a plane at an angle to its own.
    fn flat(self) -> bool {
        self.centred() && self != MeasureTool::Sphere || self.freehand()
    }
}

/// The image's values in a region.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionStats {
    pub voxels: usize,
    /// (0 for a volume.)
    pub area_mm2: f64,
    /// Of a volume (a ball, a 3D freehand region).
    pub volume_mm3: Option<f64>,
    pub mean: f64,
    pub sd: f64,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub tool: MeasureTool,
    pub plane: Plane,
    pub slice: usize,
    /// Made on an oblique plane: its frame (it goes through the points; `slice` is the slice
    /// nearest to the first of them).
    pub frame: Option<Frame>,
    /// Voxel coordinates.
    pub points: Vec<DVec3>,
    /// A 3D freehand region: how many of the points each of its outlines has.
    pub rings: Vec<usize>,
    /// mm (distances; the first of two), degrees (angles) or the radius in mm (circles, ball).
    pub value: f64,
    /// The second distance, or the obtuse angle between two lines.
    pub second: Option<f64>,
    pub stats: Option<RegionStats>,
    /// The user's text.
    pub note: String,
    /// Shown on every slice, not its own alone.
    pub everywhere: bool,
    /// The levels widths along it are measured at, by image ([`crate::profile`]).
    pub edges: Vec<(String, crate::profile::EdgeSetting)>,
}

/// `x` with as many decimals as its size calls for.
fn num(x: f64) -> String {
    match x.abs() {
        a if a >= 100.0 || a == 0.0 => format!("{x:.0}"),
        a if a >= 10.0 => format!("{x:.1}"),
        a if a >= 1.0 => format!("{x:.2}"),
        _ => format!("{x:.4}"),
    }
}

fn volume_text(mm3: f64) -> String {
    if mm3 >= 1000.0 {
        format!("{:.2} mL", mm3 / 1000.0)
    } else {
        format!("{mm3:.1} mm³")
    }
}

impl Measurement {
    /// `points` (voxel coordinates) measured with `tool` in the view of `plane`: on its slice
    /// `slice`, or on the oblique plane of `frame` through the first of them.
    pub fn new(vol: &LoadedVolume, tool: MeasureTool, plane: Plane, slice: usize, frame: Option<Frame>, points: Vec<DVec3>) -> Self {
        let rings = if tool == MeasureTool::Freehand3d { vec![points.len()] } else { Vec::new() };
        let mut m = Self { tool, plane, slice, frame, points, rings, value: 0.0, second: None, stats: None, note: String::new(), everywhere: false, edges: Vec::new() };
        m.evaluate(vol);
        m
    }

    /// Work it out anew: its points, or the image, changed.
    pub fn evaluate(&mut self, vol: &LoadedVolume) {
        self.snap(vol);
        self.lengths(vol);
        self.stats = self.region(vol);
    }

    /// The second of two perpendicular lines, brought square to the first.
    fn snap(&mut self, vol: &LoadedVolume) {
        if self.tool != MeasureTool::Perpendicular || self.points.len() < 4 {
            return;
        }
        let w: Vec<DVec3> = self.points.iter().map(|p| vol.geometry.world(*p)).collect();
        let n = self.basis(vol)[2];
        if let Some(across) = n.cross(w[1] - w[0]).try_normalize() {
            let end = w[2] + across * (w[3] - w[2]).dot(across);
            self.points[3] = vol.geometry.matrix().inverse().transform_point3(end);
        }
    }

    /// The distances and angles.
    fn lengths(&mut self, vol: &LoadedVolume) {
        let w: Vec<DVec3> = self.points.iter().take(4).map(|p| vol.geometry.world(*p)).collect();
        self.second = None;
        let turn = |a: DVec3, b: DVec3| {
            let d = a.angle_between(b).to_degrees();
            if d.is_finite() { d } else { 0.0 }
        };
        self.value = match self.tool {
            MeasureTool::Vertical => (w[1] - w[0]).dot(self.basis(vol)[1]).abs(),
            MeasureTool::Angle => turn(w[0] - w[1], w[2] - w[1]),
            MeasureTool::TwoLines | MeasureTool::Cobb => {
                let a = turn(w[1] - w[0], w[3] - w[2]);
                let acute = a.min(180.0 - a);
                if self.tool == MeasureTool::TwoLines {
                    self.second = Some(180.0 - acute);
                }
                acute
            }
            MeasureTool::Perpendicular | MeasureTool::Ratio => {
                self.second = Some(w[2].distance(w[3]));
                w[0].distance(w[1])
            }
            MeasureTool::Point | MeasureTool::Freehand | MeasureTool::Freehand3d => 0.0,
            _ => w.get(1).map_or(0.0, |b| w[0].distance(*b)),
        };
    }

    /// Its plane's directions in RAS: across and down the view, and its normal.
    fn basis(&self, vol: &LoadedVolume) -> Frame {
        self.frame.unwrap_or_else(|| {
            let (m, axes) = (vol.geometry.matrix(), plane_axes(&vol.geometry, self.plane));
            let along = |a: usize| {
                let mut e = DVec3::ZERO;
                e[a] = 1.0;
                m.transform_vector3(e)
            };
            let u = along(axes.across).normalize_or(DVec3::X);
            let v = along(axes.down);
            let v = (v - u * v.dot(u)).normalize_or(u.any_orthonormal_vector());
            [u, v, u.cross(v)]
        })
    }

    /// Whether the point (`x`, `y`) mm across and down its plane from its first point is in the
    /// (flat) region.
    fn inside(&self, vol: &LoadedVolume) -> impl Fn(f64, f64) -> bool + Sync + use<> {
        let b = self.basis(vol);
        let c = vol.geometry.world(self.points[0]);
        let flat: Vec<(f64, f64)> = self.points.iter().map(|p| vol.geometry.world(*p) - c).map(|d| (d.dot(b[0]), d.dot(b[1]))).collect();
        let (tool, r) = (self.tool, self.value);
        let poly = Polygon::new(if tool.freehand() { flat.clone() } else { Vec::new() });
        let (rx, ry) = flat.get(1).map_or((0.0, 0.0), |e| (e.0.abs().max(1e-9), e.1.abs().max(1e-9)));
        move |x, y| match tool {
            MeasureTool::Ellipse => (x / rx).powi(2) + (y / ry).powi(2) <= 1.0 + 1e-9,
            MeasureTool::Freehand => poly.contains(x, y),
            _ => x.hypot(y) <= r + 1e-9,
        }
    }

    /// The image's values in it.
    fn region(&self, vol: &LoadedVolume) -> Option<RegionStats> {
        let [b0, b1, b2] = self.basis(vol);
        let to_world = vol.geometry.matrix();
        let c = to_world.transform_point3(self.points[0]);
        let cell = to_world.determinant().abs();
        match self.tool {
            MeasureTool::Point => {
                let v = self.points[0].to_array().map(|x| x.round());
                if (0..3).any(|a| v[a] < 0.0 || v[a] >= vol.dims[a] as f64) {
                    return None;
                }
                let x = vol.get(v[0] as usize, v[1] as usize, v[2] as usize);
                x.is_finite().then_some(RegionStats { voxels: 1, area_mm2: 0.0, volume_mm3: None, mean: x as f64, sd: 0.0, min: x, max: x })
            }
            MeasureTool::Region | MeasureTool::Ellipse | MeasureTool::Freehand => {
                let inside = self.inside(vol);
                match self.frame {
                    // The plane's (interpolated) pixels.
                    Some(f) => {
                        let g = ObliqueGrid::new(vol, f, self.points[0]);
                        let (cu, cv, _) = g.pixel(c);
                        let values = g.sample_masked(vol, |u, v| inside((u - cu) * g.px, (v - cv) * g.px));
                        values.iter().fold(Sum::default(), |s, &x| s.with(x)).stats(Some(g.px * g.px), None)
                    }
                    // The slice's voxels.
                    None => {
                        let axes = plane_axes(&vol.geometry, self.plane);
                        let outline = self.outline(vol);
                        let (mut lo, mut hi) = bounds(vol, outline.iter().chain(&self.points).copied(), 1.0)?;
                        (lo[axes.slice], hi[axes.slice]) = (self.slice, self.slice);
                        // (A pixel of a sheared grid is a parallelogram.)
                        let pixel = to_world.col(axes.across).truncate().cross(to_world.col(axes.down).truncate()).length();
                        gather(vol, lo, hi, |w| inside((w - c).dot(b0), (w - c).dot(b1))).stats(Some(pixel), None)
                    }
                }
            }
            MeasureTool::Sphere => {
                // How far the ball reaches along each voxel axis.
                let inverse = to_world.inverse().to_cols_array_2d();
                let reach = [0, 1, 2].map(|a| self.value * DVec3::new(inverse[0][a], inverse[1][a], inverse[2][a]).length());
                let (reach, p) = (DVec3::from(reach), self.points[0]);
                let (lo, hi) = bounds(vol, [p - reach, p + reach].into_iter(), 0.0)?;
                let r = self.value;
                let mut stats = gather(vol, lo, hi, |w| w.distance(c) <= r + 1e-9).stats(None, Some(cell))?;
                // Wholly in the image: the ball's own volume (few voxels tell it badly).
                if (0..3).all(|a| p[a] - reach[a] >= -0.5 && p[a] + reach[a] <= vol.dims[a] as f64 - 0.5) {
                    stats.volume_mm3 = Some(4.0 / 3.0 * std::f64::consts::PI * r.powi(3));
                }
                Some(stats)
            }
            MeasureTool::Freehand3d => {
                // The voxels nearest to a plane drawn on, within an outline on it.
                let thick = self.thickness(vol) * 0.5 + 1e-6;
                let mut at = 0;
                let rings: Vec<(f64, Polygon)> = self
                    .rings
                    .iter()
                    .map(|n| {
                        let flat: Vec<DVec3> = self.points[at..at + n].iter().map(|p| to_world.transform_point3(*p) - c).collect();
                        at += n;
                        (flat[0].dot(b2), Polygon::new(flat.iter().map(|d| (d.dot(b0), d.dot(b1))).collect()))
                    })
                    .collect();
                if let Some(f) = self.frame {
                    // Turned: the planes' (interpolated) pixels, each plane's once.
                    let mut sum = Sum::default();
                    for (k, (z, _)) in rings.iter().enumerate() {
                        let on = |o: f64| (o - z).abs() <= thick;
                        if rings[..k].iter().any(|(o, _)| on(*o)) {
                            continue;
                        }
                        let here: Vec<&Polygon> = rings.iter().filter(|(o, _)| on(*o)).map(|(_, p)| p).collect();
                        let g = ObliqueGrid::new(vol, f, to_world.inverse().transform_point3(c + b2 * *z));
                        let (cu, cv, _) = g.pixel(c);
                        let values = g.sample_masked(vol, |u, v| here.iter().any(|p| p.contains((u - cu) * g.px, (v - cv) * g.px)));
                        sum = values.iter().fold(sum, |s, &x| s.with(x));
                    }
                    return sum.stats(None, Some(thick_px(vol, f, self.points[0]).powi(3)));
                }
                let (lo, hi) = bounds(vol, self.points.iter().copied(), 1.0)?;
                gather(vol, lo, hi, |w| {
                    let d = w - c;
                    let (x, y, z) = (d.dot(b0), d.dot(b1), d.dot(b2));
                    rings.iter().any(|(at, ring)| (z - at).abs() <= thick && ring.contains(x, y))
                })
                .stats(None, Some(cell))
            }
            _ => None,
        }
    }

    /// Between one slice of its plane and the next (mm).
    fn thickness(&self, vol: &LoadedVolume) -> f64 {
        match self.frame {
            Some(f) => thick_px(vol, f, self.points[0]),
            None => vol.geometry.spacing[plane_axes(&vol.geometry, self.plane).slice],
        }
    }

    /// The outline of a round region (voxel coordinates), or the points of a freehand one.
    fn outline(&self, vol: &LoadedVolume) -> Vec<DVec3> {
        match self.tool {
            MeasureTool::Freehand | MeasureTool::Freehand3d => self.points.clone(),
            _ => {
                let [u, v, _] = self.basis(vol);
                let (rx, ry) = self.radii(vol, [u, v]);
                round(vol, vol.geometry.world(self.points[0]), u * rx, v * ry)
            }
        }
    }

    fn radii(&self, vol: &LoadedVolume, [u, v]: [DVec3; 2]) -> (f64, f64) {
        if self.tool == MeasureTool::Ellipse {
            let d = vol.geometry.world(self.points[1]) - vol.geometry.world(self.points[0]);
            (d.dot(u).abs(), d.dot(v).abs())
        } else {
            (self.value, self.value)
        }
    }

    /// What it measured, in words.
    pub fn text(&self) -> String {
        self.text_with(&self.note)
    }

    /// [`Self::text`] with `note` for the text typed at it (identifiers in it masked).
    fn text_with(&self, note: &str) -> String {
        let second = self.second.unwrap_or(0.0);
        let result = match self.tool {
            MeasureTool::Ruler | MeasureTool::Vertical => format!("{:.2} mm", self.value),
            MeasureTool::Perpendicular => format!("{:.2} × {second:.2} mm", self.value),
            MeasureTool::Ratio => format!("{} ({:.2} / {second:.2} mm)", self.ratio(), self.value),
            MeasureTool::Angle | MeasureTool::Cobb => format!("{:.1}°", self.value),
            MeasureTool::TwoLines => format!("{:.1}° / {second:.1}°", self.value),
            MeasureTool::Arrow | MeasureTool::Text | MeasureTool::Circle => String::new(),
            _ => match &self.stats {
                None => "no voxels inside".into(),
                Some(s) if self.tool == MeasureTool::Point => format!("value {}", num(s.mean)),
                Some(s) => {
                    let size = s.volume_mm3.map_or_else(|| format!("{:.1} mm²", s.area_mm2), volume_text);
                    format!("{size} · mean {} ± {} ({} – {}), {} {}", num(s.mean), num(s.sd), num(s.min as f64), num(s.max as f64), s.voxels, if self.frame.is_some() && self.tool != MeasureTool::Sphere { "samples" } else { "voxels" })
                }
            },
        };
        match (note.is_empty(), result.is_empty()) {
            (true, _) => result,
            (false, true) => note.to_string(),
            (false, false) => format!("{note}: {result}"),
        }
    }

    fn ratio(&self) -> String {
        match self.second {
            Some(b) if b > 1e-9 => format!("{:.3}", self.value / b),
            _ => "–".into(),
        }
    }

    /// As [`Self::text_with`], in the lines written beside it in the view.
    fn lines(&self, note: &str) -> String {
        let second = self.second.unwrap_or(0.0);
        let result = match (self.tool, &self.stats) {
            (MeasureTool::Ratio, _) => format!("{}\n{:.2} / {second:.2} mm", self.ratio(), self.value),
            (MeasureTool::Point, Some(s)) => num(s.mean),
            (_, Some(s)) => {
                let size = s.volume_mm3.map_or_else(|| format!("{:.1} mm²", s.area_mm2), volume_text);
                format!("{size}\nMean {} ± {}\nMin {}  Max {}", num(s.mean), num(s.sd), num(s.min as f64), num(s.max as f64))
            }
            _ => return self.text_with(note),
        };
        if note.is_empty() { result } else { format!("{note}\n{result}") }
    }

    /// Where it was made, in words.
    pub fn place(&self) -> String {
        match self.frame {
            Some(_) => format!("{} (turned)", self.plane.label()),
            None => format!("{} {}", self.plane.label(), self.slice + 1),
        }
    }

    /// Whether `m` shows a plane parallel to its own.
    fn parallel(&self, m: &ViewMap) -> bool {
        match (&self.frame, &m.oblique) {
            (None, None) => self.plane == m.plane,
            (Some(f), Some(g)) => f[2].dot(g.frame[2]).abs() > 1.0 - 1e-6,
            _ => false,
        }
    }

    /// How far it lies from the plane `m` shows, in its slices or pixels; `None` when it is not
    /// drawn there (another slice's, or a flat region on a plane at an angle to it).
    fn off(&self, m: &ViewMap) -> Option<f64> {
        if self.everywhere && self.parallel(m) {
            return Some(0.0);
        }
        match (&self.frame, &m.oblique) {
            (None, None) => (self.plane == m.plane).then(|| self.slice.abs_diff(m.slice) as f64),
            _ if self.tool.flat() && !self.parallel(m) => None,
            _ => Some(self.points.iter().map(|p| m.project(*p).1.abs()).fold(0.0, f64::max)),
        }
    }

    /// How far off the plane of `m` it lies, when it is drawn there.
    pub(crate) fn off_plane(&self, vol: &LoadedVolume, m: &ViewMap) -> Option<f64> {
        self.shape(vol, m).map(|(_, off)| off)
    }

    /// What to draw of it in `m`, and how far off that plane it lies (see [`Self::off`]).
    fn shape(&self, vol: &LoadedVolume, m: &ViewMap) -> Option<(Drawn, f64)> {
        let at = |p: DVec3| m.project(p).0;
        let world = |k: usize| vol.geometry.world(self.points[k]);
        let to_voxel = vol.geometry.matrix().inverse();
        let mut d = Drawn::default();
        // The volumes are drawn wherever a plane cuts them.
        match self.tool {
            MeasureTool::Sphere => {
                let off = m.project(self.points[0]).1;
                let (mm, u, v, n) = match &m.oblique {
                    Some(g) => (off * g.px, g.frame[0], g.frame[1], g.frame[2]),
                    None => {
                        let of_view = Measurement { plane: m.plane, frame: None, ..self.clone() };
                        let [u, v, n] = of_view.basis(vol);
                        // (Slices along the voxel axis, which may run against the normal.)
                        let mut step = DVec3::ZERO;
                        step[m.axes.slice] = off;
                        (vol.geometry.matrix().transform_vector3(step).dot(n), u, v, n)
                    }
                };
                let left = self.value * self.value - mm * mm;
                if left <= 0.0 {
                    return None;
                }
                let r = left.sqrt();
                let centre = world(0) - n * mm;
                d.lines.push(round(vol, centre, u * r, v * r).into_iter().map(at).collect());
                d.closed = true;
                if off.abs() <= 0.5 {
                    d.handles = vec![at(self.points[0])];
                    if self.parallel(m) {
                        d.handles.push(at(self.points[1]));
                    }
                }
                d.label = d.lines[0].iter().copied().fold(Pos2::new(f32::MIN, 0.0), |a, b| if b.x > a.x { b } else { a });
                return Some((d, 0.0));
            }
            MeasureTool::Freehand3d => {
                if !self.parallel(m) {
                    return None;
                }
                let (mut from, mut nearest) = (0, f64::INFINITY);
                for n in &self.rings {
                    let ring = &self.points[from..from + n];
                    from += n;
                    let off = m.project(ring[0]).1.abs();
                    nearest = nearest.min(off);
                    if off <= 0.5 || self.everywhere {
                        d.lines.push(ring.iter().map(|p| at(*p)).collect());
                    }
                }
                d.closed = true;
                d.label = rightmost(d.lines.first()?);
                return Some((d, if self.everywhere { 0.0 } else { nearest }));
            }
            _ => {}
        }
        let off = self.off(m).filter(|d| *d < 2.5)?;
        let pts: Vec<Pos2> = self.points.iter().map(|p| at(*p)).collect();
        match self.tool {
            MeasureTool::Vertical => {
                // Level lines through both points, and the drop between them.
                let [u, ..] = self.basis(vol);
                let (a, b) = (world(0), world(1));
                let across = (b - a).dot(u);
                let corner = at(to_voxel.transform_point3(a + u * across));
                let back = at(to_voxel.transform_point3(b - u * across));
                d.lines = vec![vec![pts[0], corner], vec![pts[1], back], vec![corner, pts[1]]];
                d.label = corner.lerp(pts[1], 0.5);
            }
            t if t.two_lines() => {
                d.lines = vec![vec![pts[0], pts[1]], vec![pts[2], pts[3]]];
                d.label = pts[2].lerp(pts[3], 0.5);
                if t == MeasureTool::Perpendicular {
                    d.corner = square(&pts);
                }
            }
            MeasureTool::Ruler => {
                d.lines = vec![pts.clone()];
                d.label = pts[0].lerp(pts[1], 0.5);
            }
            MeasureTool::Angle => {
                d.lines = vec![pts.clone()];
                d.label = pts[1];
            }
            MeasureTool::Point => {
                let p = pts[0];
                d.lines = vec![vec![p - vec2(6.0, 0.0), p + vec2(6.0, 0.0)], vec![p - vec2(0.0, 6.0), p + vec2(0.0, 6.0)]];
                d.label = p;
            }
            MeasureTool::Arrow | MeasureTool::Text => {
                d.label = pts[pts.len() - 1];
                if let [tip, tail] = pts[..] {
                    d.lines = vec![vec![tip, tail]];
                    let back = (tail - tip).normalized() * 11.0;
                    if back.is_finite() {
                        d.head = Some([tip, tip + back + back.rot90() * 0.38, tip + back - back.rot90() * 0.38]);
                    }
                }
            }
            _ => {
                d.lines = vec![self.outline(vol).into_iter().map(at).collect()];
                d.closed = true;
                d.label = rightmost(&d.lines[0]);
            }
        }
        if !self.tool.freehand() {
            d.handles = pts;
        }
        Some((d, off))
    }

    /// Move the point `part` (or all of it) by `by` from where `was` had it.
    fn moved(&mut self, vol: &LoadedVolume, was: &Measurement, part: Option<usize>, by: DVec3) {
        self.points.clone_from(&was.points);
        match part {
            Some(k) if !(k == 0 && self.tool.centred()) => self.points[k] += by,
            _ => self.points.iter_mut().for_each(|p| *p += by),
        }
        // (The first line turned: the second turns with it.)
        self.snap(vol);
        self.lengths(vol);
    }
}

/// A round outline about `c` (RAS) with the half axes `u` and `v`, in voxel coordinates.
fn round(vol: &LoadedVolume, c: DVec3, u: DVec3, v: DVec3) -> Vec<DVec3> {
    let to_voxel = vol.geometry.matrix().inverse();
    (0..72)
        .map(|k| {
            let (s, x) = (k as f64 * std::f64::consts::TAU / 72.0).sin_cos();
            to_voxel.transform_point3(c + u * x + v * s)
        })
        .collect()
}

fn rightmost(pts: &[Pos2]) -> Pos2 {
    pts.iter().copied().reduce(|a, b| if b.x > a.x { b } else { a }).unwrap_or_default()
}

/// The mark of a right angle where two lines cross (`None` when they do not).
fn square(p: &[Pos2]) -> Option<[Pos2; 3]> {
    let (r, s) = (p[1] - p[0], p[3] - p[2]);
    let cross = |a: Vec2, b: Vec2| a.x * b.y - a.y * b.x;
    let d = cross(r, s);
    if d.abs() < 1e-3 {
        return None;
    }
    let (t, q) = (cross(p[2] - p[0], s) / d, cross(p[2] - p[0], r) / d);
    if !(0.0..=1.0).contains(&t) || !(-0.02..=1.02).contains(&q) {
        return None;
    }
    let x = p[0] + r * t;
    let a = r.normalized() * if t > 0.5 { -7.0 } else { 7.0 };
    let b = s.normalized() * if q > 0.5 { -7.0 } else { 7.0 };
    Some([x + a, x + a + b, x + b])
}

/// A freehand outline in its plane (mm).
struct Polygon {
    points: Vec<(f64, f64)>,
    lo: (f64, f64),
    hi: (f64, f64),
}

impl Polygon {
    fn new(points: Vec<(f64, f64)>) -> Self {
        let fold = |f: fn(f64, f64) -> f64, from: f64| points.iter().fold((from, from), |a, p| (f(a.0, p.0), f(a.1, p.1)));
        let (lo, hi) = (fold(f64::min, f64::INFINITY), fold(f64::max, f64::NEG_INFINITY));
        Self { points, lo, hi }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        if x < self.lo.0 || y < self.lo.1 || x > self.hi.0 || y > self.hi.1 {
            return false;
        }
        let n = self.points.len();
        let mut inside = false;
        for k in 0..n {
            let (a, b) = (self.points[k], self.points[(k + 1) % n]);
            if (a.1 > y) != (b.1 > y) && x < (b.0 - a.0) * (y - a.1) / (b.1 - a.1) + a.0 {
                inside = !inside;
            }
        }
        inside
    }
}

/// The voxels from `lo` to `hi` that hold `points` and `more` voxels around them; `None` when
/// they all lie outside the volume.
fn bounds(vol: &LoadedVolume, points: impl Iterator<Item = DVec3>, more: f64) -> Option<([usize; 3], [usize; 3])> {
    let (lo, hi) = points.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)));
    let (mut from, mut to) = ([0; 3], [0; 3]);
    for a in 0..3 {
        let last = vol.dims[a] as f64 - 1.0;
        let (l, h) = ((lo[a] - more).floor(), (hi[a] + more).ceil());
        if !(l <= last && h >= 0.0) {
            return None;
        }
        (from[a], to[a]) = (l.max(0.0) as usize, h.min(last) as usize);
    }
    Some((from, to))
}

/// Values added up.
#[derive(Clone, Copy)]
struct Sum {
    n: usize,
    /// About the first value, so that nothing is lost of a small spread about a large mean.
    about: f64,
    sum: f64,
    squares: f64,
    min: f32,
    max: f32,
}

impl Default for Sum {
    fn default() -> Self {
        Self { n: 0, about: 0.0, sum: 0.0, squares: 0.0, min: f32::INFINITY, max: f32::NEG_INFINITY }
    }
}

impl Sum {
    fn with(mut self, x: f32) -> Self {
        if !x.is_finite() {
            return self;
        }
        if self.n == 0 {
            self.about = x as f64;
        }
        let d = x as f64 - self.about;
        self.n += 1;
        self.sum += d;
        self.squares += d * d;
        self.min = self.min.min(x);
        self.max = self.max.max(x);
        self
    }

    fn and(self, o: Self) -> Self {
        if self.n == 0 || o.n == 0 {
            return if self.n == 0 { o } else { self };
        }
        // The other's values about this one's.
        let by = o.about - self.about;
        Self {
            n: self.n + o.n,
            about: self.about,
            sum: self.sum + o.sum + by * o.n as f64,
            squares: self.squares + o.squares + 2.0 * by * o.sum + by * by * o.n as f64,
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    /// Each value covering `mm2`, or filling `mm3`.
    fn stats(self, mm2: Option<f64>, mm3: Option<f64>) -> Option<RegionStats> {
        if self.n == 0 {
            return None;
        }
        let n = self.n as f64;
        let mean = self.sum / n;
        let sd = (self.squares / n - mean * mean).max(0.0).sqrt();
        Some(RegionStats { voxels: self.n, area_mm2: mm2.map_or(0.0, |a| n * a), volume_mm3: mm3.map(|v| n * v), mean: self.about + mean, sd, min: self.min, max: self.max })
    }
}

/// The values of the voxels from `lo` to `hi` whose centres (RAS) `inside` takes.
fn gather(vol: &LoadedVolume, lo: [usize; 3], hi: [usize; 3], inside: impl Fn(DVec3) -> bool + Sync) -> Sum {
    let m = vol.geometry.matrix();
    let slice = |k: usize| {
        let mut s = Sum::default();
        for j in lo[1]..=hi[1] {
            for i in lo[0]..=hi[0] {
                if inside(m.transform_point3(DVec3::new(i as f64, j as f64, k as f64))) {
                    s = s.with(vol.get(i, j, k));
                }
            }
        }
        s
    };
    if (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) < 200_000 {
        return (lo[2]..=hi[2]).map(slice).fold(Sum::default(), Sum::and);
    }
    // (Collected in order: the same sum to the bit every time.)
    let slices: Vec<Sum> = (lo[2]..=hi[2]).into_par_iter().map(slice).collect();
    slices.into_iter().fold(Sum::default(), Sum::and)
}

/// Measure `points` (voxel coordinates, on `slice` of `plane`) with `tool`.
pub fn measure(vol: &LoadedVolume, tool: MeasureTool, plane: Plane, slice: usize, points: Vec<DVec3>) -> Measurement {
    Measurement::new(vol, tool, plane, slice, None, points)
}

/// Measure `points` (voxel coordinates) with `tool` on the oblique plane of `frame` through the
/// first of them, seen in the view of `plane`. A region's values are read at the plane's pixels.
pub fn measure_oblique(vol: &LoadedVolume, tool: MeasureTool, plane: Plane, frame: Frame, points: Vec<DVec3>) -> Measurement {
    let axis = plane_axes(&vol.geometry, plane).slice;
    let slice = points[0][axis].round().clamp(0.0, vol.dims[axis] as f64 - 1.0) as usize;
    Measurement::new(vol, tool, plane, slice, Some(frame), points)
}

/// A measurement as a view draws it (screen positions).
#[derive(Default)]
struct Drawn {
    lines: Vec<Vec<Pos2>>,
    /// The lines are outlines: their ends meet.
    closed: bool,
    handles: Vec<Pos2>,
    label: Pos2,
    corner: Option<[Pos2; 3]>,
    head: Option<[Pos2; 3]>,
}

impl Drawn {
    /// Returns where its text was written.
    fn paint(&self, painter: &egui::Painter, text: &str, colour: Color32, width: f32, hot: Option<usize>) -> Option<Rect> {
        let stroke = Stroke::new(width, colour);
        // Dark under the line, so that it stands out from bone and air alike.
        let under = Stroke::new(width + 1.5, Color32::from_black_alpha(colour.a() / 2));
        for s in [under, stroke] {
            for l in &self.lines {
                painter.add(if self.closed { Shape::closed_line(l.clone(), s) } else { Shape::line(l.clone(), s) });
            }
        }
        if let Some(c) = self.corner {
            painter.add(Shape::line(c.to_vec(), Stroke::new(1.0, colour)));
        }
        if let Some(h) = self.head {
            painter.add(Shape::convex_polygon(h.to_vec(), colour, Stroke::NONE));
        }
        for (k, &p) in self.handles.iter().enumerate() {
            // (An arrow's head marks that end.)
            if !(k == 0 && self.head.is_some()) {
                painter.circle_filled(p, if hot == Some(k) { 5.0 } else if width >= SELECTED_WIDTH { 4.0 } else { 2.5 }, colour);
            }
        }
        if !text.is_empty() {
            let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(12.0), colour);
            // Beside it, and in the view if it can be.
            let view = painter.clip_rect().shrink(4.0);
            let mut at = Rect::from_min_size(self.label + vec2(8.0, -8.0 - galley.size().y), galley.size());
            if view.contains(self.label) {
                at = at.translate(vec2((view.right() - at.right()).min(0.0), (view.top() - at.top()).max(0.0)));
            }
            painter.rect_filled(at.expand(2.0), 2.0, Color32::from_black_alpha((160 * colour.a() as u32 / 255) as u8));
            painter.galley(at.min, galley, colour);
            return Some(at.expand(2.0));
        }
        None
    }

    /// The handle at `p`, or the line there (`None` in `Some`).
    fn hit(&self, p: Pos2, handles_only: bool) -> Option<Option<usize>> {
        let near = self.handles.iter().enumerate().map(|(k, h)| (k, h.distance(p))).filter(|h| h.1 <= 7.0).min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, _)) = near {
            return Some(Some(k));
        }
        if handles_only {
            return None;
        }
        let on = |a: Pos2, b: Pos2| {
            let d = b - a;
            let t = ((p - a).dot(d) / d.length_sq().max(1e-6)).clamp(0.0, 1.0);
            (a + d * t).distance(p) <= 5.0
        };
        let line = |l: &Vec<Pos2>| l.windows(2).any(|w| on(w[0], w[1])) || (self.closed && l.len() > 2 && on(l[l.len() - 1], l[0]));
        self.lines.iter().any(line).then_some(None)
    }
}

/// A press in a view with a tool in use, and its drag so far.
#[derive(Clone, Debug)]
struct Press {
    map: ViewMap,
    points: Vec<DVec3>,
}

/// A measurement's point (or all of it) being dragged.
#[derive(Clone, Debug)]
struct Grab {
    item: usize,
    part: Option<usize>,
    map: ViewMap,
    from: DVec3,
    was: Measurement,
    moved: bool,
}

/// The measurements of a set of views, and the tool in use.
#[derive(Clone, Debug, Default)]
pub struct Measurements {
    pub tool: Option<MeasureTool>,
    pub items: Vec<Measurement>,
    /// Neither drawn nor to be grabbed (everything over the images is hidden).
    pub hidden: bool,
    /// The graph of the values along one of them.
    pub profile: crate::profile::ProfileUi,
    /// Points placed so far for the next one, and the slice or plane they are on.
    pending: Vec<DVec3>,
    pending_on: Option<ViewMap>,
    stroke: Option<Press>,
    /// Another button joined the press: it draws nothing.
    spoiled: bool,
    /// The 3D freehand region further outlines go to.
    open: Option<usize>,
    /// The radius (mm) a click gives a round region.
    size_mm: Option<f64>,
    /// What is under the pointer: a measurement, and which of its points.
    hot: Option<(usize, Option<usize>)>,
    grab: Option<Grab>,
    /// The one clicked or drawn last, which Backspace deletes, and whether a view shows it.
    selected: Option<usize>,
    seen: bool,
    /// Where the views wrote the texts of those on their slices: part of them for the pointer.
    texts: Vec<(Plane, usize, Rect)>,
    /// The view the pointer was over.
    over: Option<ViewMap>,
    /// Right-clicked: its menu, and where.
    menu: Option<(usize, Pos2, u64)>,
    /// Its text being typed, where, and whether it was only just made.
    typing: Option<Typing>,
    /// A tool was chosen or used.
    used: bool,
}

#[derive(Clone, Debug)]
struct Typing {
    item: usize,
    text: String,
    at: Pos2,
    new: bool,
    focused: bool,
}

const COLOUR: Color32 = Color32::from_rgb(120, 220, 255);
const HOT: Color32 = Color32::from_rgb(255, 230, 120);
/// Lines of the one selected.
const SELECTED_WIDTH: f32 = 2.5;
/// A press that moves less than this (points) is a click.
const STILL: f32 = 4.0;

impl Measurements {
    pub fn choose(&mut self, tool: Option<MeasureTool>) {
        if tool != self.tool {
            self.drop_pending();
            self.selected = None;
        }
        self.used |= tool.is_some();
        self.tool = tool;
    }

    /// Whether a tool was chosen or drew something since this was last asked: what is drawn
    /// has to be visible then.
    pub fn take_used(&mut self) -> bool {
        std::mem::take(&mut self.used)
    }

    /// Something of the measurements was opened: what is drawn has to be visible.
    pub(crate) fn was_used(&mut self) {
        self.used = true;
    }

    /// Whether one is half drawn: some of its points placed, or a stroke under way.
    pub fn in_progress(&self) -> bool {
        !self.pending.is_empty() || self.stroke.is_some() || self.grab.is_some() || self.open.is_some()
    }

    fn drop_pending(&mut self) -> bool {
        self.stroke = None;
        let open = self.open.take().is_some();
        !std::mem::take(&mut self.pending).is_empty() || open
    }

    pub fn remove(&mut self, k: usize) {
        if k < self.items.len() {
            self.items.remove(k);
            self.profile.removed(k);
        }
        (self.hot, self.grab, self.menu, self.typing, self.open, self.selected) = (None, None, None, None, None, None);
        self.texts.clear();
    }

    pub fn deselect(&mut self) {
        self.selected = None;
    }

    /// The measurement selected (an index into `items`).
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    /// The menu of one of them is open.
    pub fn menu_open(&self) -> bool {
        self.menu.is_some()
    }

    /// Backspace or Delete: drop the measurement being made, or delete the one selected (only
    /// while a view shows it).
    pub fn delete_key(&mut self, ctx: &egui::Context) {
        use egui::{Key, Modifiers};
        let any = self.selected.is_some_and(|k| self.seen && k < self.items.len());
        if (!any && self.pending.is_empty()) || self.grab.is_some() || self.stroke.is_some() || ctx.egui_wants_keyboard_input() {
            return;
        }
        if !ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Backspace) | i.consume_key(Modifiers::NONE, Key::Delete)) {
            return;
        }
        // (Cobb's last line waits for the next one: that is not a measurement begun.)
        let begun = !self.pending.is_empty() && !(self.tool == Some(MeasureTool::Cobb) && self.pending.len() == 2 && any);
        self.drop_pending();
        if let Some(k) = self.selected.filter(|_| any && !begun) {
            self.remove(k);
        }
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.profile.item = None;
        self.remove(0);
        self.drop_pending();
    }

    /// The image the measurements are on was replaced by another on the same grid.
    pub fn image_changed(&mut self, vol: &LoadedVolume) {
        self.items.iter_mut().for_each(|m| m.evaluate(vol));
    }

    /// The measurement (and which of its points) at `p` in the view `m`.
    fn at(&self, vol: &LoadedVolume, m: &ViewMap, p: Pos2, handles_only: bool) -> Option<(usize, Option<usize>)> {
        if self.hidden {
            return None;
        }
        let drawn = |k: usize| self.items[k].shape(vol, m).filter(|(_, off)| *off <= 0.5);
        // The last drawn lies on top; a point goes before a line.
        let find = |handles: bool| (0..self.items.len()).rev().find_map(|k| Some((k, drawn(k)?.0.hit(p, handles)?)));
        let text = || self.texts.iter().rev().find(|(plane, k, r)| *plane == m.plane && *k < self.items.len() && r.contains(p)).map(|t| (t.1, None));
        find(true).or_else(|| if handles_only { None } else { find(false).or_else(text) })
    }

    /// Before the views are drawn: whether the left button is for the measurements this frame
    /// (a tool is in use, or the pointer is on one that can be dragged). `free`: no other tool
    /// has it.
    pub fn takes_left(&mut self, ctx: &egui::Context, vol: &LoadedVolume, free: bool) -> bool {
        let down = ctx.input(|i| i.pointer.any_down());
        if self.grab.is_none() && !down {
            let p = ctx.pointer_hover_pos().filter(|_| free && self.pending.is_empty() && self.typing.is_none() && !ctx.input(|i| i.modifiers.any()));
            self.hot = self.over.zip(p).filter(|(m, p)| m.rect.contains(*p)).and_then(|(m, p)| self.at(vol, &m, p, self.tool.is_some()));
        }
        self.tool.is_some() || self.grab.is_some() || (free && self.hot.is_some())
    }

    /// The pointer is on a measurement, or drags one.
    pub fn on_one(&self) -> bool {
        self.hot.is_some() || self.grab.is_some()
    }

    /// The left button's clicks and drags in the views, for the tool in use or a measurement
    /// grabbed, and right clicks on measurements.
    pub fn input(&mut self, vol: &LoadedVolume, responses: &[(Plane, SliceResponse)]) {
        self.over = responses.iter().find(|(_, r)| r.response.hovered()).map(|(_, r)| r.map);
        let Some(ctx) = responses.first().map(|(_, r)| r.response.ctx.clone()) else { return };
        let (down, others, latest) = ctx.input(|i| (i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down(), i.pointer.latest_pos()));
        for (_, r) in responses.iter().filter(|(_, r)| r.response.secondary_clicked()) {
            if let Some(p) = r.response.interact_pointer_pos() {
                self.menu = self.at(vol, &r.map, p, false).map(|(k, _)| (k, p, ctx.cumulative_frame_nr()));
                self.selected = self.menu.map(|m| m.0);
            }
        }
        // A press selects the one under it, or none.
        // (Pressed and let go within one frame, a tap is a click only.)
        if ctx.input(|i| i.pointer.primary_pressed()) && responses.iter().any(|(_, r)| r.response.is_pointer_button_down_on() || r.response.clicked()) {
            self.selected = self.hot.map(|h| h.0);
        }
        let dragged = responses.iter().find_map(|(_, r)| r.left_drag_voxel.map(|v| (r.map, v)));
        let clicked = responses.iter().find_map(|(_, r)| r.clicked_voxel.map(|v| (r.map, v)));
        // (⌥ + drag turns the planes: it draws and moves nothing.)
        if self.stroke.is_none() && self.grab.is_none() && dragged.is_some() && ctx.input(|i| i.modifiers.alt) {
            self.spoiled = true;
        }
        let dragged = dragged.filter(|_| !self.spoiled);
        // One already there, dragged.
        if let (None, Some((map, from)), Some((item, part)), false) = (&self.grab, dragged, self.hot, others) {
            if let (None, Some(was)) = (&self.stroke, self.items.get(item).cloned()) {
                self.grab = Some(Grab { item, part, map, from, was, moved: false });
            }
        }
        if let Some(g) = &mut self.grab {
            if others {
                // A window / level drag after all.
                self.items[g.item] = g.was.clone();
                self.grab = None;
                self.hot = None;
                return;
            }
            let now = latest.filter(|p| g.map.on_image(*p)).map(|p| g.map.voxel_at(p));
            if let Some(v) = now {
                let far = g.map.project(v).0.distance(g.map.project(g.from).0);
                g.moved |= far > STILL;
                if g.moved {
                    let m = &mut self.items[g.item];
                    m.moved(vol, &g.was, g.part, v - g.from);
                    self.profile.follow(g.item, m.tool);
                    // (A ball's or a large region's values wait for the button.)
                    if !down || !matches!(m.tool, MeasureTool::Sphere | MeasureTool::Freehand | MeasureTool::Freehand3d) {
                        m.evaluate(vol);
                    }
                }
            }
            if down {
                return;
            }
            let moved = g.moved;
            if moved {
                self.items[g.item].evaluate(vol);
            }
            self.grab = None;
            if moved {
                return;
            }
        }
        let Some(tool) = self.tool else {
            self.drop_pending();
            return;
        };
        if others {
            (self.stroke, self.spoiled) = (None, true);
        }
        if self.spoiled {
            self.spoiled = down || others;
            return;
        }
        if let Some((map, v)) = dragged {
            match &mut self.stroke {
                Some(s) if s.map.same_plane(&map) => {
                    let last = s.points.last().copied().unwrap_or(v);
                    if !tool.freehand() {
                        s.points.truncate(1);
                        s.points.push(v);
                    } else if map.project(last).0.distance(map.project(v).0) >= 2.0 {
                        s.points.push(v);
                    }
                }
                Some(_) => {}
                None => {
                    self.stroke = Some(Press { map, points: vec![v] });
                    // (What is drawn has to be seen.)
                    self.used = true;
                }
            }
        }
        if down {
            return;
        }
        let stroke = self.stroke.take();
        if let Some(mut s) = stroke {
            // Where the button was let go.
            if let Some(p) = latest.filter(|p| s.map.on_image(*p)) {
                s.points.push(s.map.voxel_at(p));
            }
            let at = |v: DVec3| s.map.project(v).0;
            let (a, b) = (s.points[0], s.points[s.points.len() - 1]);
            if tool.freehand() {
                let round = s.points.iter().map(|p| at(*p).distance(at(a))).fold(0.0, f32::max);
                if s.points.len() >= 4 && round > STILL {
                    self.finish(vol, tool, &s.map, s.points);
                }
                return;
            }
            if tool == MeasureTool::Point {
                // One point, also when the pointer slipped.
                self.on(&s.map);
                self.push(vol, tool, &s.map, b, false);
                return;
            }
            if at(a).distance(at(b)) > STILL {
                // A line drawn; or the end of one whose start was clicked.
                self.on(&s.map);
                let begun = match tool {
                    MeasureTool::Angle => !self.pending.is_empty(),
                    _ => self.pending.len() % 2 == 1,
                };
                if !begun {
                    // (Also where the line before it ended.)
                    self.place(vol, tool, &s.map, a, true);
                }
                self.push(vol, tool, &s.map, b, true);
                return;
            }
        }
        // A click on the line of one already there selects it, but for the tools that need no
        // more than a click (which may mark something on a line). On its end, a new one starts
        // where it ended.
        // (Cobb's last line waits for the next one: that is not a measurement begun.)
        let free = self.pending.is_empty() || (tool == MeasureTool::Cobb && self.pending.len() == 2);
        if let (Some((map, v)), true, false) = (clicked, free, matches!(tool, MeasureTool::Point | MeasureTool::Text)) {
            if let Some((k, None)) = self.at(vol, &map, map.project(v).0, false) {
                self.selected = Some(k);
                return;
            }
        }
        if let (Some((map, v)), false) = (clicked, tool.freehand()) {
            self.on(&map);
            self.push(vol, tool, &map, v, false);
        }
    }

    /// Points on another slice or plane than those placed start anew.
    fn on(&mut self, map: &ViewMap) {
        if !self.pending_on.is_some_and(|on| on.same_plane(map)) {
            self.pending.clear();
            self.pending_on = Some(*map);
        }
    }

    fn push(&mut self, vol: &LoadedVolume, tool: MeasureTool, map: &ViewMap, v: DVec3, drawn: bool) {
        let near = |p: &DVec3| map.project(*p).0.distance(map.project(v).0) < 1.5;
        if self.pending.last().is_some_and(near) {
            return;
        }
        self.place(vol, tool, map, v, drawn);
    }

    fn place(&mut self, vol: &LoadedVolume, tool: MeasureTool, map: &ViewMap, v: DVec3, drawn: bool) {
        self.used = true;
        self.pending.push(v);
        // A click places a region of the size set, and a text without an arrow.
        if let (MeasureTool::Region | MeasureTool::Sphere, false, 1, Some(r)) = (tool, drawn, self.pending.len(), self.size_mm) {
            let probe = Measurement::new(vol, MeasureTool::Point, map.plane, map.slice, map.oblique.map(|g| g.frame), vec![v]);
            let edge = vol.geometry.world(v) + probe.basis(vol)[0] * r;
            self.pending.push(vol.geometry.matrix().inverse().transform_point3(edge));
        }
        let enough = match tool {
            MeasureTool::Text => !drawn || self.pending.len() == 2,
            _ => self.pending.len() >= tool.points(),
        };
        if enough {
            let points = std::mem::take(&mut self.pending);
            if tool == MeasureTool::Cobb {
                self.pending = points[2..].to_vec();
            }
            self.finish(vol, tool, map, points);
        }
    }

    fn finish(&mut self, vol: &LoadedVolume, tool: MeasureTool, map: &ViewMap, points: Vec<DVec3>) {
        self.used = true;
        self.keep_text();
        // Another outline of the 3D region.
        if let (MeasureTool::Freehand3d, Some(m)) = (tool, self.open.and_then(|k| self.items.get_mut(k)).filter(|m| m.parallel(map))) {
            m.rings.push(points.len());
            m.points.extend(points);
            m.evaluate(vol);
            self.selected = self.open;
            return;
        }
        self.items.push(match &map.oblique {
            Some(g) => measure_oblique(vol, tool, map.plane, g.frame, points),
            None => measure(vol, tool, map.plane, map.slice, points),
        });
        let k = self.items.len() - 1;
        self.selected = Some(k);
        self.profile.follow(k, tool);
        if tool == MeasureTool::Freehand3d {
            self.open = Some(k);
        }
        if matches!(tool, MeasureTool::Text | MeasureTool::Circle) {
            let at = self.items[k].shape(vol, map).map_or(map.rect.center(), |(d, _)| d.label);
            self.typing = Some(Typing { item: k, text: String::new(), at, new: true, focused: false });
        }
    }

    /// Esc: close the menu or the text being typed, or drop the measurement being made;
    /// `false` when there was nothing of the kind.
    pub fn cancel_pending(&mut self) -> bool {
        if self.menu.take().is_some() {
            return true;
        }
        if let Some(t) = self.typing.take() {
            if t.new && self.items.get(t.item).is_some_and(|m| m.tool == MeasureTool::Text && m.note.is_empty()) {
                self.remove(t.item);
            }
            return true;
        }
        self.drop_pending() || (self.tool.is_none() && self.selected.take().is_some() && self.seen)
    }

    /// Draw the measurements on the views showing their slices, and the one being made; and
    /// the menu and the text field of the one they are open for. `mask` takes patients' names
    /// out of the texts typed (*Hide identifiers*). Without a `pointer` nothing is lit up under it.
    pub fn paint(&mut self, ui: &egui::Ui, vol: &LoadedVolume, maps: &[ViewMap], pointer: Option<Pos2>, mask: &dyn Fn(&str) -> String) {
        self.seen = false;
        self.texts.clear();
        if self.hidden {
            (self.menu, self.hot) = (None, None);
            return;
        }
        let hot = self.grab.as_ref().map(|g| (g.item, g.part)).or(self.hot).filter(|_| pointer.is_some());
        for m in maps {
            let painter = ui.painter_at(m.rect);
            // On their slice in full; fainter within two slices of it.
            for (k, item) in self.items.iter().enumerate() {
                let Some((d, off)) = item.shape(vol, m) else { continue };
                let hot = hot.filter(|h| h.0 == k && off <= 0.5);
                let selected = self.selected == Some(k);
                self.seen |= selected;
                let colour = if hot.is_some() || selected { HOT } else { COLOUR };
                let text = if self.typing.as_ref().is_some_and(|t| t.item == k) { String::new() } else { item.lines(&mask(&item.note)) };
                let at = d.paint(&painter, &text, if off <= 0.5 { colour } else { colour.gamma_multiply(0.4) }, if selected { SELECTED_WIDTH } else { 1.5 }, hot.and_then(|h| h.1));
                self.texts.extend(at.filter(|_| off <= 0.5).map(|r| (m.plane, k, r)));
            }
            self.paint_draft(&painter, vol, m, pointer.filter(|p| m.rect.contains(*p)));
        }
        if let (Some(_), Some(p)) = (hot, pointer) {
            if maps.iter().any(|m| m.rect.contains(p)) {
                ui.ctx().set_cursor_icon(if self.grab.is_some() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
            }
        } else if self.tool.is_some() && self.over.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        self.menu_ui(ui.ctx(), mask);
        self.typing_ui(ui.ctx());
    }

    /// The one being made, with its end at the pointer.
    fn paint_draft(&self, painter: &egui::Painter, vol: &LoadedVolume, m: &ViewMap, pointer: Option<Pos2>) {
        let Some(tool) = self.tool else { return };
        let stroke = self.stroke.as_ref().filter(|s| s.map.same_plane(m));
        let line = Stroke::new(1.5, HOT);
        let screen = |v: &DVec3| m.project(*v).0;
        if tool.freehand() {
            if let Some(s) = stroke {
                painter.add(Shape::line(s.points.iter().map(screen).collect(), line));
            }
            return;
        }
        let mut points: Vec<DVec3> = if self.pending_on.is_some_and(|on| on.same_plane(m)) { self.pending.clone() } else { Vec::new() };
        if let Some(s) = stroke {
            let begun = if tool == MeasureTool::Angle { !points.is_empty() } else { points.len() % 2 == 1 };
            if !begun {
                points.push(s.points[0]);
            }
        }
        if points.is_empty() {
            return;
        }
        // (Between a first line and the second there is nothing to stretch to the pointer.)
        let between = stroke.is_none() && tool.two_lines() && points.len() == 2;
        if let Some(p) = pointer.filter(|_| !between) {
            points.push(m.voxel_at(p));
        }
        let enough = if tool == MeasureTool::Text { points.len() == 2 } else { points.len() == tool.points() };
        if enough && points.windows(2).all(|w| screen(&w[0]).distance(screen(&w[1])) > 0.5) {
            let mut draft = Measurement { tool, plane: m.plane, slice: m.slice, frame: m.oblique.map(|g| g.frame), points, rings: Vec::new(), value: 0.0, second: None, stats: None, note: String::new(), everywhere: false, edges: Vec::new() };
            draft.snap(vol);
            draft.lengths(vol);
            if matches!(tool, MeasureTool::Region | MeasureTool::Ellipse) {
                draft.stats = draft.region(vol);
            }
            if let Some((d, _)) = draft.shape(vol, m) {
                let text = match tool {
                    MeasureTool::Sphere => format!("⌀ {:.1} mm", 2.0 * draft.value),
                    _ => draft.lines(""),
                };
                d.paint(painter, &text, HOT, 1.5, None);
            }
            return;
        }
        let pts: Vec<Pos2> = points.iter().map(screen).collect();
        for &p in &pts {
            painter.circle_filled(p, 2.5, HOT);
        }
        for l in pts.chunks(if tool.two_lines() { 2 } else { pts.len() }) {
            painter.add(Shape::line(l.to_vec(), line));
        }
    }

    /// The right-click menu.
    fn menu_ui(&mut self, ctx: &egui::Context, mask: &dyn Fn(&str) -> String) {
        let Some((k, at, since)) = self.menu else { return };
        let Some(m) = self.items.get_mut(k) else {
            self.menu = None;
            return;
        };
        let (mut close, mut delete, mut write, mut graph) = (false, false, false, false);
        let area = egui::Area::new(egui::Id::NULL.with("measure.menu")).order(egui::Order::Foreground).fixed_pos(at).constrain(true).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_max_width(260.0);
                ui.strong(m.tool.label());
                if m.tool != MeasureTool::Sphere {
                    close |= ui.checkbox(&mut m.everywhere, "Show on all slices").clicked();
                }
                if matches!(m.tool, MeasureTool::Region | MeasureTool::Sphere) {
                    if self.size_mm.is_some_and(|s| (s - m.value).abs() < 1e-9) {
                        if ui.button("Forget the size set").on_hover_text("A click no longer places a region of this size: drag them out").clicked() {
                            (self.size_mm, close) = (None, true);
                        }
                    } else if ui.button("Set size as default").on_hover_text("The next circular and spherical ROIs are this big: click where they go (drag one out for another size)").clicked() {
                        (self.size_mm, close) = (Some(m.value), true);
                    }
                }
                if m.tool == MeasureTool::Ruler {
                    graph = ui.button(crate::profile::TITLE).on_hover_text(crate::profile::ABOUT).clicked();
                }
                write = ui.button(if m.note.is_empty() { "Add a text…" } else { "Edit the text…" }).clicked();
                if ui.button("Copy").on_hover_text("Its result, as text").clicked() {
                    ui.ctx().copy_text(format!("{}\t{}\t{}", m.tool.label(), m.place(), m.text_with(&mask(&m.note))));
                    close = true;
                }
                delete = ui.button("Delete").on_hover_text("Or Backspace, while it is selected").clicked();
            });
        });
        // A press anywhere else closes it.
        close |= ctx.cumulative_frame_nr() > since && ctx.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !area.response.rect.contains(p)));
        if write {
            let gone = self.keep_text();
            let item = k - gone.is_some_and(|g| g < k) as usize;
            if let Some(m) = self.items.get(item).filter(|_| gone != Some(k)) {
                self.typing = Some(Typing { item, text: m.note.clone(), at, new: false, focused: false });
            }
        }
        if graph {
            self.show_profile(k);
        }
        if delete {
            self.remove(k);
        } else if close || write || graph {
            self.menu = None;
        }
    }

    /// The field a text is typed in.
    fn typing_ui(&mut self, ctx: &egui::Context) {
        let Some(t) = &mut self.typing else { return };
        let mut done = false;
        egui::Area::new(egui::Id::NULL.with("measure.text")).order(egui::Order::Foreground).fixed_pos(t.at + vec2(8.0, -12.0)).constrain(true).show(ctx, |ui| {
            let r = egui::Frame::popup(ui.style()).show(ui, |ui| ui.add(egui::TextEdit::singleline(&mut t.text).desired_width(180.0).hint_text("Text, then Enter"))).inner;
            if !t.focused {
                r.request_focus();
                t.focused = true;
            } else if r.lost_focus() {
                done = true;
            }
        });
        if !done {
            return;
        }
        // (Esc takes the keyboard away too: nothing is kept then.)
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.cancel_pending();
            return;
        }
        self.keep_text();
    }

    /// Close the text field and keep what was typed; the text it was for goes when nothing was
    /// (its index is returned then).
    fn keep_text(&mut self) -> Option<usize> {
        let t = self.typing.take()?;
        let m = self.items.get_mut(t.item)?;
        m.note = t.text.trim().to_string();
        let gone = m.note.is_empty() && m.tool == MeasureTool::Text;
        if gone {
            self.remove(t.item);
        }
        gone.then_some(t.item)
    }

    /// The tools used most, as pictures, and the menu of them all: for a toolbar. (Always as
    /// wide, whichever is in use: a toolbar that wraps must not move the views.)
    pub fn tool_buttons(&mut self, ui: &mut egui::Ui) {
        // (In one piece, so that a wrapped toolbar keeps them in a row.)
        let size = vec2(24.0, 22.0);
        let (row, _) = ui.allocate_exact_size(vec2((size.x + 2.0) * BUTTONS.len() as f32 - 2.0, size.y), egui::Sense::hover());
        for (k, t) in BUTTONS.into_iter().enumerate() {
            let on = self.tool == Some(t);
            let rect = Rect::from_min_size(row.min + vec2(k as f32 * (size.x + 2.0), 0.0), size);
            let r = ui.interact(rect, ui.scope_id().with(("measure.tool", t.key())), egui::Sense::click());
            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, t.label()));
            let look = ui.style().interact_selectable(&r, on);
            if on || r.hovered() || r.has_focus() {
                ui.painter().rect_filled(rect, 4.0, look.weak_bg_fill);
            }
            icon(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(14.0)), t, look.text_color());
            if r.on_hover_text(format!("{}: {}", t.label(), t.hint())).clicked() {
                self.choose(if on { None } else { Some(t) });
            }
        }
        let other = self.tool.is_some_and(|t| !BUTTONS.contains(&t));
        let title = egui::RichText::new("Measure ▾");
        ui.menu_button(if other { title.color(ui.visuals().selection.stroke.color).background_color(ui.visuals().selection.bg_fill) } else { title }, |ui| {
            ui.set_min_width(190.0);
            let mut pick = None;
            for (k, (name, tools)) in GROUPS.iter().enumerate() {
                if k > 0 {
                    ui.separator();
                }
                ui.weak(*name);
                for &t in *tools {
                    if tool_row(ui, t, self.tool == Some(t)).on_hover_text(t.hint()).clicked() {
                        pick = Some(t);
                    }
                }
            }
            ui.separator();
            let mut graph = self.profile.open;
            if ui.checkbox(&mut graph, crate::profile::TITLE).on_hover_text(crate::profile::ABOUT).clicked() {
                self.toggle_profile();
                ui.close();
            }
            let any = !self.items.is_empty();
            if ui.add_enabled(any, egui::Button::new("Delete all")).on_hover_text("Every measurement and annotation on this image").clicked() {
                self.clear();
                ui.close();
            }
            if let Some(t) = pick {
                self.choose(if self.tool == Some(t) { None } else { Some(t) });
                ui.close();
            }
        })
        .response
        .on_hover_text("Distances, angles, regions of interest and annotations, drawn in the slice views. Drag their ends to change them; click one and press Backspace to delete it; right-click for more");
    }

    /// The list of measurements, each with a button to remove it; Copy puts them on the
    /// clipboard as text. Returns where to go to see the one clicked (voxel coordinates, inside
    /// the image of size `dims`). `mask`: as for [`Self::paint`].
    pub fn list(&mut self, ui: &mut egui::Ui, dims: [usize; 3], mask: &dyn Fn(&str) -> String) -> Option<DVec3> {
        if self.items.is_empty() {
            ui.weak("Measure ▾ (in the toolbar) has distances, angles, regions of interest and annotations for the slice views.");
            return None;
        }
        let (mut remove, mut go, mut select, mut graph) = (None, None, None, None);
        let graphed = self.profiled();
        for (k, m) in self.items.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui.small_button("×").on_hover_text("Delete it").clicked() {
                    remove = Some(k);
                }
                if m.tool == MeasureTool::Ruler && graph_button(ui, graphed == Some(k)).clicked() {
                    graph = Some(k);
                }
                let text = m.text_with(&mask(&m.note));
                let line = format!("{} · {}{}{text}", m.tool.label(), m.place(), if text.is_empty() { "" } else { ": " });
                let line = egui::RichText::new(line);
                let line = if self.selected == Some(k) { line.strong() } else { line };
                if ui.add(egui::Label::new(line).wrap().sense(egui::Sense::click())).on_hover_text("Click: go to it and select it (Backspace deletes it)").clicked() {
                    select = Some(k);
                    // (Points beside a turned plane's image are outside it.)
                    let last = DVec3::from(dims.map(|n| n as f64 - 1.0));
                    let inside = |p: &&DVec3| p.cmpge(DVec3::ZERO).all() && p.cmple(last).all();
                    go = Some(m.points.iter().find(inside).unwrap_or(&m.points[0]).clamp(DVec3::ZERO, last));
                }
            });
        }
        self.selected = select.or(self.selected);
        match graph {
            Some(k) if graphed == Some(k) => self.profile.open = false,
            Some(k) => self.show_profile(k),
            None => {}
        }
        if let Some(k) = remove {
            self.remove(k);
        }
        ui.horizontal(|ui| {
            if ui.button("Copy").clicked() {
                let text: Vec<String> = self.items.iter().map(|m| format!("{}\t{}\t{}", m.tool.label(), m.place(), m.text_with(&mask(&m.note)))).collect();
                ui.ctx().copy_text(text.join("\n"));
            }
            if ui.button("Clear").on_hover_text("Delete them all").clicked() {
                self.clear();
            }
        });
        go
    }

    /// What a click or drag does now, for a status bar.
    pub fn mouse_hint(&self) -> Option<&'static str> {
        match (self.tool, self.hot) {
            (Some(t), _) => Some(t.hint()),
            (None, Some(_)) => Some("Click: select it (Backspace deletes it) · Drag: move it, or the end under the pointer · Right-click: more"),
            _ => None,
        }
    }
}

/// Between the planes of a turned stack through `at`: a pixel of theirs.
fn thick_px(vol: &LoadedVolume, frame: Frame, at: DVec3) -> f64 {
    ObliqueGrid::new(vol, frame, at).px
}

/// The button that opens (`on`: closes) the graph of the values along a distance.
fn graph_button(ui: &mut egui::Ui, on: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(vec2(18.0, 16.0), egui::Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, crate::profile::TITLE));
    let look = ui.style().interact_selectable(&r, on);
    if on || r.hovered() || r.has_focus() {
        ui.painter().rect_filled(rect, 3.0, look.weak_bg_fill);
    }
    crate::profile::graph_icon(ui.painter(), rect.shrink2(vec2(3.0, 3.0)), look.text_color());
    r.on_hover_text(format!("{}: {}", crate::profile::TITLE, crate::profile::ABOUT))
}

/// A tool in the menu: its picture and name.
fn tool_row(ui: &mut egui::Ui, t: MeasureTool, on: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width().max(190.0), 22.0), egui::Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, t.label()));
    let look = ui.style().interact_selectable(&r, on);
    if on || r.hovered() || r.has_focus() {
        ui.painter().rect_filled(rect, 4.0, look.weak_bg_fill);
    }
    let colour = look.text_color();
    icon(ui.painter(), Rect::from_center_size(pos2(rect.left() + 13.0, rect.center().y), Vec2::splat(15.0)), t, colour);
    ui.painter().text(pos2(rect.left() + 28.0, rect.center().y), egui::Align2::LEFT_CENTER, t.label(), egui::TextStyle::Button.resolve(ui.style()), colour);
    r
}

/// A small picture of a tool.
fn icon(painter: &egui::Painter, r: Rect, t: MeasureTool, colour: Color32) {
    let s = Stroke::new(1.3, colour);
    let at = |x: f32, y: f32| pos2(r.left() + r.width() * x, r.top() + r.height() * y);
    let line = |a: (f32, f32), b: (f32, f32)| {
        painter.line_segment([at(a.0, a.1), at(b.0, b.1)], s);
    };
    let dot = |x: f32, y: f32| {
        painter.circle_filled(at(x, y), 1.8, colour);
    };
    let ellipse = |rx: f32, ry: f32| {
        let pts = (0..28).map(|k| k as f32 * std::f32::consts::TAU / 28.0).map(|a| r.center() + vec2(a.cos() * rx, a.sin() * ry)).collect();
        painter.add(Shape::closed_line(pts, s));
    };
    let blob = |dy: f32, k: f32| {
        let pts = [(0.1, 0.5), (0.3, 0.15), (0.6, 0.25), (0.9, 0.4), (0.75, 0.8), (0.45, 0.7), (0.2, 0.85)];
        painter.add(Shape::closed_line(pts.iter().map(|p| r.center() + (at(p.0, p.1) - r.center()) * k + vec2(0.0, dy)).collect(), s));
    };
    match t {
        MeasureTool::Ruler => {
            line((0.05, 0.9), (0.95, 0.1));
            dot(0.05, 0.9);
            dot(0.95, 0.1);
        }
        MeasureTool::Perpendicular => {
            line((0.05, 0.75), (0.95, 0.75));
            line((0.5, 0.75), (0.5, 0.05));
            line((0.5, 0.58), (0.67, 0.58));
            line((0.67, 0.58), (0.67, 0.75));
        }
        MeasureTool::Vertical => {
            line((0.05, 0.08), (0.95, 0.08));
            line((0.05, 0.92), (0.95, 0.92));
            line((0.5, 0.08), (0.5, 0.92));
        }
        MeasureTool::Ratio => {
            line((0.1, 0.2), (0.9, 0.2));
            line((0.25, 0.8), (0.75, 0.8));
            line((0.05, 0.5), (0.95, 0.5));
        }
        MeasureTool::Angle => {
            line((0.05, 0.9), (0.95, 0.9));
            line((0.05, 0.9), (0.75, 0.1));
        }
        MeasureTool::TwoLines => {
            line((0.05, 0.75), (0.95, 0.95));
            line((0.05, 0.45), (0.95, 0.05));
        }
        MeasureTool::Cobb => {
            line((0.05, 0.25), (0.75, 0.05));
            line((0.05, 0.75), (0.75, 0.95));
            line((0.85, 0.3), (0.85, 0.7));
        }
        MeasureTool::Region => {
            painter.circle_stroke(r.center(), r.width() * 0.46, s);
            dot(0.5, 0.5);
        }
        MeasureTool::Ellipse => {
            ellipse(r.width() * 0.5, r.width() * 0.3);
            dot(0.5, 0.5);
        }
        MeasureTool::Freehand => blob(0.0, 1.0),
        MeasureTool::Point => {
            line((0.5, 0.05), (0.5, 0.95));
            line((0.05, 0.5), (0.95, 0.5));
        }
        MeasureTool::Sphere => {
            painter.circle_stroke(r.center(), r.width() * 0.46, s);
            ellipse(r.width() * 0.46, r.width() * 0.16);
        }
        MeasureTool::Freehand3d => {
            blob(-3.0, 0.8);
            blob(3.5, 0.8);
        }
        MeasureTool::Arrow => {
            line((0.95, 0.9), (0.1, 0.1));
            line((0.1, 0.1), (0.5, 0.15));
            line((0.1, 0.1), (0.15, 0.5));
        }
        MeasureTool::Text => {
            line((0.15, 0.1), (0.85, 0.1));
            line((0.5, 0.1), (0.5, 0.92));
        }
        MeasureTool::Circle => {
            painter.circle_stroke(at(0.38, 0.6), r.width() * 0.36, s);
            line((0.65, 0.3), (0.95, 0.05));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SliceOptions, SliceView, ViewState};
    use mm_volume::geometry::Geometry;

    fn vol() -> LoadedVolume {
        // 0.5 × 0.5 × 2 mm voxels; values are i.
        let g = Geometry::from_axes([20, 20, 5, 1], [0.5, 0.5, 2.0], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        LoadedVolume::from_values("t", [20, 20, 5], (0..2000).map(|n| (n % 20) as f32).collect(), g)
    }

    /// 60³ voxels of 0.5 mm; values are the position along x (mm).
    fn cube() -> LoadedVolume {
        let g = Geometry::from_axes([60, 60, 60, 1], [0.5; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        LoadedVolume::from_values("t", [60, 60, 60], (0..216_000).map(|n| (n % 60) as f32 * 0.5).collect(), g)
    }

    #[test]
    fn rulers_angles_and_regions() {
        let v = vol();
        let r = measure(&v, MeasureTool::Ruler, Plane::Axial, 2, vec![DVec3::new(0.0, 0.0, 2.0), DVec3::new(6.0, 8.0, 2.0)]);
        assert!((r.value - 5.0).abs() < 1e-9, "{}", r.value);
        let a = measure(&v, MeasureTool::Angle, Plane::Axial, 2, vec![DVec3::new(4.0, 0.0, 2.0), DVec3::new(0.0, 0.0, 2.0), DVec3::new(0.0, 4.0, 2.0)]);
        assert!((a.value - 90.0).abs() < 1e-9);
        // A circle of radius 1 mm (2 voxels) about voxel (10, 10): 13 voxels of 0.25 mm².
        let g = measure(&v, MeasureTool::Region, Plane::Axial, 2, vec![DVec3::new(10.0, 10.0, 2.0), DVec3::new(12.0, 10.0, 2.0)]);
        let s = g.stats.unwrap();
        assert_eq!(s.voxels, 13);
        assert!((s.area_mm2 - 13.0 * 0.25).abs() < 1e-9);
        assert!((s.mean - 10.0).abs() < 1e-9 && (s.min, s.max) == (8.0, 12.0));
    }

    #[test]
    fn regions_on_a_turned_plane() {
        // The axial plane turned 60° about y: a circle in it spans x by its radius × cos 60°
        // each way.
        let v = cube();
        let frame = crate::oblique::rotated(crate::slice_view::grid_frames(&v)[0], DVec3::Y, 60f64.to_radians());
        let c = DVec3::splat(30.0);
        let edge = c + frame[1] * 10.0;
        let m = measure_oblique(&v, MeasureTool::Region, Plane::Axial, frame, vec![c, edge]);
        let s = m.stats.as_ref().unwrap();
        assert!((m.value - 5.0).abs() < 1e-9);
        assert!((s.area_mm2 / (std::f64::consts::PI * 25.0) - 1.0).abs() < 0.03, "{}", s.area_mm2);
        assert!((s.mean - 15.0).abs() < 0.05, "{}", s.mean);
        assert!((s.max - 17.5).abs() < 0.3 && (s.min - 12.5).abs() < 0.3, "{} – {}", s.min, s.max);
        assert_eq!(m.place(), "Axial (turned)");
        // An ellipse of 5 × 2 mm half axes there, and the same drawn by hand.
        let e = measure_oblique(&v, MeasureTool::Ellipse, Plane::Axial, frame, vec![c, c + frame[0] * 10.0 + frame[1] * 4.0]);
        let area = std::f64::consts::PI * 10.0;
        assert!((e.stats.as_ref().unwrap().area_mm2 / area - 1.0).abs() < 0.04, "{:?}", e.stats);
        let hand = measure_oblique(&v, MeasureTool::Freehand, Plane::Axial, frame, e.outline(&v));
        assert!((hand.stats.as_ref().unwrap().area_mm2 / area - 1.0).abs() < 0.05, "{:?}", hand.stats);
    }

    #[test]
    fn two_distances_and_the_angles_between_lines() {
        let v = vol();
        let at = |x: f64, y: f64| DVec3::new(x, y, 2.0);
        // The second line is brought square to the first: 4 mm along, 3 mm across.
        let p = measure(&v, MeasureTool::Perpendicular, Plane::Axial, 2, vec![at(2.0, 4.0), at(10.0, 4.0), at(6.0, 1.0), at(9.0, 7.0)]);
        assert!((p.value - 4.0).abs() < 1e-9 && (p.second.unwrap() - 3.0).abs() < 1e-9, "{p:?}");
        assert!(p.points[3].distance(at(6.0, 7.0)) < 1e-9);
        let r = measure(&v, MeasureTool::Ratio, Plane::Axial, 2, vec![at(0.0, 0.0), at(4.0, 0.0), at(0.0, 0.0), at(0.0, 8.0)]);
        assert!(r.text().starts_with("0.500 "), "{}", r.text());
        // Lines at 45°, whichever way each was drawn.
        for flip in [false, true] {
            let (a, b) = if flip { (at(4.0, 4.0), at(0.0, 0.0)) } else { (at(0.0, 0.0), at(4.0, 4.0)) };
            let t = measure(&v, MeasureTool::TwoLines, Plane::Axial, 2, vec![at(0.0, 9.0), at(6.0, 9.0), a, b]);
            assert!((t.value - 45.0).abs() < 1e-9 && (t.second.unwrap() - 135.0).abs() < 1e-9);
            let c = measure(&v, MeasureTool::Cobb, Plane::Axial, 2, t.points.clone());
            assert!((c.value - 45.0).abs() < 1e-9 && c.second.is_none());
        }
        // Straight down a sagittal view (1.5 of 2 mm slices), whatever the way across.
        let d = measure(&v, MeasureTool::Vertical, Plane::Sagittal, 3, vec![DVec3::new(3.0, 1.0, 1.0), DVec3::new(3.0, 15.0, 2.5)]);
        assert!((d.value - 3.0).abs() < 1e-9, "{}", d.value);
        // Nothing is NaN when a line has no length.
        let z = measure(&v, MeasureTool::Cobb, Plane::Axial, 2, vec![at(1.0, 1.0); 4]);
        assert_eq!(z.value, 0.0);
    }

    #[test]
    fn regions_of_every_shape() {
        let v = cube();
        let c = DVec3::splat(30.0);
        // An ellipse of 6 × 3 mm half axes.
        let e = measure(&v, MeasureTool::Ellipse, Plane::Axial, 30, vec![c, c + DVec3::new(12.0, 6.0, 0.0)]);
        let s = e.stats.as_ref().unwrap();
        assert!((s.area_mm2 / (std::f64::consts::PI * 18.0) - 1.0).abs() < 0.03, "{}", s.area_mm2);
        assert!((s.mean - 15.0).abs() < 1e-9 && (s.min, s.max) == (9.0, 21.0), "{s:?}");
        // A square of 10 × 10 voxels drawn by hand.
        let square = |z: f64| [(20.5, 20.5), (30.5, 20.5), (30.5, 30.5), (20.5, 30.5)].map(|(x, y)| DVec3::new(x, y, z)).to_vec();
        let f = measure(&v, MeasureTool::Freehand, Plane::Axial, 30, square(30.0));
        let s = f.stats.as_ref().unwrap();
        assert_eq!((s.voxels, s.min, s.max), (100, 10.5, 15.0));
        // A ball of 5 mm, half of it outside when it lies on the volume's face.
        let ball = |c: DVec3| measure(&v, MeasureTool::Sphere, Plane::Axial, c.z as usize, vec![c, c + DVec3::X * 10.0]);
        let s = ball(c).stats.unwrap();
        let mm3 = 4.0 / 3.0 * std::f64::consts::PI * 125.0;
        assert!((s.volume_mm3.unwrap() / mm3 - 1.0).abs() < 0.02 && (s.mean - 15.0).abs() < 1e-9, "{s:?}");
        let s = ball(DVec3::new(30.0, 30.0, 0.0)).stats.unwrap();
        assert!((s.volume_mm3.unwrap() / mm3 - 0.5).abs() < 0.05, "{s:?}");
        // Points, in and out of the image.
        assert_eq!(measure(&v, MeasureTool::Point, Plane::Axial, 30, vec![c]).text(), "value 15.0");
        assert!(measure(&v, MeasureTool::Point, Plane::Axial, 30, vec![c * -1.0]).stats.is_none());
        // Drawn on two slices: the voxels of both, once each where outlines overlap.
        let mut m = measure(&v, MeasureTool::Freehand3d, Plane::Axial, 30, square(30.0));
        for z in [31.0, 31.0] {
            m.points.extend(square(z));
            m.rings.push(4);
        }
        m.evaluate(&v);
        assert_eq!(m.stats.as_ref().unwrap().voxels, 200);
        assert!((m.stats.unwrap().volume_mm3.unwrap() - 200.0 * 0.125).abs() < 1e-9);
    }

    #[test]
    fn sums_split_across_threads_lose_nothing() {
        let x: Vec<f32> = (0..1000).map(|k| 30_000.0 + (k % 7) as f32 * 0.25).collect();
        let whole = x.iter().fold(Sum::default(), |s, &v| s.with(v)).stats(Some(1.0), None).unwrap();
        let parts = x.chunks(37).map(|c| c.iter().fold(Sum::default(), |s, &v| s.with(v))).fold(Sum::default(), Sum::and).stats(Some(1.0), None).unwrap();
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / 1000.0;
        let sd = (x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / 1000.0).sqrt();
        for s in [whole, parts] {
            assert!((s.mean - mean).abs() < 1e-9 && (s.sd - sd).abs() < 1e-9 && s.voxels == 1000, "{s:?}");
        }
    }

    /// An axial view with the measurements over it.
    struct Bench {
        ctx: egui::Context,
        vol: LoadedVolume,
        state: ViewState,
        view: SliceView,
        m: Measurements,
        map: Option<ViewMap>,
    }

    impl Bench {
        fn new() -> Self {
            let vol = cube();
            let state = ViewState::new(&vol);
            Self { ctx: egui::Context::default(), state, vol, view: SliceView::new(Plane::Axial), m: Measurements::default(), map: None }
        }

        fn frame(&mut self, events: Vec<egui::Event>) {
            self.frame_with(events, Default::default());
        }

        fn frame_with(&mut self, mut events: Vec<egui::Event>, modifiers: egui::Modifiers) {
            events.insert(0, egui::Event::ModifiersChanged(modifiers));
            let time = self.ctx.input(|i| i.time) + 0.4;
            let input = egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 600.0))), events, ..Default::default() };
            let ctx = self.ctx.clone();
            let _ = ctx.run_ui(input, |ui| {
                self.m.delete_key(ui.ctx());
                let left = self.m.takes_left(ui.ctx(), &self.vol, true);
                let opts = SliceOptions { left_drag_scrolls: !left, ..Default::default() };
                let r = self.view.ui(ui, &self.vol, &mut self.state, None, &opts);
                self.map = Some(r.map);
                let responses = [(Plane::Axial, r)];
                self.m.input(&self.vol, &responses);
                self.m.paint(ui, &self.vol, &[self.map.unwrap()], ui.ctx().pointer_hover_pos(), &str::to_string);
            });
        }

        fn at(&self, x: f64, y: f64) -> Pos2 {
            self.map.unwrap().project(DVec3::new(x, y, self.state.cursor.z)).0
        }

        fn press(p: Pos2, button: egui::PointerButton, pressed: bool) -> egui::Event {
            egui::Event::PointerButton { pos: p, button, pressed, modifiers: Default::default() }
        }

        fn drag(&mut self, points: &[(f64, f64)]) {
            let pts: Vec<Pos2> = points.iter().map(|p| self.at(p.0, p.1)).collect();
            self.frame(vec![egui::Event::PointerMoved(pts[0])]);
            self.frame(vec![Self::press(pts[0], egui::PointerButton::Primary, true)]);
            for &p in &pts[1..] {
                self.frame(vec![egui::Event::PointerMoved(p)]);
            }
            self.frame(vec![Self::press(pts[pts.len() - 1], egui::PointerButton::Primary, false)]);
            self.frame(vec![]);
        }

        fn click(&mut self, x: f64, y: f64) {
            self.drag(&[(x, y)]);
        }
    }

    #[test]
    fn lines_are_dragged_or_clicked() {
        let mut b = Bench::new();
        b.frame(vec![]);
        b.m.choose(Some(MeasureTool::Ruler));
        b.drag(&[(10.0, 10.0), (20.0, 14.0), (30.0, 10.0)]);
        b.click(10.0, 40.0);
        b.click(30.0, 40.0);
        let cursor = b.state.cursor;
        assert_eq!(b.m.items.len(), 2);
        assert!(b.m.items.iter().all(|m| (m.value - 10.0).abs() < 0.05), "{:?}", b.m.items);
        // The angle's first leg dragged, the second clicked.
        b.m.choose(Some(MeasureTool::Angle));
        b.drag(&[(20.0, 30.0), (20.0, 20.0)]);
        b.click(35.0, 20.0);
        assert!((b.m.items[2].value - 90.0).abs() < 0.5, "{:?}", b.m.items[2]);
        // Cobb's chain: every further line makes an angle with the last.
        b.m.choose(Some(MeasureTool::Cobb));
        for y in [25.0, 32.0, 45.0] {
            b.drag(&[(5.0, 28.0), (25.0, y + 3.0)]);
        }
        assert_eq!(b.m.items.len(), 5);
        assert_eq!(b.m.items[4].points[..2], b.m.items[3].points[2..]);
        assert!(b.m.cancel_pending() && !b.m.cancel_pending(), "Esc ends the chain, then puts the tool away");
        // A line begun by a click can end with a drag's release.
        b.m.choose(Some(MeasureTool::Ratio));
        b.click(40.0, 40.0);
        b.drag(&[(45.0, 40.0), (50.0, 40.0)]);
        b.drag(&[(40.0, 50.0), (45.0, 50.0)]);
        assert!((b.m.items[5].value / b.m.items[5].second.unwrap() - 2.0).abs() < 0.05, "{:?}", b.m.items[5]);
        assert_eq!(b.state.cursor, cursor, "the crosshair stays where it is");
    }

    #[test]
    fn regions_and_texts_are_drawn_in_the_view() {
        let mut b = Bench::new();
        b.frame(vec![]);
        b.m.choose(Some(MeasureTool::Freehand));
        b.drag(&[(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0)]);
        let s = b.m.items[0].stats.clone().unwrap();
        assert!((s.area_mm2 - 100.0).abs() < 8.0, "{s:?}");
        b.click(30.0, 30.0);
        assert_eq!(b.m.items.len(), 1, "a click draws no outline");
        // The 3D region takes another outline on the next slice, until Esc.
        b.m.choose(Some(MeasureTool::Freehand3d));
        for _ in 0..2 {
            b.drag(&[(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0)]);
            b.state.cursor.z += 1.0;
            b.frame(vec![]);
        }
        assert_eq!((b.m.items.len(), b.m.items[1].rings.len()), (2, 2));
        let v = b.m.items[1].stats.as_ref().unwrap().volume_mm3.unwrap();
        assert!((v - 100.0).abs() < 8.0, "{v}");
        assert!(b.m.cancel_pending());
        b.drag(&[(20.0, 20.0), (40.0, 20.0), (40.0, 40.0)]);
        assert_eq!(b.m.items.len(), 3);
        // A text: typed where it was clicked; without one it is gone.
        b.m.choose(Some(MeasureTool::Text));
        b.click(10.0, 10.0);
        b.frame(vec![egui::Event::Text("PICA".into())]);
        let enter = |pressed| egui::Event::Key { key: egui::Key::Enter, physical_key: None, pressed, repeat: false, modifiers: Default::default() };
        b.frame(vec![enter(true)]);
        b.frame(vec![enter(false)]);
        assert_eq!(b.m.items[3].text(), "PICA");
        b.drag(&[(10.0, 50.0), (20.0, 50.0)]);
        assert_eq!((b.m.items.len(), b.m.items[4].points.len()), (5, 2), "with an arrow");
        b.frame(vec![enter(true)]);
        b.frame(vec![enter(false)]);
        assert_eq!(b.m.items.len(), 4, "no text, no annotation");
    }

    #[test]
    fn what_is_drawn_can_be_changed() {
        let mut b = Bench::new();
        b.frame(vec![]);
        b.m.choose(Some(MeasureTool::Region));
        b.drag(&[(30.0, 30.0), (40.0, 30.0)]);
        assert!((b.m.items[0].value - 5.0).abs() < 0.05);
        // Its edge dragged with the tool still in use, then its centre without one: no new ones.
        b.drag(&[(40.0, 30.0), (45.0, 30.0), (50.0, 30.0)]);
        b.m.choose(None);
        let cursor = b.state.cursor;
        b.drag(&[(30.0, 30.0), (25.0, 30.0), (20.0, 30.0)]);
        assert_eq!(b.m.items.len(), 1);
        let m = &b.m.items[0];
        assert!((m.value - 10.0).abs() < 0.1 && (m.points[0].x - 20.0).abs() < 0.3, "{m:?}");
        assert!((m.stats.as_ref().unwrap().mean - 10.0).abs() < 0.2, "worked out anew: {m:?}");
        assert_eq!(b.state.cursor, cursor, "nor did the drag move the slices or the crosshair");
        // Elsewhere the left button is the view's.
        b.click(55.0, 55.0);
        assert!((b.state.cursor.x - 55.0).abs() < 0.6);
        // Right click: its menu. Its size for the next, placed by a click.
        let edge = b.at(40.0, 30.0);
        b.frame(vec![egui::Event::PointerMoved(edge)]);
        b.frame(vec![Bench::press(edge, egui::PointerButton::Secondary, true)]);
        b.frame(vec![Bench::press(edge, egui::PointerButton::Secondary, false)]);
        assert!(b.m.menu.is_some_and(|m| m.0 == 0));
        b.m.menu = None;
        b.m.size_mm = Some(3.0);
        b.m.choose(Some(MeasureTool::Region));
        b.click(50.0, 50.0);
        assert!((b.m.items[1].value - 3.0).abs() < 1e-6, "{:?}", b.m.items);
        // A second button makes it a window / level drag, not a measurement.
        let (p, q) = (b.at(10.0, 50.0), b.at(20.0, 50.0));
        b.frame(vec![egui::Event::PointerMoved(p)]);
        b.frame(vec![Bench::press(p, egui::PointerButton::Primary, true)]);
        b.frame(vec![Bench::press(p, egui::PointerButton::Secondary, true)]);
        b.frame(vec![egui::Event::PointerMoved(q)]);
        b.frame(vec![Bench::press(q, egui::PointerButton::Secondary, false)]);
        b.frame(vec![Bench::press(q, egui::PointerButton::Primary, false)]);
        b.frame(vec![]);
        assert_eq!(b.m.items.len(), 2);
    }

    #[test]
    fn the_one_selected_is_deleted_by_backspace() {
        let mut b = Bench::new();
        b.frame(vec![]);
        let backspace = |b: &mut Bench| {
            for pressed in [true, false] {
                b.frame(vec![egui::Event::Key { key: egui::Key::Backspace, physical_key: None, pressed, repeat: false, modifiers: Default::default() }]);
            }
        };
        b.m.choose(Some(MeasureTool::Ruler));
        for y in [10.0, 20.0, 30.0, 40.0] {
            b.drag(&[(10.0, y), (30.0, y)]);
        }
        let ys = |b: &Bench| b.m.items.iter().map(|m| m.points[0].y.round() as i32).collect::<Vec<_>>();
        // What was just drawn; then nothing is selected any more.
        assert_eq!(b.m.selected(), Some(3));
        backspace(&mut b);
        backspace(&mut b);
        assert_eq!(ys(&b), [10, 20, 30]);
        // One clicked while the tool is in use: no point is placed.
        b.click(20.0, 10.0);
        assert_eq!((b.m.selected(), b.m.pending.len()), (Some(0), 0));
        // On its end, another one starts; Backspace takes that back first.
        b.click(30.0, 10.0);
        assert_eq!((b.m.selected(), b.m.pending.len()), (Some(0), 1));
        backspace(&mut b);
        assert_eq!((ys(&b).len(), b.m.pending.len()), (3, 0));
        // A line begun goes first, without the one selected.
        b.click(45.0, 50.0);
        assert_eq!((b.m.selected(), b.m.pending.len()), (None, 1));
        backspace(&mut b);
        assert_eq!((ys(&b).len(), b.m.pending.len()), (3, 0));
        // Without a tool: a click on it selects and moves nothing; elsewhere it deselects.
        b.m.choose(None);
        let cursor = b.state.cursor;
        b.click(20.0, 20.0);
        assert_eq!((b.m.selected(), b.state.cursor), (Some(1), cursor));
        b.click(50.0, 50.0);
        assert_eq!(b.m.selected(), None);
        b.click(20.0, 20.0);
        // Not while no view shows it, or everything over the images is hidden.
        let z = b.state.cursor.z;
        b.state.cursor.z += 9.0;
        b.frame(vec![]);
        backspace(&mut b);
        b.state.cursor.z = z;
        b.m.hidden = true;
        b.frame(vec![]);
        backspace(&mut b);
        b.m.hidden = false;
        b.frame(vec![]);
        assert_eq!(ys(&b), [10, 20, 30]);
        backspace(&mut b);
        assert_eq!(ys(&b), [10, 30]);
        // Esc deselects.
        b.click(20.0, 30.0);
        assert!(b.m.cancel_pending() && b.m.selected().is_none() && !b.m.cancel_pending());
        // In a text being typed it takes a letter, not the annotation.
        b.m.choose(Some(MeasureTool::Text));
        b.click(50.0, 20.0);
        b.frame(vec![egui::Event::Text("PICA".into())]);
        backspace(&mut b);
        b.click(50.0, 40.0);
        assert_eq!(b.m.items[2].note, "PIC");
        // Clicked on its words, or tapped (press and release in one frame).
        b.m.choose(None);
        b.click(5.0, 5.0);
        assert_eq!(b.m.selected(), None);
        let words = b.m.texts.iter().find(|t| t.1 == 2).unwrap().2.center();
        b.frame(vec![egui::Event::PointerMoved(words)]);
        b.frame(vec![Bench::press(words, egui::PointerButton::Primary, true), Bench::press(words, egui::PointerButton::Primary, false)]);
        assert_eq!(b.m.selected(), Some(2));
        // Out of sight, it does not use up Esc.
        b.state.cursor.z += 9.0;
        b.frame(vec![]);
        assert!(!b.m.cancel_pending());
        b.state.cursor.z = z;
        b.frame(vec![]);
        // Cobb's angle just drawn goes with the line waiting for the next.
        b.m.choose(Some(MeasureTool::Cobb));
        b.drag(&[(5.0, 45.0), (25.0, 48.0)]);
        b.drag(&[(5.0, 50.0), (25.0, 58.0)]);
        let n = b.m.items.len();
        backspace(&mut b);
        assert_eq!((b.m.items.len(), b.m.pending.len()), (n - 1, 0));
        // Its waiting line does not keep a click from selecting.
        b.drag(&[(5.0, 45.0), (25.0, 48.0)]);
        b.drag(&[(5.0, 50.0), (25.0, 58.0)]);
        b.click(20.0, 10.0);
        assert_eq!((b.m.selected(), b.m.items.len()), (Some(0), n));
    }

    #[test]
    fn slips_and_second_strokes_do_what_was_meant() {
        let mut b = Bench::new();
        b.frame(vec![]);
        // A point stays one point when the pointer slips.
        b.m.choose(Some(MeasureTool::Point));
        b.drag(&[(10.0, 10.0), (11.5, 10.0)]);
        assert_eq!(b.m.items.len(), 1);
        // The second line may start where the first one ended.
        b.m.choose(Some(MeasureTool::Ratio));
        b.drag(&[(20.0, 20.0), (40.0, 20.0)]);
        b.drag(&[(40.0, 20.0), (40.0, 30.0)]);
        assert_eq!(b.m.items.len(), 2);
        assert!((b.m.items[1].value / b.m.items[1].second.unwrap() - 2.0).abs() < 0.05, "{:?}", b.m.items[1]);
        // A text not ended by Enter is kept when the next is placed, by a click or a drag.
        b.m.choose(Some(MeasureTool::Text));
        b.click(10.0, 50.0);
        b.frame(vec![egui::Event::Text("PICA".into())]);
        b.click(50.0, 50.0);
        b.frame(vec![egui::Event::Text("SCA".into())]);
        b.drag(&[(10.0, 40.0), (20.0, 40.0)]);
        b.click(50.0, 10.0);
        let notes: Vec<String> = b.m.items[2..].iter().map(|m| m.note.clone()).collect();
        assert_eq!(notes, ["PICA", "SCA", ""], "and one left empty goes");
        b.m.cancel_pending();
        // ⌥ + drag turns the planes, and measures nothing.
        let n = b.m.items.len();
        b.m.choose(Some(MeasureTool::Ruler));
        let alt = egui::Modifiers::ALT;
        let (p, q) = (b.at(45.0, 30.0), b.at(45.0, 45.0));
        let press = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: alt };
        for events in [vec![egui::Event::PointerMoved(p)], vec![press(p, true)], vec![egui::Event::PointerMoved(q)], vec![press(q, false)], vec![]] {
            b.frame_with(events, alt);
        }
        assert_eq!(b.m.items.len(), n);
        assert!(b.state.frames.is_some());
    }

    #[test]
    fn sizes_on_awkward_grids() {
        // A grid sheared by a gantry tilt of 20°: a circle's area stays the circle's.
        let (sin, cos) = 20f64.to_radians().sin_cos();
        let m = glam::DMat4::from_cols((DVec3::X * 0.5).extend(0.0), (DVec3::Y * 0.5).extend(0.0), (DVec3::new(0.0, sin, cos) * 0.5).extend(0.0), glam::DVec4::W);
        let v = LoadedVolume::from_values("t", [60, 60, 60], vec![1.0; 216_000], Geometry::from_affine([60, 60, 60, 1], m));
        let c = DVec3::splat(30.0);
        let r = measure(&v, MeasureTool::Region, Plane::Sagittal, 30, vec![c, c + DVec3::Y * 20.0]);
        assert!((r.stats.as_ref().unwrap().area_mm2 / (std::f64::consts::PI * 100.0) - 1.0).abs() < 0.02, "{:?}", r.stats);
        // A ball thinner than the slices has its own volume.
        let v = vol();
        let c = DVec3::new(10.0, 10.0, 2.0);
        let ball = measure(&v, MeasureTool::Sphere, Plane::Axial, 2, vec![c, c + DVec3::X * 2.0]);
        assert!((ball.stats.unwrap().volume_mm3.unwrap() - 4.0 / 3.0 * std::f64::consts::PI).abs() < 1e-6);
        // Too flat to hold a voxel, inside the image: not said to be outside it.
        let flat = measure(&v, MeasureTool::Ellipse, Plane::Axial, 2, vec![c + DVec3::Y * 0.5, c + DVec3::new(4.0, 0.5, 0.0)]);
        assert_eq!(flat.text(), "no voxels inside");
        // Drawn by hand in 3D on a plane turned in itself, between the thick slices.
        let frame = crate::oblique::rotated(crate::slice_view::grid_frames(&v)[0], DVec3::Z, 0.3);
        for z in [2.0, 2.25, 2.5] {
            let ring = [(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)].map(|(x, y)| DVec3::new(x, y, z)).to_vec();
            let m = measure_oblique(&v, MeasureTool::Freehand3d, Plane::Axial, frame, ring);
            let mm3 = m.stats.unwrap().volume_mm3.unwrap();
            assert!((mm3 / 12.5 - 1.0).abs() < 0.1, "{mm3} at {z}");
        }
    }

    #[test]
    fn a_narrow_toolbar_keeps_the_tools_in_a_row() {
        let ctx = egui::Context::default();
        for width in [150.0, 220.0, 400.0, 900.0] {
            let mut height = 0.0;
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 600.0))), ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                let r = ui.horizontal_wrapped(|ui| {
                    ui.label("The image's name");
                    Measurements::default().tool_buttons(ui);
                });
                height = r.response.rect.height();
            });
            assert!(height < 90.0, "{height} at {width}");
        }
    }

    #[test]
    fn where_each_is_drawn() {
        let mut b = Bench::new();
        b.frame(vec![]);
        let map = b.map.unwrap();
        let z = map.slice as f64;
        let on = |m: &Measurement| m.shape(&b.vol, &map).map(|d| d.1);
        let ruler = |dz: f64| measure(&b.vol, MeasureTool::Ruler, Plane::Axial, (z + dz) as usize, vec![DVec3::new(10.0, 10.0, z + dz), DVec3::new(20.0, 10.0, z + dz)]);
        assert_eq!(on(&ruler(0.0)), Some(0.0));
        assert!(on(&ruler(2.0)).is_some_and(|d| d > 0.5), "faint nearby");
        assert_eq!(on(&ruler(9.0)), None);
        let mut m = ruler(9.0);
        m.everywhere = true;
        assert_eq!(on(&m), Some(0.0), "shown on all slices");
        m.plane = Plane::Coronal;
        assert_eq!(on(&m), None, "of its own plane");
        // A ball of 5 mm: its section 3 mm off its centre has a radius of 4 mm.
        let c = DVec3::new(30.0, 30.0, z + 6.0);
        for plane in [Plane::Axial, Plane::Sagittal] {
            let ball = measure(&b.vol, MeasureTool::Sphere, plane, 30, vec![c, c + DVec3::Y * 10.0]);
            let (d, _) = ball.shape(&b.vol, &map).unwrap();
            let r = d.lines[0].iter().map(|p| p.distance(map.project(c).0)).fold(0.0, f32::max);
            assert!((r / map.points_per_mm(b.vol.geometry.spacing) - 4.0).abs() < 0.05, "{r}");
        }
        let far = measure(&b.vol, MeasureTool::Sphere, Plane::Axial, 30, vec![c + DVec3::Z * 5.0, c + DVec3::new(0.0, 10.0, 5.0)]);
        assert!(far.shape(&b.vol, &map).is_none());
    }
}

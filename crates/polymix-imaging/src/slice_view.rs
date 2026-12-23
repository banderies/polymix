//! One plane of a volume, for the three-plane views: the slice through the cursor in the
//! radiological convention, with the shared mouse controls ([`Nav`]), the other two planes
//! as crosshair lines in their colours, the patient directions at the edges, and labels drawn
//! over the image; in a colour map, as a thick slab, and with a second image over it
//! ([`crate::layers`]).
//!
//! Voxel coordinates are continuous, in the convention of the volume's affine: voxel
//! (i, j, k) is centred on (i, j, k) and covers ±0.5 around it, so rounding gives the voxel
//! and `geometry.world(cursor)` gives its position in the patient.

use crate::histogram;
use crate::layers::{ColourMap, Compare, Fusion, FusionLook, Placed, Slab, SlabMode};
use crate::mpr::{self, Grab};
use crate::nav::{drag_window, Nav, NavEvents};
use crate::oblique::{direction_letter, Frame, ObliqueGrid};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use glam::DVec3;
use mm_volume::load::LoadedVolume;
use mm_volume::slice::{plane_axes, Plane, PlaneAxes};
use rayon::prelude::*;
use std::ops::{Range, RangeInclusive};

/// The three planes in the order the image tabs show them.
pub const PLANES: [Plane; 3] = [Plane::Axial, Plane::Sagittal, Plane::Coronal];

/// What the three views (and the 3D view) share: the voxel they go through, the window and
/// how values are shown.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewState {
    /// Voxel coordinates (i, j, k).
    pub cursor: DVec3,
    /// Window (centre, width).
    pub window: (f64, f64),
    pub colour_map: ColourMap,
    /// Thick slabs in the slice views.
    pub slab: Slab,
    /// A second image on the same grid, over this one or compared with it.
    pub fusion: Option<Fusion>,
    /// Oblique planes (axial, sagittal, coronal views' frames in RAS); `None`: the views
    /// follow the voxel grid.
    pub frames: Option<[Frame; 3]>,
    /// The views are an MPR set: moved and turned by the lines in them ([`crate::mpr`]).
    pub mpr: bool,
    /// The frames are another image's slices, which this one is shown on beside it: turned by
    /// that, not by hand, so these are 2D views all the same.
    pub resliced: bool,
}

impl ViewState {
    /// The middle voxel of the volume, with the automatic window.
    pub fn new(vol: &LoadedVolume) -> Self {
        let mid = |a: usize| (vol.dims[a].saturating_sub(1) / 2) as f64;
        Self { cursor: DVec3::new(mid(0), mid(1), mid(2)), window: vol.auto_window, colour_map: ColourMap::Grey, slab: Slab::default(), fusion: None, frames: None, mpr: false, resliced: false }
    }

    /// The point the views' crosshair is drawn at: on the voxel grid, the middle of the voxel
    /// shown.
    pub fn shown(&self) -> DVec3 {
        if self.frames.is_some() { self.cursor } else { self.cursor.round() }
    }

    /// Back to the stock 2D views: planes along the voxel grid, thin slices, no MPR lines.
    /// (Each view goes back to the zoom and pan it had before MPR.)
    pub fn to_2d(&mut self) {
        self.mpr = false;
        self.frames = None;
        self.resliced = false;
        self.slab.mode = SlabMode::Off;
    }
}

/// Labels drawn over the image.
pub struct LabelOverlay<'a> {
    /// One per voxel, in the volume's voxel order; 0 = no label.
    pub labels: &'a [u8],
    /// Colour of each label (index = label); label 0 is never drawn.
    pub colours: &'a [Color32],
    pub opacity: f32,
    /// Changes whenever the labels do: the view re-reads them only then.
    pub version: u64,
}

/// Where the labels changed between two versions of a [`LabelOverlay`]: from version `since`
/// to version `until`, only voxels in `lo..=hi` (voxel indices, inclusive) differ, in the same
/// labels array, and nothing else drawn (the colours) changed. Given to
/// [`SliceView::set_label_dirty`], it lets a view re-read and recolour just the part of its
/// image those voxels cover. Both versions are the overlay's own, as the view saw them; a box
/// that does not lead from the view's version to the overlay's version now is not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelsDirty {
    pub since: u64,
    pub until: u64,
    pub lo: [usize; 3],
    pub hi: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceOptions {
    /// Left drag scrolls slices and a click moves the crosshair; off while a tool (e.g. a
    /// brush) uses the left button.
    pub left_drag_scrolls: bool,
    /// Lines where the other two planes cut this one.
    pub crosshair: bool,
    /// Interpolate between voxels (off: every voxel is a sharp square).
    pub smooth: bool,
    /// A brush of this radius (mm) follows the pointer, and Shift + wheel sizes it
    /// ([`SliceResponse::brush_wheel`]) instead of scrolling slices.
    pub brush_mm: Option<f32>,
    /// ⌘ / Ctrl + right drag is a tool's ([`SliceResponse::tool_drag`]) instead of a pan.
    pub tool_secondary_drag: bool,
    /// What is written and drawn over the image: the plane's name, the patient's directions,
    /// the position and the window, and the crosshair or MPR lines. Off: the image alone.
    pub info: bool,
    /// The pointer is on something drawn over the view that can be dragged (a measurement, a
    /// seed): it goes before the MPR handles there.
    pub held: bool,
    /// The image is shown beside another, whose views move with this one's: what it is called
    /// ("Scan 2"). Its crosshair may then lie outside it, where the other image goes on; a plane
    /// that misses it is black and says how far off it is.
    pub beside: Option<&'static str>,
    /// The image beside it shows its own slices, and this one the same planes: it scrolls by
    /// that one's slices.
    pub slices_of: Option<OtherGrid>,
    /// Put this voxel in the middle of the view (plus its pan): the planes went on along a
    /// vessel, and the vessel is to stay there.
    pub centre: Option<DVec3>,
    /// The planes turn with a vessel as the crosshair moves: where one was moved to in this
    /// view, it stays under the pointer.
    pub turning: bool,
    /// The wheel and a left drag move along something that is not a straight stack of slices:
    /// they are told ([`SliceResponse::along`]), and the view stays where it is.
    pub along: bool,
    /// This view is across a vessel: how far along it, and how long it is, mm.
    pub note: Option<[f64; 2]>,
    /// What is there for the mouse: the handles on the MPR lines, what is under the pointer, the
    /// brush and the histogram. Off while a picture of the view is taken ([`crate::snapshot`]).
    pub chrome: bool,
}

/// How a view is looked at, whatever the image in it: screen points per millimetre, and where
/// the crosshair is from the view's middle (points).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    pub ppm: f32,
    pub cross: Vec2,
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self { left_drag_scrolls: true, crosshair: true, smooth: true, brush_mm: None, tool_secondary_drag: false, info: true, held: false, beside: None, slices_of: None, centre: None, turning: false, along: false, note: None, chrome: true }
    }
}

pub struct SliceResponse {
    pub response: egui::Response,
    /// The voxel under the pointer (over the image only).
    pub hover_voxel: Option<DVec3>,
    /// The voxel left-clicked (the cursor has moved there, unless a tool has the left
    /// button).
    pub clicked_voxel: Option<DVec3>,
    /// The voxel under a left drag, when the left button is a tool's (`left_drag_scrolls`
    /// off).
    pub left_drag_voxel: Option<DVec3>,
    /// Shift + wheel over the view while a brush is shown, in notches (positive = up).
    pub brush_wheel: f32,
    /// The wheel and left drag over a view with `along`, in slices (positive = on; fractions of
    /// one too).
    pub along: f32,
    /// The left drag that moved along turned into another gesture: it goes back to where it was
    /// pressed. (Not counted in `along`: the way may have ended before the drag did.)
    pub along_undone: bool,
    /// A tool's ⌘ / Ctrl + right drag (`tool_secondary_drag` on), with the voxel it was
    /// pressed on (over the image only).
    pub tool_drag: Option<(crate::ToolDrag, Option<DVec3>)>,
    /// Double-clicked (the layout around the view decides what that does).
    pub double_clicked: bool,
    /// Where voxels of the slice shown were drawn this frame (to draw over the view).
    pub map: ViewMap,
}

/// Where a slice view drew its slice: screen positions of voxel coordinates on it, and back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewMap {
    pub plane: Plane,
    /// The voxel axes across, down and through the slice, and whether across / down run
    /// against the screen's.
    pub axes: PlaneAxes,
    /// The slice shown (along `axes.slice`), and the voxel step along that axis towards the
    /// patient's superior, anterior or right (±1: the slice's normal).
    pub slice: usize,
    pub step: i64,
    /// The view, and the image within it.
    pub rect: Rect,
    pub image: Rect,
    size: [usize; 2],
    /// An oblique plane (the view does not follow the voxel grid: `axes` and `slice` do not
    /// apply, and positions across and down the plane are its image's pixels).
    pub oblique: Option<ObliqueGrid>,
    /// How far (mm) the plane asked for (the middle of a slab) lies outside the volume; 0: it
    /// cuts it.
    pub gap: f64,
}

impl ViewMap {
    /// Where voxel coordinates `v` lie across and down the plane shown: voxel coordinates on a
    /// slice of the grid, pixels of the image on an oblique plane.
    pub fn flat(&self, v: DVec3) -> (f64, f64) {
        match &self.oblique {
            Some(g) => {
                let (u, w, _) = g.pixel(g.to_world.transform_point3(v));
                (u, w)
            }
            None => (v[self.axes.across], v[self.axes.down]),
        }
    }

    /// Millimetres per unit of [`Self::flat`]'s positions, across and down.
    pub fn flat_mm(&self, spacing: [f64; 3]) -> (f64, f64) {
        match &self.oblique {
            Some(g) => (g.px, g.px),
            None => (spacing[self.axes.across], spacing[self.axes.down]),
        }
    }

    /// Voxel coordinates of a point across and down the plane shown (see [`Self::flat`]).
    pub fn unflat(&self, (across, down): (f64, f64)) -> DVec3 {
        match &self.oblique {
            Some(g) => g.to_voxel.transform_point3(g.world(across, down)),
            None => {
                let mut v = DVec3::splat(self.slice as f64);
                (v[self.axes.across], v[self.axes.down]) = (across, down);
                v
            }
        }
    }

    /// Whether `o` shows the same plane (wherever it is drawn). A slice of the grid is the same
    /// plane as an oblique one lying in it (its view keeps its plane when the other two are
    /// turned), though their positions ([`Self::flat`]) differ: see [`Self::same_positions`].
    pub fn same_plane(&self, o: &ViewMap) -> bool {
        // In the slice: along it, and no farther off than to the next one's middle.
        let lies_in = |g: &ObliqueGrid, slice: &ViewMap| {
            let off = |a: f64, d: f64, more: f64| {
                let mut v = slice.unflat((a, d));
                v[slice.axes.slice] += more;
                g.pixel(g.to_world.transform_point3(v)).2
            };
            let (at, next) = (off(0.0, 0.0, 0.0), off(0.0, 0.0, 1.0));
            let level = [(100.0, 0.0), (0.0, 100.0)].iter().all(|&(a, d)| (off(a, d, 0.0) - at).abs() < 1e-3);
            level && at.abs() <= (next - at).abs() * 0.5 + 1e-6
        };
        self.plane == o.plane
            && match (&self.oblique, &o.oblique) {
                (Some(a), Some(b)) => a.same_plane(b),
                (None, None) => self.slice == o.slice,
                (Some(g), None) => lies_in(g, o),
                (None, Some(g)) => lies_in(g, self),
            }
    }

    /// Whether positions across and down `o`'s plane mean the same here (given the same plane).
    pub fn same_positions(&self, o: &ViewMap) -> bool {
        self.oblique.is_some() == o.oblique.is_some()
    }

    /// Screen position of a point across and down the plane shown (see [`Self::flat`]).
    pub fn screen(&self, across: f64, down: f64) -> Pos2 {
        if self.oblique.is_some() {
            return Pos2::new(self.image.min.x + (across / self.size[0] as f64) as f32 * self.image.width(), self.image.min.y + (down / self.size[1] as f64) as f32 * self.image.height());
        }
        let u = if self.axes.flip_across { self.size[0] as f64 - (across + 0.5) } else { across + 0.5 };
        let v = if self.axes.flip_down { self.size[1] as f64 - (down + 0.5) } else { down + 0.5 };
        Pos2::new(self.image.min.x + (u / self.size[0] as f64) as f32 * self.image.width(), self.image.min.y + (v / self.size[1] as f64) as f32 * self.image.height())
    }

    /// Voxel coordinates (across, down) on the slice of the grid at a screen position
    /// (anywhere, not only over the image).
    fn voxel(&self, p: Pos2) -> (f64, f64) {
        let u = (p.x - self.image.min.x) as f64 / self.image.width() as f64 * self.size[0] as f64;
        let v = (p.y - self.image.min.y) as f64 / self.image.height() as f64 * self.size[1] as f64;
        let a = if self.axes.flip_across { self.size[0] as f64 - u } else { u };
        let d = if self.axes.flip_down { self.size[1] as f64 - v } else { v };
        (a - 0.5, d - 0.5)
    }

    /// The pixels of the image that the view shows, as columns from / to and rows from / to: out
    /// to the next 64, so that a pan does not change them at every point (`None`: all of them).
    fn pixels_seen(&self) -> Option<[usize; 4]> {
        let range = |lo: f32, hi: f32, from: f32, long: f32, n: usize| {
            let at = |p: f32| ((p - from) / long.max(1e-6)) as f64 * n as f64;
            let (a, b) = ((at(lo) / 64.0 - 0.05).floor() * 64.0, (at(hi) / 64.0 + 0.05).ceil() * 64.0);
            (a.clamp(0.0, n as f64) as usize, b.clamp(0.0, n as f64) as usize)
        };
        let (r, i) = (self.rect, self.image);
        let (x, y) = (range(r.min.x, r.max.x, i.min.x, i.width(), self.size[0]), range(r.min.y, r.max.y, i.min.y, i.height(), self.size[1]));
        ((x.0, x.1, y.0, y.1) != (0, self.size[0], 0, self.size[1])).then_some([x.0, x.1, y.0, y.1])
    }

    /// Screen points per millimetre (across).
    pub fn points_per_mm(&self, spacing: [f64; 3]) -> f32 {
        match &self.oblique {
            Some(g) => self.image.width() / (self.size[0] as f64 * g.px) as f32,
            None => self.image.width() / (self.size[0] as f64 * spacing[self.axes.across]) as f32,
        }
    }

    /// Screen position of voxel coordinates `v`, and how far `v` lies from the plane shown
    /// (in slices: voxels along the grid, or pixels of an oblique plane).
    pub fn project(&self, v: DVec3) -> (Pos2, f64) {
        match &self.oblique {
            Some(g) => {
                let (u, w, d) = g.pixel(g.to_world.transform_point3(v));
                (self.screen(u, w), d)
            }
            None => (self.screen(v[self.axes.across], v[self.axes.down]), v[self.axes.slice] - self.slice as f64),
        }
    }

    /// Voxel coordinates of the point of the plane shown at a screen position.
    pub fn voxel_at(&self, p: Pos2) -> DVec3 {
        let u = (p.x - self.image.min.x) as f64 / self.image.width() as f64 * self.size[0] as f64;
        let v = (p.y - self.image.min.y) as f64 / self.image.height() as f64 * self.size[1] as f64;
        match &self.oblique {
            Some(g) => g.to_voxel.transform_point3(g.world(u, v)),
            None => {
                let (a, d) = self.voxel(p);
                let mut c = [0.0; 3];
                c[self.axes.across] = a;
                c[self.axes.down] = d;
                c[self.axes.slice] = self.slice as f64;
                DVec3::from(c)
            }
        }
    }

    /// Over the image (not the view's margins).
    pub fn on_image(&self, p: Pos2) -> bool {
        let (u, v) = ((p.x - self.image.min.x) / self.image.width(), (p.y - self.image.min.y) / self.image.height());
        (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v)
    }
}

/// View colours as in 3D Slicer: red axial, yellow sagittal, green coronal.
pub fn plane_colour(p: Plane) -> Color32 {
    match p {
        Plane::Axial => Color32::from_rgb(243, 74, 51),
        Plane::Sagittal => Color32::from_rgb(237, 213, 76),
        Plane::Coronal => Color32::from_rgb(110, 176, 75),
    }
}

/// Patient directions at the left, right, top and bottom edges of a plane's view.
fn edge_letters(p: Plane) -> [&'static str; 4] {
    match p {
        Plane::Axial => ["R", "L", "A", "P"],
        Plane::Coronal => ["R", "L", "S", "I"],
        Plane::Sagittal => ["A", "P", "S", "I"],
    }
}

/// The world axis (R, A, S) a plane's slices step along, and its letter.
fn slice_world_axis(p: Plane) -> (usize, &'static str) {
    match p {
        Plane::Sagittal => (0, "R"),
        Plane::Coronal => (1, "A"),
        Plane::Axial => (2, "S"),
    }
}

/// The three planes as the views along the voxel grid show them, as frames (RAS: right and down
/// on the screen, and towards the next slice): what turning them starts from. Along the
/// patient's axes for a grid that is; at right angles to each other for a sheared one (gantry
/// tilt).
pub fn grid_frames(vol: &LoadedVolume) -> [Frame; 3] {
    let [x, y, z] = vol.geometry.directions();
    let x = x.normalize_or(DVec3::X);
    let y = (y - x * y.dot(x)).normalize_or(x.any_orthonormal_vector());
    let z = x.cross(y) * if x.cross(y).dot(z) < 0.0 { -1.0 } else { 1.0 };
    let axis = [x, y, z];
    crate::PLANES.map(|p| {
        let g = Grid::new(vol, p);
        let along = |a: usize, back: bool| if back { -axis[a] } else { axis[a] };
        [along(g.axes.across, g.axes.flip_across), along(g.axes.down, g.axes.flip_down), along(g.axes.slice, g.step < 0)]
    })
}

/// Voxel coordinates `v` brought into the volume.
pub fn within(vol: &LoadedVolume, v: DVec3) -> DVec3 {
    DVec3::from([0, 1, 2].map(|a| v[a].clamp(0.0, vol.dims[a] as f64 - 1.0)))
}

/// How far (voxels) a position may lie outside the volume by rounding alone.
const ROUNDING: f64 = 1e-6;

/// `to`, or where the way there from `from` (in the volume) leaves the volume.
pub(crate) fn towards(vol: &LoadedVolume, from: DVec3, to: DVec3) -> DVec3 {
    let from = within(vol, from);
    let t = (0..3).fold(1.0f64, |t, a| {
        let (by, end) = (to[a] - from[a], vol.dims[a] as f64 - 1.0);
        if to[a] > end + ROUNDING {
            t.min((end - from[a]) / by)
        } else if to[a] < -ROUNDING {
            t.min(-from[a] / by)
        } else {
            t
        }
    });
    within(vol, from + (to - from) * t)
}

/// Whether voxel coordinates `v` lie in the volume (but for rounding).
pub(crate) fn contains(vol: &LoadedVolume, v: DVec3) -> bool {
    v.distance(within(vol, v)) < ROUNDING
}

/// How far (mm) the volume reaches along `normal` (RAS) from the point `at` (RAS): its nearest
/// and farthest voxel centres, or with `more` the box that many voxels wider on every side.
fn reach(vol: &LoadedVolume, at: DVec3, normal: DVec3, more: f64) -> (f64, f64) {
    let corners = corners(vol, more).map(|c| (c - at).dot(normal));
    corners.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| (lo.min(d), hi.max(d)))
}

/// The corners (RAS) of the box through the outermost voxel centres, or one `more` voxels wider
/// on every side.
fn corners(vol: &LoadedVolume, more: f64) -> [DVec3; 8] {
    let end = |a: usize, far: bool| if far { vol.dims[a] as f64 - 1.0 + more } else { -more };
    std::array::from_fn(|c| vol.geometry.world(DVec3::new(end(0, c & 1 > 0), end(1, c & 2 > 0), end(2, c & 4 > 0))))
}

/// `at` (RAS) moved by `by` mm along `normal`, no farther than the volume's outermost voxels lie
/// that way; from beyond them, to the nearest. Never sideways: where the plane cuts the volume
/// somewhere else, the point stays where it is in the plane.
pub(crate) fn slide(vol: &LoadedVolume, at: DVec3, normal: DVec3, by: f64) -> DVec3 {
    let (lo, hi) = reach(vol, at, normal, 0.0);
    let by = if lo > 1e-9 { lo } else if hi < -1e-9 { hi } else { by.clamp(lo.min(0.0), hi.max(0.0)) };
    at + normal * by
}

/// The point of the volume nearest to `to` (in voxels) on the plane through `from` across
/// `normal` (RAS), or on the nearest plane that cuts the volume: `to` itself when it is in the
/// volume.
pub(crate) fn on_plane(vol: &LoadedVolume, from: DVec3, normal: DVec3, to: DVec3) -> DVec3 {
    // Millimetres off the plane for each step along i, j and k.
    let m = vol.geometry.matrix();
    let steps = DVec3::from([DVec3::X, DVec3::Y, DVec3::Z].map(|e| m.transform_vector3(e).dot(normal)));
    let steps = DVec3::from(steps.to_array().map(|s| if s.abs() < 1e-9 * steps.abs().max_element() { 0.0 } else { s }));
    let at = |l: f64| within(vol, to + steps * l);
    // (`from` may lie beside the volume, or its plane outside it.)
    let level = from.dot(steps);
    let ends = (0..3).fold((0.0, 0.0), |(lo, hi), a| {
        let far = steps[a] * (vol.dims[a] as f64 - 1.0);
        (lo + far.min(0.0), hi + far.max(0.0))
    });
    let level = level.clamp(ends.0, ends.1);
    let off = |l: f64| at(l).dot(steps) - level;
    if off(0.0).abs() < ROUNDING {
        return at(0.0);
    }
    // The nearest point is `to` moved some way along `steps`, then brought into the volume; the
    // farther it is moved the farther it lies towards the normal.
    let (mut lo, mut hi) = (-1.0, 1.0);
    for _ in 0..80 {
        if off(lo) <= 0.0 && off(hi) >= 0.0 {
            break;
        }
        (lo, hi) = (lo * 2.0, hi * 2.0);
    }
    for _ in 0..100 {
        let mid = (lo + hi) * 0.5;
        if off(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    at(hi)
}

/// Move the cursor `n` slices on in the view of `plane` (towards the patient's superior, right
/// or anterior): along the grid, or along an oblique plane's normal a pixel at a time.
pub fn step_slices(vol: &LoadedVolume, state: &mut ViewState, plane: Plane, n: i64) {
    let index = crate::PLANES.iter().position(|p| *p == plane).unwrap_or(0);
    match state.frames {
        Some(f) => {
            let g = ObliqueGrid::new(vol, f[index], state.cursor);
            let w = g.to_world.transform_point3(state.cursor) + f[index][2] * (g.px * n as f64);
            state.cursor = within(vol, g.to_voxel.transform_point3(w));
        }
        None => {
            let grid = Grid::new(vol, plane);
            let (a, dim) = (grid.axes.slice, vol.dims[grid.axes.slice]);
            state.cursor[a] = (nearest(state.cursor[a], dim) as i64 + n * grid.step).clamp(0, dim as i64 - 1) as f64;
        }
    }
}

/// The grid of the image one is shown beside: which of its voxels lie where this one's do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OtherGrid {
    /// This image's voxels → that one's.
    to: glam::DMat4,
    /// For the views of [`crate::PLANES`]: the axis its slices are along, and which way a step
    /// goes on it.
    slices: [(usize, i64); 3],
}

impl OtherGrid {
    /// `other`'s, for `vol`: `to_other` takes `vol`'s world to that one's.
    pub fn new(vol: &LoadedVolume, other: &LoadedVolume, to_other: glam::DMat4) -> Self {
        let slices = crate::PLANES.map(|plane| {
            let g = Grid::new(other, plane);
            (g.axes.slice, g.step)
        });
        Self { to: other.geometry.matrix().inverse() * to_other * vol.geometry.matrix(), slices }
    }
}

/// [`step_slices`] for an image shown beside another ([`SliceOptions::beside`]): the crosshair
/// may lie outside this one, and moves across the planes only. With `other`, by the slices of
/// that grid, as far as this image goes (and not only that one).
pub fn step_beside(vol: &LoadedVolume, state: &mut ViewState, plane: Plane, n: i64, other: Option<&OtherGrid>) {
    let index = crate::PLANES.iter().position(|p| *p == plane).unwrap_or(0);
    let Some(f) = state.frames else { return step_slices(vol, state, plane, n) };
    let Some(o) = other else {
        let g = ObliqueGrid::new(vol, f[index], state.cursor);
        let w = slide(vol, g.to_world.transform_point3(state.cursor), f[index][2], g.px * n as f64);
        state.cursor = g.to_voxel.transform_point3(w);
        return;
    };
    let (a, step) = o.slices[index];
    let to_own = o.to.inverse();
    let ends = corners(vol, 0.0).map(|c| (o.to * vol.geometry.matrix().inverse()).transform_point3(c)[a]);
    let (lo, hi) = ends.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let mut at = o.to.transform_point3(state.cursor);
    let k = at[a].round().max((lo - 1e-6).ceil()).min((hi + 1e-6).floor()) + (n * step) as f64;
    at[a] = k.max((lo - 1e-6).ceil()).min((hi + 1e-6).floor());
    state.cursor = to_own.transform_point3(at);
}

/// Voxel index nearest coordinate `x` on an axis of `n` voxels.
fn nearest(x: f64, n: usize) -> usize {
    x.round().clamp(0.0, n.saturating_sub(1) as f64) as usize
}

/// Work (in about nanoseconds on one thread) worth splitting across threads: a job's tasks
/// wait for threads to take them, which on a busy machine takes longer than doing it all here
/// (an oblique view's colours with a second image, 3 ms here, took three times as long split)
/// until the job outlasts the time the system lets a thread run at a stretch. So only jobs of
/// several milliseconds or more are split (sagittal slabs of 30 mm or more), in tasks of half
/// a millisecond or more; every slice's colours are worked out on the calling thread.
const PARALLEL_WORK: usize = 8_000_000;
const TASK_WORK: usize = 500_000;

/// The cost of a pixel's colour (in the units of [`PARALLEL_WORK`]): its value through the
/// colour map, and a second image's.
pub(crate) fn colour_cost(fusion: bool) -> usize {
    if fusion {
        5
    } else {
        1
    }
}

/// `f` on each row of `out` (`w` pixels wide, each costing `cost`) with its number: in
/// parallel tasks for big jobs.
pub(crate) fn for_rows<T: Send>(out: &mut [T], w: usize, cost: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let w = w.max(1);
    if out.len() * cost >= PARALLEL_WORK {
        out.par_chunks_mut(w).with_min_len(TASK_WORK.div_ceil(w * cost)).enumerate().for_each(|(y, r)| f(y, r));
    } else {
        out.chunks_mut(w).enumerate().for_each(|(y, r)| f(y, r));
    }
}

/// As [`for_rows`], over the same rows of two images.
fn for_rows2<A: Send, B: Send>(a: &mut [A], b: &mut [B], w: usize, cost: usize, f: impl Fn(usize, &mut [A], &mut [B]) + Sync) {
    let w = w.max(1);
    if a.len() * cost >= PARALLEL_WORK {
        a.par_chunks_mut(w).zip(b.par_chunks_mut(w)).with_min_len(TASK_WORK.div_ceil(w * cost)).enumerate().for_each(|(y, (a, b))| f(y, a, b));
    } else {
        a.chunks_mut(w).zip(b.chunks_mut(w)).enumerate().for_each(|(y, (a, b))| f(y, a, b));
    }
}

/// A window (centre, width) as grey levels.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    lo: f64,
    scale: f64,
    invert: bool,
}

impl Level {
    pub(crate) fn new((c, w): (f64, f64), invert: bool) -> Self {
        Self { lo: c - w * 0.5, scale: 255.0 / w.max(f64::MIN_POSITIVE), invert }
    }

    fn grey(&self, x: f32) -> u8 {
        let g = ((x as f64 - self.lo) * self.scale).round().clamp(0.0, 255.0) as u8;
        if self.invert {
            255 - g
        } else {
            g
        }
    }
}

/// How the slice's values become colours: the window and colour map, and the second image's
/// as compared with the first.
pub(crate) struct Palette<'a> {
    pub level: Level,
    pub lut: [Color32; 256],
    pub second: Option<Second<'a>>,
}

pub(crate) struct Second<'a> {
    pub values: &'a [f32],
    pub level: Level,
    pub lut: [Color32; 256],
    pub compare: Compare,
    pub opacity: f32,
    /// Wipe: pixels left of this column show the first image.
    pub divider: usize,
    pub showing: bool,
}

impl Palette<'_> {
    /// The colours of columns `x` of row `y` (its pixels' `values`) into `out`.
    pub(crate) fn row(&self, y: usize, x: Range<usize>, values: &[f32], out: &mut [Color32]) {
        let (first, w) = (x.start, values.len());
        let (values, out) = (&values[x.clone()], &mut out[x]);
        match &self.second {
            // The colour map alone: a loop the compiler can tighten.
            None => out.iter_mut().zip(values).for_each(|(c, &v)| *c = self.first(v)),
            Some(_) => out.iter_mut().zip(values).enumerate().for_each(|(x, (c, &v))| *c = self.colour(y * w + first + x, first + x, v)),
        }
    }

    /// The image's own colour for `v`; black where it has nothing (a turned plane's pixels
    /// outside the volume), whatever the window and colour map.
    fn first(&self, v: f32) -> Color32 {
        if v.is_nan() {
            Color32::BLACK
        } else {
            self.lut[self.level.grey(v) as usize]
        }
    }

    /// The colour of pixel `p` (in column `x`) of value `v`.
    fn colour(&self, p: usize, x: usize, v: f32) -> Color32 {
        let a = self.first(v);
        let Some(f) = &self.second else { return a };
        // Where the second image has nothing (outside a placed image) it is black, so that
        // fading to it fades the first image out everywhere.
        let second = f.values[p];
        let b = if second.is_nan() { Color32::BLACK } else { f.lut[f.level.grey(second) as usize] };
        match f.compare {
            Compare::Blend => a.lerp_to_gamma(b, f.opacity),
            Compare::Wipe => {
                if x < f.divider {
                    a
                } else {
                    b
                }
            }
            Compare::Toggle => {
                if f.showing {
                    b
                } else {
                    a
                }
            }
        }
    }
}

/// Segments as Slicer draws them over the image: a see-through fill and a solid outline.
pub(crate) struct Outline<'a> {
    /// The slice's labels, row by row.
    pub labels: &'a [u8],
    pub colours: &'a [Color32],
    pub fill: f32,
    pub size: [usize; 2],
}

impl Outline<'_> {
    /// Row `y` with the labels over its colours `base`, into `out` (most pixels have no label
    /// and keep their colour).
    pub(crate) fn row(&self, y: usize, base: &[Color32], out: &mut [Color32]) {
        out.copy_from_slice(base);
        let w = self.size[0];
        for (x, &l) in self.labels[y * w..][..w].iter().enumerate() {
            if l != 0 {
                out[x] = self.colour(base[x], x, y);
            }
        }
    }

    /// The colour of pixel (`x`, `y`), `g` without the labels. A pixel's colour depends on its
    /// own label and its four neighbours' alone.
    fn colour(&self, g: Color32, x: usize, y: usize) -> Color32 {
        let ([w, h], labels) = (self.size, self.labels);
        let p = y * w + x;
        let l = labels[p];
        let Some(col) = self.colours.get(l as usize).filter(|c| l != 0 && c.a() > 0) else { return g };
        let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h || labels[p - 1] != l || labels[p + 1] != l || labels[p - w] != l || labels[p + w] != l;
        let alpha = if edge { 1.0 } else { self.fill };
        let mix = |g: u8, c: u8| (g as f32 + (c as f32 - g as f32) * alpha).round() as u8;
        Color32::from_rgb(mix(g.r(), col.r()), mix(g.g(), col.g()), mix(g.b(), col.b()))
    }
}

/// Part of a slice's image: columns `x` and rows `y`.
#[derive(Clone, Debug, PartialEq)]
struct Span {
    x: Range<usize>,
    y: Range<usize>,
}

impl Span {
    /// One more pixel on every side, within an image of `size`.
    fn grown(&self, size: [usize; 2]) -> Span {
        Span { x: self.x.start.saturating_sub(1)..(self.x.end + 1).min(size[0]), y: self.y.start.saturating_sub(1)..(self.y.end + 1).min(size[1]) }
    }
}

/// What reading the labels changed: nothing, all of them, or (from a dirty box) the pixels of
/// a span or none.
#[derive(Clone, Debug, PartialEq)]
enum LabelsRead {
    Kept,
    All,
    Part(Option<Span>),
}

/// How a plane cuts a volume.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Grid {
    axes: PlaneAxes,
    /// Pixels across and down.
    size: [usize; 2],
    /// Millimetres per pixel across and down.
    mm: [f64; 2],
    /// Voxel step along the slice axis to the next slice (towards patient S, A or R): ±1.
    step: i64,
}

impl Grid {
    fn new(vol: &LoadedVolume, plane: Plane) -> Self {
        let g = &vol.geometry;
        let axes = plane_axes(g, plane);
        let step = if g.directions()[axes.slice][slice_world_axis(plane).0] >= 0.0 { 1 } else { -1 };
        Self { axes, size: [vol.dims[axes.across], vol.dims[axes.down]], mm: [g.spacing[axes.across], g.spacing[axes.down]], step }
    }

    /// Size of the plane in millimetres.
    fn content(&self) -> Vec2 {
        Vec2::new((self.size[0] as f64 * self.mm[0]) as f32, (self.size[1] as f64 * self.mm[1]) as f32)
    }

    /// Voxel coordinates across and down at image position (`u`, `v`) in pixels from the
    /// top left.
    #[cfg(test)]
    fn voxel_at(&self, u: f64, v: f64) -> (f64, f64) {
        let a = if self.axes.flip_across { self.size[0] as f64 - u } else { u };
        let d = if self.axes.flip_down { self.size[1] as f64 - v } else { v };
        (a - 0.5, d - 0.5)
    }

    /// Image position (pixels from the left) of voxel coordinate `a` across.
    fn u_of(&self, a: f64) -> f64 {
        if self.axes.flip_across { self.size[0] as f64 - (a + 0.5) } else { a + 0.5 }
    }

    /// Image position (pixels from the top) of voxel coordinate `d` down.
    fn v_of(&self, d: f64) -> f64 {
        if self.axes.flip_down { self.size[1] as f64 - (d + 0.5) } else { d + 0.5 }
    }

    /// Slice `s` of volume-ordered values, or the slab of `half` slices on each side of it
    /// combined as `mode`, row by row from the top left.
    fn extract_slab(&self, values: &[f32], dims: [usize; 3], s: usize, half: usize, mode: SlabMode) -> Vec<f32> {
        if half == 0 || mode == SlabMode::Off {
            return self.extract(values, dims, s);
        }
        let n = dims[self.axes.slice];
        let (from, to) = (s.saturating_sub(half), (s + half).min(n - 1));
        match mode {
            SlabMode::Max => self.fold_slab(values, dims, s, from..=to, f32::max, None),
            SlabMode::Min => self.fold_slab(values, dims, s, from..=to, f32::min, None),
            _ => self.fold_slab(values, dims, s, from..=to, |a, b| a + b, Some((to - from + 1) as f32)),
        }
    }

    /// Each pixel of slice `s` combined with the slices `ks` (but `s`) in ascending order by
    /// `op`, then divided by `count` if given: one pass over the slab, each pixel folded in
    /// the order slice-by-slice combining used, so the values are the same to the bit.
    fn fold_slab(&self, values: &[f32], dims: [usize; 3], s: usize, ks: RangeInclusive<usize>, op: impl Fn(f32, f32) -> f32 + Sync, count: Option<f32>) -> Vec<f32> {
        let stride = [1, dims[0], dims[0] * dims[1]];
        let (sa, sd, ss) = (stride[self.axes.across], stride[self.axes.down], stride[self.axes.slice]);
        let ([w, h], (from, to)) = (self.size, (*ks.start(), *ks.end()));
        let mut out = vec![0.0; w * h];
        // A row is combined from the start of the volume's axis across, then turned round if
        // the screen runs the other way.
        let row = |y: usize, out: &mut [f32]| {
            let first = if self.axes.flip_down { h - 1 - y } else { y } * sd;
            if ss < sa {
                // A pixel's slab lies closer together than the pixels (sagittal slices of an
                // axial series): each pixel's slices in turn.
                for (a, o) in out.iter_mut().enumerate() {
                    let slab = &values[first + a * sa + from * ss..=first + a * sa + to * ss];
                    let at = |k: usize| slab[(k - from) * ss];
                    let mut acc = at(s);
                    for k in (from..s).chain(s + 1..=to) {
                        acc = op(acc, at(k));
                    }
                    *o = acc;
                }
            } else {
                // Whole rows of each slice in turn, read along the row.
                let line = |k: usize| &values[first + k * ss..=first + k * ss + (w - 1) * sa];
                match sa {
                    1 => out.copy_from_slice(line(s)),
                    _ => out.iter_mut().zip(line(s).iter().step_by(sa)).for_each(|(o, &v)| *o = v),
                }
                for k in (from..s).chain(s + 1..=to) {
                    match sa {
                        1 => out.iter_mut().zip(line(k)).for_each(|(o, &v)| *o = op(*o, v)),
                        _ => out.iter_mut().zip(line(k).iter().step_by(sa)).for_each(|(o, &v)| *o = op(*o, v)),
                    }
                }
            }
            if let Some(c) = count {
                out.iter_mut().for_each(|o| *o /= c);
            }
            if self.axes.flip_across {
                out.reverse();
            }
        };
        // A sample read along a row costs an eighth of one read across the volume.
        let n = to - from + 1;
        for_rows(&mut out, w, if ss < sa { n } else { n.div_ceil(8) }, row);
        out
    }

    /// Values of slice `s` of a volume-ordered array, row by row from the top left.
    fn extract<T: Copy>(&self, values: &[T], dims: [usize; 3], s: usize) -> Vec<T> {
        let stride = [1, dims[0], dims[0] * dims[1]];
        let (sa, sd) = (stride[self.axes.across], stride[self.axes.down]);
        let base = s * stride[self.axes.slice];
        let [w, h] = self.size;
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            let d = if self.axes.flip_down { h - 1 - y } else { y };
            let row = base + d * sd;
            for x in 0..w {
                let a = if self.axes.flip_across { w - 1 - x } else { x };
                out.push(values[row + a * sa]);
            }
        }
        out
    }

    /// A placed second image's values at the pixels of slice `s` (a slab of `half` slices on
    /// each side combined as `mode`), row by row from the top left as `extract_slab` gives the
    /// first image's: trilinear (`smooth`) or nearest, NaN where the second image has nothing.
    fn sample_placed(&self, dims: [usize; 3], s: usize, half: usize, mode: SlabMode, p: &Placed, smooth: bool) -> Vec<f32> {
        let [w, h] = self.size;
        let n = dims[self.axes.slice];
        let (from, to) = if half == 0 || mode == SlabMode::Off { (s, s) } else { (s.saturating_sub(half), (s + half).min(n - 1)) };
        let m = p.to_voxel;
        let along = |a: usize| {
            let mut v = DVec3::ZERO;
            v[a] = 1.0;
            m.transform_vector3(v)
        };
        let (ea, ed, es, origin) = (along(self.axes.across), along(self.axes.down), along(self.axes.slice), m.transform_point3(DVec3::ZERO));
        let mut out = vec![0.0f32; w * h];
        for_rows(&mut out, w, 8 * (to - from + 1), |y, row| {
            let d = if self.axes.flip_down { h - 1 - y } else { y } as f64;
            for (x, o) in row.iter_mut().enumerate() {
                let a = if self.axes.flip_across { w - 1 - x } else { x } as f64;
                let at = origin + ea * a + ed * d;
                *o = crate::oblique::combine((from..=to).map(|k| crate::oblique::placed_value(&p.volume, at + es * k as f64, smooth)), mode);
            }
        });
        out
    }

    /// Re-read pixels `x` × `y` of slice `s` into `out` (the whole slice, as `extract` makes
    /// it), leaving the other pixels as they are.
    fn extract_in<T: Copy>(&self, values: &[T], dims: [usize; 3], s: usize, out: &mut [T], x: Range<usize>, y: Range<usize>) {
        let stride = [1, dims[0], dims[0] * dims[1]];
        let (sa, sd) = (stride[self.axes.across], stride[self.axes.down]);
        let base = s * stride[self.axes.slice];
        let [w, h] = self.size;
        for y in y {
            let d = if self.axes.flip_down { h - 1 - y } else { y };
            let row = base + d * sd;
            for x in x.clone() {
                let a = if self.axes.flip_across { w - 1 - x } else { x };
                out[y * w + x] = values[row + a * sa];
            }
        }
    }

    /// A full voxel position from coordinates across and down on slice `s`.
    #[cfg(test)]
    fn voxel(&self, a: f64, d: f64, s: f64) -> DVec3 {
        let mut c = [0.0; 3];
        c[self.axes.across] = a;
        c[self.axes.down] = d;
        c[self.axes.slice] = s;
        DVec3::from(c)
    }
}

/// Take the wheel events of this frame from the input (so the slice controls do not see
/// them) and return them in notches. macOS turns Shift + wheel into a horizontal scroll, so
/// either direction counts.
pub fn take_wheel(ctx: &egui::Context) -> f32 {
    ctx.input_mut(|i| {
        let mut notches = 0.0;
        for e in &i.raw.events {
            if let egui::Event::MouseWheel { unit, delta, .. } = e {
                let d = if delta.y != 0.0 { delta.y } else { delta.x };
                notches += match unit {
                    egui::MouseWheelUnit::Point => d / 24.0,
                    _ => d,
                };
            }
        }
        let wheel = |e: &egui::Event| matches!(e, egui::Event::MouseWheel { .. });
        i.raw.events.retain(|e| !wheel(e));
        i.events.retain(|e| !wheel(e));
        i.smooth_scroll_delta = Vec2::ZERO;
        notches
    })
}

/// Identifies a volume so a new one is noticed: by its number (a later one may lie at the same
/// address) and its voxel array.
pub(crate) type VolumeId = (u64, usize, usize, [usize; 3]);

pub(crate) fn volume_id(vol: &LoadedVolume) -> VolumeId {
    (vol.id.number(), vol.values.as_ptr() as usize, vol.values.len(), vol.dims)
}

/// The same for the second image `f`: its own volume, or its values on the grid of `vol`.
pub(crate) fn second_id(f: &Fusion, vol: &LoadedVolume) -> VolumeId {
    f.placed.as_ref().map_or((f.values_id, f.values.as_ptr() as usize, f.values.len(), vol.dims), |p| volume_id(&p.volume))
}

/// Which image of a volume a view shows: a slice of the voxel grid, or an oblique plane (its
/// frame and pixel size as bits, its offset along its normal in nanometres, and the part of it
/// sampled).
#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    Slice(usize),
    Oblique([u64; 11], Option<[usize; 4]>),
}

/// The origin itself is not part of the key: it is recomputed from the cursor, so a click in
/// the plane or a step along another view's normal changes its last bits without moving the
/// plane. Only its offset along the normal says which plane it is (the image's place in the
/// plane depends on the volume alone).
fn at_oblique(g: &ObliqueGrid) -> At {
    let f = g.frame;
    let offset = (g.origin.dot(f[2]) * 1e6).round() as i64;
    let b = [f[0].x, f[0].y, f[0].z, f[1].x, f[1].y, f[1].z, f[2].x, f[2].y, f[2].z, g.px].map(f64::to_bits);
    At::Oblique([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], offset as u64], g.part)
}

/// What the texture shows.
#[derive(Clone, Debug, PartialEq)]
struct Shown {
    volume: VolumeId,
    at: At,
    window: (f64, f64),
    invert: bool,
    smooth: bool,
    /// Labels version and opacity.
    labels: Option<(u64, u32)>,
    colour_map: ColourMap,
    slab: Slab,
    /// Which second image, placed how, and its colours (not itself, which may be large).
    fusion: Option<(SecondKey, FusionLook)>,
}

/// Which slice values of a second image are held: its (values or placed volume, how it is
/// placed, slice, slab, interpolated).
type SecondKey = (VolumeId, [u64; 16], At, usize, SlabMode, bool);

/// Which slab of which volume a cached slice holds (and whether it was interpolated).
type SliceKey = (VolumeId, At, usize, SlabMode, bool);

/// Samples of a turned plane's slab above which a view that is [`SliceView::quick`] takes fewer
/// (a sixth of what 20 mm through a large scan take).
const QUICK: usize = 6_000_000;

pub struct SliceView {
    pub plane: Plane,
    pub nav: Nav,
    /// Draw a thick slab through a turned plane at half the pixels: for a view that follows
    /// another that is moved, until it stops. What the view says of places stays exact.
    pub quick: bool,
    texture: Option<egui::TextureHandle>,
    /// Slice values for (volume, slice, slab).
    values_of: Option<SliceKey>,
    values: Vec<f32>,
    /// The second image's slice values.
    fusion_of: Option<SecondKey>,
    fusion_values: Vec<f32>,
    /// Slice labels for (volume, slice, version).
    labels_of: Option<(VolumeId, At, u64)>,
    labels: Vec<u8>,
    /// The labels array they were read from (its address): a dirty box only tells how that
    /// one changed.
    labels_from: usize,
    /// The label colours the texture was drawn with: a dirty box recolours its part alone.
    colours_drawn: Vec<Color32>,
    /// The oblique plane the labels were sampled on, to re-sample part of them on it.
    labels_grid: Option<ObliqueGrid>,
    /// The image's colours before the labels go over them, for what is shown but the labels
    /// (kept only while labels are drawn: a dab then recolours just the labels).
    base_of: Option<Shown>,
    base: Vec<Color32>,
    /// Where the labels changed, for the next `ui` call.
    label_dirty: Option<LabelsDirty>,
    shown: Option<Shown>,
    /// The plane last drawn, while turned from the grid.
    turned: Option<Frame>,
    /// The cursor last drawn.
    cursor: Option<DVec3>,
    /// The zoom and pan before MPR, to go back to.
    before_mpr: Option<(f32, Vec2)>,
    /// As the view was last drawn ([`SliceOptions::turning`]).
    turning: bool,
    /// The MPR line or handle being dragged.
    grab: Option<Grab>,
    /// Where the title was written last (from the view's corner): the lines' handles leave it free.
    titled: Rect,
    /// How high the texts at the bottom stood last ([`Self::foot`]).
    foot: f32,
}

impl SliceView {
    pub fn new(plane: Plane) -> Self {
        Self {
            plane,
            nav: Nav::default(),
            quick: false,
            texture: None,
            values_of: None,
            values: Vec::new(),
            fusion_of: None,
            fusion_values: Vec::new(),
            labels_of: None,
            labels: Vec::new(),
            labels_from: 0,
            colours_drawn: Vec::new(),
            labels_grid: None,
            base_of: None,
            base: Vec::new(),
            label_dirty: None,
            shown: None,
            turned: None,
            cursor: None,
            before_mpr: None,
            turning: false,
            grab: None,
            titled: Rect::NOTHING,
            foot: 0.0,
        }
    }

    /// Show the whole image (zoom and pan back to the start). In MPR, 2D still goes back to its
    /// own zoom and pan.
    pub fn fit(&mut self) {
        self.nav.reset();
    }

    /// The view is to keep something in its middle from now on: the pan made to frame something
    /// else goes (the zoom stays; 2D gets both back).
    pub fn drop_pan(&mut self) {
        self.before_mpr.get_or_insert((self.nav.zoom, self.nav.pan));
        self.nav.pan = Vec2::ZERO;
    }

    /// Where the view draws its plane in `rect`.
    fn map(&self, vol: &LoadedVolume, grid: &Grid, state: &ViewState, index: usize, rect: Rect) -> ViewMap {
        let slice = nearest(state.cursor[grid.axes.slice], vol.dims[grid.axes.slice]);
        let oblique = state.frames.map(|f| ObliqueGrid::new(vol, f[index], state.cursor));
        let (size, content) = match &oblique {
            Some(g) => (g.size, Vec2::new((g.size[0] as f64 * g.px) as f32, (g.size[1] as f64 * g.px) as f32)),
            None => (grid.size, grid.content()),
        };
        let image = self.nav.image_rect_as(rect, content, grid.content());
        let gap = match &oblique {
            Some(g) => {
                let (lo, hi) = reach(vol, g.origin, g.frame[2], 0.5);
                lo.max(-hi).max(0.0)
            }
            None => {
                let a = grid.axes.slice;
                (-0.5 - state.cursor[a]).max(state.cursor[a] - (vol.dims[a] as f64 - 0.5)).max(0.0) * vol.geometry.spacing[a]
            }
        };
        ViewMap { plane: self.plane, axes: grid.axes, slice, step: grid.step, rect, image, size, oblique, gap }
    }

    /// The view's map in `rect` as [`Self::ui`] will draw it, and the point its crosshair is
    /// drawn at (voxel coordinates).
    fn aim(&mut self, vol: &LoadedVolume, state: &ViewState, rect: Rect) -> (ViewMap, DVec3) {
        let index = crate::PLANES.iter().position(|p| *p == self.plane).unwrap_or(0);
        self.follow_planes(vol, state, index, &SliceOptions { turning: self.turning, ..Default::default() });
        let map = self.map(vol, &Grid::new(vol, self.plane), state, index, rect);
        (map, state.shown())
    }

    /// How the view, drawn in `rect`, is looked at: to look at another image the same way
    /// ([`Self::look_at`]).
    pub fn sight(&mut self, vol: &LoadedVolume, state: &ViewState, rect: Rect) -> Sight {
        let (map, at) = self.aim(vol, state, rect);
        Sight { ppm: map.points_per_mm(vol.geometry.spacing), cross: map.project(at).0 - rect.center() }
    }

    /// Zoom and pan the view, drawn in `rect`, to look at its image as `s` says.
    pub fn look_at(&mut self, vol: &LoadedVolume, state: &ViewState, rect: Rect, s: Sight) {
        let (map, _) = self.aim(vol, state, rect);
        self.nav.zoom *= s.ppm / map.points_per_mm(vol.geometry.spacing).max(1e-9);
        self.nav.pan = Vec2::ZERO;
        let (map, at) = self.aim(vol, state, rect);
        self.nav.pan = rect.center() + s.cross - map.project(at).0;
    }

    /// The image's outline in the plane shown, in millimetres from the crosshair (right and down
    /// on the screen): the slice of the grid, or on a turned plane all of the volume as seen
    /// across it, so that it is the same on every slice.
    pub fn outline(&self, vol: &LoadedVolume, state: &ViewState) -> Rect {
        let index = crate::PLANES.iter().position(|p| *p == self.plane).unwrap_or(0);
        let at = state.shown();
        let Some(f) = state.frames.map(|f| f[index]) else {
            let grid = Grid::new(vol, self.plane);
            let from = Vec2::new((grid.u_of(at[grid.axes.across]) * grid.mm[0]) as f32, (grid.v_of(at[grid.axes.down]) * grid.mm[1]) as f32);
            return Rect::from_min_size((-from).to_pos2(), grid.content());
        };
        let c = vol.geometry.world(at);
        corners(vol, 0.5).iter().fold(Rect::NOTHING, |mut r, p| {
            r.extend_with(Pos2::new((*p - c).dot(f[0]) as f32, (*p - c).dot(f[1]) as f32));
            r
        })
    }

    /// Where the view draws its plane in `rect`, as `state` is now.
    pub fn map_now(&self, vol: &LoadedVolume, state: &ViewState, rect: Rect) -> ViewMap {
        let index = crate::PLANES.iter().position(|p| *p == self.plane).unwrap_or(0);
        self.map(vol, &Grid::new(vol, self.plane), state, index, rect)
    }

    /// Keep the crosshair where it is on the screen when the plane has been turned (an oblique
    /// image is centred on the volume), and the zoom and pan of before MPR to go back to.
    fn follow_planes(&mut self, vol: &LoadedVolume, state: &ViewState, index: usize, opts: &SliceOptions) {
        self.turning = opts.turning;
        match (state.mpr, self.before_mpr) {
            (true, None) => self.before_mpr = Some((self.nav.zoom, self.nav.pan)),
            (false, Some((zoom, pan))) => {
                (self.nav.zoom, self.nav.pan) = (zoom, pan);
                self.before_mpr = None;
            }
            _ => {}
        }
        let jumped = self.cursor.replace(state.cursor).is_some_and(|c| c != state.cursor);
        let Some(now) = state.frames.map(|f| f[index]) else {
            self.nav.shift = Vec2::ZERO;
            self.turned = None;
            return;
        };
        let was = self.turned.replace(now).unwrap_or_else(|| grid_frames(vol)[index]);
        // The crosshair (or `voxel`) from the volume's middle, across and down the plane `f`.
        let middle = vol.geometry.world(DVec3::from(vol.dims.map(|n| (n as f64 - 1.0) * 0.5)));
        let at = |f: &Frame, voxel: DVec3| {
            let c = vol.geometry.world(voxel) - middle;
            Vec2::new(c.dot(f[0]) as f32, c.dot(f[1]) as f32)
        };
        if let Some(c) = opts.centre {
            self.nav.shift = -at(&now, c);
        } else if let (true, Some(g)) = (opts.turning && was != now, self.grab.as_ref().filter(|g| g.moves_planes())) {
            // A line dragged stays under the pointer, on whatever the planes have turned to.
            let scale = g.map().points_per_mm(vol.geometry.spacing).max(1e-6);
            let to = g.map().project(state.cursor).0;
            self.nav.shift = (to - g.map().rect.center() - self.nav.pan) / scale - at(&now, state.cursor);
        } else if was != now && jumped && !opts.turning {
            // To another place at another angle (a vessel's next section): nothing to keep in
            // place, and what earlier turns left over does not add up.
            self.nav.shift = Vec2::ZERO;
        } else if was != now {
            self.nav.shift += at(&was, state.cursor) - at(&now, state.cursor);
        }
    }

    /// How high above the view's bottom its texts there stood when it was drawn last (points; in a
    /// narrow view they take several lines): what is put over them goes above that.
    pub fn foot(&self) -> f32 {
        self.foot
    }

    /// The other planes' lines in the view, their handles clear of its title.
    pub(crate) fn scouts(&self, map: &ViewMap, vol: &LoadedVolume, state: &ViewState) -> Vec<mpr::Scout> {
        let mut scouts = mpr::scouts(map, vol, state);
        if self.titled.is_positive() {
            let title = self.titled.translate(map.rect.min.to_vec2());
            scouts.iter_mut().for_each(|s| s.keep_clear(title));
        }
        scouts
    }

    /// A press on an MPR line or handle, and its drag: whether it has the pointer (the view's
    /// other controls and the tools do not get it then).
    fn drag_planes(&mut self, ui: &egui::Ui, response: &egui::Response, vol: &LoadedVolume, map: &ViewMap, state: &mut ViewState, busy: bool) -> bool {
        let (pressed, down, others, press, pos, modifiers) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.secondary_down() || i.pointer.middle_down(), i.pointer.press_origin(), i.pointer.latest_pos(), i.modifiers));
        if let (true, Some(p), false) = (pressed && response.is_pointer_button_down_on() && !others, press, modifiers.any()) {
            let scouts = self.scouts(map, vol, state);
            self.grab = mpr::hit(&scouts, p, busy).map(|part| Grab::new(part, p, *map, &scouts, vol, state));
        }
        let Some(grab) = &mut self.grab else { return false };
        // Another button joined: the drag is a window / level one after all.
        if others {
            grab.undo(state);
            self.grab = None;
            return false;
        }
        if let Some(p) = pos {
            grab.drag(p, vol, state);
        }
        if down {
            return true;
        }
        // Let go: a press that never moved is a click like any other.
        self.grab.take().is_some_and(|g| g.moved)
    }

    /// The overlay version of the labels the view holds (`None`: none yet), which a dirty box
    /// given to [`Self::set_label_dirty`] has to start from.
    pub fn labels_version(&self) -> Option<u64> {
        self.labels_of.map(|(_, _, v)| v)
    }

    /// Where the labels changed since the version the view holds, for the next [`Self::ui`]
    /// call: the view then re-reads and recolours just the part of its image those voxels
    /// cover (nothing if its plane misses them). Without it, a new version re-reads every
    /// label shown, as it does when the box does not lead from the view's version to the
    /// overlay's version then, or the overlay's labels array or colours are not the ones the
    /// view drew. Set it (or `None`) before each `ui` call: a box is used or dropped there.
    pub fn set_label_dirty(&mut self, dirty: Option<LabelsDirty>) {
        self.label_dirty = dirty;
    }

    /// Show the plane through `state.cursor` in the space left in `ui`, and apply the mouse
    /// controls: they move the cursor (slices, click) and set the window in `state`.
    pub fn ui(&mut self, ui: &mut egui::Ui, vol: &LoadedVolume, state: &mut ViewState, overlay: Option<&LabelOverlay>, opts: &SliceOptions) -> SliceResponse {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let grid = Grid::new(vol, self.plane);
        let index = crate::PLANES.iter().position(|p| *p == self.plane).unwrap_or(0);
        self.follow_planes(vol, state, index, opts);
        let lines = state.mpr && opts.crosshair && opts.info;
        let busy = !opts.left_drag_scrolls;
        let grabbed = if lines {
            let map = self.map(vol, &grid, state, index, rect);
            !(opts.held && self.grab.is_none()) && self.drag_planes(ui, &response, vol, &map, state, busy)
        } else {
            self.grab = None;
            false
        };
        let (primary, secondary) = ui.input(|i| (i.pointer.primary_down(), i.pointer.secondary_down()));
        let tool_drag = !grabbed && busy && primary && !secondary && response.is_pointer_button_down_on();
        let brush_wheel = if opts.brush_mm.is_some() && response.hovered() && ui.input(|i| i.modifiers.shift) { take_wheel(ui.ctx()) } else { 0.0 };
        self.nav.tool_secondary = opts.tool_secondary_drag;
        let ev = if grabbed { NavEvents { hover: response.hover_pos(), ..Default::default() } } else { self.nav.handle(ui, &response) };

        // Slices (a tool's left drag does not scroll).
        let along_undone = opts.along && ev.undone && !busy;
        let along = if opts.along { ev.wheel + if (busy && primary) || along_undone { 0.0 } else { ev.dragged } } else { 0.0 };
        // (Nor is it taken back when another button joins it.)
        let slices = if tool_drag || opts.along || (busy && ev.undone) { 0 } else { ev.slices as i64 };
        match (slices, opts.beside) {
            (0, _) => {}
            (n, Some(_)) => step_beside(vol, state, self.plane, n, opts.slices_of.as_ref()),
            (n, None) => step_slices(vol, state, self.plane, n),
        }
        if let Some(d) = ev.window {
            state.window = drag_window(state.window, d);
        }
        // ⌥ + left drag turns the other two planes about this one's normal, around the cursor
        // (the crosshair lines follow the pointer).
        if let Some((a, b)) = ev.rotate {
            let c = self.map(vol, &grid, state, index, rect).project(state.cursor).0;
            let turn = (b - c).angle() - (a - c).angle();
            state.frames = Some(mpr::turned(state.frames.unwrap_or_else(|| grid_frames(vol)), index, turn as f64));
            state.resliced = false;
        }
        let map = self.map(vol, &grid, state, index, rect);
        let missed = map.gap > 0.0 && opts.beside.is_some();
        // Pointer → voxel coordinates (over the image only).
        let at = |p: Pos2| (map.on_image(p) && !missed).then(|| map.voxel_at(p));
        let clicked_voxel = ev.clicked.and_then(at);
        if let (Some(c), true) = (clicked_voxel, opts.left_drag_scrolls) {
            state.cursor = map.oblique.map_or_else(|| within(vol, c), |g| on_plane(vol, state.cursor, g.frame[2], c));
        }
        let hover_voxel = ev.hover.and_then(at);
        let left_drag_voxel = if tool_drag { response.interact_pointer_pos().and_then(at) } else { None };
        let tool_drag = ev.tool_drag.map(|d| (d, at(d.press)));

        if !missed {
            self.update_texture(ui.ctx(), vol, &grid, &map, state, overlay, opts.smooth);
        }
        let scouts = if lines { self.scouts(&map, vol, state) } else { Vec::new() };
        let hot = match (&self.grab, ev.hover) {
            (Some(g), _) => Some(g.part),
            (None, Some(p)) if !primary && !secondary && !opts.held => mpr::hit(&scouts, p, busy),
            _ => None,
        };
        let hot = hot.filter(|_| opts.chrome);
        self.paint(ui, &map, vol, &grid, state, opts, ev.hover.filter(|_| hot.is_none()));
        // (The frame around an MPR view is not part of a picture of the image alone.)
        if state.mpr && (opts.info || opts.chrome) {
            mpr::paint(ui, &map, &scouts, state, busy, opts.chrome, hot, self.grab.as_ref(), ui.ctx().pointer_latest_pos());
        }
        // (Over the crosshair's and MPR's lines, which may cross there.)
        if let Some(name) = opts.beside.filter(|_| missed && opts.info) {
            let mm = if map.gap < 10.0 { format!("{:.1}", map.gap) } else { format!("{:.0}", map.gap) };
            let painter = ui.painter_at(rect);
            let text = painter.layout_no_wrap(format!("{name} ends {mm} mm from here"), FontId::proportional(14.0), Color32::from_gray(170));
            let at = Rect::from_center_size(rect.center(), text.size());
            painter.rect_filled(at.expand2(Vec2::new(8.0, 4.0)), 3.0, Color32::BLACK);
            painter.galley(at.min, text, Color32::from_gray(170));
        }
        // Above the slice position in the bottom left corner.
        let key = (volume_id(vol), vol.range.0.to_bits(), vol.range.1.to_bits());
        // (And above the opacity slider, while two images are blended.)
        let blended = opts.info && state.fusion.as_ref().is_some_and(|f| f.compare == crate::Compare::Blend);
        let bottom = rect.bottom() - (self.foot + 3.0).max(24.0) - if blended { crate::layers::FADE_ROOM } else { 0.0 };
        if opts.chrome {
            histogram::show(ui, response.id, rect, bottom, key, &vol.values, state.window, vol.invert, self.nav.windowing());
        }
        SliceResponse { response, hover_voxel, clicked_voxel, left_drag_voxel, brush_wheel, along, along_undone, tool_drag, double_clicked: ev.double_clicked, map }
    }

    /// The pixels to draw the turned plane `g` with: half as many each way while the view is
    /// quick and a slab through what is seen would take long.
    fn drawn_on(&self, g: ObliqueGrid, slab: Slab) -> ObliqueGrid {
        let [a, b, c, d] = g.part.unwrap_or([0, g.size[0], 0, g.size[1]]);
        let through = 2 * g.slab_steps(slab.mm * 0.5, slab.mode).max(0) as usize + 1;
        if self.quick && through > 1 && (b - a) * (d - c) * through > QUICK { g.halved() } else { g }
    }

    /// Which part of the turned plane `g` to have sampled for a view that shows `seen` of it
    /// (`None`: all). Of a plane not held yet, what is seen; one held stays as it is while that
    /// covers what is seen, and is sampled whole the first time it does not: panning and zooming
    /// over a plane then only move its texture.
    fn part_to_hold(&self, volume: VolumeId, g: &ObliqueGrid, seen: Option<[usize; 4]>, slab: Slab, smooth: bool) -> Option<[usize; 4]> {
        let half = g.slab_steps(slab.mm * 0.5, slab.mode).max(0) as usize;
        let held = self.values_of.and_then(|(v, at, h, m, s)| match at {
            At::Oblique(_, part) if (v, at, h, m, s) == (volume, at_oblique(&ObliqueGrid { part, ..*g }), half, slab.mode, smooth) => Some(part),
            _ => None,
        });
        match (held, seen) {
            (None, _) => seen,
            (Some(Some(h)), Some(s)) if h[0] <= s[0] && h[1] >= s[1] && h[2] <= s[2] && h[3] >= s[3] => Some(h),
            (Some(_), _) => None,
        }
    }

    /// Re-make the texture when what it shows has changed: only the part a dirty box covers
    /// when the labels alone moved on, only the labels over the kept image colours when the
    /// labels or their opacity changed, otherwise all of it.
    #[allow(clippy::too_many_arguments)]
    fn update_texture(&mut self, ctx: &egui::Context, vol: &LoadedVolume, grid: &Grid, map: &ViewMap, state: &ViewState, overlay: Option<&LabelOverlay>, smooth: bool) {
        let dirty = self.label_dirty.take();
        let volume = volume_id(vol);
        let window = state.window;
        let slice = map.slice;
        let mode = state.slab.mode;
        // (Only what the view shows of a turned plane: it covers the whole volume at any angle,
        // and going along a vessel samples all three planes anew at every step.)
        let oblique = map.oblique.map(|g| {
            let g = self.drawn_on(ObliqueGrid { part: map.pixels_seen(), ..g }, state.slab);
            ObliqueGrid { part: self.part_to_hold(volume, &g, g.part, state.slab, smooth), ..g }
        });
        let size = oblique.map_or(map.size, |g| g.size);
        let [w, h] = size;
        let [x0, x1, y0, y1] = oblique.and_then(|g| g.part).unwrap_or([0, w, 0, h]);
        // The image's values, the second image's and the labels: a slice (slab) of the grid,
        // or sampled on the oblique plane. `half` is the slab's slices (or samples along an
        // oblique plane's normal) on each side, which the values depend on.
        let (at, half, half_mm, interpolated) = match &oblique {
            Some(g) => (at_oblique(g), g.slab_steps(state.slab.mm * 0.5, mode).max(0) as usize, state.slab.mm * 0.5, smooth),
            None => (At::Slice(slice), state.slab.half(vol.geometry.spacing[grid.axes.slice]), 0.0, false),
        };
        let take = |values: &[f32]| match &oblique {
            Some(g) => g.sample(vol, values, smooth, half_mm, mode),
            None => grid.extract_slab(values, vol.dims, slice, half, mode),
        };
        if self.values_of != Some((volume, at, half, mode, interpolated)) {
            self.values = take(&vol.values);
            self.values_of = Some((volume, at, half, mode, interpolated));
        }
        let fusion = state.fusion.as_ref().filter(|f| f.placed.is_some() || f.on_grid_of(vol));
        // A placed image is sampled at the pixels (interpolated when smooth, on the grid
        // too); one on this grid is read as this image is.
        let second = fusion.map(|f| {
            let (place, between) = f.placed.as_ref().map_or(([0; 16], interpolated), |p| (p.to_voxel.to_cols_array().map(f64::to_bits), smooth));
            (second_id(f, vol), place, at, half, mode, between)
        });
        if let Some((f, key)) = fusion.zip(second) {
            if self.fusion_of != Some(key) {
                self.fusion_values = match (&f.placed, &oblique) {
                    (Some(p), Some(g)) => g.sample_placed(&p.volume, p.to_voxel, smooth, half_mm, mode),
                    (Some(p), None) => grid.sample_placed(vol.dims, slice, half, mode, p, smooth),
                    (None, _) => take(&f.values),
                };
                self.fusion_of = Some(key);
            }
        }
        let overlay = overlay.filter(|o| o.labels.len() == vol.values.len());
        let mut read = LabelsRead::Kept;
        if let Some(o) = overlay {
            if self.labels_of != Some((volume, at, o.version)) {
                // After a dirty box from the version held to this one, in the labels read
                // before, only the pixels it covers.
                let from = o.labels.as_ptr() as usize;
                let leads_here = |d: &LabelsDirty| self.labels_of == Some((volume, at, d.since)) && d.until == o.version && self.labels_from == from && self.labels.len() == w * h;
                let part = dirty.filter(leads_here).and_then(|d| self.dirty_span(vol, grid, map, &d));
                read = match part {
                    Some(span) => {
                        if let Some(s) = &span {
                            match &self.labels_grid {
                                Some(g) => g.sample_labels_in(vol, o.labels, &mut self.labels, s.x.clone(), s.y.clone()),
                                None => grid.extract_in(o.labels, vol.dims, slice, &mut self.labels, s.x.clone(), s.y.clone()),
                            }
                        }
                        LabelsRead::Part(span)
                    }
                    None => {
                        self.labels = match &oblique {
                            Some(g) => g.sample_labels(vol, o.labels),
                            None => grid.extract(o.labels, vol.dims, slice),
                        };
                        self.labels_grid = oblique;
                        self.labels_from = from;
                        LabelsRead::All
                    }
                };
                self.labels_of = Some((volume, at, o.version));
            }
        }
        let shown = Shown { volume, at, window, invert: vol.invert, smooth, labels: overlay.map(|o| (o.version, o.opacity.to_bits())), colour_map: state.colour_map, slab: state.slab, fusion: second.zip(fusion.map(Fusion::look)) };
        if self.shown.as_ref() == Some(&shown) && self.texture.is_some() {
            return;
        }
        let options = if smooth { egui::TextureOptions::LINEAR } else { egui::TextureOptions::NEAREST };
        let base_key = Shown { labels: None, ..shown.clone() };
        let base_ok = self.base_of.as_ref() == Some(&base_key) && self.base.len() == w * h;
        let fill = overlay.map_or(0.0, |o| o.opacity.clamp(0.0, 1.0));
        let outline = overlay.map(|o| Outline { labels: &self.labels, colours: o.colours, fill, size });
        // Only the labels moved on, the texture showing everything else as it is (in the same
        // label colours): recolour the pixels they changed and the outline around them (or
        // nothing).
        let labels_only = base_ok
            && overlay.is_some_and(|o| o.colours == &self.colours_drawn[..])
            && self.shown.as_ref().is_some_and(|s| s.labels.map(|l| l.1) == shown.labels.map(|l| l.1) && Shown { labels: shown.labels, ..s.clone() } == shown);
        if let (LabelsRead::Part(span), true, Some(outline), Some(t)) = (&read, labels_only, &outline, &mut self.texture) {
            if let Some(s) = span.as_ref().map(|s| s.grown(size)) {
                let base = &self.base;
                let mut patch = vec![Color32::TRANSPARENT; s.x.len() * s.y.len()];
                for_rows(&mut patch, s.x.len(), 1, |r, row| {
                    let y = s.y.start + r;
                    for (x, c) in s.x.clone().zip(row) {
                        *c = outline.colour(base[y * w + x], x, y);
                    }
                });
                t.set_partial([s.x.start, s.y.start], egui::ColorImage::new([s.x.len(), s.y.len()], patch), options);
            }
            self.shown = Some(shown);
            return;
        }
        let palette = Palette {
            level: Level::new(window, vol.invert),
            lut: state.colour_map.lut(),
            second: fusion.map(|f| Second {
                values: &self.fusion_values,
                level: Level::new(f.window, false),
                lut: f.colour_map.lut(),
                compare: f.compare,
                opacity: f.opacity.clamp(0.0, 1.0),
                divider: (f.wipe.clamp(0.0, 1.0) * w as f32).round() as usize,
                showing: f.showing,
            }),
        };
        // Row by row (each pixel's colour is worked out as on its own).
        let values = &self.values;
        let mut pixels = vec![if oblique.is_some() { Color32::BLACK } else { Color32::TRANSPARENT }; w * h];
        let line = |y: usize| y * w..(y + 1) * w;
        match (&outline, base_ok) {
            // The image's colours are kept: the labels over them alone.
            (Some(outline), true) => {
                let base = &self.base;
                for_rows(&mut pixels, w, 1, |y, row| outline.row(y, &base[line(y)], row));
            }
            // One pass over the rows: the image's colours, kept for the next change of the
            // labels, and the labels over them.
            (Some(outline), false) => {
                self.base.clear();
                self.base.resize(w * h, Color32::BLACK);
                for_rows2(&mut pixels[line(y0).start..line(y1).start], &mut self.base[line(y0).start..line(y1).start], w, colour_cost(fusion.is_some()) + 1, |r, row, base| {
                    let y = y0 + r;
                    palette.row(y, x0..x1, &values[line(y)], base);
                    outline.row(y, base, row);
                });
                self.base_of = Some(base_key);
            }
            // No labels (any more): the kept image's colours, or the image's colours alone
            // (not kept: nothing is drawn over them).
            (None, true) => pixels.copy_from_slice(&self.base),
            (None, false) => {
                for_rows(&mut pixels[line(y0).start..line(y1).start], w, colour_cost(fusion.is_some()), |r, row| palette.row(y0 + r, x0..x1, &values[line(y0 + r)], row));
                self.base_of = None;
                self.base = Vec::new();
            }
        }
        self.colours_drawn.clear();
        if let Some(o) = overlay {
            self.colours_drawn.extend_from_slice(o.colours);
        }
        let image = egui::ColorImage::new(size, pixels);
        match &mut self.texture {
            Some(t) => t.set(image, options),
            None => self.texture = Some(ctx.load_texture(format!("slice.{:?}", self.plane), image, options)),
        }
        self.shown = Some(shown);
    }

    /// The pixels whose labels can differ after the changes in dirty box `d`: `Some(None)`
    /// when the plane shown misses the box, `None` when the view cannot tell.
    fn dirty_span(&self, vol: &LoadedVolume, grid: &Grid, map: &ViewMap, d: &LabelsDirty) -> Option<Option<Span>> {
        let (lo, hi) = (d.lo, [0, 1, 2].map(|a| d.hi[a].min(vol.dims[a].saturating_sub(1))));
        if (0..3).any(|a| lo[a] > hi[a]) {
            return Some(None);
        }
        if map.oblique.is_none() {
            let (ax, [w, h]) = (grid.axes, grid.size);
            if map.slice < lo[ax.slice] || map.slice > hi[ax.slice] {
                return Some(None);
            }
            let x = if ax.flip_across { w - 1 - hi[ax.across]..w - lo[ax.across] } else { lo[ax.across]..hi[ax.across] + 1 };
            let y = if ax.flip_down { h - 1 - hi[ax.down]..h - lo[ax.down] } else { lo[ax.down]..hi[ax.down] + 1 };
            return Some(Some(Span { x, y }));
        }
        // An oblique plane (the one the labels were sampled on) samples a changed voxel only
        // at points within half a voxel of the box: where it cuts the box widened by that,
        // with a pixel to spare for rounding.
        let g = self.labels_grid.as_ref()?;
        let (mut u, mut v) = ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY));
        let (mut above, mut below) = (true, true);
        for c in 0..8 {
            let corner = DVec3::from([0, 1, 2].map(|a| if c & (1 << a) > 0 { hi[a] as f64 + 0.5 } else { lo[a] as f64 - 0.5 }));
            let (cu, cv, cd) = g.pixel(g.to_world.transform_point3(corner));
            if !(cu.is_finite() && cv.is_finite() && cd.is_finite()) {
                return None;
            }
            (u, v) = ((u.0.min(cu), u.1.max(cu)), (v.0.min(cv), v.1.max(cv)));
            above &= cd > 1e-6;
            below &= cd < -1e-6;
        }
        if above || below {
            return Some(None);
        }
        let span = |(lo, hi): (f64, f64), n: usize| {
            let (a, b) = ((lo.floor() - 1.0).max(0.0), (hi.ceil() + 1.0).min(n as f64 - 1.0));
            (a <= b).then(|| a as usize..b as usize + 1)
        };
        Some(span(u, g.size[0]).zip(span(v, g.size[1])).map(|(x, y)| Span { x, y }))
    }

    #[allow(clippy::too_many_arguments)]
    fn paint(&mut self, ui: &egui::Ui, map: &ViewMap, vol: &LoadedVolume, grid: &Grid, state: &ViewState, opts: &SliceOptions, pointer: Option<Pos2>) {
        let (rect, img) = (map.rect, map.image);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let missed = opts.beside.is_some() && map.gap > 0.0;
        if let Some(t) = self.texture.as_ref().filter(|_| !missed) {
            painter.image(t.id(), img, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        if let (Some(r), Some(p)) = (opts.brush_mm.filter(|_| opts.chrome), pointer) {
            painter.circle_stroke(p, (r * map.points_per_mm(vol.geometry.spacing)).max(1.5), Stroke::new(1.5, Color32::from_rgb(255, 230, 120)));
        }
        let axes = grid.axes;
        self.foot = 0.0;
        if !opts.info {
            return;
        }
        // The wipe's divider.
        if let Some(f) = state.fusion.as_ref().filter(|f| f.compare == Compare::Wipe) {
            let x = img.min.x + img.width() * ((f.wipe * map.size[0] as f32).round() / map.size[0] as f32);
            painter.vline(x, img.y_range(), Stroke::new(1.5, Color32::from_rgb(255, 230, 120)));
        }
        if opts.crosshair && !state.mpr {
            match (&map.oblique, &state.frames) {
                // Where the other planes cut this one: lines through the cursor.
                (Some(g), Some(frames)) => {
                    let c = map.project(state.cursor).0;
                    let reach = rect.width().max(rect.height()) * 2.0;
                    for (k, other) in crate::PLANES.into_iter().enumerate().filter(|(_, p)| *p != self.plane) {
                        let d = g.frame[2].cross(frames[k][2]);
                        let dir = Vec2::new(d.dot(g.frame[0]) as f32, d.dot(g.frame[1]) as f32);
                        if dir.length() < 1e-6 {
                            continue;
                        }
                        let dir = dir.normalized() * reach;
                        painter.line_segment([c - dir, c + dir], Stroke::new(1.0, plane_colour(other).gamma_multiply(0.7)));
                    }
                }
                // The other planes, through the voxels they show.
                _ => {
                    for other in Plane::ALL.into_iter().filter(|&p| p != self.plane) {
                        let s = plane_axes(&vol.geometry, other).slice;
                        let colour = plane_colour(other).gamma_multiply(0.7);
                        // (Beside another image, where it is there.)
                        let k = if opts.beside.is_some() { state.cursor[s].round() } else { nearest(state.cursor[s], vol.dims[s]) as f64 };
                        if s == axes.across {
                            let x = img.min.x + (grid.u_of(k) / grid.size[0] as f64) as f32 * img.width();
                            painter.vline(x, rect.y_range(), Stroke::new(1.0, colour));
                        } else if s == axes.down {
                            let y = img.min.y + (grid.v_of(k) / grid.size[1] as f64) as f32 * img.height();
                            painter.hline(rect.x_range(), y, Stroke::new(1.0, colour));
                        }
                    }
                }
            }
        }
        let font = FontId::proportional(12.0);
        let text = Color32::from_gray(200);
        let pad = 6.0;
        let title = match (&map.oblique, state.mpr) {
            (Some(g), true) => {
                let index = crate::PLANES.iter().position(|p| *p == self.plane).unwrap_or(0);
                match mpr::obliquity(vol, &g.frame, index) {
                    d if d >= 0.05 => format!("{} MPR · turned {d:.0}°", self.plane.label()),
                    _ => format!("{} MPR", self.plane.label()),
                }
            }
            (None, true) => format!("{} MPR", self.plane.label()),
            (Some(_), false) if state.resliced => format!("{} · resliced", self.plane.label()),
            (Some(_), false) => format!("{} (oblique)", self.plane.label()),
            (None, false) => self.plane.label().to_string(),
        };
        let title = opts.note.map_or(title, |[at, length]| format!("{} MPR · across the vessel · {at:.1} of {length:.1} mm", self.plane.label()));
        let colour = if state.mpr { mpr::mpr_colour(self.plane) } else { plane_colour(self.plane) };
        // (Lighter than the lines: blue on grey is hard to read.)
        let colour = colour.lerp_to_gamma(Color32::WHITE, 0.3);
        let title = shortened(&title, &|t| painter.layout_no_wrap(t.into(), FontId::proportional(13.0), colour).size().x + 2.0 * pad + 4.0 <= rect.width());
        let title = painter.layout_no_wrap(title, FontId::proportional(13.0), colour);
        let titled = crate::layers::shadowed(&painter, rect.left_top() + Vec2::new(pad + 2.0, pad), title, colour);
        self.titled = titled.translate(-rect.min.to_vec2());
        // Patient directions at the edges.
        let [left, right, top, bottom] = match &map.oblique {
            Some(g) => [direction_letter(-g.frame[0]), direction_letter(g.frame[0]), direction_letter(-g.frame[1]), direction_letter(g.frame[1])],
            None => edge_letters(self.plane),
        };
        let letters = Color32::from_gray(160);
        painter.text(Pos2::new(rect.left() + pad, rect.center().y), Align2::LEFT_CENTER, left, font.clone(), letters);
        painter.text(Pos2::new(rect.right() - pad, rect.center().y), Align2::RIGHT_CENTER, right, font.clone(), letters);
        // (Below a title that comes this far.)
        let y = if titled.right() + 10.0 > rect.center().x { titled.bottom() } else { rect.top() + pad };
        painter.text(Pos2::new(rect.center().x, y), Align2::CENTER_TOP, top, font.clone(), letters);
        // Slice position (as Slicer shows it) and number, and the window.
        let position = match &map.oblique {
            Some(g) => {
                let w = vol.geometry.world(state.cursor);
                let slab = if state.slab.mode == SlabMode::Off { String::new() } else { format!("   {} {:.0} mm", state.slab.mode.label(), state.slab.mm.max(g.px)) };
                format!("R {:.1}  A {:.1}  S {:.1} mm{slab}", w.x, w.y, w.z)
            }
            // (No slice is shown: where the plane is.)
            None if missed => {
                let (world_axis, letter) = slice_world_axis(self.plane);
                format!("{letter} {:.1} mm", vol.geometry.world(state.cursor)[world_axis])
            }
            None => {
                let n = vol.dims[axes.slice];
                let slice = nearest(state.cursor[axes.slice], n);
                let mut voxel = state.cursor;
                voxel[axes.slice] = slice as f64;
                let (world_axis, letter) = slice_world_axis(self.plane);
                let mm = vol.geometry.world(voxel)[world_axis];
                let slab = match state.slab.mode {
                    SlabMode::Off => String::new(),
                    m => format!("   {} {:.0} mm", m.label(), (2 * state.slab.half(vol.geometry.spacing[axes.slice]) + 1) as f64 * vol.geometry.spacing[axes.slice]),
                };
                format!("{letter} {mm:.1} mm   {} / {n}{slab}", slice + 1)
            }
        };
        let position = in_lines(&position, &|t| painter.layout_no_wrap(t.into(), font.clone(), text).size().x + 2.0 * pad + 4.0 <= rect.width());
        let position = painter.layout_no_wrap(position, font.clone(), text);
        let corner = rect.left_bottom() + Vec2::new(pad + 2.0, -pad - position.size().y);
        let at = crate::layers::shadowed(&painter, corner, position, text);
        // (In a narrow view the direction stands above it, and the window is left out.)
        let raised = at.right() + 8.0 > rect.center().x;
        let y = if raised { at.top() } else { rect.bottom() - pad };
        // (And above the opacity slider that goes there while two images are blended.)
        let blended = state.fusion.as_ref().is_some_and(|f| f.compare == Compare::Blend);
        let y = if raised && blended && rect.center().x - 6.0 < rect.left() + crate::layers::FADE_REACH { y - crate::layers::FADE_ROOM } else { y };
        painter.text(Pos2::new(rect.center().x, y), Align2::CENTER_BOTTOM, bottom, font.clone(), letters);
        self.foot = rect.bottom() - at.top();
        let (c, w) = state.window;
        let window = painter.layout_no_wrap(format!("W {w:.0}  L {c:.0}"), font, text);
        let corner = rect.right_bottom() - Vec2::splat(pad) - Vec2::new(2.0, 0.0) - window.size();
        if corner.x > at.right() + 8.0 {
            crate::layers::shadowed(&painter, corner, window, text);
        }
    }
}

/// A title (parts between dots) with as much of it as fits: its first part stays, and of the
/// others the last is the last to go.
fn shortened(title: &str, fits: &dyn Fn(&str) -> bool) -> String {
    let mut parts: Vec<_> = title.split(" · ").collect();
    while parts.len() > 1 && !fits(&parts.join(" · ")) {
        parts.remove(1);
    }
    parts.join(" · ")
}

/// `text` in as many lines as it takes to fit, broken at its wider gaps.
fn in_lines(text: &str, fits: &dyn Fn(&str) -> bool) -> String {
    match text.rsplit_once("  ").filter(|_| !fits(text)) {
        Some((a, b)) => format!("{}\n{}", in_lines(a.trim_end(), fits), b.trim_start()),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drawn quickly, a slab is the same picture with half the pixels; what the view says of
    /// places is not changed, and a thin plane or a small slab is drawn as ever.
    #[test]
    fn a_quick_slab_is_the_same_picture_with_fewer_pixels() {
        let n = 120usize;
        let g = Geometry::from_axes([n, n, n, 1], [0.8; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let ball = |k: usize| {
            let p = DVec3::new((k % n) as f64, ((k / n) % n) as f64, (k / n / n) as f64);
            if p.distance(DVec3::new(50.0, 66.0, 60.0)) < 18.0 { 200.0 } else { 10.0 }
        };
        let vol = LoadedVolume::from_values("t", [n; 3], (0..n * n * n).map(ball).collect(), g);
        let full = ObliqueGrid::new(&vol, rotated(grid_frames(&vol)[0], DVec3::new(1.0, 0.4, 0.2).normalize(), 0.3), DVec3::splat(60.0));
        let half = full.halved();
        assert!((full.size[0] as f64 * full.px - half.size[0] as f64 * half.px).abs() < 1e-9 && half.size[0] == full.size[0].div_ceil(2));
        assert!(full.origin == half.origin && full.frame == half.frame);
        assert_eq!(ObliqueGrid { part: Some([3, 9, 0, 5]), ..full }.halved().part, Some([1, 5, 0, 3]));
        let bright = |g: &ObliqueGrid| g.sample(&vol, &vol.values, true, 15.0, SlabMode::Max).iter().filter(|v| **v > 100.0).count() as f64 * g.px * g.px;
        assert!((bright(&half) / bright(&full) - 1.0).abs() < 0.03, "{} {}", bright(&half), bright(&full));

        let mut view = SliceView::new(Plane::Axial);
        let slab = |mm: f64, mode: SlabMode| Slab { mm, mode };
        for quick in [false, true] {
            view.quick = quick;
            let drawn = view.drawn_on(full, slab(200.0, SlabMode::Max));
            assert_eq!(drawn.size, if quick { half.size } else { full.size });
            for s in [slab(200.0, SlabMode::Off), slab(2.0, SlabMode::Max)] {
                assert_eq!(view.drawn_on(full, s).size, full.size);
            }
            // (Of a small part, no more than that is sampled.)
            assert_eq!(view.drawn_on(ObliqueGrid { part: Some([64, 128, 64, 128]), ..full }, slab(200.0, SlabMode::Max)).size, full.size);
        }
    }

    #[test]
    fn a_long_position_is_broken_at_its_gaps() {
        let to = |n: usize| in_lines("R -3.0  A -0.7  S -1.3 mm   Max 5 mm", &|t| t.len() <= n);
        assert_eq!(to(99), "R -3.0  A -0.7  S -1.3 mm   Max 5 mm");
        assert_eq!(to(26), "R -3.0  A -0.7  S -1.3 mm\nMax 5 mm");
        assert_eq!(to(15), "R -3.0  A -0.7\nS -1.3 mm\nMax 5 mm");
        assert_eq!(to(2), "R -3.0\nA -0.7\nS -1.3 mm\nMax 5 mm");
        let title = |n: usize| shortened("Axial MPR · across the vessel · 20.0 of 68.8 mm", &|t| t.chars().count() <= n);
        assert_eq!([title(99), title(30), title(12)], ["Axial MPR · across the vessel · 20.0 of 68.8 mm", "Axial MPR · 20.0 of 68.8 mm", "Axial MPR"]);
    }
    use crate::oblique::{rotated, standard_frame};
    use mm_volume::geometry::Geometry;

    /// A world-space test object sampled on a grid with the given voxel axes (unit vectors
    /// in RAS) and spacing, centred on the origin: values tell R, A and S apart.
    fn phantom(axes: [DVec3; 3], dims: [usize; 3], spacing: [f64; 3]) -> LoadedVolume {
        let half = |a: usize| (dims[a] as f64 - 1.0) * 0.5 * spacing[a];
        let origin = -(axes[0] * half(0) + axes[1] * half(1) + axes[2] * half(2));
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], spacing, axes, origin);
        let mut values = Vec::with_capacity(dims.iter().product());
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let p = g.world(DVec3::new(i as f64, j as f64, k as f64)).round();
                    values.push((p.x * 10_000.0 + p.y * 100.0 + p.z) as f32);
                }
            }
        }
        LoadedVolume::from_values("phantom", dims, values, g)
    }

    /// The same 4 × 6 × 8 mm object stored three ways: RAS, LPS (DICOM axial) and PIR (a
    /// sagittal acquisition).
    fn layouts() -> Vec<LoadedVolume> {
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        vec![phantom([x, y, z], [5, 7, 9], [1.0; 3]), phantom([-x, -y, z], [5, 7, 9], [1.0; 3]), phantom([-y, -z, x], [7, 9, 5], [1.0; 3])]
    }

    #[test]
    fn every_layout_shows_the_same_planes() {
        let vols = layouts();
        for plane in Plane::ALL {
            let shown: Vec<(Vec<f32>, [usize; 2])> = vols
                .iter()
                .map(|v| {
                    let g = Grid::new(v, plane);
                    let s = nearest(ViewState::new(v).cursor[g.axes.slice], v.dims[g.axes.slice]);
                    (g.extract(&v.values, v.dims, s), g.size)
                })
                .collect();
            assert_eq!(shown[0], shown[1], "{plane:?}: RAS and LPS differ");
            assert_eq!(shown[0], shown[2], "{plane:?}: RAS and PIR differ");
        }
    }

    #[test]
    fn a_placed_image_is_sampled_where_the_pixels_lie() {
        for v in layouts() {
            let second = std::sync::Arc::new(LoadedVolume::from_values("second", v.dims, v.values.iter().map(|x| x * 0.5 + 3.0).collect(), v.geometry.clone()));
            for plane in Plane::ALL {
                let g = Grid::new(&v, plane);
                for s in [0, v.dims[g.axes.slice] / 2] {
                    // Placed where it is (the same grid): the values as read on the grid, every
                    // slab mode alike.
                    let same = Placed { volume: second.clone(), to_voxel: glam::DMat4::IDENTITY };
                    for smooth in [false, true] {
                        assert_eq!(g.sample_placed(v.dims, s, 0, SlabMode::Off, &same, smooth), g.extract(&second.values, v.dims, s), "{plane:?} {s}");
                    }
                    for mode in [SlabMode::Max, SlabMode::Min] {
                        assert_eq!(g.sample_placed(v.dims, s, 1, mode, &same, true), g.extract_slab(&second.values, v.dims, s, 1, mode), "{plane:?} {s} {mode:?}");
                    }
                    // Moved a voxel along i: a voxel on in i, and nothing past its edge.
                    let shifted = Placed { volume: second.clone(), to_voxel: glam::DMat4::from_translation(DVec3::X) };
                    let got = g.sample_placed(v.dims, s, 0, SlabMode::Off, &shifted, true);
                    let mut index = vec![0usize; v.values.len()];
                    let n = v.dims[0];
                    for (k, x) in index.iter_mut().enumerate() {
                        *x = k;
                    }
                    let at = g.extract(&index.iter().map(|&k| k as f32).collect::<Vec<_>>(), v.dims, s);
                    for (p, &k) in got.iter().zip(&at) {
                        let k = k as usize;
                        if k % n + 1 < n {
                            assert_eq!(*p, second.values[k + 1], "{plane:?} {s}");
                        } else {
                            assert!(p.is_nan(), "past the edge: {p}");
                        }
                    }
                }
            }
        }
        // Where the second image has nothing it is black: the slider fades the first image out
        // there too, so its far end shows the second image alone.
        let v = &layouts()[0];
        let second = std::sync::Arc::new(LoadedVolume::from_values("second", v.dims, vec![1000.0; v.values.len()], v.geometry.clone()));
        let f = Fusion { window: (500.0, 1000.0), ..Fusion::placed("second", second, glam::DMat4::IDENTITY, ColourMap::Grey) };
        let values = [f32::NAN, 0.0];
        let row = |opacity: f32| {
            let palette = Palette { level: Level::new((0.0, 2.0), false), lut: ColourMap::Grey.lut(), second: Some(Second { values: &values, level: Level::new(f.window, false), lut: f.colour_map.lut(), compare: f.compare, opacity, divider: 0, showing: false }) };
            let mut out = [Color32::TRANSPARENT; 2];
            // The first image white, the second black where it is and nothing past its edge.
            palette.row(0, 0..2, &[5.0, 5.0], &mut out);
            out
        };
        assert_eq!(row(0.0), [Color32::WHITE; 2], "the first alone");
        assert_eq!(row(0.5), [Color32::WHITE.lerp_to_gamma(Color32::BLACK, 0.5); 2]);
        assert_eq!(row(1.0), [Color32::BLACK; 2], "the second alone: nothing of the first, past its edge too");
    }

    #[test]
    fn edge_letters_match_the_image() {
        // Radiological convention: patient right on the left of axial and coronal views,
        // anterior on the left of sagittal ones, anterior or superior up.
        let direction = |letter: &str| match letter {
            "R" => (0, 1.0),
            "L" => (0, -1.0),
            "A" => (1, 1.0),
            "P" => (1, -1.0),
            "S" => (2, 1.0),
            _ => (2, -1.0),
        };
        for v in layouts() {
            for plane in Plane::ALL {
                let g = Grid::new(&v, plane);
                let (w, h) = (g.size[0] as f64, g.size[1] as f64);
                let world = |u: f64, y: f64| {
                    let (a, d) = g.voxel_at(u, y);
                    v.geometry.world(g.voxel(a, d, 0.0))
                };
                let [left, right, top, bottom] = edge_letters(plane);
                let (axis, sign) = direction(left);
                assert!((world(0.5, h / 2.0) - world(w - 0.5, h / 2.0))[axis] * sign > 0.0, "{plane:?} {left}");
                assert_eq!(direction(right), (axis, -sign));
                let (axis, sign) = direction(top);
                assert!((world(w / 2.0, 0.5) - world(w / 2.0, h - 0.5))[axis] * sign > 0.0, "{plane:?} {top}");
                assert_eq!(direction(bottom), (axis, -sign));
            }
        }
    }

    #[test]
    fn pixels_and_voxels_round_trip() {
        for v in layouts() {
            for plane in Plane::ALL {
                let g = Grid::new(&v, plane);
                for a in 0..g.size[0] {
                    for d in 0..g.size[1] {
                        let (u, w) = (g.u_of(a as f64), g.v_of(d as f64));
                        let (a2, d2) = g.voxel_at(u, w);
                        assert!((a2 - a as f64).abs() < 1e-9 && (d2 - d as f64).abs() < 1e-9);
                        // The pixel covering (u, w) holds voxel (a, d).
                        let img = g.extract(&v.values, v.dims, 0);
                        let p = g.voxel(a as f64, d as f64, 0.0);
                        assert_eq!(img[w.floor() as usize * g.size[0] + u.floor() as usize], v.get(p.x as usize, p.y as usize, p.z as usize));
                    }
                }
            }
        }
    }

    #[test]
    fn next_slice_goes_to_superior_anterior_right() {
        for v in layouts() {
            for plane in Plane::ALL {
                let g = Grid::new(&v, plane);
                let mut p = DVec3::new(2.0, 2.0, 2.0);
                let before = v.geometry.world(p);
                p[g.axes.slice] += g.step as f64;
                let moved = v.geometry.world(p) - before;
                assert!(moved[slice_world_axis(plane).0] > 0.0, "{plane:?}");
            }
        }
    }

    #[test]
    fn slabs_combine_the_slices_around_the_cursor() {
        // Axial slices whose values are their slice number (k).
        let g = Geometry::from_axes([3, 3, 6, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [3, 3, 6], (0..54).map(|n| (n / 9) as f32).collect(), g);
        let grid = Grid::new(&vol, Plane::Axial);
        assert!(grid.extract_slab(&vol.values, vol.dims, 2, 0, SlabMode::Max).iter().all(|&v| v == 2.0));
        assert!(grid.extract_slab(&vol.values, vol.dims, 2, 1, SlabMode::Max).iter().all(|&v| v == 3.0));
        assert!(grid.extract_slab(&vol.values, vol.dims, 2, 1, SlabMode::Min).iter().all(|&v| v == 1.0));
        assert!(grid.extract_slab(&vol.values, vol.dims, 2, 1, SlabMode::Mean).iter().all(|&v| v == 2.0));
        // At the edge the slab is cut short.
        assert!(grid.extract_slab(&vol.values, vol.dims, 5, 2, SlabMode::Mean).iter().all(|&v| v == 4.0));
    }

    #[test]
    fn oblique_maps_round_trip() {
        let g = Geometry::from_axes([20, 20, 20, 1], [1.0, 1.0, 2.0], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-10.0, -10.0, -20.0));
        let vol = LoadedVolume::from_values("t", [20, 20, 20], vec![0.0; 8000], g);
        let frame = crate::oblique::rotated(crate::oblique::standard_frame(Plane::Coronal), DVec3::new(1.0, 1.0, 0.0).normalize(), 0.4);
        let cursor = DVec3::new(7.0, 9.0, 11.0);
        let ob = ObliqueGrid::new(&vol, frame, cursor);
        let grid = Grid::new(&vol, Plane::Coronal);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 300.0));
        let map = ViewMap { plane: Plane::Coronal, axes: grid.axes, slice: 0, step: 1, rect, image: rect, size: ob.size, oblique: Some(ob), gap: 0.0 };
        // The cursor lies on the plane; a screen point maps to a voxel on it and back.
        let (p, d) = map.project(cursor);
        assert!(d.abs() < 1e-9);
        assert!((map.voxel_at(p) - cursor).length() < 1e-3, "through screen points (f32)");
        let q = Pos2::new(120.0, 80.0);
        let (back, d) = map.project(map.voxel_at(q));
        assert!(back.distance(q) < 1e-3 && d.abs() < 1e-6);
    }

    /// A small xorshift generator: the tests' random volumes and edits are the same each run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }

        fn chance(&mut self, p: f64) -> bool {
            (self.next() % 1_000_000) as f64 / 1e6 < p
        }
    }

    /// Slabs as they were combined before the one-pass fold: slice by slice (verbatim).
    fn slab_slice_by_slice(grid: &Grid, values: &[f32], dims: [usize; 3], s: usize, half: usize, mode: SlabMode) -> Vec<f32> {
        let mut out = grid.extract(values, dims, s);
        if half == 0 || mode == SlabMode::Off {
            return out;
        }
        let n = dims[grid.axes.slice];
        let (from, to) = (s.saturating_sub(half), (s + half).min(n - 1));
        for k in (from..=to).filter(|&k| k != s) {
            let other = grid.extract(values, dims, k);
            for (o, &x) in out.iter_mut().zip(&other) {
                *o = match mode {
                    SlabMode::Max => o.max(x),
                    SlabMode::Min => o.min(x),
                    _ => *o + x,
                };
            }
        }
        if mode == SlabMode::Mean {
            let count = (to - from + 1) as f32;
            out.iter_mut().for_each(|o| *o /= count);
        }
        out
    }

    #[test]
    fn rows_in_parallel_are_numbered_as_in_turn() {
        // Pixels costly enough for the rows to be split.
        let (w, h) = (1000, 203);
        let cost = PARALLEL_WORK.div_ceil(w * h);
        let (mut a, mut b, mut c) = (vec![0; w * h], vec![0; w * h], vec![0; w * h]);
        for_rows2(&mut a, &mut b, w, cost, |y, a, b| {
            for (x, (a, b)) in a.iter_mut().zip(b).enumerate() {
                (*a, *b) = (y * w + x, y);
            }
        });
        for_rows(&mut c, w, cost, |y, c| c.iter_mut().enumerate().for_each(|(x, c)| *c = y * w + x));
        assert!((0..w * h).all(|p| a[p] == p && b[p] == p / w && c[p] == p));
    }

    #[test]
    fn slabs_fold_to_the_bit_as_slice_by_slice() {
        // Values that make the order of the fold matter: NaNs, signed zeros, large and small
        // magnitudes (sums round differently in another order).
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let value = |rng: &mut Rng| match rng.below(12) {
            0 => f32::NAN,
            1 => 0.0,
            2 => -0.0,
            3 => 1e7 * (rng.below(1000) as f32 - 500.0),
            _ => (rng.next() % 100_000) as f32 * 0.013 - 600.0,
        };
        // Layouts whose slices run along each voxel axis, with rows read along each, both ways.
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let layouts = [([x, y, z], [9, 7, 11]), ([-x, -y, z], [9, 7, 11]), ([-y, -z, x], [7, 11, 9]), ([z, x, y], [11, 9, 7]), ([-z, y, -x], [11, 7, 9])];
        let vols: Vec<LoadedVolume> = layouts
            .into_iter()
            .map(|(axes, dims)| {
                let mut v = phantom(axes, dims, [1.0; 3]);
                v.values.iter_mut().for_each(|x| *x = value(&mut rng));
                v
            })
            .collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // Large enough for a thick sagittal slab's rows to be combined in parallel.
        let mut big = phantom([x, y, z], [64, 360, 400], [1.0; 3]);
        let grid = Grid::new(&big, Plane::Sagittal);
        assert!(grid.size[0] * grid.size[1] * 61 >= PARALLEL_WORK);
        big.values.iter_mut().for_each(|x| *x = value(&mut rng));
        for mode in SlabMode::ALL {
            let want = slab_slice_by_slice(&grid, &big.values, big.dims, 32, 30, mode);
            assert_eq!(bits(&grid.extract_slab(&big.values, big.dims, 32, 30, mode)), bits(&want), "big {mode:?}");
        }
        for v in &vols {
            for plane in Plane::ALL {
                let grid = Grid::new(v, plane);
                let n = v.dims[grid.axes.slice];
                let slices: Vec<usize> = (0..n).collect();
                for s in slices {
                    for half in [0, 1, 2, 5, 30] {
                        for mode in SlabMode::ALL {
                            let want = slab_slice_by_slice(&grid, &v.values, v.dims, s, half, mode);
                            let got = grid.extract_slab(&v.values, v.dims, s, half, mode);
                            assert_eq!(bits(&got), bits(&want), "{plane:?} slice {s} half {half} {mode:?} dims {:?}", v.dims);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn oblique_keys_follow_the_plane_not_the_cursor() {
        let g = Geometry::from_axes([60, 50, 40, 1], [0.5, 0.5, 0.6], [DVec3::NEG_X, DVec3::NEG_Y, DVec3::Z], DVec3::new(15.0, 12.0, -10.0));
        let vol = LoadedVolume::from_values("t", [60, 50, 40], vec![0.0; 120_000], g);
        let frames = crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0;
        let keys = |cursor: DVec3| frames.map(|f| at_oblique(&ObliqueGrid::new(&vol, f, cursor)));
        let mut cursor = DVec3::new(30.0, 25.0, 20.0);
        let mut others_moved = 0;
        for i in 0..200 {
            // A wheel step in view `k`, as SliceView::ui takes it (back and forth, so the
            // cursor stays inside).
            let k = i % 3;
            let before = keys(cursor);
            let ob = ObliqueGrid::new(&vol, frames[k], cursor);
            let w = ob.to_world.transform_point3(cursor) + frames[k][2] * (ob.px * if i % 2 == 0 { 1.0 } else { -1.0 });
            let v = ob.to_voxel.transform_point3(w);
            cursor = DVec3::from([0, 1, 2].map(|a| v[a].clamp(0.0, vol.dims[a] as f64 - 1.0)));
            let after = keys(cursor);
            assert_ne!(before[k], after[k], "the stepped view shows another plane");
            others_moved += (0..3).filter(|&j| j != k && before[j] != after[j]).count();
        }
        assert_eq!(others_moved, 0, "views the step does not move keep their image");
        // A click in a view's plane moves the other two planes, not its own.
        for k in 0..3 {
            let before = keys(cursor);
            let ob = ObliqueGrid::new(&vol, frames[k], cursor);
            cursor = ob.to_voxel.transform_point3(ob.to_world.transform_point3(cursor) + frames[k][0] * 2.3 - frames[k][1] * 1.7);
            let after = keys(cursor);
            assert_eq!(before[k], after[k]);
            assert!((0..3).filter(|&j| j != k).all(|j| before[j] != after[j]));
        }
    }

    /// A slice's colours as the views made them before the image colours were kept and
    /// coloured a row at a time, from the same values and labels (but black outside the volume).
    #[allow(clippy::too_many_arguments)]
    fn colours_as_before(values: &[f32], fusion_values: &[f32], labels: &[u8], size: [usize; 2], window: (f64, f64), invert: bool, colour_map: ColourMap, fusion: Option<&Fusion>, overlay: Option<(&[Color32], f32)>) -> Vec<Color32> {
        let level = |(c, w): (f64, f64), invert: bool| {
            let (lo, scale) = (c - w * 0.5, 255.0 / w.max(f64::MIN_POSITIVE));
            move |x: f32| {
                let g = ((x as f64 - lo) * scale).round().clamp(0.0, 255.0) as u8;
                if invert {
                    255 - g
                } else {
                    g
                }
            }
        };
        let (grey, lut) = (level(window, invert), colour_map.lut());
        let first = |x: f32| if x.is_nan() { Color32::BLACK } else { lut[grey(x) as usize] };
        let [w, h] = size;
        let base: Vec<Color32> = match fusion {
            Some(f) => {
                let (fgrey, flut) = (level(f.window, false), f.colour_map.lut());
                let divider = (f.wipe.clamp(0.0, 1.0) * w as f32).round() as usize;
                values
                    .iter()
                    .zip(fusion_values)
                    .enumerate()
                    .map(|(p, (&x, &y))| {
                        let a = first(x);
                        let b = if y.is_nan() { Color32::BLACK } else { flut[fgrey(y) as usize] };
                        match f.compare {
                            Compare::Blend => a.lerp_to_gamma(b, f.opacity.clamp(0.0, 1.0)),
                            Compare::Wipe => {
                                if p % w < divider {
                                    a
                                } else {
                                    b
                                }
                            }
                            Compare::Toggle => {
                                if f.showing {
                                    b
                                } else {
                                    a
                                }
                            }
                        }
                    })
                    .collect()
            }
            None => values.iter().map(|&x| first(x)).collect(),
        };
        match overlay {
            Some((colours, opacity)) => {
                let fill = opacity.clamp(0.0, 1.0);
                (0..w * h)
                    .map(|p| {
                        let (g, l) = (base[p], labels[p]);
                        let Some(col) = colours.get(l as usize).filter(|c| l != 0 && c.a() > 0) else { return g };
                        let (x, y) = (p % w, p / w);
                        let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h || labels[p - 1] != l || labels[p + 1] != l || labels[p - w] != l || labels[p + w] != l;
                        let alpha = if edge { 1.0 } else { fill };
                        let mix = |g: u8, c: u8| (g as f32 + (c as f32 - g as f32) * alpha).round() as u8;
                        Color32::from_rgb(mix(g.r(), col.r()), mix(g.g(), col.g()), mix(g.b(), col.b()))
                    })
                    .collect()
            }
            None => base,
        }
    }

    /// Slice views run in a headless egui context, their textures kept as a renderer keeps
    /// them: whole images replace, patches are written in place.
    struct Screen {
        ctx: egui::Context,
        textures: std::collections::HashMap<egui::TextureId, egui::ColorImage>,
        wholes: usize,
        patches: usize,
    }

    impl Screen {
        fn new() -> Self {
            Self { ctx: egui::Context::default(), textures: Default::default(), wholes: 0, patches: 0 }
        }

        /// One frame of `view`; its image as its texture now holds it.
        fn frame(&mut self, view: &mut SliceView, vol: &LoadedVolume, state: &ViewState, overlay: Option<&LabelOverlay>, smooth: bool) -> egui::ColorImage {
            let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 260.0))), ..Default::default() };
            let (mut state, opts) = (state.clone(), SliceOptions { smooth, ..Default::default() });
            let out = self.ctx.run_ui(raw, |ui| {
                view.ui(ui, vol, &mut state, overlay, &opts);
            });
            for (id, deltas) in &out.textures_delta.set {
                for d in deltas {
                    let egui::ImageData::Color(img) = &d.image;
                    match d.pos {
                        None => {
                            self.wholes += 1;
                            self.textures.insert(*id, (**img).clone());
                        }
                        Some([x0, y0]) => {
                            self.patches += 1;
                            let t = self.textures.get_mut(id).expect("a patch of a texture set before");
                            let [pw, ph] = img.size;
                            assert!(x0 + pw <= t.size[0] && y0 + ph <= t.size[1]);
                            for y in 0..ph {
                                t.pixels[(y0 + y) * t.size[0] + x0..][..pw].copy_from_slice(&img.pixels[y * pw..][..pw]);
                            }
                        }
                    }
                }
            }
            self.textures[&view.texture.as_ref().expect("a texture").id()].clone()
        }
    }

    #[test]
    fn what_a_turned_view_shows_is_sampled_wherever_it_is_zoomed_and_panned_to() {
        let vol = phantom([DVec3::X, DVec3::Y, DVec3::Z], [90, 80, 100], [1.0, 1.0, 1.0]);
        let mut state = ViewState::new(&vol);
        state.frames = Some(crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0);
        state.window = vol.auto_window;
        state.fusion = Some(Fusion { opacity: 0.4, ..Fusion::new("second", vol.values.iter().map(|v| v * 0.5).collect(), ColourMap::Hot) });
        let mut labels: Vec<u8> = (0..vol.values.len()).map(|k| (k / 7 % 5 == 0) as u8).collect();
        let colours = [Color32::TRANSPARENT, Color32::from_rgb(230, 80, 60)];
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 260.0));
        for plane in Plane::ALL {
            let (mut view, mut screen) = (SliceView::new(plane), Screen::new());
            // Zoomed out so far that it shows all of its image.
            let (mut whole, mut other) = (SliceView::new(plane), Screen::new());
            whole.nav.zoom = 0.3;
            view.nav.zoom = 5.0;
            let mut parts = 0;
            for step in 0..60 {
                view.nav.pan = Vec2::angled(step as f32 * 0.3) * step as f32 * 9.0;
                if step % 3 == 0 {
                    // (Another plane: what is seen of it alone is sampled.)
                    state.frames = Some(crate::oblique::along_vessel(DVec3::new(0.3, 0.4 + step as f64 * 0.001, 0.87).normalize()).0);
                }
                if step % 7 == 0 {
                    labels[step * 1000] ^= 1;
                }
                if step == 40 {
                    view.nav.zoom = 1.5;
                }
                let overlay = LabelOverlay { labels: &labels, colours: &colours, opacity: 0.5, version: step as u64 / 7 };
                let got = screen.frame(&mut view, &vol, &state, Some(&overlay), true);
                let want = other.frame(&mut whole, &vol, &state, Some(&overlay), true);
                let map = view.map_now(&vol, &state, rect);
                assert_eq!(whole.map_now(&vol, &state, rect).pixels_seen(), None);
                parts += matches!(view.values_of, Some((_, At::Oblique(_, Some(_)), ..))) as usize;
                let [w, h] = got.size;
                let seen = |p: usize, from: f32, long: f32, n: usize, view: egui::Rangef| view.contains(from + (p as f32 + 0.5) / n as f32 * long);
                for y in (0..h).filter(|&y| seen(y, map.image.min.y, map.image.height(), h, rect.y_range())) {
                    for x in (0..w).filter(|&x| seen(x, map.image.min.x, map.image.width(), w, rect.x_range())) {
                        assert_eq!(got.pixels[y * w + x], want.pixels[y * w + x], "{plane:?} step {step} at {x}, {y}");
                    }
                }
            }
            assert!(parts > 15, "{parts}");
        }
    }

    #[test]
    fn an_image_put_where_another_was_is_read_anew_and_none_is_kept() {
        // As loading an image of the same size often gives: the same address, other values.
        let zeroed = |mut vol: LoadedVolume| {
            let (at, mut values) = (vol.values.as_ptr(), std::mem::take(&mut vol.values));
            values.fill(7.0);
            let new = LoadedVolume::from_values("another", vol.dims, values, vol.geometry.clone());
            assert_eq!(new.values.as_ptr(), at);
            new
        };
        let sevens = |values: &[f32]| values.iter().all(|v| *v == 7.0 || v.is_nan() || *v == 0.0) && values.contains(&7.0);
        for turned in [false, true] {
            let mut vol = phantom([DVec3::X, DVec3::Y, DVec3::Z], [30, 28, 26], [1.0, 1.0, 1.0]);
            let mut state = ViewState::new(&vol);
            state.frames = turned.then(|| crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0);
            let second = |vol: LoadedVolume| Some(Fusion::placed("second", std::sync::Arc::new(vol), glam::DMat4::IDENTITY, ColourMap::Hot));
            state.fusion = second(vol.clone());
            let (mut view, mut screen) = (SliceView::new(Plane::Axial), Screen::new());
            screen.frame(&mut view, &vol, &state, None, true);
            assert!(!sevens(&view.values) && !sevens(&view.fusion_values), "turned {turned}");
            let old = state.fusion.take().unwrap().placed.unwrap().volume;
            state.fusion = second(zeroed(std::sync::Arc::try_unwrap(old).expect("held by the view")));
            screen.frame(&mut view, &vol, &state, None, true);
            assert!(!sevens(&view.values) && sevens(&view.fusion_values), "turned {turned}");
            vol = zeroed(vol);
            screen.frame(&mut view, &vol, &state, None, true);
            assert!(sevens(&view.values), "turned {turned}");
        }
    }

    #[test]
    fn panning_over_a_turned_plane_samples_it_once_more_at_most() {
        let vol = phantom([DVec3::X, DVec3::Y, DVec3::Z], [90, 80, 100], [1.0, 1.0, 1.0]);
        let mut state = ViewState::new(&vol);
        state.frames = Some(crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0);
        state.slab = Slab { mode: SlabMode::Max, mm: 10.0 };
        state.fusion = Some(Fusion { opacity: 0.4, ..Fusion::new("second", vol.values.clone(), ColourMap::Hot) });
        let (mut view, mut screen) = (SliceView::new(Plane::Axial), Screen::new());
        view.nav.zoom = 6.0;
        let mut sampled = Vec::new();
        for step in 0..60 {
            view.nav.pan = Vec2::new(-10.0, 7.0) * step as f32;
            if step > 40 {
                view.nav.zoom = 6.0 - (step - 40) as f32 * 0.25;
            }
            screen.frame(&mut view, &vol, &state, None, true);
            let key = (view.values_of, view.fusion_of);
            if sampled.last() != Some(&key) {
                sampled.push(key);
            }
        }
        assert_eq!(sampled.len(), 2, "what was seen of it first, then all of it");
        // The next plane starts with what is seen again.
        view.nav.zoom = 6.0;
        view.nav.pan = Vec2::ZERO;
        state.frames = Some(crate::oblique::along_vessel(DVec3::new(0.35, 0.4, 0.87).normalize()).0);
        screen.frame(&mut view, &vol, &state, None, true);
        assert!(matches!(view.values_of, Some((_, At::Oblique(_, Some(_)), ..))));
    }

    #[test]
    fn dirty_boxes_and_kept_colours_draw_what_a_new_view_draws() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let vols = [phantom([x, y, z], [12, 10, 8], [0.8, 1.0, 1.5]), phantom([-x, -y, z], [12, 10, 8], [1.0; 3]), phantom([-y, -z, x], [10, 8, 12], [1.0; 3])];
        // Label 3's colour is see-through and 4 and 5 have none: never drawn.
        let first_colours = [Color32::TRANSPARENT, Color32::from_rgb(230, 80, 60), Color32::from_rgb(60, 200, 90), Color32::from_rgba_unmultiplied(0, 0, 255, 0)];
        let oblique = [crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0, crate::PLANES.map(|p| rotated(standard_frame(p), DVec3::new(1.0, -0.5, 0.2).normalize(), 0.35))];
        // Patched and untouched textures, along the grid and oblique.
        let (mut fresh, mut patches, mut misses) = (Screen::new(), [0; 2], [0; 2]);
        for vol in &vols {
            let second = Fusion::new("second", vol.values.iter().map(|v| (v * 0.37).sin() * 50.0 + v * 0.01).collect(), ColourMap::Hot);
            let fusions = [None, Some(Fusion { opacity: 0.3, ..second.clone() }), Some(Fusion { compare: Compare::Wipe, wipe: 0.4, ..second.clone() }), Some(Fusion { compare: Compare::Toggle, showing: true, ..second.clone() })];
            for plane in Plane::ALL {
                for frames in [None, Some(oblique[0]), Some(oblique[1])] {
                    for fusion in &fusions {
                        let mut state = ViewState::new(vol);
                        state.frames = frames;
                        state.fusion = fusion.clone();
                        state.window = (vol.auto_window.0 + rng.below(200) as f64 - 100.0, vol.auto_window.1 * 0.7);
                        state.colour_map = ColourMap::ALL[rng.below(ColourMap::ALL.len())];
                        if rng.chance(0.3) {
                            state.slab = Slab { mode: SlabMode::Max, mm: 3.0 };
                        }
                        // The cursor in the middle or by an edge.
                        state.cursor = DVec3::from([0, 1, 2].map(|a| if rng.chance(0.3) { 0.0 } else { rng.below(vol.dims[a]) as f64 }));
                        let smooth = rng.chance(0.5);
                        let mut labels: Vec<u8> = (0..vol.values.len()).map(|_| if rng.chance(0.6) { 0 } else { rng.below(6) as u8 }).collect();
                        // Another labels array shown instead at times (a threshold preview).
                        let preview: Vec<u8> = (0..vol.values.len()).map(|_| if rng.chance(0.5) { 0 } else { 1 + rng.below(2) as u8 }).collect();
                        let (mut version, mut opacity, mut drawn, mut previewing, mut colours) = (1u64, 0.5f32, true, false, first_colours);
                        // A view left out of a frame (another one fills the layout).
                        let mut skipped = false;
                        // The voxels changed since the version the view holds.
                        let mut changed: Option<([usize; 3], [usize; 3])> = None;
                        let mut view = SliceView::new(plane);
                        let mut screen = Screen::new();
                        for step in 0..24 {
                            let mut dirty = None;
                            if step > 0 {
                                // An edit in a box (at the volume's edges at times, or a single
                                // voxel): paint, erase, or erase one label only ("inside").
                                let mut lo = [0; 3];
                                let mut hi = [0; 3];
                                for a in 0..3 {
                                    let n = vol.dims[a];
                                    let reach = if rng.chance(0.3) { n } else { 3 };
                                    let (l, size) = (rng.below(n), 1 + rng.below(reach));
                                    lo[a] = if rng.chance(0.15) { 0 } else { l };
                                    hi[a] = if rng.chance(0.15) { n - 1 } else { (lo[a] + size - 1).min(n - 1) };
                                }
                                let (op, label) = (rng.below(3), 1 + rng.below(5) as u8);
                                for k in lo[2]..=hi[2] {
                                    for j in lo[1]..=hi[1] {
                                        for i in lo[0]..=hi[0] {
                                            let l = &mut labels[vol.index(i, j, k)];
                                            *l = match op {
                                                0 => label,
                                                1 => 0,
                                                _ if *l == label => 0,
                                                _ => *l,
                                            };
                                        }
                                    }
                                }
                                version += 1;
                                let (lo, hi) = match changed {
                                    Some((a, b)) => ([0, 1, 2].map(|i| a[i].min(lo[i])), [0, 1, 2].map(|i| b[i].max(hi[i]))),
                                    None => (lo, hi),
                                };
                                changed = Some((lo, hi));
                                // Mostly a box from the view's version to this one; at times none,
                                // one that does not start from it or does not end here, or a box
                                // beyond the volume.
                                let since = view.labels_version().unwrap_or(0);
                                dirty = match rng.below(12) {
                                    0 => None,
                                    1 => Some(LabelsDirty { since: since.wrapping_sub(1), until: version, lo, hi }),
                                    2 => Some(LabelsDirty { since, until: version, lo, hi: hi.map(|h| h + 5) }),
                                    3 => Some(LabelsDirty { since, until: version - 1, lo, hi }),
                                    _ => Some(LabelsDirty { since, until: version, lo, hi }),
                                };
                                // What else changes now and then: the opacity, the window, the
                                // labels hidden and shown, the second image's opacity, a label's
                                // colour (with the box), the preview shown instead (the box tells
                                // of the labels' changes), the slab.
                                match rng.below(15) {
                                    0 => opacity = rng.below(11) as f32 * 0.1,
                                    1 => state.window.0 += 7.0,
                                    2 => drawn = !drawn,
                                    3 => {
                                        if let Some(f) = state.fusion.as_mut() {
                                            f.opacity = 0.8;
                                        }
                                    }
                                    4 => colours[1 + rng.below(2)] = Color32::from_rgb(rng.below(256) as u8, rng.below(256) as u8, rng.below(256) as u8),
                                    5 => previewing = !previewing,
                                    6 => state.slab = Slab { mode: SlabMode::ALL[rng.below(SlabMode::ALL.len())], mm: [1.0, 3.0, 6.0][rng.below(3)] },
                                    _ => drawn = true,
                                }
                            }
                            let overlay = LabelOverlay { labels: if previewing { &preview } else { &labels }, colours: &colours, opacity, version };
                            let overlay = drawn.then_some(&overlay);
                            // After a frame left out, the box given for it is at times all the
                            // view has (it no longer leads to the version shown).
                            if !skipped || rng.chance(0.5) {
                                view.set_label_dirty(dirty);
                            }
                            skipped = step > 0 && rng.chance(0.1);
                            if skipped {
                                continue;
                            }
                            let (wholes, patches_before) = (screen.wholes, screen.patches);
                            let got = screen.frame(&mut view, vol, &state, overlay, smooth);
                            if drawn {
                                changed = None;
                            }
                            patches[frames.is_some() as usize] += screen.patches - patches_before;
                            misses[frames.is_some() as usize] += (step > 0 && drawn && dirty.is_some() && screen.wholes == wholes && screen.patches == patches_before) as usize;
                            // A new view of the same.
                            let mut new = SliceView::new(plane);
                            let want = fresh.frame(&mut new, vol, &state, overlay, smooth);
                            let at = format!("{:?} {plane:?} oblique {} {:?} step {step}", vol.dims, frames.is_some(), fusion.as_ref().map(|f| f.compare));
                            if drawn {
                                assert!(view.labels == new.labels, "{at}: labels");
                            }
                            assert!(got.size == want.size && got.pixels == want.pixels, "{at}: the image differs from a new view's");
                            // And the new view's colours are those of the colouring before.
                            let before = colours_as_before(&new.values, &new.fusion_values, &new.labels, want.size, state.window, vol.invert, state.colour_map, state.fusion.as_ref(), overlay.map(|o| (o.colours, o.opacity)));
                            assert!(want.pixels == before, "{at}: the colours differ from before");
                            fresh.textures.remove(&new.texture.as_ref().expect("a texture").id());
                        }
                    }
                }
            }
        }
        assert!(patches.iter().chain(&misses).all(|&n| n > 100), "the dirty boxes were used: {patches:?} patches, {misses:?} misses");
    }

    #[test]
    fn dirty_boxes_that_do_not_lead_to_the_labels_shown_are_not_used() {
        let g = Geometry::from_axes([40, 40, 20, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [40, 40, 20], (0..32_000).map(|n| (n % 97) as f32 * 10.0).collect(), g);
        let paint = |labels: &mut [u8], lo: [usize; 3], hi: [usize; 3], l: u8| {
            for k in lo[2]..=hi[2] {
                for j in lo[1]..=hi[1] {
                    for i in lo[0]..=hi[0] {
                        labels[vol.index(i, j, k)] = l;
                    }
                }
            }
        };
        let colours = [Color32::TRANSPARENT, Color32::from_rgb(230, 80, 60), Color32::from_rgb(60, 200, 90)];
        let mut state = ViewState::new(&vol);
        state.cursor = DVec3::new(20.0, 20.0, 10.0);
        // A frame of `view`, which must draw what a new view draws.
        let check = |what: &str, view: &mut SliceView, screen: &mut Screen, o: &LabelOverlay| {
            let got = screen.frame(view, &vol, &state, Some(o), false);
            let want = Screen::new().frame(&mut SliceView::new(Plane::Axial), &vol, &state, Some(o), false);
            assert!(got.pixels == want.pixels, "{what}: the image differs from a new view's");
        };
        // A box given for a frame the view is left out of, then another edit: the next frame
        // (given no box) shows both.
        let mut labels = vec![0; 32_000];
        let (mut view, mut screen) = (SliceView::new(Plane::Axial), Screen::new());
        check("first", &mut view, &mut screen, &LabelOverlay { labels: &labels, colours: &colours, opacity: 0.5, version: 1 });
        paint(&mut labels, [5, 5, 10], [8, 8, 10], 1);
        view.set_label_dirty(Some(LabelsDirty { since: 1, until: 2, lo: [5, 5, 10], hi: [8, 8, 10] }));
        paint(&mut labels, [20, 20, 10], [25, 25, 10], 1);
        check("a box left over", &mut view, &mut screen, &LabelOverlay { labels: &labels, colours: &colours, opacity: 0.5, version: 3 });
        // To another labels array (a threshold preview) and back, with boxes of the labels'
        // own changes.
        let mut preview = vec![0; 32_000];
        paint(&mut preview, [3, 3, 10], [30, 12, 10], 2);
        view.set_label_dirty(Some(LabelsDirty { since: 3, until: 4, lo: [0, 0, 10], hi: [1, 1, 10] }));
        check("to the preview", &mut view, &mut screen, &LabelOverlay { labels: &preview, colours: &colours, opacity: 0.5, version: 4 });
        paint(&mut labels, [30, 30, 10], [31, 31, 10], 2);
        view.set_label_dirty(Some(LabelsDirty { since: 4, until: 5, lo: [30, 30, 10], hi: [31, 31, 10] }));
        check("back from the preview", &mut view, &mut screen, &LabelOverlay { labels: &labels, colours: &colours, opacity: 0.5, version: 5 });
        // A label's colour changed along with a dab.
        let mut recoloured = colours;
        recoloured[1] = Color32::from_rgb(40, 90, 250);
        paint(&mut labels, [32, 32, 10], [34, 34, 10], 2);
        view.set_label_dirty(Some(LabelsDirty { since: 5, until: 6, lo: [32, 32, 10], hi: [34, 34, 10] }));
        check("a colour changed", &mut view, &mut screen, &LabelOverlay { labels: &labels, colours: &recoloured, opacity: 0.5, version: 6 });
        // And a box that does lead here is used: a patch, no new image.
        paint(&mut labels, [10, 30, 10], [12, 31, 10], 1);
        view.set_label_dirty(Some(LabelsDirty { since: 6, until: 7, lo: [10, 30, 10], hi: [12, 31, 10] }));
        let (wholes, patches) = (screen.wholes, screen.patches);
        check("a box from the version shown", &mut view, &mut screen, &LabelOverlay { labels: &labels, colours: &recoloured, opacity: 0.5, version: 7 });
        assert_eq!((screen.wholes, screen.patches), (wholes, patches + 1));
    }

    #[test]
    fn oblique_slabs_follow_their_thickness() {
        let g = Geometry::from_axes([30, 28, 20, 1], [0.7, 0.9, 1.1], [DVec3::NEG_X, DVec3::NEG_Y, DVec3::Z], DVec3::new(10.0, -5.0, 3.0));
        let vol = LoadedVolume::from_values("t", [30, 28, 20], (0..16_800u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32).collect(), g);
        let mut state = ViewState::new(&vol);
        state.frames = Some(crate::oblique::along_vessel(DVec3::new(0.3, 0.4, 0.87)).0);
        state.fusion = Some(Fusion::new("second", vol.values.iter().map(|v| v * 0.5 - 300.0).collect(), ColourMap::Hot));
        let (mut view, mut screen) = (SliceView::new(Plane::Axial), Screen::new());
        let mut images = Vec::new();
        // Thicker and thinner with the mode kept, and thin with the thickness changed.
        for (mode, mm) in [(SlabMode::Max, 2.0), (SlabMode::Max, 12.0), (SlabMode::Mean, 12.0), (SlabMode::Mean, 3.0), (SlabMode::Off, 3.0), (SlabMode::Off, 12.0)] {
            state.slab = Slab { mode, mm };
            let got = screen.frame(&mut view, &vol, &state, None, false);
            let want = Screen::new().frame(&mut SliceView::new(Plane::Axial), &vol, &state, None, false);
            assert!(got.pixels == want.pixels, "{mode:?} {mm} mm: the image differs from a new view's");
            images.push(got.pixels);
        }
        assert!(images[0] != images[1] && images[2] != images[3], "the thickness shows");
    }

    /// Two images of one patient on different grids: other voxels, other spacing and turned.
    fn two_grids() -> [LoadedVolume; 2] {
        let r = glam::DMat3::from_axis_angle(DVec3::new(0.4, -0.2, 1.0).normalize(), 0.3);
        [phantom([-DVec3::X, -DVec3::Y, DVec3::Z], [60, 50, 40], [1.0, 1.0, 2.0]), phantom([r.x_axis, r.y_axis, r.z_axis], [80, 70, 90], [0.5, 0.5, 0.4])]
    }

    #[test]
    fn a_view_is_looked_at_as_another_image_s_is() {
        let vols = two_grids();
        let rects = [Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(400.0, 300.0)), Rect::from_min_size(Pos2::new(420.0, 10.0), Vec2::new(400.0, 300.0))];
        let oblique = |v: &LoadedVolume| grid_frames(v).map(|f| rotated(f, DVec3::new(1.0, 0.5, 0.2).normalize(), 0.4));
        for (k, plane) in PLANES.into_iter().enumerate() {
            for turned in 0..4 {
                let mut state = [0, 1].map(|n| ViewState { frames: (turned & (1 << n) > 0).then(|| oblique(&vols[n])), cursor: DVec3::new(12.3, 30.6, 7.8), ..ViewState::new(&vols[n]) });
                let mut views = [SliceView::new(plane), SliceView::new(plane)];
                (views[0].nav.zoom, views[0].nav.pan) = (2.3, Vec2::new(-31.0, 12.0));
                let s = views[0].sight(&vols[0], &state[0], rects[0]);
                views[1].look_at(&vols[1], &state[1], rects[1], s);
                let got = views[1].sight(&vols[1], &state[1], rects[1]);
                assert!((got.ppm / s.ppm - 1.0).abs() < 1e-4 && (got.cross - s.cross).length() < 0.01, "{plane:?} {turned}: {got:?} for {s:?}");
                // A millimetre is as many points in both, and its own sight changes nothing.
                let map = views[1].map_now(&vols[1], &state[1], rects[1]);
                assert!((map.points_per_mm(vols[1].geometry.spacing) / s.ppm - 1.0).abs() < 1e-4);
                let nav = views[0].nav.clone();
                views[0].look_at(&vols[0], &state[0], rects[0], s);
                assert!((views[0].nav.zoom - nav.zoom).abs() < 1e-4 && (views[0].nav.pan - nav.pan).length() < 0.01);
                // The outline is where the image is drawn (on the grid), or holds it.
                let at = |p: Pos2| rects[1].center() + s.cross + p.to_vec2() * s.ppm;
                let o = views[1].outline(&vols[1], &state[1]);
                let drawn = Rect::from_min_max(at(o.min), at(o.max));
                if turned & 2 == 0 {
                    assert!(drawn.min.distance(map.image.min) < 0.05 && drawn.max.distance(map.image.max) < 0.05, "{plane:?}: {drawn:?} for {:?}", map.image);
                } else {
                    let size = o.size();
                    state[1].cursor = vols[1].geometry.matrix().inverse().transform_point3(vols[1].geometry.world(state[1].cursor) + state[1].frames.unwrap()[k][2] * 5.0);
                    let next = views[1].outline(&vols[1], &state[1]);
                    assert!((next.size() - size).length() < 1e-3 && next.min.distance(o.min) < 1e-3, "the same on every slice");
                    assert!(map.image.expand(1.0).contains_rect(drawn), "{plane:?}: {drawn:?} in {:?}", map.image);
                }
            }
        }
    }

    #[test]
    fn a_crosshair_beside_the_volume_is_not_pulled_in() {
        let [_, vol] = two_grids();
        let world = |v: DVec3| vol.geometry.world(v);
        let frames = grid_frames(&vol).map(|f| rotated(f, DVec3::new(0.2, 1.0, 0.1).normalize(), 0.25));
        for (k, plane) in PLANES.into_iter().enumerate() {
            let n = frames[k][2];
            // Far beside it in the plane, which still cuts it.
            let middle = DVec3::from(vol.dims.map(|n| (n as f64 - 1.0) * 0.5));
            let from = world(middle) + frames[k][0] * 90.0 - frames[k][1] * 70.0;
            let mut state = ViewState { frames: Some(frames), cursor: vol.geometry.matrix().inverse().transform_point3(from), ..ViewState::new(&vol) };
            step_beside(&vol, &mut state, plane, 3, None);
            let by = world(state.cursor) - from;
            assert!((by - n * by.dot(n)).length() < 1e-9 && (by.dot(n) - 3.0 * 0.4).abs() < 1e-9, "{plane:?}: across the plane only, {by}");
            // To its last slice and no farther; from beyond it, back to the last one at once.
            step_beside(&vol, &mut state, plane, 10_000, None);
            let last = world(state.cursor);
            assert!(reach(&vol, last, n, 0.0).1.abs() < 1e-6, "{plane:?}");
            state.cursor = vol.geometry.matrix().inverse().transform_point3(last + n * 25.0);
            step_beside(&vol, &mut state, plane, 1, None);
            assert!(world(state.cursor).distance(last) < 1e-6);
            // A click on the plane stays on it, although the crosshair was beside the volume.
            let to = middle + DVec3::new(3.0, -2.0, 0.5);
            let on = on_plane(&vol, vol.geometry.matrix().inverse().transform_point3(from), n, to);
            assert!((world(on) - from).dot(n).abs() < 1e-6 && contains(&vol, on), "{plane:?}");
        }
    }

    /// The texts and the pictures a view drew.
    fn drawn(out: &egui::FullOutput) -> (Vec<String>, usize) {
        fn walk(s: &egui::Shape, out: &mut (Vec<String>, usize)) {
            match s {
                egui::Shape::Text(t) => out.0.push(t.galley.text().to_string()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
                s if s.texture_id() != egui::TextureId::default() => out.1 += 1,
                _ => {}
            }
        }
        let mut found = (Vec::new(), 0);
        out.shapes.iter().for_each(|s| walk(&s.shape, &mut found));
        found
    }

    #[test]
    fn a_plane_outside_an_image_beside_another_is_black_and_says_so() {
        let vol = &two_grids()[0];
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(300.0));
        // A few frames of a new view: how far the plane is from the
        // volume, and what was drawn last.
        let frame = |state: &mut ViewState, opts: SliceOptions| {
            let (mut view, mut gap, mut last) = (SliceView::new(Plane::Axial), 0.0, Default::default());
            for _ in 0..3 {
                let out = ctx.run_ui(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ui| {
                    gap = view.ui(ui, vol, state, None, &opts).map.gap;
                });
                last = drawn(&out);
            }
            (gap, last)
        };
        let beside = SliceOptions { beside: Some("Scan 2"), ..Default::default() };
        let at = |z: f64| ViewState { cursor: DVec3::new(20.0, 20.0, z), ..ViewState::new(vol) };
        // (Slices of 2 mm: 6.5 past the last one's far side.)
        let (gap, (texts, pictures)) = frame(&mut at(46.0), beside);
        assert!((gap - 13.0).abs() < 1e-9 && pictures == 0 && texts.iter().any(|t| t == "Scan 2 ends 13 mm from here"), "{gap} {texts:?} {pictures}");
        assert!(!texts.iter().any(|t| t.contains("/ 40")), "no slice is claimed: {texts:?}");
        let hidden = frame(&mut at(46.0), SliceOptions { info: false, ..beside });
        assert!(hidden.1 == (vec![], 0), "{:?}", hidden.1);
        let (gap, (texts, pictures)) = frame(&mut at(39.4), beside);
        assert!(gap == 0.0 && pictures == 1 && !texts.iter().any(|t| t.contains("ends")), "{texts:?}");
        // On its own a view never leaves its image.
        assert_eq!(frame(&mut at(46.0), SliceOptions::default()).1 .1, 1);
        // On a turned plane, as far as the nearest corner.
        let turned = grid_frames(vol).map(|f| rotated(f, DVec3::X, 0.2));
        let mut state = ViewState { frames: Some(turned), resliced: true, ..at(60.0) };
        let (gap, (texts, pictures)) = frame(&mut state, beside);
        let w = vol.geometry.world(state.cursor);
        let nearest = corners(vol, 0.5).iter().map(|c| (w - *c).dot(turned[0][2])).fold(f64::INFINITY, f64::min);
        assert!((gap - nearest).abs() < 1e-6 && gap > 0.0 && pictures == 0, "{gap} {nearest}");
        assert!(texts.iter().any(|t| t == "Axial · resliced"), "{texts:?}");
        // A slab ends where its middle does, on the grid and resliced: two images side by side go
        // black at the same place.
        for z in [39.4, 41.0, 46.0] {
            let slab = crate::Slab { mode: SlabMode::Max, mm: 20.0 };
            let gaps = [None, Some(grid_frames(vol))].map(|frames| frame(&mut ViewState { frames, slab, mpr: true, ..at(z) }, beside).0);
            assert!((gaps[0] - gaps[1]).abs() < 1e-9 && (gaps[0] - (z - 39.5).max(0.0) * 2.0).abs() < 1e-9, "{z}: {gaps:?}");
        }
    }

    #[test]
    fn a_resliced_image_scrolls_by_the_slices_of_the_other() {
        let [own, vol] = two_grids();
        let to_own = glam::DMat4::from_translation(DVec3::new(3.0, -2.0, 1.3)) * glam::DMat4::from_axis_angle(DVec3::Y, 0.2);
        let other = OtherGrid::new(&vol, &own, to_own);
        let (axes, back) = (grid_frames(&own), to_own.inverse());
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(300.0));
        for (k, plane) in PLANES.into_iter().enumerate() {
            let a = other.slices[k].0;
            let mut state = ViewState { frames: Some(axes.map(|f| f.map(|v| back.transform_vector3(v)))), resliced: true, ..ViewState::new(&vol) };
            let there = |s: &ViewState| other.to.transform_point3(s.cursor);
            let from = there(&state);
            let mut view = SliceView::new(plane);
            for notch in 0..4 {
                let was = there(&state);
                for events in [vec![], vec![egui::Event::PointerMoved(rect.center()), egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: Vec2::new(0.0, 1.0), phase: egui::TouchPhase::Move, modifiers: Default::default(), source: egui::MouseWheelSource::Wheel }], vec![]] {
                    let opts = SliceOptions { beside: Some("Scan 2"), slices_of: Some(other), ..Default::default() };
                    let _ = ctx.run_ui(egui::RawInput { screen_rect: Some(rect), events, ..Default::default() }, |ui| {
                        view.ui(ui, &vol, &mut state, None, &opts);
                    });
                }
                let now = there(&state);
                assert!((now[a] - now[a].round()).abs() < 1e-9, "{plane:?}: on a slice of the other, {now}");
                assert!(((now[a] - if notch == 0 { was[a].round() } else { was[a] }).abs() - 1.0).abs() < 1e-9, "{plane:?}: one of them a notch");
            }
            // As far as this image goes, and in the plane nowhere.
            step_beside(&vol, &mut state, plane, 10_000, Some(&other));
            let (f, end) = (state.frames.unwrap()[k][2], vol.geometry.world(state.cursor));
            let left = reach(&vol, end, f, 0.0).1;
            assert!((-1e-6..own.geometry.spacing[a] + 1e-6).contains(&left), "{plane:?}: {left}");
            let moved = there(&state) - from;
            assert!((0..3).filter(|b| *b != a).all(|b| moved[b].abs() < 1e-9), "{moved}");
        }
    }

    /// How long a thick slab on a turned plane takes to scroll, in one view (run by hand:
    /// `--ignored --nocapture`).
    #[test]
    #[ignore = "timing"]
    fn time_a_slab_on_a_turned_plane() {
        let dims = [512, 512, 600];
        let g = Geometry::from_axes([512, 512, 600, 1], [0.5; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", dims, (0..512 * 512 * 600).map(|n| (n * 7 % 1000) as f32).collect(), g);
        let f = rotated(grid_frames(&vol)[0], DVec3::new(1.0, 0.4, 0.2).normalize(), 0.3);
        for (what, half, mode, quick) in [("thin", 0.0, SlabMode::Off, false), ("20 mm MIP", 10.0, SlabMode::Max, false), ("20 mm MIP, quick", 10.0, SlabMode::Max, true)] {
            let t = std::time::Instant::now();
            for k in 0..10 {
                let g = ObliqueGrid::new(&vol, f, DVec3::new(256.0, 256.0, 300.0 + k as f64));
                let g = if quick { g.halved() } else { g };
                assert!(g.sample(&vol, &vol.values, true, half, mode).len() == g.size[0] * g.size[1]);
            }
            println!("{what}: {:.1} ms a slice", t.elapsed().as_secs_f64() * 100.0);
        }
    }
}

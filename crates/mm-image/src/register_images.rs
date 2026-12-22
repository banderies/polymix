//! Two scans of a patient registered by the images themselves, as fusion workstations do: no
//! segmentation needed. For scans of different kinds and fields of view (a cone-beam CT inside
//! an MRI's), by any of several measures of how well they fit ([`Measure`]), so that one can be
//! tried when another fails, or all of them compared.
//!
//! - The scan covering less is sampled and looked up in the other ([`ImagePair`]): sampling the
//!   larger one would mostly give points the smaller does not show.
//! - A cone-beam CT's cylinder: the constant voxels around it are left out ([`field_of_view`]).
//!   They would count as air, and their edge as anatomy.
//! - Three resolutions, block averages that skip what is left out, about 1/22 of the smaller
//!   field first (3 to 8 mm).
//! - Search: shifts and turns on a grid about the start (and about the scans' centres laid on
//!   each other) are scored on the coarsest, the best climbed, and the best of those climbed on
//!   the finer ones. Without it, only the start and small steps around it.
//! - The best fit found elsewhere ([`ImageFit::rival`]) tells how clear the answer is.

use crate::image::{check, Progress};
use crate::register::{ascend, transform_of, Motion, Rng};
use crate::vessel::{vesselness, VesselMethod, VesselParams};
use anyhow::{bail, Result};
use glam::{DMat3, DMat4, DVec3};
use mm_volume::geometry::Geometry;
use mm_volume::load::LoadedVolume;
use rayon::prelude::*;
use std::sync::OnceLock;

/// How the fit of two images is measured. Higher is better in each; the values of different
/// measures cannot be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measure {
    /// Normalised mutual information (Studholme 1999): how well one image's values foretell the
    /// other's, whatever the relation. What clinical fusion uses for CT with MR.
    MutualInformation,
    /// Normalised gradient fields (Haber & Modersitzki 2006): edges on edges running the same
    /// way, whichever side is brighter.
    Edges,
    /// Bright vessels on bright vessels, found by their shape (Hessian): for a scan showing
    /// little but contrast (DSA), without segmenting it.
    Vessels,
    /// Pearson's correlation: scans of the same kind.
    Correlation,
}

impl Measure {
    pub const ALL: [Measure; 4] = [Measure::MutualInformation, Measure::Edges, Measure::Vessels, Measure::Correlation];

    pub fn label(self) -> &'static str {
        match self {
            Measure::MutualInformation => "Mutual information",
            Measure::Edges => "Edges",
            Measure::Vessels => "Bright vessels",
            Measure::Correlation => "Correlation",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Measure::MutualInformation => "mutual_information",
            Measure::Edges => "edges",
            Measure::Vessels => "vessels",
            Measure::Correlation => "correlation",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageParams {
    pub motion: Motion,
    /// Look for the fit around the start and around the scans' centres on each other; without
    /// it, only refine the start.
    pub search: bool,
    /// Search: the turns tried, up to this many degrees from the start's.
    pub max_turn_deg: f64,
}

impl Default for ImageParams {
    fn default() -> Self {
        Self { motion: Motion::Rigid, search: true, max_turn_deg: 45.0 }
    }
}

/// Another placement that scored nearly as well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rival {
    /// Scan 2's world → scan 1's.
    pub pose: DMat4,
    /// Its gain over scans that have nothing to do with each other, as a share of the best's.
    pub share: f64,
    /// How far it puts the shared field from where the best does (mm, at most).
    pub apart_mm: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageFit {
    pub measure: Measure,
    /// Scan 2's world → scan 1's (RAS mm).
    pub pose: DMat4,
    /// The measure at the start and as registered (see [`Measure`]).
    pub before: f64,
    pub after: f64,
    /// The share of the smaller scan's field that lies in the other's.
    pub overlap: f64,
    pub rival: Option<Rival>,
}

/// An image averaged to voxels of about the same size; NaN: not in the field of view.
struct Level {
    dims: [usize; 3],
    values: Vec<f32>,
    to_voxel: DMat4,
    to_world: DMat4,
    /// Voxel size (mm, the smallest axis).
    voxel: f64,
    /// Gradient (world axes, per mm), made when first asked for, and its typical size.
    gradient: OnceLock<(Vec<[f32; 3]>, f32)>,
}

/// Which voxels of a scan were reconstructed, slice by slice along `axis`: those within
/// `radius²` of the slice's middle (in halves of the grid).
struct FieldOfView {
    axis: usize,
    radius2: Vec<f32>,
}

impl FieldOfView {
    fn holds(&self, ijk: [usize; 3], dims: [usize; 3]) -> bool {
        slice_radius2(ijk, dims, self.axis) <= self.radius2[ijk[self.axis]]
    }
}

fn slice_radius2(ijk: [usize; 3], dims: [usize; 3], axis: usize) -> f32 {
    let u = |a: usize| (ijk[a] as f32 * 2.0 + 1.0 - dims[a] as f32) / dims[a] as f32;
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    u(a) * u(a) + u(b) * u(b)
}

/// The round field of a cone-beam reconstruction, if `vol` is one: every corner holds one
/// value, and so does everything outside a circle of about the grid's width in every slice,
/// while little inside does. (An angiogram's empty background, or air cut off at one value, is
/// not padding: it says that nothing is there.)
fn field_of_view(vol: &LoadedVolume) -> Option<FieldOfView> {
    let d = vol.dims;
    if d.iter().any(|&n| n < 4) {
        return None;
    }
    let pad = vol.get(0, 0, 0);
    let same = |x: f32| x == pad || (x.is_nan() && pad.is_nan());
    if ![0, d[0] - 1].iter().all(|&i| [0, d[1] - 1].iter().all(|&j| [0, d[2] - 1].iter().all(|&k| same(vol.get(i, j, k))))) {
        return None;
    }
    let widest = (0..d[2])
        .into_par_iter()
        .map(|k| {
            let mut r = [vec![-1.0f32; d[0]], vec![-1.0f32; d[1]], vec![-1.0f32; d[2]]];
            for j in 0..d[1] {
                for i in 0..d[0] {
                    if !same(vol.get(i, j, k)) {
                        let ijk = [i, j, k];
                        for (a, r) in r.iter_mut().enumerate() {
                            r[ijk[a]] = r[ijk[a]].max(slice_radius2(ijk, d, a));
                        }
                    }
                }
            }
            r
        })
        .reduce(
            || [vec![-1.0f32; d[0]], vec![-1.0f32; d[1]], vec![-1.0f32; d[2]]],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x = x.max(y)));
                a
            },
        );
    let (axis, radius2) = widest.into_iter().enumerate().filter(|(_, r)| r.iter().all(|&x| x <= 1.05) && r.iter().any(|&x| x > 0.0)).min_by(|(_, a), (_, b)| a.iter().sum::<f32>().total_cmp(&b.iter().sum()))?;
    let field = FieldOfView { axis, radius2 };
    let (inside, held) = (0..d[2])
        .into_par_iter()
        .map(|k| {
            let (mut inside, mut held) = (0usize, 0usize);
            for j in 0..d[1] {
                for i in (0..d[0]).filter(|&i| field.holds([i, j, k], d)) {
                    inside += 1;
                    held += !same(vol.get(i, j, k)) as usize;
                }
            }
            (inside, held)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if held * 10 < inside * 7 {
        return None;
    }
    let FieldOfView { axis, radius2 } = field;
    // (A voxel to spare: the edge itself is half padding.)
    Some(FieldOfView { axis, radius2: radius2.into_iter().map(|r| if r > 0.0 { (r.sqrt() - 2.0 / d[0].max(d[1]) as f32).powi(2) } else { r }).collect() })
}

impl Level {
    fn new(vol: &LoadedVolume, fov: Option<&FieldOfView>, mm: f64) -> Self {
        let g = vol.geometry.matrix();
        let spacing = [g.x_axis, g.y_axis, g.z_axis].map(|a| a.truncate().length());
        let f: [usize; 3] = std::array::from_fn(|a| ((mm / spacing[a]).round().max(1.0) as usize).min(vol.dims[a].div_ceil(4).max(1)));
        let d: [usize; 3] = std::array::from_fn(|a| vol.dims[a].div_ceil(f[a]));
        let full = (f[0] * f[1] * f[2]) as f32;
        let mut values = vec![f32::NAN; d[0] * d[1] * d[2]];
        values.par_chunks_mut(d[0]).enumerate().for_each(|(row, out)| {
            let (y, z) = (row % d[1], row / d[1]);
            for (x, out) in out.iter_mut().enumerate() {
                let (mut sum, mut n) = (0.0f32, 0.0f32);
                for k in z * f[2]..((z + 1) * f[2]).min(vol.dims[2]) {
                    for j in y * f[1]..((y + 1) * f[1]).min(vol.dims[1]) {
                        for i in x * f[0]..((x + 1) * f[0]).min(vol.dims[0]) {
                            let v = vol.get(i, j, k);
                            if v.is_finite() && fov.is_none_or(|m| m.holds([i, j, k], vol.dims)) {
                                sum += v;
                                n += 1.0;
                            }
                        }
                    }
                }
                if n * 2.0 >= full || (n > 0.0 && fov.is_none() && full > 1.0 && n * 4.0 >= full) {
                    *out = sum / n;
                }
            }
        });
        let half = DVec3::from_array(f.map(|f| (f as f64 - 1.0) * 0.5));
        let to_world = g * DMat4::from_translation(half) * DMat4::from_scale(DVec3::from_array(f.map(|f| f as f64)));
        let voxel = (0..3).map(|a| spacing[a] * f[a] as f64).fold(f64::INFINITY, f64::min);
        let mut l = Self { dims: d, values, to_voxel: to_world.inverse(), to_world, voxel, gradient: OnceLock::new() };
        l.smooth();
        l
    }

    /// ¼ ½ ¼ along each axis, over the voxels in the field.
    fn smooth(&mut self) {
        let d = self.dims;
        for stride in [1, d[0], d[0] * d[1]] {
            let n = if stride == 1 { d[0] } else if stride == d[0] { d[1] } else { d[2] };
            let src = &self.values;
            self.values = (0..src.len())
                .into_par_iter()
                .with_min_len(4096)
                .map(|q| {
                    let v = src[q];
                    if v.is_nan() {
                        return v;
                    }
                    let i = q / stride % n;
                    let (mut sum, mut w) = (2.0 * v, 2.0);
                    for near in [(i > 0).then(|| src[q - stride]), (i + 1 < n).then(|| src[q + stride])].into_iter().flatten().filter(|x| !x.is_nan()) {
                        sum += near;
                        w += 1.0;
                    }
                    sum / w
                })
                .collect();
        }
    }

    fn corner(&self, v: DVec3) -> Option<(usize, [f32; 3])> {
        let d = self.dims;
        if (0..3).any(|a| !(v[a] >= 0.0 && v[a] < d[a] as f64 - 1.0)) {
            return None;
        }
        let (i, j, k) = (v.x as usize, v.y as usize, v.z as usize);
        Some(((k * d[1] + j) * d[0] + i, [(v.x - i as f64) as f32, (v.y - j as f64) as f32, (v.z - k as f64) as f32]))
    }

    /// Trilinear value at voxel coordinates `v` of `field` (this level's values, or another
    /// image on its grid); `None` outside the field of view.
    fn at(&self, field: &[f32], v: DVec3) -> Option<f32> {
        let (q, [x, y, z]) = self.corner(v)?;
        let (sy, sz) = (self.dims[0], self.dims[0] * self.dims[1]);
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let row = |q: usize| l(field[q], field[q + 1], x);
        let r = l(l(row(q), row(q + sy), y), l(row(q + sz), row(q + sz + sy), y), z);
        (!r.is_nan()).then_some(r)
    }

    fn gradient(&self) -> &(Vec<[f32; 3]>, f32) {
        self.gradient.get_or_init(|| {
            let d = self.dims;
            // Voxel steps → world: rows of the inverse map's 3 × 3 part.
            let back = DMat3::from_mat4(self.to_voxel).transpose().as_mat3();
            let strides = [1, d[0], d[0] * d[1]];
            let grad: Vec<[f32; 3]> = (0..self.values.len())
                .into_par_iter()
                .with_min_len(4096)
                .map(|q| {
                    let ijk = [q % d[0], q / d[0] % d[1], q / strides[2]];
                    if (0..3).any(|a| ijk[a] == 0 || ijk[a] + 1 == d[a]) {
                        return [f32::NAN; 3];
                    }
                    let g = glam::Vec3::from_array(std::array::from_fn(|a| 0.5 * (self.values[q + strides[a]] - self.values[q - strides[a]])));
                    (back * g).to_array()
                })
                .collect();
            let sizes = grad.par_iter().filter(|g| !g[0].is_nan()).map(|g| (glam::Vec3::from_array(*g).length() as f64, 1usize)).reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let typical = (sizes.0 / sizes.1.max(1) as f64) as f32;
            (grad, typical.max(1e-9))
        })
    }

    fn gradient_at(&self, v: DVec3) -> Option<glam::Vec3> {
        let g = &self.gradient().0;
        let (q, [x, y, z]) = self.corner(v)?;
        let (sy, sz) = (self.dims[0], self.dims[0] * self.dims[1]);
        let at = |q: usize| glam::Vec3::from_array(g[q]);
        let row = |q: usize| at(q).lerp(at(q + 1), x);
        let r = row(q).lerp(row(q + sy), y).lerp(row(q + sz).lerp(row(q + sz + sy), y), z);
        (!r.is_nan()).then_some(r)
    }

    fn world_of(&self, q: usize, off: DVec3) -> DVec3 {
        let d = self.dims;
        self.to_world.transform_point3(DVec3::new((q % d[0]) as f64, (q / d[0] % d[1]) as f64, (q / (d[0] * d[1])) as f64) + off)
    }

    /// The values' `p` quantiles.
    fn quantiles<const N: usize>(&self, p: [f64; N]) -> [f32; N] {
        let mut v: Vec<f32> = self.values.iter().step_by((self.values.len() / 200_000).max(1)).copied().filter(|x| !x.is_nan()).collect();
        if v.is_empty() {
            return [0.0; N];
        }
        v.sort_by(f32::total_cmp);
        p.map(|p| v[((v.len() - 1) as f64 * p).round() as usize])
    }
}

/// Bins of each image's values, its 0.5th to 99.5th percentile.
const BINS: usize = 32;
/// Points sampled on each level, coarse to fine.
const POINTS: [usize; 3] = [3000, 10_000, 30_000];
/// Placements climbed on the coarsest level, then kept after each level.
const TRIED: [usize; 4] = [120, 24, 6, 4];
/// At least this share of the points must lie in the other scan.
const MIN_OVERLAP: f64 = 0.5;
/// The score of a placement with less.
const APART: f64 = -1e6;
/// The voxels vessels are looked for on (mm), and the diameters looked for.
const VESSEL_TOP: f64 = 0.9995;
const VESSEL_VOXEL: f64 = 1.5;
const VESSEL_MM: (f64, f64) = (3.0, 9.0);

/// Vesselness of a scan on its finest level's grid, blurred for each level.
struct VesselMap {
    grid: Level,
    blurred: [Vec<f32>; 3],
}

/// Two scans prepared for registering by any measure.
pub struct ImagePair {
    /// The scan sampled (the smaller field) and the one it is looked up in, coarse to fine.
    fixed: [Level; 3],
    moving: [Level; 3],
    /// The one sampled is scan 2.
    second_is_fixed: bool,
    /// The middle of the sampled field, and points spread over it (to tell placements apart).
    centre: DVec3,
    spread: Vec<DVec3>,
    /// Middles and centres of mass (fixed, moving).
    mass: [DVec3; 2],
    middle: DVec3,
    vessels: [OnceLock<VesselMap>; 2],
    /// How the scans' contrasts are spread ([`ImagePair::shows_only_vessels`]), scan 1 first.
    bulk: [f64; 2],
}

fn volume_mm3(l: &Level) -> f64 {
    l.values.iter().filter(|v| !v.is_nan()).count() as f64 * l.to_world.determinant().abs()
}

/// Centre of what stands out from the background, by its value.
fn centre_of_mass(l: &Level) -> DVec3 {
    let [lo, hi] = l.quantiles([0.02, 0.98]);
    let t = lo + 0.15 * (hi - lo);
    let (mut sum, mut w) = (DVec3::ZERO, 0.0);
    for (q, &v) in l.values.iter().enumerate().filter(|(_, v)| **v > t) {
        let x = (v.min(hi) - lo) as f64;
        sum += l.world_of(q, DVec3::ZERO) * x;
        w += x;
    }
    if w > 0.0 { sum / w } else { middle_of(l) }
}

fn middle_of(l: &Level) -> DVec3 {
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for (q, _) in l.values.iter().enumerate().filter(|(_, v)| !v.is_nan()) {
        let d = l.dims;
        let v = DVec3::new((q % d[0]) as f64, (q / d[0] % d[1]) as f64, (q / (d[0] * d[1])) as f64);
        (lo, hi) = (lo.min(v), hi.max(v));
    }
    l.to_world.transform_point3(if lo.x <= hi.x { (lo + hi) * 0.5 } else { DVec3::ZERO })
}

impl ImagePair {
    pub fn new(scan_1: &LoadedVolume, scan_2: &LoadedVolume, progress: Progress) -> Result<Self> {
        if scan_1.values.is_empty() || scan_2.values.is_empty() {
            bail!("an image is empty");
        }
        let fovs = [scan_1, scan_2].map(field_of_view);
        check(progress, 0.3)?;
        let fine = [(scan_1, &fovs[0]), (scan_2, &fovs[1])].map(|(v, f)| Level::new(v, f.as_ref(), 1.5));
        check(progress, 0.5)?;
        let sizes = [volume_mm3(&fine[0]), volume_mm3(&fine[1])];
        if sizes.iter().any(|&s| s <= 0.0) {
            bail!("an image holds one value only");
        }
        // The finest level's average width of the smaller field sets the coarsest's voxels.
        let second_is_fixed = sizes[1] <= sizes[0];
        let across = sizes[0].min(sizes[1]).cbrt();
        let coarse = (across / 22.0).clamp(3.0, 8.0);
        let mid = (coarse * 1.5).sqrt().max(1.5);
        let [f1, f2] = fine;
        let make = |v: &LoadedVolume, f: &Option<FieldOfView>, last: Level| [Level::new(v, f.as_ref(), coarse), Level::new(v, f.as_ref(), mid), last];
        let (a, b) = (make(scan_1, &fovs[0], f1), make(scan_2, &fovs[1], f2));
        check(progress, 0.95)?;
        let bulk = [&a, &b].map(|l| {
            let [lo, hi, top] = l[1].quantiles([0.02, 0.9, 0.9995]);
            let mid = l[1].quantiles([0.5])[0];
            (hi - lo) as f64 / ((top - mid) as f64).max(1e-9)
        });
        let (fixed, moving) = if second_is_fixed { (b, a) } else { (a, b) };
        let centre = middle_of(&fixed[0]);
        let held: Vec<usize> = (0..fixed[0].values.len()).filter(|&q| !fixed[0].values[q].is_nan()).collect();
        let far = held.iter().map(|&q| (fixed[0].world_of(q, DVec3::ZERO) - centre).length_squared()).sum::<f64>() / held.len().max(1) as f64;
        let r = far.sqrt();
        let spread = (0..8).map(|c| centre + DVec3::new(if c & 1 == 0 { -1.0 } else { 1.0 }, if c & 2 == 0 { -1.0 } else { 1.0 }, if c & 4 == 0 { -1.0 } else { 1.0 }) * r / 3f64.sqrt() * 1.2).collect();
        let mass = [centre_of_mass(&fixed[0]), centre_of_mass(&moving[0])];
        let middle = middle_of(&moving[0]);
        Ok(Self { fixed, moving, second_is_fixed, centre, spread, mass, middle, vessels: [OnceLock::new(), OnceLock::new()], bulk })
    }

    /// Whether scan 1 / scan 2 shows little but vessels (a subtracted angiogram): apart from its
    /// brightest voxels, it is one even grey.
    pub fn shows_only_vessels(&self) -> [bool; 2] {
        self.bulk.map(|b| b < 0.12)
    }

    fn vessel_map(&self, n: usize) -> &VesselMap {
        self.vessels[n].get_or_init(|| {
            let l = if n == 0 { &self.fixed[2] } else { &self.moving[2] };
            let [lo, mid] = l.quantiles([0.02, 0.5]);
            let fill = if self.bulk.iter().any(|b| *b < 0.12) { mid } else { lo };
            // The level's image, in the field's own axes.
            let axes = [l.to_world.x_axis, l.to_world.y_axis, l.to_world.z_axis].map(|a| a.truncate());
            let spacing = axes.map(|a| a.length());
            let geometry = Geometry::from_axes([l.dims[0], l.dims[1], l.dims[2], 1], spacing, axes.map(|a| a.normalize_or_zero()), l.to_world.w_axis.truncate());
            let vol = LoadedVolume::from_values("vessels", l.dims, l.values.iter().map(|&v| if v.is_nan() { fill } else { v }).collect(), geometry);
            let p = VesselParams { method: VesselMethod::Sato, min_diameter_mm: VESSEL_MM.0, max_diameter_mm: VESSEL_MM.1, scales: 3, ..Default::default() };
            let mut v = vesselness(&vol, &p, &|_| true).unwrap_or_else(|_| vec![0.0; vol.values.len()]);
            let mut top: Vec<f32> = v.iter().step_by((v.len() / 400_000).max(1)).copied().collect();
            top.sort_by(f32::total_cmp);
            let top = top[((top.len() - 1) as f64 * VESSEL_TOP) as usize].max(1e-9);
            v.iter_mut().zip(&l.values).for_each(|(v, x)| *v = if x.is_nan() { 0.0 } else { (*v / top).min(1.0) });
            let blur = |s: f64| {
                let b = crate::filter::gaussian(&v, l.dims, spacing.map(|h| s / h), &|_| true).unwrap_or_else(|_| v.clone());
                let top = b.par_iter().copied().reduce(|| 0.0, f32::max).max(1e-9);
                b.into_iter().map(|x| x / top).collect::<Vec<f32>>()
            };
            let blurred = [blur(5.0), blur(2.5), blur(1.0)];
            VesselMap { grid: Level { dims: l.dims, values: v, to_voxel: l.to_voxel, to_world: l.to_world, voxel: VESSEL_VOXEL, gradient: OnceLock::new() }, blurred }
        })
    }

    /// The largest distance between where two placements (fixed world → moving world) put the
    /// sampled field.
    fn apart(&self, a: &DMat4, b: &DMat4) -> f64 {
        self.spread.iter().map(|p| (a.transform_point3(*p) - b.transform_point3(*p)).length()).fold(0.0, f64::max)
    }

    /// The largest distance between where two placements of scan 2 (its world → scan 1's) put
    /// the shared field.
    pub fn poses_apart(&self, a: DMat4, b: DMat4) -> f64 {
        self.apart(&self.inner(a), &self.inner(b))
    }

    /// Scan 2's placement ↔ the map from the sampled scan's world to the other's.
    fn inner(&self, pose: DMat4) -> DMat4 {
        if self.second_is_fixed { pose } else { pose.inverse() }
    }

    fn sample(&self, l: usize, measure: Measure) -> Result<Samples<'_>> {
        let (f, m) = (&self.fixed[l], &self.moving[l]);
        let mut rng = Rng(0x5eed_2002_0000_0001 + l as u64);
        let mut points = Vec::new();
        let kind = match measure {
            Measure::Vessels => {
                let (a, b) = (self.vessel_map(0), self.vessel_map(1));
                let q: Vec<usize> = (0..a.grid.values.len()).filter(|&q| a.grid.values[q] > 0.3).collect();
                if q.len() < 50 {
                    bail!("no vessels stand out in one of the scans");
                }
                let n = (POINTS[l] / 2).min(q.len() * 2);
                let mut w = Vec::with_capacity(n);
                for _ in 0..n {
                    let q = q[(rng.next() % q.len() as u64) as usize];
                    points.push(a.grid.world_of(q, DVec3::ZERO));
                    w.push(a.grid.values[q]);
                }
                Kind::Vessels { weights: w, map: &b.grid, field: &b.blurred[l] }
            }
            Measure::Edges => {
                let (g, typical) = f.gradient();
                m.gradient();
                let size = |q: usize| glam::Vec3::from_array(g[q]).length_squared();
                let strong: Vec<usize> = (0..g.len()).filter(|&q| !g[q][0].is_nan() && size(q) > typical * typical).collect();
                if strong.len() < 50 {
                    bail!("one of the scans has no edges");
                }
                let mut normals = Vec::new();
                for _ in 0..POINTS[l].min(strong.len() * 2) {
                    let q = strong[(rng.next() % strong.len() as u64) as usize];
                    // (Between voxels: on them, the measure ripples with the grids.)
                    let d = f.dims;
                    let v = DVec3::new((q % d[0]) as f64, (q / d[0] % d[1]) as f64, (q / (d[0] * d[1])) as f64) + DVec3::new(rng.unit() - 0.5, rng.unit() - 0.5, rng.unit() - 0.5);
                    if let Some(g) = f.gradient_at(v) {
                        points.push(f.to_world.transform_point3(v));
                        normals.push(g / (g.length_squared() + typical * typical).sqrt());
                    }
                }
                if points.len() < 50 {
                    bail!("one of the scans has no edges");
                }
                Kind::Edges { normals }
            }
            _ => {
                let held: Vec<usize> = (0..f.values.len()).filter(|&q| !f.values[q].is_nan()).collect();
                let mut values = Vec::new();
                for _ in 0..POINTS[l].min(held.len() * 2) {
                    let q = held[(rng.next() % held.len() as u64) as usize];
                    let d = f.dims;
                    let v = DVec3::new((q % d[0]) as f64, (q / d[0] % d[1]) as f64, (q / (d[0] * d[1])) as f64) + DVec3::new(rng.unit() - 0.5, rng.unit() - 0.5, rng.unit() - 0.5) * 0.8;
                    let (v, x) = f.at(&f.values, v).map_or((v.round(), f.values[q]), |x| (v, x));
                    points.push(f.to_world.transform_point3(v));
                    values.push(x);
                }
                let [lo, hi] = f.quantiles([0.005, 0.995]);
                let scale = (BINS - 1) as f32 / (hi - lo).max(1e-9);
                let bins = values.iter().map(|v| ((v - lo) * scale).round().clamp(0.0, (BINS - 1) as f32) as u16).collect();
                let [lo, hi] = m.quantiles([0.005, 0.995]);
                Kind::Values { values, bins, lo, scale: (BINS - 1) as f32 / (hi - lo).max(1e-9), measure }
            }
        };
        let far = points.iter().map(|p| (*p - self.centre).length_squared()).sum::<f64>() / points.len() as f64;
        Ok(Samples { points, kind, moving: m, radius: far.sqrt().max(1.0) })
    }

    /// Register by `measure`, from scan 2 placed by `start` (its world → scan 1's).
    pub fn register(&self, measure: Measure, start: DMat4, p: &ImageParams, progress: Progress) -> Result<ImageFit> {
        let from = self.inner(start);
        let turn = |m: &DMat4| {
            let r = DMat3::from_mat4(*m) * DMat3::from_mat4(from).inverse();
            (((r.x_axis.x + r.y_axis.y + r.z_axis.z) / r.determinant().cbrt() - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees()
        };
        // A placement: `from`, the shift that lays one centre on the other, and parameters about
        // the sampled field's centre.
        let place = |x: &[f64], shift: DVec3| DMat4::from_translation(shift) * from * transform_of(x, self.centre, DVec3::ZERO);
        let coarse = self.sample(0, measure)?;
        check(progress, 0.1)?;
        let mut starts: Vec<(Vec<f64>, DVec3)> = Vec::new();
        if p.search {
            let turns = turns(p.max_turn_deg);
            let steps: Vec<f64> = (-2..=2).map(|k| k as f64 * 16.0).collect();
            let mut bases = vec![DVec3::ZERO];
            for (a, b) in [(self.centre, self.middle), (self.mass[0], self.mass[1])] {
                let s = b - from.transform_point3(a);
                if bases.iter().all(|x| (*x - s).length() > 8.0) {
                    bases.push(s);
                }
            }
            for b in bases {
                for t in &turns {
                    for x in &steps {
                        for y in &steps {
                            for z in &steps {
                                starts.push((vec![t.x, t.y, t.z, 0.0, 0.0, 0.0], b + DVec3::new(*x, *y, *z)));
                            }
                        }
                    }
                }
            }
        } else {
            starts.push((vec![0.0; 6], DVec3::ZERO));
            for a in 0..6 {
                for s in [-1.0, 1.0] {
                    let mut x = vec![0.0; 6];
                    x[a] = s * if a < 3 { 5f64.to_radians() } else { 5.0 };
                    starts.push((x, DVec3::ZERO));
                }
            }
        }
        let mut scored: Vec<(f64, usize)> = starts.par_iter().enumerate().map(|(n, (x, s))| (coarse.score(&place(x, *s)), n)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.retain(|s| s.0 > APART);
        if scored.is_empty() {
            bail!("the scans do not overlap: place scan 2 roughly first, or search everywhere");
        }
        check(progress, 0.3)?;
        let mut found: Vec<(f64, Vec<f64>, DVec3)> = scored.iter().take(TRIED[0]).map(|(s, n)| (*s, starts[*n].0.clone(), starts[*n].1)).collect();
        let mut fit = None;
        for l in 0..3 {
            let fresh = if l == 0 { None } else { Some(self.sample(l, measure)?) };
            let s = fresh.as_ref().unwrap_or(&coarse);
            let np = if l == 0 { 6 } else { p.motion.params() };
            let scales: Vec<f64> = (0..np).map(|k| if (3..6).contains(&k) { 1.0 } else { s.radius }).collect();
            let voxel = self.fixed[l].voxel.max(self.moving[l].voxel.min(self.fixed[l].voxel * 2.0));
            found = found
                .into_par_iter()
                .map(|(_, mut x, shift)| {
                    x.resize(np, 0.0);
                    let (_, best) = ascend(&|x: &[f64]| s.score(&place(x, shift)), &mut x, &scales, voxel, [40, 40, 80][l], &mut |_| Ok(()))?;
                    Ok((best, x, shift))
                })
                .collect::<Result<_>>()?;
            found.retain(|f| f.0 > APART && (!p.search || turn(&place(&f.1, f.2)) <= p.max_turn_deg + 10.0));
            found.sort_by(|a, b| b.0.total_cmp(&a.0));
            // One of each place.
            let mut kept: Vec<(f64, Vec<f64>, DVec3)> = Vec::new();
            for f in found {
                let at = place(&f.1, f.2);
                if kept.len() < TRIED[l + 1] && kept.iter().all(|k| self.apart(&place(&k.1, k.2), &at) > voxel.max(3.0)) {
                    kept.push(f);
                }
            }
            found = kept;
            if found.is_empty() {
                bail!("found no fit within {:.0}°", p.max_turn_deg);
            }
            check(progress, [0.55, 0.75, 1.0][l])?;
            if l == 2 {
                let best = place(&found[0].1, found[0].2);
                let floor = s.floor();
                let rival = found.iter().skip(1).map(|f| (f.0, place(&f.1, f.2))).find(|(_, m)| self.apart(m, &best) > 5.0).map(|(v, m)| Rival { pose: self.outer(m), share: ((v - floor) / (found[0].0 - floor).max(1e-12)).clamp(0.0, 1.0), apart_mm: self.apart(&m, &best) });
                fit = Some(ImageFit { measure, pose: self.outer(best), before: s.score(&from).max(floor), after: found[0].0, overlap: self.overlap(&best), rival });
            }
        }
        fit.ok_or_else(|| anyhow::anyhow!("found no fit"))
    }

    fn outer(&self, m: DMat4) -> DMat4 {
        if self.second_is_fixed { m } else { m.inverse() }
    }

    fn overlap(&self, m: &DMat4) -> f64 {
        let (f, g) = (&self.fixed[0], &self.moving[0]);
        let to = g.to_voxel * *m;
        let (mut inside, mut n) = (0usize, 0usize);
        for q in (0..f.values.len()).filter(|&q| !f.values[q].is_nan()) {
            n += 1;
            let v = to.transform_point3(f.world_of(q, DVec3::ZERO));
            inside += (0..3).all(|a| v[a] >= -0.5 && v[a] <= g.dims[a] as f64 - 0.5) as usize;
        }
        inside as f64 / n.max(1) as f64
    }
}

/// Turns up to `max` degrees, about 25° apart (rotation vectors would be the same; these are
/// the angles about R, A and S that [`transform_of`] takes).
fn turns(max: f64) -> Vec<DVec3> {
    let step = 25.0;
    let n = (max.clamp(0.0, 180.0) / step).ceil() as i32;
    let mut out = Vec::new();
    for a in -n..=n {
        for b in -n.min(3)..=n.min(3) {
            for c in -n..=n {
                let e = DVec3::new(a as f64, b as f64, c as f64) * step.to_radians();
                let r = DMat3::from_rotation_z(e.z) * DMat3::from_rotation_y(e.y) * DMat3::from_rotation_x(e.x);
                let angle = ((r.x_axis.x + r.y_axis.y + r.z_axis.z - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
                if angle <= max + 1e-6 && a.abs() * 25 <= 180 && c.abs() * 25 <= 180 {
                    out.push(e);
                }
            }
        }
    }
    out
}

enum Kind<'a> {
    Values { values: Vec<f32>, bins: Vec<u16>, lo: f32, scale: f32, measure: Measure },
    Edges { normals: Vec<glam::Vec3> },
    Vessels { weights: Vec<f32>, map: &'a Level, field: &'a [f32] },
}

/// Points of the sampled scan on one level, and what is needed to score a placement there.
struct Samples<'a> {
    points: Vec<DVec3>,
    kind: Kind<'a>,
    moving: &'a Level,
    /// Root mean square distance of the points from the centre (mm).
    radius: f64,
}

impl Samples<'_> {
    /// The measure for scans that have nothing to do with each other.
    fn floor(&self) -> f64 {
        match &self.kind {
            Kind::Values { measure: Measure::MutualInformation, .. } => 1.0,
            _ => 0.0,
        }
    }

    /// How well the scans fit placed by `t` (sampled world → the other's).
    fn score(&self, t: &DMat4) -> f64 {
        let n = self.points.len() as f64;
        match &self.kind {
            Kind::Values { values, bins, lo, scale, measure } => {
                let to = self.moving.to_voxel * *t;
                let looked = self.points.iter().enumerate().filter_map(|(q, p)| self.moving.at(&self.moving.values, to.transform_point3(*p)).map(|m| (q, ((m - lo) * scale).clamp(0.0, (BINS - 1) as f32))));
                match measure {
                    Measure::MutualInformation => {
                        let mut joint = [0.0f64; BINS * BINS];
                        for (q, m) in looked {
                            let b = (m as usize).min(BINS - 2);
                            let w = (m - b as f32) as f64;
                            joint[bins[q] as usize * BINS + b] += 1.0 - w;
                            joint[bins[q] as usize * BINS + b + 1] += w;
                        }
                        nmi(&joint, n)
                    }
                    _ => {
                        let mut s = [0.0f64; 6];
                        for (q, m) in looked {
                            let (f, m) = (values[q] as f64, m as f64);
                            for (s, x) in s.iter_mut().zip([1.0, f, m, f * f, m * m, f * m]) {
                                *s += x;
                            }
                        }
                        if s[0] < MIN_OVERLAP * n {
                            return APART;
                        }
                        let (vf, vm) = (s[3] - s[1] * s[1] / s[0], s[4] - s[2] * s[2] / s[0]);
                        (s[5] - s[1] * s[2] / s[0]) / (vf * vm).sqrt().max(1e-9)
                    }
                }
            }
            Kind::Edges { normals } => {
                let to = self.moving.to_voxel * *t;
                let back = DMat3::from_mat4(*t).transpose().as_mat3();
                let typical = self.moving.gradient().1;
                let (mut sum, mut all, mut seen) = (0.0f64, 0.0f64, 0.0f64);
                for (p, f) in self.points.iter().zip(normals) {
                    if let Some(g) = self.moving.gradient_at(to.transform_point3(*p)) {
                        let g = back * g;
                        sum += (f.dot(g).powi(2) / (g.length_squared() + typical * typical)) as f64;
                        all += f.length_squared() as f64;
                        seen += 1.0;
                    }
                }
                if seen < MIN_OVERLAP * n { APART } else { sum / all.max(1e-9) }
            }
            Kind::Vessels { weights, map, field } => {
                let to = map.to_voxel * *t;
                let (mut sum, mut all, mut seen) = (0.0f64, 0.0f64, 0.0f64);
                for (p, w) in self.points.iter().zip(weights) {
                    all += *w as f64;
                    if let Some(v) = map.at(field, to.transform_point3(*p)) {
                        sum += (w * v.sqrt()) as f64;
                        seen += 1.0;
                    }
                }
                if seen < MIN_OVERLAP * n { APART } else { sum / all.max(1e-9) }
            }
        }
    }
}

/// (H(A) + H(B)) / H(A, B) of a joint histogram of `n` points, those outside left out.
fn nmi(joint: &[f64; BINS * BINS], n: f64) -> f64 {
    let total: f64 = joint.iter().sum();
    if total < MIN_OVERLAP * n {
        return APART;
    }
    let (mut a, mut b, mut both) = ([0.0f64; BINS], [0.0f64; BINS], 0.0);
    let h = |p: f64| if p > 0.0 { -p * p.ln() } else { 0.0 };
    for i in 0..BINS {
        for j in 0..BINS {
            let p = joint[i * BINS + j] / total;
            a[i] += p;
            b[j] += p;
            both += h(p);
        }
    }
    (a.into_iter().map(h).sum::<f64>() + b.into_iter().map(h).sum::<f64>()) / both.max(1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::no_progress;

    fn capsule(p: DVec3, a: DVec3, b: DVec3) -> f64 {
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        (p - (a + (b - a) * t)).length()
    }

    /// 0 air, 1 skin, 2 bone, 3 brain, 4 fluid, 5 vein: a head without symmetry.
    fn tissue(p: DVec3) -> usize {
        let e = |s: f64| (p / DVec3::new(60.0 - s, 75.0 - s, 65.0 - s)).length();
        if e(0.0) > 1.0 {
            if [58.0, -58.0].iter().any(|x| capsule(p, DVec3::new(*x, 2.0, -12.0), DVec3::new(x * 1.12, -8.0, 4.0)) < 5.0) {
                return 1;
            }
            return if capsule(p, DVec3::new(4.0, 70.0, -20.0), DVec3::new(6.0, 86.0, -30.0)) < 9.0 { 1 } else { 0 };
        }
        let veins = [
            (DVec3::new(0.0, 35.0, 48.0), DVec3::new(0.0, -25.0, 52.0)),
            (DVec3::new(0.0, -25.0, 52.0), DVec3::new(2.0, -58.0, 5.0)),
            (DVec3::new(2.0, -58.0, 5.0), DVec3::new(42.0, -30.0, -8.0)),
            (DVec3::new(42.0, -30.0, -8.0), DVec3::new(32.0, -14.0, -36.0)),
            (DVec3::new(2.0, -58.0, 5.0), DVec3::new(-38.0, -34.0, -2.0)),
        ];
        if veins.iter().any(|(a, b)| capsule(p, *a, *b) < 3.6) {
            return 5;
        }
        if [(DVec3::new(18.0, 42.0, -32.0), 10.0), (DVec3::new(-22.0, 38.0, -30.0), 8.0), (DVec3::new(34.0, -4.0, -30.0), 6.0)].iter().any(|(c, r)| (p - *c).length() < *r) {
            return 0;
        }
        if e(4.0) > 1.0 {
            1
        } else if e(10.0 + 2.0 * (p.x * 0.07).sin() + 2.0 * (p.y * 0.05).cos()) > 1.0 || (p.z < -26.0 && p.y > 0.0) {
            2
        } else if (p - DVec3::new(8.0, 4.0, 8.0)).length() < 13.0 {
            4
        } else {
            3
        }
    }

    const MR: [f64; 6] = [5.0, 700.0, 80.0, 450.0, 150.0, 1000.0];
    const CT: [f64; 6] = [-1000.0, 10.0, 1100.0, 35.0, 5.0, 60.0];
    const DSA: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 900.0];

    /// The head as `values`, on a grid of `mm` voxels about the origin of the scan's world,
    /// which `to_head` takes to the head; `round`: a cone-beam field, padded with this.
    fn scan(dims: [usize; 3], mm: f64, values: [f64; 6], to_head: DMat4, noise: f64, round: Option<f64>) -> LoadedVolume {
        let half = DVec3::from_array(dims.map(|n| (n as f64 - 1.0) * 0.5 * mm));
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], [mm; 3], [DVec3::X, DVec3::Y, DVec3::Z], -half);
        let v = (0..dims.iter().product::<usize>())
            .into_par_iter()
            .map(|n| {
                let p = g.world(DVec3::new((n % dims[0]) as f64, (n / dims[0] % dims[1]) as f64, (n / (dims[0] * dims[1])) as f64));
                if let Some(pad) = round.filter(|_| p.truncate().length() > half.x + 0.5 * mm) {
                    return pad as f32;
                }
                // (The voxel's average, as a scanner's: sampled at its middle, edges move by half a voxel.)
                let part = |c: i32| DVec3::new((c & 1) as f64 - 0.5, (c >> 1 & 1) as f64 - 0.5, (c >> 2) as f64 - 0.5) * 0.5 * mm;
                let mean = (0..8).map(|c| values[tissue(to_head.transform_point3(p + part(c)))]).sum::<f64>() / 8.0;
                (mean + noise * (Rng(n as u64).unit() - 0.5)) as f32
            })
            .collect();
        LoadedVolume::from_values("head", dims, v, g)
    }

    fn mri() -> LoadedVolume {
        scan([68, 84, 72], 2.2, MR, DMat4::IDENTITY, 60.0, None)
    }

    fn turned(deg: f64, t: DVec3) -> DMat4 {
        DMat4::from_translation(t) * DMat4::from_axis_angle(DVec3::new(0.4, -0.3, 1.0).normalize(), deg.to_radians())
    }

    fn error(pair: &ImagePair, pose: DMat4, truth: DMat4) -> f64 {
        pair.poses_apart(pose, truth)
    }

    #[test]
    fn a_cone_beam_ct_is_placed_on_an_mri_by_edges_and_by_mutual_information() {
        let truth = turned(24.0, DVec3::new(9.0, -12.0, 6.0));
        let cbct = scan([62, 62, 54], 1.9, CT, truth, 150.0, Some(-1000.0));
        let mri = mri();
        let pair = ImagePair::new(&mri, &cbct, no_progress()).unwrap();
        assert_eq!(pair.shows_only_vessels(), [false, false]);
        for m in [Measure::Edges, Measure::MutualInformation] {
            let f = pair.register(m, DMat4::IDENTITY, &ImageParams::default(), no_progress()).unwrap();
            let e = error(&pair, f.pose, truth);
            eprintln!("{}: {e:.2} mm, {:.3} → {:.3}, overlap {:.2}, rival {:?}", m.label(), f.before, f.after, f.overlap, f.rival.map(|r| (r.share, r.apart_mm)));
            assert!(e < 1.5, "{m:?} {e}");
            assert!(f.after > f.before && f.overlap > 0.85);
            // The other way round (scan 1 the smaller) gives the inverse.
            let back = ImagePair::new(&cbct, &mri, no_progress()).unwrap();
            let g = back.register(m, DMat4::IDENTITY, &ImageParams::default(), no_progress()).unwrap();
            assert!(error(&back, g.pose, truth.inverse()) < 1.5);
            // Refining a rough placement only.
            let near = truth * turned(6.0, DVec3::new(4.0, -3.0, 5.0));
            let r = pair.register(m, near, &ImageParams { search: false, ..Default::default() }, no_progress()).unwrap();
            let e = error(&pair, r.pose, truth);
            assert!(e < 1.5, "{m:?} refined: {e}");
        }
    }

    #[test]
    fn an_angiogram_of_vessels_alone_is_placed_by_its_vessels() {
        let truth = turned(20.0, DVec3::new(-8.0, 6.0, 10.0));
        // Noisy, and with its background cut off to one value.
        for noise in [120.0, 0.0] {
            let dsa = scan([76, 76, 70], 1.8, DSA, truth, noise, Some(0.0));
            let pair = ImagePair::new(&mri(), &dsa, no_progress()).unwrap();
            assert_eq!(pair.shows_only_vessels(), [false, true]);
            let f = pair.register(Measure::Vessels, DMat4::IDENTITY, &ImageParams::default(), no_progress()).unwrap();
            let e = error(&pair, f.pose, truth);
            eprintln!("vessels (noise {noise}): {e:.2} mm, rival {:?}", f.rival.map(|r| (r.share, r.apart_mm)));
            assert!(e < 3.5, "{e}");
        }
    }

    #[test]
    fn scans_of_a_kind_are_placed_by_correlation_and_a_scale_is_found() {
        let truth = turned(12.0, DVec3::new(5.0, 7.0, -4.0)) * DMat4::from_scale(DVec3::splat(1.05));
        let again = scan([70, 80, 68], 2.0, MR.map(|v| v * 0.6 + 40.0), truth, 40.0, None);
        let pair = ImagePair::new(&mri(), &again, no_progress()).unwrap();
        for m in [Measure::Correlation, Measure::Edges] {
            let f = pair.register(m, DMat4::IDENTITY, &ImageParams { motion: Motion::Similarity, ..Default::default() }, no_progress()).unwrap();
            let scale = DMat3::from_mat4(f.pose).determinant().cbrt();
            let e = error(&pair, f.pose, truth);
            eprintln!("{}: {e:.2} mm, scale {scale:.4}, {:.3}", m.label(), f.after);
            assert!(e < 1.5 && (scale - 1.05).abs() < 0.01, "{m:?} {e} {scale}");
        }
    }

    #[test]
    fn the_field_of_view_is_found_only_where_there_is_one() {
        let v = scan([40, 40, 20], 3.0, CT, DMat4::IDENTITY, 100.0, Some(-2000.0));
        let f = field_of_view(&v).expect("a cylinder");
        assert_eq!(f.axis, 2);
        assert!(f.holds([20, 20, 10], v.dims) && f.holds([20, 3, 10], v.dims) && !f.holds([1, 1, 10], v.dims));
        assert!(field_of_view(&mri()).is_none(), "noise to the corners");
        // Its padding does not reach the levels.
        let l = Level::new(&v, Some(&f), 6.0);
        assert!(l.values.iter().filter(|x| !x.is_nan()).all(|&x| x > -1200.0) && l.values[0].is_nan());
    }

    #[test]
    fn what_cannot_be_registered_says_so() {
        let mri = mri();
        let flat = LoadedVolume::from_values("flat", [20, 20, 20], vec![7.0; 8000], Geometry::from_axes([20, 20, 20, 1], [4.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::splat(-38.0)));
        if let Ok(p) = ImagePair::new(&mri, &flat, no_progress()) {
            assert!([Measure::Edges, Measure::Vessels].iter().all(|m| p.register(*m, DMat4::IDENTITY, &ImageParams::default(), no_progress()).is_err()));
        }
        let cbct = scan([40, 40, 40], 2.5, CT, DMat4::IDENTITY, 50.0, None);
        let p = ImagePair::new(&mri, &cbct, no_progress()).unwrap();
        let away = DMat4::from_translation(DVec3::X * 900.0);
        let e = p.register(Measure::Edges, away, &ImageParams { search: false, ..Default::default() }, no_progress()).unwrap_err();
        assert!(e.to_string().contains("do not overlap"), "{e}");
        // Searching finds it from there: centre laid on centre.
        let f = p.register(Measure::Edges, away, &ImageParams::default(), no_progress()).unwrap();
        assert!(error(&p, f.pose, DMat4::IDENTITY) < 1.5);
        assert_eq!(p.register(Measure::Edges, DMat4::IDENTITY, &ImageParams::default(), &|_| false).unwrap_err().to_string(), "cancelled");
    }

    #[test]
    fn the_answer_does_not_depend_on_the_threads() {
        let cbct = scan([50, 50, 44], 2.3, CT, turned(10.0, DVec3::new(3.0, 2.0, -4.0)), 100.0, Some(-1000.0));
        let mri = mri();
        let run = || {
            let p = ImagePair::new(&mri, &cbct, no_progress()).unwrap();
            [Measure::Edges, Measure::MutualInformation].map(|m| p.register(m, DMat4::IDENTITY, &ImageParams { max_turn_deg: 25.0, ..Default::default() }, no_progress()).unwrap())
        };
        let one = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(run);
        assert_eq!(run(), one);
    }
}

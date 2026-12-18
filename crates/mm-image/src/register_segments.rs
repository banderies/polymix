//! Registration of two scans by segments of the same structure in each, for scans too unlike
//! to register by their values (T1 post-contrast MRI against an angiogram's cone-beam CT): the
//! moving scan's segment is placed onto the fixed scan's, rigidly or by an affine map.
//!
//! - Each segment gives points on its surface (the faces between its voxels and the voxels
//!   beside them outside it, at the scan's own resolution; the scan's edges are not surface)
//!   and its signed distance (mm, negative inside) in a box around it, on a block-averaged grid
//!   when that box would be large.
//! - A placement scores the mean, over the surface points of both segments that fall inside the
//!   other scan, of Geman–McClure's ρ(d) = d² / (d² + σ²), d being the point's distance from the
//!   other segment's surface. A scan sees nothing past its edges, so a vessel leaving one
//!   scan's field of view counts for nothing there; parts segmented in one scan alone (veins in
//!   the MRI, branches the injection did not fill) cost at most 1 per point however far they
//!   are, so they do not pull the placement.
//! - From the start given, translations within ± `search_mm` are tried on a grid (half the
//!   widest σ apart); then [`crate::register`]'s gradient ascent refines the placement while σ
//!   halves, from 8 × the finest σ (three quarters of the larger voxel, at least 0.5 mm) to it,
//!   rotations and the affine part acting about the moving segment's centre.

use crate::image::{check, Progress};
use crate::register::{affine_from_params, ascend, Motion, Rng};
use anyhow::{bail, Result};
use glam::{DMat4, DVec3};
use mm_segment::Mask;
use mm_volume::geometry::Geometry;
use rayon::prelude::*;

/// A segment of a scan: its voxels on the scan's grid (`mask.dims`, the scan's field of view),
/// placed in the world (RAS mm) by `geometry`.
#[derive(Clone, Copy)]
pub struct ScanSegment<'a> {
    pub mask: &'a Mask,
    pub geometry: &'a Geometry,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SegmentParams {
    pub motion: Motion,
    /// Translations tried around the start first: ± this many mm along each axis (0: none).
    pub search_mm: f64,
    /// Optimiser iterations per level.
    pub iterations: usize,
    /// Surface points of each segment used at the finest level.
    pub samples: usize,
}

impl Default for SegmentParams {
    fn default() -> Self {
        Self { motion: Motion::Rigid, search_mm: 0.0, iterations: 100, samples: 20_000 }
    }
}

/// How closely two segments' surfaces lie on each other: the distance (mm) of each surface
/// point from the other segment's surface, both ways, over the points inside the other scan.
/// Points further than the distance boxes reach count as that far (about 18 mm or more).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceFit {
    /// Points compared (of both segments).
    pub points: usize,
    pub median_mm: f64,
    pub mean_mm: f64,
    /// Share of the points within 1 mm of the other surface (0–1).
    pub within_1mm: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SegmentRegistration {
    /// The moving scan's world → the fixed scan's (RAS mm): where the moving scan lies in the
    /// fixed one's space.
    pub pose: DMat4,
    pub before: SurfaceFit,
    pub after: SurfaceFit,
    /// The translation the search chose (mm, in the fixed scan's world), before refining.
    pub searched: DVec3,
    /// Optimiser iterations at each level, coarse to fine.
    pub iterations: Vec<usize>,
}

/// Levels of σ, each half the one before.
const LEVELS: usize = 4;
/// Most voxels in a segment's distance box (larger boxes are block-averaged).
const DISTANCE_VOXELS: usize = 8_000_000;
/// Points of each segment scored in the search.
const SEARCH_POINTS: usize = 1500;
/// Points per chunk of a score's sums (summed in order, so a score does not depend on how the
/// work was shared out).
const CHUNK: usize = 1024;

/// A segment ready to be scored against.
struct Surface {
    /// World points on its surface, in an order whose every prefix is spread over all of it.
    points: Vec<DVec3>,
    /// World → the scan's voxel coordinates, and the scan's size (its field of view).
    to_voxel: DMat4,
    dims: [usize; 3],
    /// Signed distance from the surface (mm, negative inside) on a box of blocks of the grid.
    sd: Vec<f32>,
    sd_dims: [usize; 3],
    /// World → the box's voxel coordinates.
    to_sd: DMat4,
    /// The box's voxel size (mm, its coarsest axis).
    sd_mm: f64,
    /// The distance taken beyond the box.
    far: f32,
}

/// Voxel coordinates `v` lie within half a voxel of a grid of `dims`.
fn within(v: DVec3, dims: [usize; 3]) -> bool {
    (0..3).all(|a| v[a] >= -0.5 && v[a] <= dims[a] as f64 - 0.5)
}

impl Surface {
    /// `s` with up to `samples` surface points (shuffled by `seed`) and its distances up to
    /// `margin_mm` (and a little more) around it.
    fn new(s: ScanSegment, margin_mm: f64, samples: usize, seed: u64, progress: &dyn Fn(f32) -> Result<()>) -> Result<Self> {
        let (mask, g) = (s.mask, s.geometry);
        let dims = mask.dims;
        if mask.data.len() != dims.iter().product::<usize>() || g.dims[..3] != dims {
            bail!("a segment's grid is not its scan's");
        }
        let Some((lo, hi)) = mask.bounds() else { bail!("a segment is empty") };
        let to_world = g.matrix();
        let spacing = g.spacing;
        // The distance box: the segment and the margin around it, within the grid.
        let reach = [0, 1, 2].map(|a| (margin_mm / spacing[a].max(1e-6)).ceil() as usize + 2);
        let blo = [0, 1, 2].map(|a| lo[a].saturating_sub(reach[a]));
        let bhi = [0, 1, 2].map(|a| (hi[a] + reach[a]).min(dims[a] - 1));
        let bd = [0, 1, 2].map(|a| bhi[a] - blo[a] + 1);
        let f = (1..=bd.iter().copied().max().unwrap_or(1)).find(|&f| bd.iter().map(|&n| n.div_ceil(f)).product::<usize>() <= DISTANCE_VOXELS).unwrap_or(1);
        let cd = bd.map(|n| n.div_ceil(f));
        // A block is inside when at least half of its voxels are (any, if that leaves none).
        let share = |n: usize| {
            let (u, v, w) = (n % cd[0], (n / cd[0]) % cd[1], n / (cd[0] * cd[1]));
            let (mut inside, mut all) = (0usize, 0usize);
            for k in blo[2] + w * f..(blo[2] + (w + 1) * f).min(bhi[2] + 1) {
                for j in blo[1] + v * f..(blo[1] + (v + 1) * f).min(bhi[1] + 1) {
                    for i in blo[0] + u * f..(blo[0] + (u + 1) * f).min(bhi[0] + 1) {
                        all += 1;
                        inside += mask.get(i, j, k) as usize;
                    }
                }
            }
            (inside, all)
        };
        let count = cd.iter().product::<usize>();
        let mut inside: Vec<u8> = (0..count).into_par_iter().map(&share).map(|(i, a)| (i > 0 && 2 * i >= a) as u8).collect();
        if f > 1 && !inside.par_iter().any(|&i| i != 0) {
            inside = (0..count).into_par_iter().map(|n| (share(n).0 > 0) as u8).collect();
        }
        progress(0.3)?;
        let cs = spacing.map(|s| s * f as f64);
        // The surface lies half a voxel past the nearest voxel on its other side.
        let half = (cs[0] + cs[1] + cs[2]) / 6.0;
        let far = (margin_mm + half) as f32;
        let mut sd = vec![0.0f32; count];
        {
            let to_inside = mm_segment::ops::distance_sq(cd, &inside, cs);
            sd.par_iter_mut().zip(&to_inside).zip(&inside).for_each(|((o, &d), &i)| {
                if i == 0 {
                    *o = if d.is_finite() { (d.sqrt() - half).max(0.0) as f32 } else { far };
                }
            });
        }
        progress(0.6)?;
        {
            let outside: Vec<u8> = inside.par_iter().map(|&i| (i == 0) as u8).collect();
            let to_outside = mm_segment::ops::distance_sq(cd, &outside, cs);
            sd.par_iter_mut().zip(&to_outside).zip(&inside).for_each(|((o, &d), &i)| {
                if i != 0 {
                    *o = -(if d.is_finite() { (d.sqrt() - half).max(0.0) as f32 } else { far });
                }
            });
        }
        progress(0.85)?;
        // Block (u, v, w)'s centre is at voxel blo + f·(u, v, w) + (f − 1) / 2.
        let sd_to_world = to_world * DMat4::from_translation(DVec3::new(blo[0] as f64, blo[1] as f64, blo[2] as f64) + DVec3::splat((f as f64 - 1.0) * 0.5)) * DMat4::from_scale(DVec3::splat(f as f64));
        let points = surface_points(mask, lo, hi, &to_world, samples, seed)?;
        progress(1.0)?;
        Ok(Self { points, to_voxel: to_world.inverse(), dims, sd, sd_dims: cd, to_sd: sd_to_world.inverse(), sd_mm: cs.iter().copied().fold(0.0, f64::max), far })
    }

    /// World point `w` lies inside the scan.
    fn sees(&self, w: DVec3) -> bool {
        within(self.to_voxel.transform_point3(w), self.dims)
    }

    /// Signed distance (mm) of world point `w` from the surface: trilinear in the box, `far`
    /// beyond it.
    fn distance(&self, w: DVec3) -> f32 {
        let v = self.to_sd.transform_point3(w);
        let d = self.sd_dims;
        if !within(v, d) {
            return self.far;
        }
        let c = [0, 1, 2].map(|a| v[a].clamp(0.0, (d[a] - 1) as f64));
        let i0 = c.map(|x| x.floor() as usize);
        let i1 = [0, 1, 2].map(|a| (i0[a] + 1).min(d[a] - 1));
        let t = [0, 1, 2].map(|a| (c[a] - i0[a] as f64) as f32);
        let at = |i: usize, j: usize, k: usize| self.sd[(k * d[1] + j) * d[0] + i];
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let x00 = l(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), t[0]);
        let x10 = l(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), t[0]);
        let x01 = l(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), t[0]);
        let x11 = l(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), t[0]);
        l(l(x00, x10, t[1]), l(x01, x11, t[1]), t[2])
    }
}

/// The six faces of a voxel: the axis and the side.
const FACES: [(usize, i64); 6] = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)];

/// Up to `samples` points (world) on the faces between the mask's voxels (within `lo..=hi`) and
/// voxels of the grid beside them outside it: faces spread evenly over all of them in voxel
/// order, then shuffled (by `seed`) so that every prefix is spread too.
fn surface_points(mask: &Mask, lo: [usize; 3], hi: [usize; 3], to_world: &DMat4, samples: usize, seed: u64) -> Result<Vec<DVec3>> {
    let dims = mask.dims;
    // Calls `f` with each surface face of slice `k` (voxel, axis, side), in order.
    let faces = |k: usize, f: &mut dyn FnMut([usize; 3], usize, i64)| {
        for j in lo[1]..=hi[1] {
            for i in lo[0]..=hi[0] {
                if !mask.get(i, j, k) {
                    continue;
                }
                let v = [i, j, k];
                for (axis, side) in FACES {
                    let n = v[axis] as i64 + side;
                    if n < 0 || n >= dims[axis] as i64 {
                        continue;
                    }
                    let mut w = v;
                    w[axis] = n as usize;
                    if !mask.get(w[0], w[1], w[2]) {
                        f(v, axis, side);
                    }
                }
            }
        }
    };
    let counts: Vec<u64> = (lo[2]..=hi[2])
        .into_par_iter()
        .map(|k| {
            let mut n = 0u64;
            faces(k, &mut |_, _, _| n += 1);
            n
        })
        .collect();
    let total: u64 = counts.iter().sum();
    if total == 0 {
        bail!("a segment has no surface inside its scan (it fills the scan)");
    }
    let keep = (samples as u64).clamp(1, total);
    let firsts: Vec<u64> = counts.iter().scan(0u64, |s, &c| {
        let f = *s;
        *s += c;
        Some(f)
    }).collect();
    // Face number `o` (in voxel order) is kept when the running share of `keep` reaches a new
    // whole number there: `keep` faces in all, evenly spread.
    let kept = |o: u64| ((o as u128 + 1) * keep as u128 / total as u128) > (o as u128 * keep as u128 / total as u128);
    let mut points: Vec<DVec3> = (lo[2]..hi[2] + 1)
        .into_par_iter()
        .zip(firsts)
        .flat_map_iter(|(k, first)| {
            let (mut out, mut o) = (Vec::new(), first);
            faces(k, &mut |v, axis, side| {
                if kept(o) {
                    let mut p = DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
                    p[axis] += 0.5 * side as f64;
                    out.push(to_world.transform_point3(p));
                }
                o += 1;
            });
            out
        })
        .collect();
    let mut rng = Rng(seed);
    for i in (1..points.len()).rev() {
        points.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    Ok(points)
}

/// Σ ρ and the count over `from`'s first `n` points carried into `to`'s world by `map` that
/// lie inside `to`'s scan (ρ with σ² = `s2`).
fn half_score(from: &Surface, n: usize, to: &Surface, map: &DMat4, s2: f64) -> (f64, usize) {
    let parts: Vec<(f64, usize)> = from.points[..n.min(from.points.len())]
        .par_chunks(CHUNK)
        .map(|c| {
            let mut acc = (0.0f64, 0usize);
            for p in c {
                let q = map.transform_point3(*p);
                if to.sees(q) {
                    let d = to.distance(q) as f64;
                    acc.0 += d * d / (d * d + s2);
                    acc.1 += 1;
                }
            }
            acc
        })
        .collect();
    parts.into_iter().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// Score of `pose` (moving world → fixed world) over the first `n` points of each segment: −
/// the mean ρ of the points compared (−1 when fewer than 5 % of them lie in the other scan).
fn score(fixed: &Surface, moving: &Surface, pose: &DMat4, n: [usize; 2], sigma: f64) -> f64 {
    let s2 = sigma * sigma;
    let (a, ca) = half_score(fixed, n[0], moving, &pose.inverse(), s2);
    let (b, cb) = half_score(moving, n[1], fixed, pose, s2);
    if ca + cb < ((n[0] + n[1]) / 20).max(20) {
        return -1.0;
    }
    -(a + b) / (ca + cb) as f64
}

/// The distances of every point of each segment that lies in the other scan.
fn fit(fixed: &Surface, moving: &Surface, pose: &DMat4) -> SurfaceFit {
    let inverse = pose.inverse();
    let away = |from: &Surface, to: &Surface, map: &DMat4| -> Vec<f64> {
        from.points
            .par_iter()
            .filter_map(|p| {
                let q = map.transform_point3(*p);
                to.sees(q).then(|| to.distance(q).abs() as f64)
            })
            .collect()
    };
    let mut d = away(fixed, moving, &inverse);
    d.extend(away(moving, fixed, pose));
    if d.is_empty() {
        return SurfaceFit::default();
    }
    d.sort_by(f64::total_cmp);
    let n = d.len();
    let median = if n % 2 == 1 { d[n / 2] } else { 0.5 * (d[n / 2 - 1] + d[n / 2]) };
    SurfaceFit { points: n, median_mm: median, mean_mm: d.iter().sum::<f64>() / n as f64, within_1mm: d.iter().filter(|&&x| x <= 1.0).count() as f64 / n as f64 }
}

/// The finest σ for two scans: three quarters of the larger voxel (the cube root of its
/// volume), at least 0.5 mm.
fn finest_sigma(a: &Geometry, b: &Geometry) -> f64 {
    let voxel = |g: &Geometry| g.spacing.iter().product::<f64>().cbrt();
    (0.75 * voxel(a).max(voxel(b))).max(0.5)
}

/// Both segments ready to score, with the σ of each level (coarse to fine).
fn prepare(fixed: ScanSegment, moving: ScanSegment, samples: usize, progress: Progress, share: f32) -> Result<(Surface, Surface, [f64; LEVELS])> {
    let finest = finest_sigma(fixed.geometry, moving.geometry);
    let widest = finest * (1 << (LEVELS - 1)) as f64;
    let margin = 3.0 * widest;
    let f = Surface::new(fixed, margin, samples, 0x05ee_d5e9_0001, &|t| check(progress, share * 0.5 * t))?;
    let m = Surface::new(moving, margin, samples, 0x05ee_d5e9_0002, &|t| check(progress, share * (0.5 + 0.5 * t)))?;
    // Not finer than half the distance boxes' voxels.
    let floor = 0.5 * f.sd_mm.max(m.sd_mm);
    let sigmas = std::array::from_fn(|l| (finest * (1 << (LEVELS - 1 - l)) as f64).max(floor));
    Ok((f, m, sigmas))
}

/// How closely `moving`'s segment, placed by `pose` (its world → `fixed`'s), lies on `fixed`'s.
pub fn surface_fit(fixed: ScanSegment, moving: ScanSegment, pose: DMat4, progress: Progress) -> Result<SurfaceFit> {
    let (f, m, _) = prepare(fixed, moving, 50_000, progress, 1.0)?;
    Ok(fit(&f, &m, &pose))
}

/// Place `moving`'s segment onto `fixed`'s, starting from `start` (the moving scan's world →
/// the fixed scan's). `progress` gets the fraction done; returning `false` cancels.
pub fn register_segments(fixed: ScanSegment, moving: ScanSegment, start: DMat4, p: &SegmentParams, progress: Progress) -> Result<SegmentRegistration> {
    let samples = p.samples.max(SEARCH_POINTS);
    let (f, m, sigmas) = prepare(fixed, moving, samples, progress, 0.3)?;
    let before = fit(&f, &m, &start);
    if before.points == 0 && p.search_mm <= 0.0 {
        bail!("the segments' scans do not overlap where they are placed: move the second scan over the first (or search further)");
    }
    // Rotations and the affine part about the moving segment's centre, where it starts.
    let centre = m.points.iter().map(|q| start.transform_point3(*q)).sum::<DVec3>() / m.points.len().max(1) as f64;
    let pose_of = |x: &[f64]| affine_from_params(x, centre) * start;
    let mut x = vec![0.0f64; p.motion.params()];
    let mut searched = DVec3::ZERO;
    if p.search_mm > 0.0 {
        let k = ((p.search_mm / (0.5 * sigmas[0])).ceil() as i64).clamp(1, 12);
        let step = p.search_mm / k as f64;
        let n = [SEARCH_POINTS; 2];
        let shifts: Vec<DVec3> = (-k..=k).flat_map(|a| (-k..=k).flat_map(move |b| (-k..=k).map(move |c| DVec3::new(a as f64, b as f64, c as f64) * step))).collect();
        let scores: Vec<f64> = shifts
            .par_iter()
            .map(|t| {
                let mut y = x.clone();
                y[3..6].copy_from_slice(&t.to_array());
                score(&f, &m, &pose_of(&y), n, sigmas[0])
            })
            .collect();
        // The best; of equals the nearest.
        let best = (0..shifts.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(shifts[b].length().total_cmp(&shifts[a].length()))).unwrap_or(0);
        searched = shifts[best];
        x[3..6].copy_from_slice(&searched.to_array());
    }
    check(progress, 0.4)?;
    // A unit (scaled) step moves points about 1 mm: rotations and the affine part by the
    // segment's radius, translations in mm.
    let radius = {
        let n = m.points.len().max(1) as f64;
        (m.points.iter().map(|q| (start.transform_point3(*q) - centre).length_squared()).sum::<f64>() / n).sqrt().max(1.0)
    };
    let scales: Vec<f64> = (0..x.len()).map(|k| if (3..6).contains(&k) { 1.0 } else { radius }).collect();
    let mut runs = Vec::with_capacity(LEVELS);
    for (level, &sigma) in sigmas.iter().enumerate() {
        let points = (samples >> (LEVELS - 1 - level)).max(SEARCH_POINTS);
        let n = [points, points];
        let s = |x: &[f64]| score(&f, &m, &pose_of(x), n, sigma);
        let at = |it: usize| 0.4 + 0.6 * (level as f32 + it as f32 / p.iterations.max(1) as f32) / LEVELS as f32;
        let (it, _) = ascend(&s, &mut x, &scales, 0.5 * sigma, p.iterations, &mut |it| check(progress, at(it)))?;
        runs.push(it);
    }
    check(progress, 1.0)?;
    let pose = pose_of(&x);
    Ok(SegmentRegistration { pose, before, after: fit(&f, &m, &pose), searched, iterations: runs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::no_progress;
    use crate::register::params_of_affine;
    use glam::DMat3;

    /// Distance from `p` to the segment `a`–`b`.
    fn to_segment(p: DVec3, a: DVec3, b: DVec3) -> f64 {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        (a + ab * t - p).length()
    }

    /// A small arterial tree (world mm): a trunk, two branches and a thin one, off-centre and
    /// asymmetric so every turn shows, and an aneurysm's sac (a ball: both ends at its centre)
    /// at a bifurcation.
    const TREE: [([f64; 3], [f64; 3], f64); 7] = [
        ([2.0, -3.0, -30.0], [0.0, 0.0, 8.0], 2.4),
        ([0.0, 0.0, 8.0], [24.0, 6.0, 14.0], 1.6),
        ([0.0, 0.0, 8.0], [-6.0, 20.0, 18.0], 1.3),
        ([0.0, 0.0, 2.0], [4.0, -18.0, 4.0], 0.9),
        ([24.0, 6.0, 14.0], [30.0, 18.0, 4.0], 1.1),
        ([24.0, 6.0, 14.0], [32.0, -4.0, 20.0], 1.2),
        ([26.0, 6.5, 17.5], [26.0, 6.5, 17.5], 3.0),
    ];
    /// What the first scan shows besides: a vein and the other side's trunk (not in the second).
    const EXTRA: [([f64; 3], [f64; 3], f64); 2] = [([-28.0, -30.0, -30.0], [-20.0, 25.0, 5.0], 3.0), ([-26.0, -2.0, -30.0], [-24.0, 0.0, 10.0], 2.2)];

    fn inside(p: DVec3, tubes: &[([f64; 3], [f64; 3], f64)]) -> bool {
        tubes.iter().any(|(a, b, r)| to_segment(p, DVec3::from(*a), DVec3::from(*b)) <= *r)
    }

    /// A scan of `dims` voxels of `spacing` along `axes`, voxel 0 at `origin`, whose voxels are
    /// in the mask where `f` (of the world point) says.
    fn scan(dims: [usize; 3], spacing: [f64; 3], axes: [DVec3; 3], origin: DVec3, f: impl Fn(DVec3) -> bool + Sync) -> (Mask, Geometry) {
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], spacing, axes, origin);
        let m = g.matrix();
        let plane = dims[0] * dims[1];
        let data = (0..plane * dims[2]).into_par_iter().map(|n| f(m.transform_point3(DVec3::new((n % dims[0]) as f64, ((n / dims[0]) % dims[1]) as f64, (n / plane) as f64))) as u8).collect();
        (Mask { dims, data }, g)
    }

    /// The first scan: 1 mm, slices 1.4 mm, the whole tree and the extras.
    fn first() -> (Mask, Geometry) {
        let all: Vec<_> = TREE.iter().chain(&EXTRA).copied().collect();
        scan([90, 90, 64], [1.0, 1.0, 1.4], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-45.0, -45.0, -44.0), move |p| inside(p, &all))
    }

    /// The second scan: 0.4 mm voxels on turned axes, a 40 mm field of view over part of the
    /// tree, which `g` places in the first's world (the second scan's world point q shows the
    /// tree at g(q)).
    fn second(g: DMat4) -> (Mask, Geometry) {
        let q = glam::DQuat::from_axis_angle(DVec3::new(0.3, -0.5, 1.0).normalize(), 0.4);
        let axes = [q * DVec3::X, q * DVec3::Y, q * DVec3::Z];
        let n = 100;
        // Centred about (6, 2, 0) of the second scan's world.
        let origin = DVec3::new(6.0, 2.0, 0.0) - (axes[0] + axes[1] + axes[2]) * (0.4 * (n as f64 - 1.0) * 0.5);
        scan([n, n, n], [0.4; 3], axes, origin, move |p| inside(g.transform_point3(p), &TREE))
    }

    fn rigid(deg: f64, axis: DVec3, t: DVec3) -> DMat4 {
        DMat4::from_translation(t) * DMat4::from_axis_angle(axis.normalize(), deg.to_radians())
    }

    /// Largest distance between where `found` and `truth` put the vessels the second scan
    /// shows (points along the tree's axes, every 0.5 mm, inside its field of view).
    fn error_mm(found: DMat4, truth: DMat4) -> f64 {
        let (_, g) = second(DMat4::IDENTITY);
        let (to_voxel, back) = (g.matrix().inverse(), truth.inverse());
        let mut worst = 0.0f64;
        for (a, b, _) in TREE {
            let (a, b) = (DVec3::from(a), DVec3::from(b));
            let n = ((b - a).length() / 0.5).ceil().max(1.0) as usize;
            for k in 0..=n {
                let q = back.transform_point3(a + (b - a) * (k as f64 / n as f64));
                if within(to_voxel.transform_point3(q), [100; 3]) {
                    worst = worst.max((found.transform_point3(q) - truth.transform_point3(q)).length());
                }
            }
        }
        worst
    }

    #[test]
    fn a_partly_seen_tree_is_placed_from_a_rough_start() {
        let (fm, fg) = first();
        let truth = rigid(9.0, DVec3::new(0.2, 1.0, 0.4), DVec3::new(-5.0, 7.0, -4.0));
        let (mm, mg) = second(truth);
        let (fixed, moving) = (ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &mm, geometry: &mg });
        let start = std::time::Instant::now();
        // From where the scanners put them (8–12 mm off, turned 9°), with a search.
        let r = register_segments(fixed, moving, DMat4::IDENTITY, &SegmentParams { search_mm: 15.0, ..Default::default() }, no_progress()).unwrap();
        let err = error_mm(r.pose, truth);
        eprintln!("rigid: {err:.3} mm in {:.2?}, searched {:?}, iterations {:?}, fit {:?} → {:?}", start.elapsed(), r.searched, r.iterations, r.before, r.after);
        assert!(err < 0.35, "error {err:.3} mm");
        assert!(r.after.median_mm < 0.3 && r.after.within_1mm > 0.9 && r.before.median_mm > 2.0, "{:?} → {:?}", r.before, r.after);
        // Measured on its own, the fit is the same.
        let again = surface_fit(fixed, moving, r.pose, no_progress()).unwrap();
        assert!((again.median_mm - r.after.median_mm).abs() < 0.05, "{again:?}");
        // Without the search the rough start is too far for the finest levels alone, but a start
        // a few mm off is refined.
        let near = DMat4::from_translation(DVec3::new(2.0, -2.5, 1.5)) * truth;
        let r = register_segments(fixed, moving, near, &SegmentParams::default(), no_progress()).unwrap();
        assert!(error_mm(r.pose, truth) < 0.35, "from near: {:.3} mm", error_mm(r.pose, truth));
        assert_eq!(r.searched, DVec3::ZERO);
    }

    #[test]
    fn a_scale_is_recovered() {
        let (fm, fg) = first();
        // A cone-beam CT's calibration a little off: 4 % larger.
        let truth = rigid(4.0, DVec3::new(1.0, 0.0, 0.3), DVec3::new(2.0, -1.0, 1.0)) * DMat4::from_scale(DVec3::splat(1.04));
        let (mm, mg) = second(truth);
        let (fixed, moving) = (ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &mm, geometry: &mg });
        let run = |motion| register_segments(fixed, moving, DMat4::IDENTITY, &SegmentParams { motion, iterations: 200, ..Default::default() }, no_progress()).unwrap();
        let (r, s) = (run(Motion::Rigid), run(Motion::Similarity));
        let e = [&r, &s].map(|x| error_mm(x.pose, truth));
        let scale = DMat3::from_mat4(s.pose).determinant().cbrt();
        eprintln!("scaled 4 %: rigid {:.3} mm, rigid + scale {:.3} mm (scale {scale:.4}); median fits {:.3}, {:.3} mm", e[0], e[1], r.after.median_mm, s.after.median_mm);
        assert!((scale - 1.04).abs() < 0.01, "scale {scale}");
        assert!(e[1] < 0.3 && e[1] < 0.5 * e[0], "{e:?}");
        // (A full affine map fits these surfaces as closely but slides along the tubes, which
        // surfaces cannot tell: segments are registered rigidly, or with a scale.)
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads() {
        let (fm, fg) = first();
        let (mm, mg) = second(rigid(6.0, DVec3::new(0.0, 0.4, 1.0), DVec3::new(3.0, -2.0, 1.0)));
        let (fixed, moving) = (ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &mm, geometry: &mg });
        let p = SegmentParams { search_mm: 6.0, iterations: 20, samples: 6000, ..Default::default() };
        let many = register_segments(fixed, moving, DMat4::IDENTITY, &p, no_progress()).unwrap();
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| register_segments(fixed, moving, DMat4::IDENTITY, &p, no_progress()).unwrap());
        assert_eq!(many, one);
    }

    #[test]
    fn empty_or_unplaced_segments_are_refused() {
        let (fm, fg) = first();
        let empty = Mask::new(fm.dims);
        let r = register_segments(ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &empty, geometry: &fg }, DMat4::IDENTITY, &SegmentParams::default(), no_progress());
        assert!(r.unwrap_err().to_string().contains("empty"));
        // A second scan 500 mm away, with no search: nothing to compare.
        let (mm, mg) = second(DMat4::IDENTITY);
        let away = DMat4::from_translation(DVec3::new(500.0, 0.0, 0.0));
        let r = register_segments(ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &mm, geometry: &mg }, away, &SegmentParams::default(), no_progress());
        assert!(r.unwrap_err().to_string().contains("do not overlap"));
        // Cancelled.
        let r = register_segments(ScanSegment { mask: &fm, geometry: &fg }, ScanSegment { mask: &mm, geometry: &mg }, DMat4::IDENTITY, &SegmentParams::default(), &|f| f < 0.5);
        assert!(r.unwrap_err().to_string().contains("cancelled"));
    }

    #[test]
    fn surface_points_lie_on_the_surface_and_spread() {
        // A ball of radius 6 mm in 0.5 mm voxels: its face points lie within half a voxel of
        // the sphere, all round it (the first hundred too).
        let (m, g) = scan([60, 60, 60], [0.5; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::splat(-14.75), |p| p.length() <= 6.0);
        let (lo, hi) = m.bounds().unwrap();
        let pts = surface_points(&m, lo, hi, &g.matrix(), 2000, 7).unwrap();
        assert_eq!(pts.len(), 2000);
        assert!(pts.iter().all(|p| (p.length() - 6.0).abs() < 0.45), "{:?}", pts.iter().map(|p| p.length()).fold((f64::MAX, 0.0f64), |a, l| (a.0.min(l), a.1.max(l))));
        let mean = pts[..100].iter().sum::<DVec3>() / 100.0;
        assert!(mean.length() < 1.5, "the first points cluster at {mean:?}");
        // The signed distance: about −6 at the centre, 0 on the surface, + outside.
        let s = Surface::new(ScanSegment { mask: &m, geometry: &g }, 3.0, 500, 1, &|_| Ok(())).unwrap();
        // (Deep inside, the staircase of a voxelised ball shortens distances along diagonals by
        // up to about a voxel; near the surface, which is what is scored, they are close.)
        assert!((s.distance(DVec3::ZERO) + 6.0).abs() < 0.8, "{}", s.distance(DVec3::ZERO));
        for p in [DVec3::new(6.0, 0.0, 0.0), DVec3::splat(6.0 / 3f64.sqrt()), DVec3::new(0.0, -4.2, 4.2)] {
            assert!(s.distance(p).abs() < 0.3, "{p:?}: {}", s.distance(p));
        }
        assert!((s.distance(DVec3::new(0.0, 8.0, 0.0)) - 2.0).abs() < 0.3);
        assert!((s.distance(DVec3::new(0.0, 0.0, 4.5)) + 1.5).abs() < 0.3);
        // Beyond the box (the ball and 3 mm, and two voxels): far.
        assert_eq!(s.distance(DVec3::new(0.0, 0.0, 11.5)), s.far);
    }

    #[test]
    fn affine_parameters_round_trip() {
        let c = DVec3::new(12.0, -40.0, 7.0);
        let rigid = rigid(23.0, DVec3::new(0.4, -1.0, 0.2), DVec3::new(-30.0, 120.0, 4.5));
        let x = params_of_affine(rigid, c);
        assert!(x[6..].iter().all(|v| v.abs() < 1e-12), "{x:?}");
        assert!(affine_from_params(&x[..6], c).abs_diff_eq(rigid, 1e-9));
        let affine = rigid * DMat4::from_scale(DVec3::new(1.05, 0.97, 1.01)) * DMat4::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.04, 1.0, 0.0, 0.0, -0.02, 0.03, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let y = params_of_affine(affine, c);
        assert!(affine_from_params(&y, c).abs_diff_eq(affine, 1e-9));
        // The translation is where the centre goes.
        assert!(DVec3::new(y[3], y[4], y[5]).abs_diff_eq(affine.transform_point3(c) - c, 1e-9));
    }
}

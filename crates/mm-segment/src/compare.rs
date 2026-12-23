//! Two lumens compared along a centerline. At stations every `step_mm` along a branch of the
//! reference's centerline, the plane across the branch (placed as [`crate::cross_sections`]
//! places it) cuts both lumens, and each cut is measured the same way: area, equivalent /
//! smallest / largest diameter, centroid, and the distance from the station to the wall along
//! rays every few degrees around it.
//!
//! A lumen is a mask on its own grid, placed in the reference's world by a transform (another
//! scan of the patient lined up by registration), or a closed surface mesh. So one tool
//! measures a segmentation against a gold-standard scan's, one operator against another (or
//! the same operator twice), a mesh against the mask it was made from, and a printed model's
//! scan against its file. Masks are cut as Cross-sections cuts them (trilinear, inside at 0.5,
//! the piece connected to the station), so neither is resampled onto the other's grid.

use crate::centerline::{hull, mask_on, piece, places, stenosis, trilinear, widths, Branch, CrossSection};
use crate::mask::Mask;
use glam::{DMat4, DVec2, DVec3};
use mm_core::{Bvh, Mesh, Plane};
use mm_volume::geometry::Geometry;
use rayon::prelude::*;

/// A lumen to compare.
pub enum Lumen<'a> {
    /// A mask on its grid. `world` maps the reference's RAS (mm) to this grid's RAS: the
    /// identity for a mask of the same scan, a registration's transform (fixed → moving) for
    /// another scan.
    Mask { mask: &'a Mask, geometry: &'a Geometry, world: DMat4 },
    /// A closed surface, its vertices in the reference's RAS (mm), with a BVH of it.
    Mesh { mesh: &'a Mesh, bvh: &'a Bvh },
}

impl Lumen<'_> {
    /// Smallest and largest voxel size of a mask's grid.
    fn spacing(&self) -> Option<(f64, f64)> {
        match self {
            Lumen::Mask { geometry, .. } => Some((geometry.spacing.iter().copied().fold(f64::INFINITY, f64::min), geometry.spacing.iter().copied().fold(0.0, f64::max))),
            Lumen::Mesh { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompareParams {
    /// Distance between stations along the branch, mm (default 0.5).
    pub step_mm: f64,
    /// Rays around each station (default 36: every 10°).
    pub rays: usize,
}

impl Default for CompareParams {
    fn default() -> Self {
        Self { step_mm: 0.5, rays: 36 }
    }
}

/// One lumen cut by a station's plane.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub area_mm2: f64,
    /// Diameter of a circle of the same area.
    pub equivalent_diameter_mm: f64,
    /// Smallest and largest caliper width.
    pub min_diameter_mm: f64,
    pub max_diameter_mm: f64,
    /// Area centroid, RAS mm (`None` when the cut is empty).
    pub centroid: Option<[f64; 3]>,
    /// From the station to the wall along each ray, mm: NaN where the station lies outside
    /// the lumen, or the wall is out of reach.
    pub radii_mm: Vec<f64>,
}

impl Cut {
    fn empty(rays: usize) -> Self {
        Self { area_mm2: 0.0, equivalent_diameter_mm: 0.0, min_diameter_mm: 0.0, max_diameter_mm: 0.0, centroid: None, radii_mm: vec![f64::NAN; rays] }
    }

    pub fn is_empty(&self) -> bool {
        self.area_mm2 <= 0.0
    }
}

/// Both lumens cut at one place along the reference's centerline.
#[derive(Clone, Debug, PartialEq)]
pub struct Station {
    /// Along the branch from its first point, mm.
    pub distance_mm: f64,
    /// The station (on the reference's centerline), RAS mm.
    pub ras: [f64; 3],
    /// The plane's normal (the branch's direction), RAS.
    pub normal: [f64; 3],
    /// Ray 0's direction (RAS unit vector): toward the head as far as the plane allows, or
    /// toward the front where the plane is nearly level. Ray k is turned 360·k/n degrees from
    /// it toward `normal × up`.
    pub up: [f64; 3],
    /// The reference centerline's inscribed radius here, mm.
    pub radius_mm: f64,
    pub reference: Cut,
    pub test: Cut,
}

impl Station {
    /// The direction of ray `k` of `n` (RAS unit vector).
    pub fn ray(&self, k: usize, n: usize) -> DVec3 {
        let (u, n_) = (DVec3::from(self.up), DVec3::from(self.normal));
        let v = n_.cross(u);
        let a = std::f64::consts::TAU * k as f64 / n.max(1) as f64;
        u * a.cos() + v * a.sin()
    }

    /// Distance between the two cuts' centroids, mm.
    pub fn centre_offset_mm(&self) -> Option<f64> {
        Some((DVec3::from(self.test.centroid?) - DVec3::from(self.reference.centroid?)).length())
    }

    /// Both cuts have a lumen.
    pub fn both(&self) -> bool {
        !self.reference.is_empty() && !self.test.is_empty()
    }
}

/// The plane's axes: toward the head (superior) as far as the plane allows, or the front
/// (anterior) where the plane is nearly level; and `normal ×` that.
pub(crate) fn plane_axes(normal: DVec3) -> (DVec3, DVec3) {
    let s = DVec3::Z - normal * normal.z;
    let u = if s.length() > 0.3 { s } else { DVec3::Y - normal * normal.y };
    let u = u.normalize_or(normal.any_orthonormal_vector());
    (u, normal.cross(u))
}

/// The patient direction `d` (RAS) points to most: R, L, A, P, S or I.
pub fn direction(d: DVec3) -> char {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        if d.x >= 0.0 { 'R' } else { 'L' }
    } else if a.y >= a.z {
        if d.y >= 0.0 { 'A' } else { 'P' }
    } else if d.z >= 0.0 {
        'S'
    } else {
        'I'
    }
}

/// A mask cut by the plane through `centre` spanned by `u`, `v` ([`piece`]), with the
/// distance to the wall along `rays` rays (where the trilinear mask falls below 0.5).
#[allow(clippy::too_many_arguments)]
fn cut_mask(mask: &Mask, to_voxel: &DMat4, centre: DVec3, u: DVec3, v: DVec3, cell: f64, limit: f64, seek: f64, rays: usize) -> Cut {
    let Some(p) = piece(mask, to_voxel, centre, u, v, cell, limit, seek) else { return Cut::empty(rays) };
    let area = p.cells as f64 * cell * cell;
    let (min, max) = p.widths(cell);
    let c = p.centroid(cell);
    let on = mask_on(mask);
    let value = |q: DVec3| trilinear(to_voxel.transform_point3(q), &on);
    let start = value(centre);
    let step = 0.5 * cell;
    let radii = (0..rays)
        .map(|k| {
            if start < 0.5 {
                return f64::NAN;
            }
            let a = std::f64::consts::TAU * k as f64 / rays as f64;
            let d = u * a.cos() + v * a.sin();
            let (mut t, mut f) = (0.0, start);
            while t < limit {
                let next = value(centre + d * (t + step));
                if next < 0.5 {
                    return t + step * (f - 0.5) / (f - next);
                }
                t += step;
                f = next;
            }
            f64::NAN
        })
        .collect();
    Cut {
        area_mm2: area,
        equivalent_diameter_mm: 2.0 * (area / std::f64::consts::PI).sqrt(),
        min_diameter_mm: min,
        max_diameter_mm: max,
        centroid: Some((centre + u * c.x + v * c.y).to_array()),
        radii_mm: radii,
    }
}

/// Whether the closed polygon given by `segments` (plane coordinates) holds the origin.
fn holds_origin(segments: &[[DVec2; 2]]) -> bool {
    // Crossings of the half-line along +x.
    let mut inside = false;
    for &[p, q] in segments {
        if (p.y > 0.0) != (q.y > 0.0) {
            let x = p.x + (q.x - p.x) * (0.0 - p.y) / (q.y - p.y);
            if x > 0.0 {
                inside = !inside;
            }
        }
    }
    inside
}

/// Distance from the origin along `d` to the first of `segments` it meets.
fn ray_hit(segments: &[[DVec2; 2]], d: DVec2) -> f64 {
    let mut best = f64::NAN;
    for &[p, q] in segments {
        let e = q - p;
        let den = d.perp_dot(e);
        if den.abs() < 1e-15 {
            continue;
        }
        // origin + t d = p + s e
        let t = p.perp_dot(e) / den;
        let s = p.perp_dot(d) / den;
        if t > 0.0 && (-1e-12..=1.0 + 1e-12).contains(&s) && (best.is_nan() || t < best) {
            best = t;
        }
    }
    best
}

/// A mesh cut by the plane through `centre` perpendicular to `normal`: the closed curve
/// around the centre (the smallest, if nested), else the nearest one within `seek` mm.
#[allow(clippy::too_many_arguments)]
fn cut_mesh(mesh: &Mesh, bvh: &Bvh, snap: f64, centre: DVec3, normal: DVec3, u: DVec3, v: DVec3, limit: f64, seek: f64, rays: usize) -> Cut {
    let curves = mm_edit::cut::local_intersection_curves_with(mesh, bvh, Plane::from_point_normal(centre, normal), centre, limit, snap);
    let to2 = |p: DVec3| DVec2::new((p - centre).dot(u), (p - centre).dot(v));
    let flat: Vec<(f64, DVec3, Vec<[DVec2; 2]>)> = curves.into_iter().filter(|c| c.closed && c.area > 0.0).map(|c| (c.area, c.centroid, c.segments.iter().map(|s| [to2(s[0]), to2(s[1])]).collect())).collect();
    let around = flat.iter().filter(|c| holds_origin(&c.2)).min_by(|a, b| a.0.total_cmp(&b.0));
    let distance = |segs: &[[DVec2; 2]]| {
        segs.iter()
            .map(|&[p, q]| {
                let e = q - p;
                let t = if e.length_squared() > 0.0 { (-p.dot(e) / e.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
                (p + e * t).length()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let chosen = around.or_else(|| flat.iter().map(|c| (distance(&c.2), c)).filter(|(d, _)| *d <= seek).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1));
    let Some((area, centroid, segs)) = chosen else { return Cut::empty(rays) };
    let (min, max) = widths(&hull(segs.iter().flat_map(|s| [s[0], s[1]]).collect()));
    let radii = (0..rays)
        .map(|k| {
            if around.is_none() {
                return f64::NAN;
            }
            let a = std::f64::consts::TAU * k as f64 / rays as f64;
            ray_hit(segs, DVec2::new(a.cos(), a.sin()))
        })
        .collect();
    Cut {
        area_mm2: *area,
        equivalent_diameter_mm: 2.0 * (area / std::f64::consts::PI).sqrt(),
        min_diameter_mm: min,
        max_diameter_mm: max,
        centroid: Some(centroid.to_array()),
        radii_mm: radii,
    }
}

/// Cut `reference` and `test` at stations every `p.step_mm` along `branch` (a branch of the
/// reference's centerline, RAS). The masks are sampled on cells a quarter of the finer grid's
/// smallest voxel; each cut reaches 6 radii from the station (at least the radius + 5 mm).
pub fn compare(reference: &Lumen, test: &Lumen, branch: &Branch, p: &CompareParams) -> Vec<Station> {
    let spacings: Vec<(f64, f64)> = [reference, test].iter().filter_map(|l| l.spacing()).collect();
    let smallest = spacings.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let largest = spacings.iter().map(|s| s.1).fold(0.0, f64::max);
    // A mesh against a mesh: half-millimetre cells (not used) and seek.
    let (smallest, largest) = if smallest.is_finite() { (smallest, largest) } else { (0.5, 0.5) };
    let cell = 0.25 * smallest;
    let rays = p.rays.max(4);
    let step = if p.step_mm > 0.0 { p.step_mm } else { smallest };
    let prepared = |l: &Lumen| match l {
        Lumen::Mask { geometry, world, .. } => (Some(geometry.matrix().inverse() * *world), 0.0),
        Lumen::Mesh { mesh, .. } => (None, mm_edit::cut::snap_distance(mesh)),
    };
    let (rp, tp) = (prepared(reference), prepared(test));
    let cut = |l: &Lumen, prep: &(Option<DMat4>, f64), centre: DVec3, normal: DVec3, u: DVec3, v: DVec3, limit: f64| match (l, prep) {
        (Lumen::Mask { mask, .. }, (Some(to_voxel), _)) => cut_mask(mask, to_voxel, centre, u, v, cell, limit, largest, rays),
        (Lumen::Mesh { mesh, bvh }, (_, snap)) => cut_mesh(mesh, bvh, *snap, centre, normal, u, v, limit, largest, rays),
        _ => Cut::empty(rays),
    };
    places(branch, step, smallest)
        .into_par_iter()
        .map(|pl| {
            let (u, v) = plane_axes(pl.normal);
            let limit = (6.0 * pl.radius).max(pl.radius + 5.0);
            Station {
                distance_mm: pl.s,
                ras: pl.centre.to_array(),
                normal: pl.normal.to_array(),
                up: u.to_array(),
                radius_mm: pl.radius,
                reference: cut(reference, &rp, pl.centre, pl.normal, u, v, limit),
                test: cut(test, &tp, pl.centre, pl.normal, u, v, limit),
            }
        })
        .collect()
}

/// Stations at least the reference's radius (and half a millimetre) from either end of the
/// branch: where a vessel leaves the image or its centerline stops, the end cuts are cut short.
pub fn away_from_ends(stations: &[Station]) -> Vec<bool> {
    let length = stations.last().map_or(0.0, |s| s.distance_mm);
    stations.iter().map(|s| {
        let r = s.radius_mm.max(0.5);
        s.distance_mm >= r && length - s.distance_mm >= r
    }).collect()
}

/// Mean and SD of a set of differences (test − reference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Agreement {
    pub n: usize,
    pub mean: f64,
    /// Sample standard deviation (0 for one value).
    pub sd: f64,
}

impl Agreement {
    pub fn of(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let v: Vec<f64> = values.into_iter().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        let sd = if n > 1 { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt() } else { 0.0 };
        Some(Self { n, mean, sd })
    }

    /// Bland–Altman 95% limits of agreement: mean ± 1.96 SD.
    pub fn limits(&self) -> (f64, f64) {
        (self.mean - 1.96 * self.sd, self.mean + 1.96 * self.sd)
    }
}

/// What a comparison found, over the stations used.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Summary {
    /// Stations used where both lumens were cut.
    pub compared: usize,
    /// Stations left out (by the caller: ends, ranges excluded).
    pub left_out: usize,
    /// Stations used where the reference or the test had no lumen.
    pub reference_empty: usize,
    pub test_empty: usize,
    /// Stations compared whose point lies outside the test's lumen (its distances to the wall
    /// unmeasured there). Many of them suggest the transform is off or the wrong way round.
    pub off_test: usize,
    /// Test − reference, per station: equivalent diameter (mm), area (mm²), and area relative
    /// to the reference's (%).
    pub diameter: Option<Agreement>,
    pub area: Option<Agreement>,
    pub area_percent: Option<Agreement>,
    /// Test − reference distance to the wall (mm), over every ray of every station compared,
    /// and by the patient direction each ray points to most (R, L, A, P, S, I).
    pub radial: Option<Agreement>,
    pub by_direction: Vec<(char, Agreement)>,
    /// Distance between the two cuts' centroids, mm: mean and largest.
    pub centre_offset: Option<(f64, f64)>,
    /// Each lumen's narrowest station by [`stenosis`] (station index, narrowing %), and its
    /// smallest area (station index).
    pub reference_narrowest: Option<(usize, f64)>,
    pub test_narrowest: Option<(usize, f64)>,
    pub reference_smallest: Option<usize>,
    pub test_smallest: Option<usize>,
}

/// Summarise the stations where `used` is set (all when it is shorter).
pub fn summarise(stations: &[Station], used: &[bool]) -> Summary {
    let rays = stations.first().map_or(0, |s| s.reference.radii_mm.len());
    let take: Vec<usize> = (0..stations.len()).filter(|&i| used.get(i).copied().unwrap_or(true)).collect();
    let both: Vec<usize> = take.iter().copied().filter(|&i| stations[i].both()).collect();
    let mut s = Summary {
        compared: both.len(),
        left_out: stations.len() - take.len(),
        reference_empty: take.iter().filter(|&&i| stations[i].reference.is_empty()).count(),
        test_empty: take.iter().filter(|&&i| stations[i].test.is_empty()).count(),
        off_test: both.iter().filter(|&&i| stations[i].test.radii_mm.iter().all(|r| r.is_nan())).count(),
        ..Default::default()
    };
    s.diameter = Agreement::of(both.iter().map(|&i| stations[i].test.equivalent_diameter_mm - stations[i].reference.equivalent_diameter_mm));
    s.area = Agreement::of(both.iter().map(|&i| stations[i].test.area_mm2 - stations[i].reference.area_mm2));
    s.area_percent = Agreement::of(both.iter().map(|&i| 100.0 * (stations[i].test.area_mm2 / stations[i].reference.area_mm2 - 1.0)));
    let mut by: Vec<(char, Vec<f64>)> = "RLAPSI".chars().map(|c| (c, Vec::new())).collect();
    let mut all = Vec::new();
    for &i in &both {
        let st = &stations[i];
        for k in 0..rays {
            let d = st.test.radii_mm[k] - st.reference.radii_mm[k];
            if d.is_finite() {
                all.push(d);
                let c = direction(st.ray(k, rays));
                if let Some(b) = by.iter_mut().find(|b| b.0 == c) {
                    b.1.push(d);
                }
            }
        }
    }
    s.radial = Agreement::of(all);
    s.by_direction = by.into_iter().filter_map(|(c, v)| Agreement::of(v).map(|a| (c, a))).collect();
    let offsets: Vec<f64> = both.iter().filter_map(|&i| stations[i].centre_offset_mm()).collect();
    if !offsets.is_empty() {
        s.centre_offset = Some((offsets.iter().sum::<f64>() / offsets.len() as f64, offsets.iter().copied().fold(0.0, f64::max)));
    }
    // Narrowest and smallest of each, over the stations used.
    let sections = |test: bool| -> Vec<CrossSection> {
        take.iter()
            .map(|&i| {
                let st = &stations[i];
                let c = if test { &st.test } else { &st.reference };
                CrossSection {
                    distance_mm: st.distance_mm,
                    ras: st.ras,
                    normal: st.normal,
                    area_mm2: c.area_mm2,
                    equivalent_diameter_mm: c.equivalent_diameter_mm,
                    min_diameter_mm: c.min_diameter_mm,
                    max_diameter_mm: c.max_diameter_mm,
                    radius_mm: st.radius_mm,
                }
            })
            .collect()
    };
    let smallest = |cs: &[CrossSection]| (0..cs.len()).filter(|&k| cs[k].area_mm2 > 0.0).min_by(|&a, &b| cs[a].area_mm2.total_cmp(&cs[b].area_mm2)).map(|k| take[k]);
    let (rs, ts) = (sections(false), sections(true));
    s.reference_narrowest = stenosis(&rs).map(|(k, pct)| (take[k], pct));
    s.test_narrowest = stenosis(&ts).map(|(k, pct)| (take[k], pct));
    s.reference_smallest = smallest(&rs);
    s.test_smallest = smallest(&ts);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::centerline::CenterlinePoint;
    use crate::mesh::{mask_to_mesh, MeshParams};
    use std::f64::consts::PI;

    /// The voxels of `geometry`'s grid whose centres (RAS) pass `inside`.
    fn shape(geometry: &Geometry, inside: impl Fn(DVec3) -> bool + Sync) -> Mask {
        let dims = [geometry.dims[0], geometry.dims[1], geometry.dims[2]];
        let mut m = Mask::new(dims);
        m.data.par_iter_mut().enumerate().for_each(|(n, v)| {
            let ijk = DVec3::new((n % dims[0]) as f64, ((n / dims[0]) % dims[1]) as f64, (n / (dims[0] * dims[1])) as f64);
            *v = inside(geometry.world(ijk)) as u8;
        });
        m
    }

    fn grid(dims: [usize; 3], spacing: f64, axes: [DVec3; 3], origin: DVec3) -> Geometry {
        Geometry::from_axes([dims[0], dims[1], dims[2], 1], [spacing; 3], axes, origin)
    }

    /// A straight branch along x from `x0` to `x1` at (y, z) = (0, 0), radius `r`.
    fn branch_x(x0: f64, x1: f64, r: f64) -> Branch {
        let n = ((x1 - x0) / 0.25).round() as usize;
        let points = (0..=n)
            .map(|k| {
                let p = DVec3::new(x0 + (x1 - x0) * k as f64 / n as f64, 0.0, 0.0);
                CenterlinePoint { voxel: p.to_array(), ras: p.to_array(), radius_mm: r }
            })
            .collect();
        Branch { points, parent: None, length_mm: x1 - x0 }
    }

    /// A tube along x of radius `r(x)` about the x axis, from x = −20 to 20 mm.
    fn tube(g: &Geometry, r: impl Fn(f64) -> f64 + Sync) -> Mask {
        shape(g, |p| p.x.abs() <= 20.0 && p.y * p.y + p.z * p.z <= r(p.x).powi(2))
    }

    /// A 0.5 mm grid around the tube (−25 to 25 mm along x, ±8 mm across).
    fn tube_grid() -> Geometry {
        grid([101, 33, 33], 0.5, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-25.0, -8.0, -8.0))
    }

    fn mask<'a>(m: &'a Mask, g: &'a Geometry) -> Lumen<'a> {
        Lumen::Mask { mask: m, geometry: g, world: DMat4::IDENTITY }
    }

    #[test]
    fn a_lumen_against_itself_differs_nowhere() {
        let g = tube_grid();
        let m = tube(&g, |_| 3.0);
        let st = compare(&mask(&m, &g), &mask(&m, &g), &branch_x(-15.0, 15.0, 3.0), &CompareParams::default());
        assert_eq!(st.len(), 61);
        let s = summarise(&st, &away_from_ends(&st));
        assert_eq!(s.compared, st.len() - s.left_out);
        assert!(s.left_out >= 10 && s.left_out <= 14, "{}", s.left_out);
        assert_eq!((s.diameter.unwrap().mean, s.diameter.unwrap().sd), (0.0, 0.0));
        assert_eq!(s.radial.unwrap().mean, 0.0);
        assert_eq!(s.off_test, 0);
        assert!(s.centre_offset.unwrap().1 < 1e-9);
        // The cut is the disk: area, diameter and radii all round.
        for x in &st {
            assert!((x.reference.area_mm2 / (PI * 9.0) - 1.0).abs() < 0.04, "{}", x.reference.area_mm2);
            assert!(x.reference.radii_mm.iter().all(|r| (r - 3.0).abs() < 0.3), "{:?}", x.reference.radii_mm);
        }
        // Ray 0 points up (superior), the plane being upright.
        assert!((DVec3::from(st[0].up) - DVec3::Z).length() < 1e-9);
        assert_eq!(direction(st[0].ray(0, 36)), 'S');
        assert_eq!(direction(st[0].ray(18, 36)), 'I');
    }

    #[test]
    fn a_wider_lumen_reads_wider_all_round() {
        let g = tube_grid();
        let (r3, r4) = (tube(&g, |_| 3.0), tube(&g, |_| 4.0));
        let st = compare(&mask(&r3, &g), &mask(&r4, &g), &branch_x(-15.0, 15.0, 3.0), &CompareParams::default());
        let s = summarise(&st, &away_from_ends(&st));
        let d = s.diameter.unwrap();
        assert!((d.mean - 2.0).abs() < 0.1, "{d:?}");
        let r = s.radial.unwrap();
        assert!((r.mean - 1.0).abs() < 0.05 && r.sd < 0.2, "{r:?}");
        // 16/9 of the area: +78%.
        assert!((s.area_percent.unwrap().mean - 77.8).abs() < 5.0, "{:?}", s.area_percent);
        // Every direction across the tube, none along it (rays lie in the plane).
        let dirs: String = s.by_direction.iter().map(|d| d.0).collect();
        assert_eq!(dirs, "APSI");
        for (_, a) in &s.by_direction {
            assert!((a.mean - 1.0).abs() < 0.1, "{a:?}");
        }
    }

    #[test]
    fn a_narrowing_is_found_in_both_and_measured() {
        let g = tube_grid();
        // Radius 3.5 narrowing to 1.5 at x = 0 over 10 mm, in the reference; the test 0.25 mm wider all along.
        let r = |x: f64| if x.abs() < 5.0 { 3.5 - 1.0 * (1.0 + (PI * x / 5.0).cos()) } else { 3.5 };
        let (a, b) = (tube(&g, r), tube(&g, move |x| r(x) + 0.25));
        let st = compare(&mask(&a, &g), &mask(&b, &g), &branch_x(-15.0, 15.0, 3.5), &CompareParams::default());
        let s = summarise(&st, &away_from_ends(&st));
        let (ri, rp) = s.reference_narrowest.unwrap();
        let (ti, tp) = s.test_narrowest.unwrap();
        assert!(st[ri].distance_mm > 13.5 && st[ri].distance_mm < 16.5, "{}", st[ri].distance_mm);
        assert!((ri as i64 - ti as i64).abs() <= 2);
        // 1.5 / 3.5 → 57% narrower; 1.75 / 3.75 → 53%.
        assert!((rp - 57.0).abs() < 6.0 && (tp - 53.0).abs() < 6.0, "{rp} {tp}");
        assert!((s.radial.unwrap().mean - 0.25).abs() < 0.06, "{:?}", s.radial);
        let smallest = s.reference_smallest.unwrap();
        assert!((st[smallest].reference.equivalent_diameter_mm - 3.0).abs() < 0.25, "{}", st[smallest].reference.equivalent_diameter_mm);
    }

    /// A rigid motion: a turn of `deg` degrees about `axis` and a shift.
    fn motion(axis: DVec3, deg: f64, shift: DVec3) -> DMat4 {
        DMat4::from_translation(shift) * DMat4::from_axis_angle(axis.normalize(), deg.to_radians())
    }

    #[test]
    fn a_scan_lined_up_by_a_transform_matches() {
        // The reference: a 3 mm-radius tube on a 0.5 mm grid. The test: the same tube scanned
        // elsewhere (moved by `t`, on a turned 0.7 mm grid), with the transform from the
        // reference's world to the test's, as registration gives it.
        let g = tube_grid();
        let a = tube(&g, |_| 3.0);
        let t = motion(DVec3::new(0.3, 1.0, 0.2), 25.0, DVec3::new(12.0, -7.0, 30.0));
        let turned = DMat4::from_axis_angle(DVec3::new(1.0, 0.4, -0.3).normalize(), 0.4);
        let axes = [turned.transform_vector3(DVec3::X), turned.transform_vector3(DVec3::Y), turned.transform_vector3(DVec3::Z)];
        let centre = t.transform_point3(DVec3::ZERO);
        let tg = grid([90, 90, 90], 0.7, axes, centre - turned.transform_vector3(DVec3::splat(45.0 * 0.7)));
        let inv = t.inverse();
        let b = shape(&tg, |p| {
            let q = inv.transform_point3(p);
            q.x.abs() <= 20.0 && q.y * q.y + q.z * q.z <= 9.0
        });
        let br = branch_x(-15.0, 15.0, 3.0);
        let st = compare(&mask(&a, &g), &Lumen::Mask { mask: &b, geometry: &tg, world: t }, &br, &CompareParams::default());
        let s = summarise(&st, &away_from_ends(&st));
        assert_eq!(s.off_test, 0);
        assert!(s.diameter.unwrap().mean.abs() < 0.12, "{:?}", s.diameter);
        assert!(s.radial.unwrap().mean.abs() < 0.08 && s.radial.unwrap().sd < 0.2, "{:?}", s.radial);
        assert!(s.centre_offset.unwrap().0 < 0.1, "{:?}", s.centre_offset);
        // The transform the wrong way round finds nothing where the reference is.
        let wrong = compare(&mask(&a, &g), &Lumen::Mask { mask: &b, geometry: &tg, world: inv }, &br, &CompareParams::default());
        let w = summarise(&wrong, &away_from_ends(&wrong));
        assert_eq!(w.compared, 0);
        assert!(w.test_empty > 40, "{}", w.test_empty);
    }

    #[test]
    fn a_mesh_against_the_mask_it_came_from() {
        let g = tube_grid();
        let m = tube(&g, |_| 3.0);
        let br = branch_x(-12.0, 12.0, 3.0);
        let lumen = mask(&m, &g);
        let surface = |sigma: f64| mask_to_mesh(&m, &g, &MeshParams { smoothing_mm: sigma, cell_mm: None, lps: false }, None).unwrap();
        // Unsmoothed, the surface follows the mask's 0.5 level: within a few hundredths.
        let mesh = surface(0.0);
        let bvh = Bvh::build(&mesh);
        let st = compare(&lumen, &Lumen::Mesh { mesh: &mesh, bvh: &bvh }, &br, &CompareParams::default());
        let s = summarise(&st, &away_from_ends(&st));
        assert_eq!(s.off_test, 0);
        assert!(s.diameter.unwrap().mean.abs() < 0.08, "{:?}", s.diameter);
        // Smoothing shrinks a curved surface: about σ² / 2R per side for a tube (0.17 mm here),
        // more with the voxel steps.
        let smooth = surface(1.0);
        let bvh = Bvh::build(&smooth);
        let st = compare(&lumen, &Lumen::Mesh { mesh: &smooth, bvh: &bvh }, &br, &CompareParams::default());
        let s = summarise(&st, &away_from_ends(&st));
        let r = s.radial.unwrap().mean;
        assert!(r < -0.1 && r > -0.4, "{r}");
    }

    /// How far the mask and Make mesh's surface (at several smoothings) sit from a known tube:
    /// the error the segmentation → mesh step adds. A report, not a check:
    /// `cargo test --release -p mm-segment mesh_step_error -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn mesh_step_error() {
        let spacing = 0.5;
        // A grid not lined up with the tube's axis by whole voxels.
        let g = grid([101, 41, 41], spacing, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-25.13, -10.21, -9.87));
        let sigmas = [0.0, 0.25, 0.5, 1.0];
        let run = |r: &(dyn Fn(f64) -> f64 + Sync)| {
            let xs: Vec<f64> = (0..=800).map(|k| -20.0 + 0.05 * k as f64).collect();
            let truth = mm_core::primitives::tube_along(&xs.iter().map(|&x| DVec3::new(x, 0.0, 0.0)).collect::<Vec<_>>(), &xs.iter().map(|&x| r(x)).collect::<Vec<_>>(), 256);
            let tb = Bvh::build(&truth);
            let m = shape(&g, |p| p.x.abs() <= 20.0 && p.y * p.y + p.z * p.z <= r(p.x).powi(2));
            let br = branch_x(-15.0, 15.0, r(-15.0));
            let reference = Lumen::Mesh { mesh: &truth, bvh: &tb };
            let mut rows = Vec::new();
            let st = compare(&reference, &Lumen::Mask { mask: &m, geometry: &g, world: DMat4::IDENTITY }, &br, &CompareParams::default());
            rows.push(("mask".to_string(), st));
            for &s in &sigmas {
                let mesh = mask_to_mesh(&m, &g, &MeshParams { smoothing_mm: s, cell_mm: None, lps: false }, None).unwrap();
                let b = Bvh::build(&mesh);
                rows.push((format!("mesh σ {s}"), compare(&reference, &Lumen::Mesh { mesh: &mesh, bvh: &b }, &br, &CompareParams::default())));
            }
            rows
        };
        eprintln!("Straight tubes on {spacing} mm voxels: equivalent diameter, test − truth (mm), mean over the middle");
        for d in [1.5, 2.0, 2.5, 3.0, 4.0, 8.0] {
            let line: Vec<String> = run(&|_| d / 2.0)
                .iter()
                .map(|(name, st)| {
                    let s = summarise(st, &away_from_ends(st));
                    format!("{name}: {}", s.diameter.map_or("gone".into(), |a| if s.test_empty > s.compared { "gone".into() } else { format!("{:+.3}", a.mean) }))
                })
                .collect();
            eprintln!("  ⌀ {d:>3} mm  {}", line.join("   "));
        }
        eprintln!("Narrowings in an 8 mm tube (cosine, to ⌀ min over a length): smallest area, test vs truth");
        for (dmin, len) in [(2.0, 4.0), (2.0, 10.0), (3.0, 4.0), (3.0, 10.0), (4.0, 4.0), (4.0, 10.0)] {
            let r = move |x: f64| if x.abs() < len / 2.0 { 4.0 - (4.0 - dmin / 2.0) * 0.5 * (1.0 + (std::f64::consts::TAU * x / len).cos()) } else { 4.0 };
            let line: Vec<String> = run(&r)
                .iter()
                .map(|(name, st)| {
                    let s = summarise(st, &away_from_ends(st));
                    let truth = s.reference_smallest.map(|i| st[i].reference.area_mm2).unwrap_or(f64::NAN);
                    let test = s.test_smallest.map_or(0.0, |i| st[i].test.area_mm2);
                    if s.test_empty > 0 {
                        return format!("{name}: closed");
                    }
                    format!("{name}: {:+.0}%", 100.0 * (test / truth - 1.0))
                })
                .collect();
            eprintln!("  ⌀ {dmin} mm, {len:>2} mm long  {}", line.join("   "));
        }
    }

    #[test]
    fn agreement_and_limits() {
        let a = Agreement::of([1.0, 2.0, 3.0, f64::NAN]).unwrap();
        assert_eq!((a.n, a.mean, a.sd), (3, 2.0, 1.0));
        assert_eq!(a.limits(), (2.0 - 1.96, 2.0 + 1.96));
        assert_eq!(Agreement::of([f64::NAN]), None);
        assert_eq!(Agreement::of([4.0]).unwrap().sd, 0.0);
    }

    #[test]
    fn rays_meet_a_polygon() {
        // A unit square about the origin.
        let sq = [DVec2::new(-1.0, -1.0), DVec2::new(1.0, -1.0), DVec2::new(1.0, 1.0), DVec2::new(-1.0, 1.0)];
        let segs: Vec<[DVec2; 2]> = (0..4).map(|k| [sq[k], sq[(k + 1) % 4]]).collect();
        assert!(holds_origin(&segs));
        assert!((ray_hit(&segs, DVec2::X) - 1.0).abs() < 1e-12);
        assert!((ray_hit(&segs, DVec2::new(1.0, 1.0).normalize()) - 2f64.sqrt()).abs() < 1e-12);
        let moved: Vec<[DVec2; 2]> = segs.iter().map(|s| [s[0] + DVec2::new(3.0, 0.0), s[1] + DVec2::new(3.0, 0.0)]).collect();
        assert!(!holds_origin(&moved));
    }
}

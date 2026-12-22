//! Drawing on an oblique plane (MPR's planes once turned): the voxels a shape on it takes, as
//! [`mm_segment::shapes`] gives them for slices of the voxel grid. Positions on the plane are
//! its image's pixels ([`polymix_imaging::ViewMap::flat`]).

use crate::ScreenPolygon;
use egui::pos2;
use glam::DVec3;
use mm_segment::shapes::trace_region;
use mm_segment::Mask;
use mm_volume::load::LoadedVolume;
use polymix_imaging::oblique::ObliqueGrid;
use rayon::prelude::*;

/// The voxels steps along i, j and k take towards the plane's normal, in millimetres.
pub(crate) fn steps_along(g: &ObliqueGrid) -> DVec3 {
    DVec3::from([DVec3::X, DVec3::Y, DVec3::Z].map(|e| g.to_world.transform_vector3(e).dot(g.frame[2])))
}

/// How far from the plane (mm) a voxel's centre can lie with the plane still passing through
/// the voxel: half a slice for a plane along the grid. The voxels nearer than this are those
/// the view shows, so a shape filled through them has no holes in it.
pub(crate) fn reach(steps: DVec3) -> f64 {
    steps.abs().element_sum() * 0.5
}

/// The voxels whose centres lie within `polygon` as seen along the plane's normal (every one:
/// `None`) and `from..to` mm along it from the plane.
pub(crate) fn prism(dims: [usize; 3], g: &ObliqueGrid, polygon: Option<&[(f64, f64)]>, from: f64, to: f64) -> Mask {
    let shape = polygon.map(|p| ScreenPolygon::new(&p.iter().map(|&(u, v)| pos2(u as f32, v as f32)).collect::<Vec<_>>()));
    let row = rows(dims, g, from, to, |u, v| shape.as_ref().is_none_or(|s| s.contains(pos2(u as f32, v as f32))));
    let mut m = Mask::new(dims);
    m.data.par_chunks_mut(dims[0].max(1)).enumerate().for_each(|(r, out)| row(r, &mut |i| out[i] = 1));
    m
}

/// For a row of voxels (`k · ny + j`), gives each voxel in it whose centre lies `from..to` mm
/// from the plane and at pixels `inside` of it.
fn rows<'a>(dims: [usize; 3], g: &'a ObliqueGrid, from: f64, to: f64, inside: impl Fn(f64, f64) -> bool + Sync + 'a) -> impl Fn(usize, &mut dyn FnMut(usize)) + Sync + 'a {
    let at = move |v: DVec3| DVec3::from(g.pixel(g.to_world.transform_point3(v)));
    // Along a row of voxels the position on the plane, and the distance from it, change evenly.
    let step = at(DVec3::X) - at(DVec3::ZERO);
    let (lo, hi) = (from / g.px, to / g.px);
    let [nx, ny, _] = dims;
    move |r, take| {
        let p = at(DVec3::new(0.0, (r % ny) as f64, (r / ny) as f64));
        // The stretch of the row within the distances (a voxel to spare each way: each is
        // tested below).
        let (mut a, mut b) = (0.0, nx as f64);
        if step.z.abs() > 1e-12 {
            let (s, t) = ((lo - p.z) / step.z, (hi - p.z) / step.z);
            (a, b) = ((s.min(t).floor() - 1.0).clamp(0.0, b), (s.max(t).ceil() + 2.0).clamp(0.0, b));
        } else if p.z < lo || p.z >= hi {
            return;
        }
        for i in a as usize..b as usize {
            let q = p + step * i as f64;
            if q.z >= lo && q.z < hi && inside(q.x, q.y) {
                take(i);
            }
        }
    }
}

/// The voxels the plane passes through within `polygon`.
pub(crate) fn fill(dims: [usize; 3], g: &ObliqueGrid, polygon: &[(f64, f64)]) -> Mask {
    let r = reach(steps_along(g));
    prism(dims, g, Some(polygon), -r, r)
}

/// Level tracing on the plane: the region of its image around `at` (pixels) with values at
/// least (`darker`: at most) the one there, as the voxels the plane passes through there and its
/// pixels.
pub(crate) fn trace(vol: &LoadedVolume, g: &ObliqueGrid, at: (f64, f64), darker: bool) -> (Vec<usize>, Vec<usize>) {
    let [w, h] = g.size;
    if at.0 < 0.0 || at.1 < 0.0 || at.0 >= w as f64 || at.1 >= h as f64 {
        return Default::default();
    }
    // (Nothing outside the volume compares: the region ends at its edge.)
    let values = g.sample_or_nan(vol);
    let pixels = trace_region([w, h], [at.0 as usize, at.1 as usize], darker, |x, y| values[y * w + x]);
    let mut inside = vec![false; w * h];
    for &[x, y] in &pixels {
        inside[y * w + x] = true;
    }
    let r = reach(steps_along(g));
    let row = rows(vol.dims, g, -r, r, |u, v| u >= 0.0 && v >= 0.0 && u < w as f64 && v < h as f64 && inside[v as usize * w + u as usize]);
    let [nx, ny, nz] = vol.dims;
    let mut voxels: Vec<usize> = (0..ny * nz)
        .into_par_iter()
        .flat_map_iter(|r| {
            let mut found = Vec::new();
            row(r, &mut |i| found.push(r * nx + i));
            found
        })
        .collect();
    // A region between the voxels' centres: the voxel its first pixel shows.
    if let (true, Some(&[x, y])) = (voxels.is_empty(), pixels.first()) {
        let v = g.to_voxel.transform_point3(g.world(x as f64 + 0.5, y as f64 + 0.5));
        let [i, j, k] = [0, 1, 2].map(|a| v[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
        voxels.push(vol.index(i, j, k));
    }
    (voxels, pixels.iter().map(|&[x, y]| y * w + x).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mm_segment::shapes::polygon_prism;
    use mm_volume::geometry::Geometry;
    use mm_volume::slice::{plane_axes, Plane};
    use polymix_imaging::oblique::rotated;
    use polymix_imaging::{grid_frames, PLANES};

    fn ball(n: usize) -> LoadedVolume {
        // A ball of radius 8 mm in the middle: values fall off from its centre.
        let g = Geometry::from_axes([n, n, n, 1], [0.8, 0.8, 1.2], [DVec3::NEG_X, DVec3::NEG_Y, DVec3::Z], DVec3::new(5.0, -3.0, 2.0));
        let c = g.world(DVec3::splat((n as f64 - 1.0) * 0.5));
        let values = (0..n * n * n).map(|i| (100.0 - g.world(DVec3::new((i % n) as f64, (i / n % n) as f64, (i / n / n) as f64)).distance(c)) as f32).collect();
        LoadedVolume::from_values("ball", [n, n, n], values, g)
    }

    #[test]
    fn on_a_plane_along_the_grid_a_shape_takes_the_slice_s_voxels() {
        let vol = ball(24);
        let cursor = DVec3::new(9.0, 13.0, 7.0);
        for (k, plane) in PLANES.into_iter().enumerate() {
            let g = ObliqueGrid::new(&vol, grid_frames(&vol)[k], cursor);
            let axes = plane_axes(&vol.geometry, plane);
            // A shape (its corners off the voxels' centres) in voxels across and down.
            let shape = [(3.3, 4.2), (17.4, 5.3), (15.2, 19.7), (6.1, 14.4)];
            let on_plane: Vec<(f64, f64)> = shape
                .iter()
                .map(|&(a, d)| {
                    let mut v = cursor;
                    (v[axes.across], v[axes.down]) = (a, d);
                    let (x, y, off) = g.pixel(g.to_world.transform_point3(v));
                    assert!(off.abs() < 1e-9);
                    (x, y)
                })
                .collect();
            let s = cursor[axes.slice] as usize;
            let want = polygon_prism(vol.dims, [axes.across, axes.down, axes.slice], &shape, s, s);
            assert!(want.count() > 50);
            assert!(fill(vol.dims, &g, &on_plane).data == want.data, "{plane:?}");
        }
    }

    #[test]
    fn a_shape_on_a_turned_plane_is_filled_without_holes() {
        let vol = ball(40);
        let cursor = DVec3::splat(19.5);
        let frame = rotated(grid_frames(&vol)[Plane::Axial as usize], DVec3::new(1.0, 0.6, 0.2).normalize(), 0.7);
        let g = ObliqueGrid::new(&vol, frame, cursor);
        let (u, v, _) = g.pixel(g.to_world.transform_point3(cursor));
        let r = 6.0 / g.px;
        let circle = mm_segment::shapes::circle((u, v), r, 1.0, 72);
        let m = fill(vol.dims, &g, &circle);
        // Every pixel well inside the circle shows a voxel that was filled; none far outside it.
        for (p, l) in g.sample_labels(&vol, &m.data).into_iter().enumerate() {
            let d = ((p % g.size[0]) as f64 + 0.5 - u).hypot((p / g.size[0]) as f64 + 0.5 - v) * g.px;
            if d < 6.0 - 1.3 {
                assert_eq!(l, 1, "a hole {d:.2} mm from the centre");
            } else if d > 6.0 + 1.3 {
                assert_eq!(l, 0, "{d:.2} mm from the centre");
            }
        }
        // Through 10 mm: about the cylinder's volume.
        let thick = prism(vol.dims, &g, Some(&circle), -5.0, 5.0).count() as f64 * 0.8 * 0.8 * 1.2;
        assert!((thick / (std::f64::consts::PI * 360.0) - 1.0).abs() < 0.03, "{thick}");
        // Inside and outside it make the slab.
        assert!(prism(vol.dims, &g, None, -5.0, 5.0).count() > m.count());
    }

    #[test]
    fn level_tracing_takes_every_voxel_the_plane_passes_through_in_the_region() {
        let vol = ball(24);
        let cursor = DVec3::splat(11.5);
        let mut frame = grid_frames(&vol)[0];
        for (axis, angle) in [(DVec3::X, 0.7), (DVec3::Y, 0.4)] {
            frame = rotated(frame, axis, angle);
            let g = ObliqueGrid::new(&vol, frame, cursor);
            let c = g.pixel(g.to_world.transform_point3(cursor));
            let (mut voxels, pixels) = trace(&vol, &g, (c.0 + 6.0, c.1), false);
            voxels.sort_unstable();
            let r = reach(steps_along(&g));
            let want: Vec<usize> = (0..24 * 24 * 24)
                .filter(|n| {
                    let (u, v, off) = g.pixel(g.to_world.transform_point3(DVec3::new((n % 24) as f64, (n / 24 % 24) as f64, (n / 576) as f64)));
                    (-r..r).contains(&(off * g.px)) && u >= 0.0 && v >= 0.0 && pixels.contains(&(v as usize * g.size[0] + u as usize))
                })
                .collect();
            assert!(want.len() > 60 && voxels == want, "{} of {}", voxels.len(), want.len());
        }
    }

    #[test]
    fn level_tracing_on_a_turned_plane() {
        let vol = ball(40);
        let cursor = DVec3::splat(19.5);
        let g = ObliqueGrid::new(&vol, rotated(grid_frames(&vol)[2], DVec3::new(0.3, 0.1, 1.0).normalize(), 0.5), cursor);
        // From a point 5 mm off the ball's centre: a disc out to the pixel it lies in.
        let (u, v, _) = g.pixel(g.to_world.transform_point3(cursor));
        let (voxels, pixels) = trace(&vol, &g, (u + 5.0 / g.px, v), false);
        let area = pixels.len() as f64 * g.px * g.px;
        let pixel = ((u + 5.0 / g.px).floor() + 0.5 - u).hypot(v.floor() + 0.5 - v) * g.px;
        assert!((area / (std::f64::consts::PI * pixel * pixel) - 1.0).abs() < 0.08, "{area} within {pixel} mm");
        assert!(!voxels.is_empty() && voxels.windows(2).all(|w| w[0] < w[1]));
        // The darker side reaches the volume's edge and stops there.
        let (_, dark) = trace(&vol, &g, (u + 5.0 / g.px, v), true);
        assert!(dark.len() > pixels.len() && dark.len() < g.size[0] * g.size[1]);
    }
}

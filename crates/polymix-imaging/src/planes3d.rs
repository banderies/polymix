//! The slice planes and the crosshair in the 3D view: each plane's outline where it cuts the
//! volume, in its view's colour, the lines where the planes meet and a ring at the crosshair.
//! Drawn over the image, which stays readable: outlines only.

use crate::crop3d::ON_PLANE;
use crate::mpr::mpr_colour;
use crate::pick3d::Hit;
use crate::render3d::{Mode3d, Over, VolumeView3d};
use crate::slice_view::{grid_frames, plane_colour, LabelOverlay, ViewState};
use crate::PLANES;
use egui::{Color32, Rect, Stroke};
use glam::{DMat3, DVec3, DVec4};
use mm_volume::load::LoadedVolume;
use mm_volume::slice::plane_axes;

/// The plane the view `k` (of [`PLANES`]) shows, in RAS millimetres: `n · x + w` is how far `x`
/// lies from it, on the side its slices are numbered towards.
pub fn slice_plane(vol: &LoadedVolume, state: &ViewState, k: usize) -> DVec4 {
    if let Some(f) = &state.frames {
        let n = f[k][2];
        return n.extend(-n.dot(vol.geometry.world(state.cursor)));
    }
    // Along the grid, the slice drawn is of whole voxels; on a sheared grid its normal is not
    // the axis its slices are counted along.
    let axis = plane_axes(&vol.geometry, PLANES[k]).slice;
    let mut plane = DVec4::ZERO;
    plane[axis] = 1.0;
    plane.w = -state.cursor[axis].round().clamp(0.0, vol.dims[axis] as f64 - 1.0);
    let plane = vol.geometry.matrix().inverse().transpose() * plane;
    let towards = plane.truncate().dot(grid_frames(vol)[k][2]);
    plane / plane.truncate().length() * if towards < 0.0 { -1.0 } else { 1.0 }
}

/// A plane of the world in the voxel coordinates of `vol`.
pub(crate) fn to_voxels(vol: &LoadedVolume, plane: DVec4) -> DVec4 {
    vol.geometry.matrix().transpose() * plane
}

/// The corners of what `plane` (RAS) cuts out of the volume, in voxel coordinates and in order
/// around it: none, or three to six.
pub fn plane_in_box(vol: &LoadedVolume, plane: DVec4) -> Vec<DVec3> {
    let n = to_voxels(vol, plane);
    let corner = |c: usize| DVec3::from([0, 1, 2].map(|a| if c >> a & 1 == 0 { -0.5 } else { vol.dims[a] as f64 - 0.5 }));
    let mut found: Vec<DVec3> = Vec::new();
    for c in 0..8usize {
        for a in (0..3).filter(|a| c >> a & 1 == 0) {
            let (p, q) = (corner(c), corner(c | 1 << a));
            let (f, g) = (n.dot(p.extend(1.0)), n.dot(q.extend(1.0)));
            if (f <= 0.0) != (g <= 0.0) {
                let x = p.lerp(q, f / (f - g));
                if found.iter().all(|o| o.distance(x) > 1e-6) {
                    found.push(x);
                }
            }
        }
    }
    if found.len() < 3 {
        return Vec::new();
    }
    let middle = found.iter().sum::<DVec3>() / found.len() as f64;
    let normal = n.truncate().normalize();
    let (u, v) = normal.any_orthonormal_pair();
    let angle = |p: &DVec3| (*p - middle).dot(v).atan2((*p - middle).dot(u));
    found.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    found
}

/// The part of the outline `shape` (in order around it) where `n · x + w` is not negative for
/// every one of `planes`, all in the same coordinates. What lies on a plane stays: the outline
/// of the slice a cut follows does, and rounding must not take corners of it.
pub(crate) fn clip_shape(mut shape: Vec<DVec3>, planes: &[DVec4]) -> Vec<DVec3> {
    for n in planes {
        let off = |p: &DVec3| n.dot(p.extend(1.0)) + ON_PLANE;
        let mut kept = Vec::new();
        for (k, p) in shape.iter().enumerate() {
            let q = &shape[(k + 1) % shape.len()];
            let (f, g) = (off(p), off(q));
            if f >= 0.0 {
                kept.push(*p);
            }
            if (f >= 0.0) != (g >= 0.0) {
                kept.push(p.lerp(*q, f / (f - g)));
            }
        }
        shape = kept;
    }
    shape
}

/// The stretch of the line `a + d · t` that lies on the inner side of `planes`, or on them.
pub(crate) fn clip_line(a: DVec3, d: DVec3, planes: &[DVec4]) -> Option<[DVec3; 2]> {
    let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
    for n in planes {
        let (f, slope) = (n.dot(a.extend(1.0)) + ON_PLANE, n.truncate().dot(d));
        if slope.abs() < 1e-12 {
            if f < 0.0 {
                return None;
            }
        } else if slope > 0.0 {
            t0 = t0.max(-f / slope);
        } else {
            t1 = t1.min(-f / slope);
        }
    }
    (t0 < t1 && t0.is_finite() && t1.is_finite()).then(|| [a + d * t0, a + d * t1])
}

/// The faces of the volume's box, inner side positive, in voxel coordinates.
pub(crate) fn box_planes(vol: &LoadedVolume) -> Vec<DVec4> {
    [DVec3::X, DVec3::Y, DVec3::Z].iter().enumerate().flat_map(|(a, e)| [e.extend(0.5), (-*e).extend(vol.dims[a] as f64 - 0.5)]).collect()
}

impl VolumeView3d {
    /// The slice planes of `state` and the crosshair, over the view drawn in `rect`. `labels`
    /// and `over` as they were drawn: the ring at the crosshair is hollow while something seen
    /// lies in front of it.
    pub fn paint_planes(&self, ui: &egui::Ui, vol: &LoadedVolume, state: &ViewState, labels: Option<&LabelOverlay>, over: Option<&Over>, rect: Rect) {
        let painter = ui.painter_at(rect);
        let project = self.projector(vol, rect);
        let line = |a: DVec3, b: DVec3, stroke: Stroke| {
            // (Nothing of what reaches behind the camera.)
            if let (Some(a), Some(b)) = (project(a), project(b)) {
                painter.line_segment([a, b], stroke);
            }
        };
        // (What the crop hides has no lines.)
        let kept: Vec<DVec4> = self.crop.planes(vol, state).iter().map(|p| to_voxels(vol, *p)).collect();
        let planes = [0, 1, 2].map(|k| slice_plane(vol, state, k));
        for (k, plane) in planes.iter().enumerate() {
            let colour = if state.mpr { mpr_colour(PLANES[k]) } else { plane_colour(PLANES[k]) };
            let shape = clip_shape(plane_in_box(vol, *plane), &kept);
            for (n, a) in shape.iter().enumerate() {
                line(*a, shape[(n + 1) % shape.len()], Stroke::new(1.25, colour.gamma_multiply(0.7)));
            }
        }
        // Where they meet: in the slices' own point, which along the grid is a whole voxel's.
        let [a, b, c] = planes.map(|p| to_voxels(vol, p));
        let m = DMat3::from_cols(a.truncate(), b.truncate(), c.truncate()).transpose();
        let meet = if m.determinant().abs() > 1e-9 { m.inverse() * -DVec3::new(a.w, b.w, c.w) } else { state.cursor };
        let within: Vec<DVec4> = box_planes(vol).into_iter().chain(kept).collect();
        for (n, o) in [(a, b), (b, c), (c, a)] {
            if let Some([p, q]) = clip_line(meet, n.truncate().cross(o.truncate()), &within) {
                line(p, q, Stroke::new(1.0, Color32::from_white_alpha(70)));
            }
        }
        if let Some(at) = project(state.cursor) {
            let hidden = self.covered(vol, state, labels, over, rect);
            painter.circle_stroke(at, 4.5, Stroke::new(3.0, Color32::from_black_alpha(150)));
            painter.circle(at, 4.5, if hidden { Color32::TRANSPARENT } else { Color32::WHITE }, Stroke::new(1.5, Color32::WHITE));
        }
    }

    /// Whether something seen lies in front of the crosshair. (A MIP hides nothing but behind
    /// the segments drawn over it.)
    pub(crate) fn covered(&self, vol: &LoadedVolume, state: &ViewState, labels: Option<&LabelOverlay>, over: Option<&Over>, rect: Rect) -> bool {
        let Some(at) = self.project(vol, rect, state.cursor) else { return false };
        let Some(hit) = self.pick_at(vol, state, labels, over, rect, at) else { return false };
        let depth = vol.geometry.world(state.cursor).distance(self.camera(vol).0.as_dvec3());
        let voxel = vol.geometry.spacing.iter().copied().fold(0.0, f64::max);
        (self.mode != Mode3d::Mip || matches!(hit.hit, Hit::Segment(_))) && hit.depth_mm < depth - voxel
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DMat4;
    use mm_volume::geometry::Geometry;

    fn volume(g: Geometry) -> LoadedVolume {
        let dims = [g.dims[0], g.dims[1], g.dims[2]];
        LoadedVolume::from_values("t", dims, vec![0.0; dims.iter().product()], g)
    }

    /// Along the patient's axes, turned, and sheared (gantry tilt), each with its own spacing.
    fn grids() -> Vec<LoadedVolume> {
        let r = DMat3::from_euler(glam::EulerRot::XYZ, 0.2, 0.3, -0.4);
        let mut sheared = DMat4::from_scale(DVec3::new(0.5, 0.6, 2.0));
        sheared.z_axis.y = 0.7;
        sheared.w_axis = DVec3::new(5.0, -7.0, 11.0).extend(1.0);
        vec![
            volume(Geometry::from_axes([20, 24, 16, 1], [0.8, 0.7, 1.5], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(-3.0, 2.0, 8.0))),
            volume(Geometry::from_axes([20, 24, 16, 1], [0.8, 0.7, 1.5], [r.x_axis, r.y_axis, r.z_axis], DVec3::ZERO)),
            volume(Geometry::from_affine([20, 24, 16, 1], sheared)),
        ]
    }

    #[test]
    fn a_plane_outlines_the_slice_shown_on_every_grid() {
        for vol in grids() {
            let mut state = ViewState::new(&vol);
            state.cursor = DVec3::new(6.3, 11.8, 9.4);
            for k in 0..3 {
                let axis = plane_axes(&vol.geometry, PLANES[k]).slice;
                let plane = slice_plane(&vol, &state, k);
                assert!((plane.truncate().length() - 1.0).abs() < 1e-9);
                // The slice's own four corners, in its middle.
                let shape = plane_in_box(&vol, plane);
                assert_eq!(shape.len(), 4, "{shape:?}");
                for p in &shape {
                    assert!((p[axis] - state.cursor[axis].round()).abs() < 1e-6, "{p}");
                    for a in (0..3).filter(|a| *a != axis) {
                        let near = (p[a] + 0.5).abs().min((p[a] - vol.dims[a] as f64 + 0.5).abs());
                        assert!(near < 1e-6, "{p} on the box's edges");
                    }
                }
                // In order around it: neighbours share a side.
                for (n, p) in shape.iter().enumerate() {
                    let q = shape[(n + 1) % 4];
                    assert_eq!((0..3).filter(|&a| (p[a] - q[a]).abs() > 1e-6).count(), 1);
                }
            }
        }
    }

    #[test]
    fn a_turned_plane_goes_through_the_crosshair() {
        for vol in grids() {
            let mut state = ViewState::new(&vol);
            state.cursor = DVec3::new(6.3, 11.8, 9.4);
            state.frames = Some(crate::mpr::turned(crate::grid_frames(&vol), 0, 0.5));
            for k in 0..3 {
                let plane = slice_plane(&vol, &state, k);
                assert!(plane.dot(vol.geometry.world(state.cursor).extend(1.0)).abs() < 1e-9);
                let shape = plane_in_box(&vol, plane);
                assert!((3..=6).contains(&shape.len()));
                assert!(shape.iter().all(|p| plane.dot(vol.geometry.world(*p).extend(1.0)).abs() < 1e-6));
            }
        }
    }

    #[test]
    fn a_plane_across_the_corners_and_one_outside() {
        let vol = volume(Geometry::from_axes([10, 10, 10, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO));
        let n = DVec3::ONE.normalize();
        assert_eq!(plane_in_box(&vol, n.extend(-n.dot(DVec3::splat(4.5)))).len(), 6);
        assert_eq!(plane_in_box(&vol, n.extend(-n.dot(DVec3::splat(0.5)))).len(), 3);
        assert!(plane_in_box(&vol, DVec3::X.extend(-20.0)).is_empty());
    }

    #[test]
    fn shapes_and_lines_are_clipped() {
        let square = vec![DVec3::ZERO, DVec3::X, DVec3::new(1.0, 1.0, 0.0), DVec3::Y];
        let half = clip_shape(square.clone(), &[DVec3::X.extend(-0.5)]);
        assert_eq!(half.len(), 4);
        assert!(half.iter().all(|p| p.x >= 0.5 - 2.0 * ON_PLANE));
        assert_eq!(clip_shape(square.clone(), &[DVec3::X.extend(1.0)]), square);
        assert!(clip_shape(square, &[DVec3::X.extend(-2.0)]).is_empty());
        let vol = volume(Geometry::from_axes([10, 10, 10, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO));
        let [a, b] = clip_line(DVec3::splat(4.0), DVec3::Z, &box_planes(&vol)).unwrap();
        assert!((a.z + 0.5).abs() < 1e-5 && (b.z - 9.5).abs() < 1e-5);
        assert!(clip_line(DVec3::splat(40.0), DVec3::Z, &box_planes(&vol)).is_none());
    }

    /// The slice a cut follows lies on the cut: its outline is whole, and so are the lines in it,
    /// at every slice.
    #[test]
    fn the_slice_a_cut_follows_keeps_its_outline() {
        let r = DMat3::from_euler(glam::EulerRot::XYZ, 0.1, 0.2, -0.15);
        for turned in [false, true] {
            let vol = volume(Geometry::from_axes([64, 64, 90, 1], [0.47, 0.47, 0.9], [r.x_axis, r.y_axis, r.z_axis], DVec3::new(-63.1, -71.7, -40.3)));
            let mut state = ViewState::new(&vol);
            if turned {
                state.frames = Some(crate::mpr::turned(crate::grid_frames(&vol), 1, 0.12));
            }
            for (view, flip) in [(0, false), (0, true), (1, false), (2, true)] {
                let crop = crate::Crop3d { bounds: None, cut: crate::Cut::Plane { view, flip } };
                for k in 0..60 {
                    state.cursor = DVec3::new(2.3, 1.7, 2.1) + DVec3::splat(k as f64);
                    let kept: Vec<DVec4> = crop.planes(&vol, &state).iter().map(|p| to_voxels(&vol, *p)).collect();
                    let plane = slice_plane(&vol, &state, view);
                    let whole = plane_in_box(&vol, plane);
                    assert_eq!(clip_shape(whole.clone(), &kept), whole, "slice {k} of view {view}, turned {turned}");
                    let across = slice_plane(&vol, &state, (view + 1) % 3);
                    let along = to_voxels(&vol, plane).truncate().cross(to_voxels(&vol, across).truncate());
                    let on = whole.iter().sum::<DVec3>() / whole.len() as f64;
                    let within = box_planes(&vol);
                    let line = clip_line(on, along, &within).unwrap();
                    let cut = clip_line(on, along, &[within, kept].concat()).expect("the line where two planes meet");
                    assert!(line[0].distance(cut[0]) + line[1].distance(cut[1]) < 1e-3);
                }
            }
        }
    }

    #[test]
    fn the_crosshair_is_covered_by_what_is_seen_in_front_of_it() {
        // Bright in front of A 12 (the camera's side); the crosshair behind it, then before it.
        let g = Geometry::from_axes([20, 20, 20, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [20, 20, 20], (0..8000).map(|k| if (12..15).contains(&(k / 20 % 20)) { 100.0 } else { 0.0 }).collect(), g);
        let mut state = ViewState::new(&vol);
        state.window = (50.0, 100.0);
        let mut view = VolumeView3d::new();
        let rect = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
        let labels = vec![1u8; 8000];
        let colours = [Color32::TRANSPARENT, Color32::RED];
        let segment = LabelOverlay { labels: &labels, colours: &colours, opacity: 1.0, version: 1 };
        for (y, behind) in [(4.0, true), (17.0, false)] {
            state.cursor = DVec3::new(9.0, y, 9.0);
            for mode in [Mode3d::Volume, Mode3d::Surface] {
                view.mode = mode;
                assert_eq!(view.covered(&vol, &state, None, None, rect), behind, "{mode:?} at A {y}");
            }
            // A projection hides nothing; a segment over it does.
            view.mode = Mode3d::Mip;
            assert!(!view.covered(&vol, &state, None, None, rect));
            assert!(view.covered(&vol, &state, Some(&segment), None, rect));
        }
    }
}

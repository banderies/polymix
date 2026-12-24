//! How linked windows follow each other.
//!
//! They share one point of the room. A window that is moved says where that point is now, and
//! every other one works out its own slice from it, through where its scan lies ([`crate::space`]).
//! Nothing is added up: a window that ran out of slices, or was not drawn for a while, is right
//! again at once.
//!
//! - Scrolling moves the windows that look the same way; the others stay on their slice, and
//!   their crosshairs move.
//! - A click brings every window to the point clicked.
//! - A window moved on its own (⇧ or L held) keeps the distance it was moved by ([`apart`]).

use glam::{DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use mm_volume::slice::{plane_axes, Plane};

/// What is done in all linked windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Links {
    pub scroll: bool,
    pub zoom: bool,
    pub window: bool,
}

impl Default for Links {
    fn default() -> Self {
        Self { scroll: true, zoom: true, window: false }
    }
}

/// Windows whose planes are turned less than this from each other scroll together (cosine of
/// about 37°: oblique brain protocols are angled up to 30° or so).
const SAME_WAY: f64 = 0.8;

/// How the shared point was moved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Went {
    /// Through the slices of a view with this normal (room).
    Scrolled(DVec3),
    /// To a point clicked.
    Clicked,
}

/// Voxel → room.
pub fn to_room(vol: &LoadedVolume, pose: DMat4) -> DMat4 {
    pose * vol.geometry.matrix()
}

/// The normal of `vol`'s slices along `plane`, in the room.
pub fn normal(vol: &LoadedVolume, pose: DMat4, plane: Plane) -> DVec3 {
    let mut e = DVec3::ZERO;
    e[plane_axes(&vol.geometry, plane).slice] = 1.0;
    // (Across the slices, also when the placement shears them.)
    to_room(vol, pose).inverse().transpose().transform_vector3(e).normalize_or_zero()
}

pub fn same_way(a: DVec3, b: DVec3) -> bool {
    a.dot(b).abs() >= SAME_WAY
}

/// The cursor (voxels, perhaps outside the scan) of a window at `cursor` when the point it
/// shares with the others is `p`.
pub fn follow(vol: &LoadedVolume, pose: DMat4, plane: Plane, cursor: DVec3, p: DVec3, went: Went) -> DVec3 {
    let mut v = to_room(vol, pose).inverse().transform_point3(p);
    if !v.is_finite() {
        return cursor;
    }
    if let Went::Scrolled(n) = went {
        if !same_way(n, normal(vol, pose, plane)) {
            let a = plane_axes(&vol.geometry, plane).slice;
            v[a] = cursor[a];
        }
    }
    v
}

/// The plane a scan was made in: the one its slices, as they are stored, are nearest to.
pub fn native_plane(g: &mm_volume::geometry::Geometry) -> Plane {
    Plane::ALL.into_iter().find(|p| plane_axes(g, *p).slice == 2).unwrap_or(Plane::Axial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::grid;

    fn vol(g: mm_volume::geometry::Geometry) -> LoadedVolume {
        let d = [g.dims[0], g.dims[1], g.dims[2]];
        LoadedVolume::from_values("t", d, vec![0.0; d.iter().product()], g)
    }

    #[test]
    fn the_plane_is_the_headers() {
        let g = |axes| mm_volume::geometry::Geometry::from_axes([64, 64, 20, 1], [1.0, 1.0, 5.0], axes, DVec3::ZERO);
        assert_eq!(native_plane(&g([-DVec3::X, -DVec3::Y, DVec3::Z])), Plane::Axial);
        assert_eq!(native_plane(&g([-DVec3::Y, -DVec3::Z, DVec3::X])), Plane::Sagittal);
        assert_eq!(native_plane(&g([-DVec3::X, -DVec3::Z, DVec3::Y])), Plane::Coronal);
        // Tilted by 25° still counts as axial.
        let (s, c) = 25f64.to_radians().sin_cos();
        assert_eq!(native_plane(&g([DVec3::X, DVec3::new(0.0, c, s), DVec3::new(0.0, -s, c)])), Plane::Axial);
    }

    #[test]
    fn windows_show_the_same_place_whatever_their_slices() {
        // 5 mm slices, and 1 mm slices of a scan placed 12 mm higher.
        let (a, b) = (vol(grid([40, 40, 20], [2.0, 2.0, 5.0], DVec3::ZERO)), vol(grid([80, 80, 100], [1.0; 3], DVec3::ZERO)));
        let pose = DMat4::from_translation(DVec3::new(0.0, 0.0, 12.0));
        let n = normal(&a, DMat4::IDENTITY, Plane::Axial);
        for k in 0..20 {
            let p = to_room(&a, DMat4::IDENTITY).transform_point3(DVec3::new(10.0, 10.0, k as f64));
            let v = follow(&b, pose, Plane::Axial, DVec3::ZERO, p, Went::Scrolled(n));
            // Also beyond its ends: nothing is clamped, so nothing is lost on the way back.
            assert!((v - DVec3::new(20.0, 20.0, 5.0 * k as f64 - 12.0)).length() < 1e-9, "{k}: {v}");
        }
    }

    #[test]
    fn scrolling_leaves_the_other_planes_on_their_slice_and_a_click_does_not() {
        let a = vol(grid([40, 40, 40], [1.0; 3], DVec3::ZERO));
        // Turned a little: scrolling axially would creep through its sagittal slices.
        let pose = DMat4::from_rotation_y(0.2);
        let n = normal(&a, DMat4::IDENTITY, Plane::Axial);
        let at = DVec3::new(20.0, 20.0, 20.0);
        let p = DVec3::new(20.0, 20.0, 35.0);
        let v = follow(&a, pose, Plane::Sagittal, at, p, Went::Scrolled(n));
        assert_eq!(v.x, 20.0);
        assert!((v.z - 20.0).abs() > 5.0, "its crosshair follows: {v}");
        assert!((follow(&a, pose, Plane::Axial, at, p, Went::Scrolled(n)).z - 20.0).abs() > 5.0);
        let v = follow(&a, pose, Plane::Sagittal, at, p, Went::Clicked);
        assert!((to_room(&a, pose).transform_point3(v) - p).length() < 1e-9);
    }
}

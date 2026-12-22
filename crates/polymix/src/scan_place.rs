//! Meshes made in Volumes from one of two scans (Make mesh with Two scans open), and the
//! moves made to them here: scan 2's placement on scan 1 as the two scans' meshes lie in this
//! tab, to send back to Volumes or save as an ITK transform.
//!
//! Meshes hold their own world positions (objects have no transforms), so a move is told by
//! comparing (as for Assembly parts, [`crate::link`], kept apart from it): when an object holds
//! another mesh with the same triangles, every vertex moved by one affine map (not a mirror),
//! that map is added to the moves made to it; anything else is an edit, which leaves its
//! place as it was. The record is part of the object, so undo brings back the place of the
//! time, and projects keep it (`scans.txt`).

use crate::link::Affine;
use crate::scene::{ObjectId, Scene};
use glam::{DMat3, DMat4, DVec3, DVec4};
use mm_core::Mesh;
use polymix_segmentation::MeshOrigin;
use std::sync::Arc;

/// Where an object made from one of two scans came from, and the moves made to it here.
#[derive(Clone, Debug)]
pub struct FromScan {
    pub origin: MeshOrigin,
    /// The mesh's coordinates as made (LPS mm) → this scene's when it arrived (the import's
    /// Z-up → Y-up flip and unit scale).
    pub to_scene: DMat4,
    /// Moves, turns and scales made to it here since: where it arrived → where it is.
    pub moved: Affine,
    /// The mesh `moved` is known for.
    pub mesh: Arc<Mesh>,
}

impl FromScan {
    pub fn new(origin: MeshOrigin, to_scene: DMat4, mesh: Arc<Mesh>) -> Self {
        Self { origin, to_scene, moved: Affine::IDENTITY, mesh }
    }

    /// The scan's world (RAS mm) → this scene, where the object is now.
    pub fn scan_to_scene(&self) -> DMat4 {
        affine_matrix(&self.moved) * self.to_scene * self.origin.made
    }
}

/// `a` as a 4×4 matrix.
pub fn affine_matrix(a: &Affine) -> DMat4 {
    DMat4::from_cols(a.m.x_axis.extend(0.0), a.m.y_axis.extend(0.0), a.m.z_axis.extend(0.0), a.t.extend(1.0))
}

/// The import's Z-up → Y-up flip ([`crate::app::flip_zy_in`]) as a matrix.
pub fn flip_zy_matrix() -> DMat4 {
    DMat4::from_cols(DVec4::X, -DVec4::Z, DVec4::Y, DVec4::W)
}

/// RAS ↔ LPS (x and y change sign).
fn lps() -> DMat4 {
    DMat4::from_scale(DVec3::new(-1.0, -1.0, 1.0))
}

/// Add to each object made from a scan the move, turn or scale made to it since it was last
/// compared (an edit of its shape leaves its place as it was).
pub fn track(scene: &mut Scene) {
    for o in scene.objects.iter_mut() {
        if let Some(f) = &mut o.from_scan {
            track_onto(f, &o.mesh);
        }
    }
}

/// The other meshes of `id`'s scan that lie as it does (moved alike since they arrived; after
/// [`track`]), but for `except`.
pub fn lying_with(scene: &Scene, id: ObjectId, except: Option<ObjectId>) -> Vec<ObjectId> {
    let Some(f) = scene.get(id).and_then(|o| o.from_scan.as_ref()) else { return Vec::new() };
    let at = f.scan_to_scene();
    let same = |g: &FromScan| g.origin.scans == f.origin.scans && g.origin.scan == f.origin.scan && g.scan_to_scene().abs_diff_eq(at, 1e-6);
    scene.objects.iter().filter(|o| o.id != id && Some(o.id) != except && o.from_scan.as_ref().is_some_and(same)).map(|o| o.id).collect()
}

/// Bring `f` up to date with its object's mesh `mesh` (or a copy's): a move, turn or scale
/// from the mesh it was known for is added to it.
pub fn track_onto(f: &mut FromScan, mesh: &Arc<Mesh>) {
    if Arc::ptr_eq(&f.mesh, mesh) {
        return;
    }
    if let Some(a) = crate::link::placement(&f.mesh, mesh) {
        f.moved = a.after(&f.moved);
    }
    f.mesh = mesh.clone();
}

/// Scan 2's placement on scan 1 as their meshes lie in a scene.
#[derive(Clone, Debug)]
pub struct Placement {
    /// Scan 1's name and scan 2's.
    pub scans: polymix_segmentation::ScanPair,
    /// Scan 2's world → scan 1's (RAS mm), as Volumes' Two scans holds it.
    pub pose: DMat4,
    /// Its .tfm's file name and folder (the data of the scan the mesh was made from).
    pub file_name: String,
    pub save_dir: Option<std::path::PathBuf>,
    /// Which meshes it was read from.
    pub about: String,
}

/// Scan 2's placement on scan 1 as the meshes of the two scans lie in `scene` (after
/// [`track`]), from object `id` (a mesh of either scan) and the other scan's meshes. With no
/// mesh of scan 1 here, scan 1 is where its meshes would arrive.
pub fn placement(scene: &Scene, id: ObjectId) -> Result<Placement, String> {
    let o = scene.get(id).ok_or("There is no such object")?;
    let f = o.from_scan.as_ref().ok_or_else(|| format!("{} was not made in Volumes with two scans open, so where its scan lies is not known", o.name))?;
    let pair = &f.origin.scans;
    let of_scan = |scan: u8| -> Vec<(&str, &FromScan)> { scene.objects.iter().filter_map(|o| o.from_scan.as_ref().filter(|g| &g.origin.scans == pair && g.origin.scan == scan).map(|g| (o.name.as_str(), g))).collect() };
    // The chosen object, or the scan's meshes here, which must lie alike.
    let one = |scan: u8| -> Result<Option<(String, DMat4)>, String> {
        if f.origin.scan == scan {
            return Ok(Some((o.name.clone(), f.scan_to_scene())));
        }
        let all = of_scan(scan);
        let Some((name, first)) = all.first() else { return Ok(None) };
        let m = first.scan_to_scene();
        if let Some((other, _)) = all.iter().find(|(_, g)| !g.scan_to_scene().abs_diff_eq(m, 1e-6)) {
            return Err(format!("Scan {scan}'s meshes here were moved apart ({name} and {other}): use one of them (right-click it → Send placement to Volumes)"));
        }
        Ok(Some((name.to_string(), m)))
    };
    let (second, second_name) = match one(2)? {
        Some((name, m)) => (m, name),
        None => return Err(format!("There is no mesh of scan 2 ({}) here: make one in Volumes with scan 2 in the views", pair[1])),
    };
    let (first, about) = match one(1)? {
        Some((name, m)) => (m, format!("{second_name} on {name}")),
        // Scan 1's meshes would arrive in this scene as scan 2's did (made in LPS).
        None => (f.to_scene * lps(), format!("{second_name} on scan 1 where its meshes arrive (none is here)")),
    };
    let pose = first.inverse() * second;
    if !pose.is_finite() || DMat3::from_mat4(pose).determinant() <= 0.0 {
        return Err("That placement mirrors or flattens scan 2".into());
    }
    Ok(Placement { scans: pair.clone(), pose, file_name: f.origin.file_name(), save_dir: f.origin.save_dir.clone(), about })
}

/// Scan 2's placement on scan 1 as two objects made from the two scans lie (after [`track`]),
/// wherever the scans' other meshes are.
pub fn placement_of(scene: &Scene, a: ObjectId, b: ObjectId) -> Result<(polymix_segmentation::ScanPair, DMat4), String> {
    let of = |id| scene.get(id).and_then(|o| o.from_scan.as_ref()).ok_or("one of them was not made in Volumes with two scans open");
    let (f, g) = (of(a)?, of(b)?);
    if f.origin.scans != g.origin.scans || f.origin.scan == g.origin.scan {
        return Err("they were not made from the two scans of one pair".into());
    }
    let (first, second) = if f.origin.scan == 1 { (f, g) } else { (g, f) };
    let pose = first.scan_to_scene().inverse() * second.scan_to_scene();
    if !pose.is_finite() || DMat3::from_mat4(pose).determinant() <= 0.0 {
        return Err("that placement mirrors or flattens scan 2".into());
    }
    Ok((f.origin.scans.clone(), pose))
}

/// The objects' records as a project keeps them (`scans.txt`; objects by index in
/// `objects`), or `None` when no object has one.
pub fn to_text<'a>(objects: impl Iterator<Item = &'a crate::scene::SceneObject>) -> Option<String> {
    let one_line = |x: &str| x.replace(['\n', '\r'], " ");
    let nums = |v: &[f64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
    let mut s = String::from("polymix-scans 1\n");
    let mut any = false;
    for (i, o) in objects.enumerate() {
        let Some(f) = &o.from_scan else { continue };
        any = true;
        // The moves since it arrived, counted for the mesh as the project stores it.
        let mut f = f.clone();
        track_onto(&mut f, &o.mesh);
        s += &format!("object {i}\nscan {}\nscan_1 {}\nscan_2 {}\n", f.origin.scan, one_line(&f.origin.scans[0]), one_line(&f.origin.scans[1]));
        s += &format!("made {}\nto_scene {}\nmoved {}\n", nums(&f.origin.made.to_cols_array()), nums(&f.to_scene.to_cols_array()), nums(&f.moved.to_array()));
        if f.origin.scans.ids != [0; 2] {
            s += &format!("ids {} {}\n", f.origin.scans.ids[0], f.origin.scans.ids[1]);
        }
        if let Some(d) = &f.origin.save_dir {
            s += &format!("dir {}\n", one_line(&d.to_string_lossy()));
        }
        s += "end\n";
    }
    any.then_some(s)
}

/// Give the objects `ids` (in project order) their records from a project's `scans.txt`; a
/// record that cannot be read is passed by.
pub fn apply_text(scene: &mut Scene, ids: &[ObjectId], text: &str) {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("polymix-scans 1") {
        return;
    }
    let nums = |rest: &str| -> Vec<f64> { rest.split_whitespace().filter_map(|x| x.parse().ok()).collect() };
    #[derive(Default)]
    struct Rec {
        object: Option<usize>,
        scan: Option<u8>,
        names: [Option<String>; 2],
        made: Option<DMat4>,
        to_scene: Option<DMat4>,
        moved: Option<Affine>,
        dir: Option<std::path::PathBuf>,
        ids: [u64; 2],
    }
    let mat = |v: Vec<f64>| -> Option<DMat4> { <[f64; 16]>::try_from(v).ok().map(|a| DMat4::from_cols_array(&a)).filter(|m| m.is_finite()) };
    let mut r = Rec::default();
    for line in lines {
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "object" => r = Rec { object: rest.trim().parse().ok(), ..Default::default() },
            "scan" => r.scan = rest.trim().parse().ok().filter(|s| [1, 2].contains(s)),
            "scan_1" => r.names[0] = Some(rest.to_string()),
            "scan_2" => r.names[1] = Some(rest.to_string()),
            "ids" => r.ids = <[u64; 2]>::try_from(rest.split_whitespace().filter_map(|x| x.parse().ok()).collect::<Vec<u64>>()).unwrap_or_default(),
            "made" => r.made = mat(nums(rest)),
            "to_scene" => r.to_scene = mat(nums(rest)),
            "moved" => r.moved = <[f64; 12]>::try_from(nums(rest)).ok().map(|a| Affine::from_array(&a)),
            "dir" => r.dir = Some(std::path::PathBuf::from(rest)),
            "end" => {
                let rec = std::mem::take(&mut r);
                let (Some(i), Some(scan), [Some(a), Some(b)], Some(made), Some(to_scene), Some(moved)) = (rec.object, rec.scan, rec.names, rec.made, rec.to_scene, rec.moved) else { continue };
                let Some(o) = ids.get(i).and_then(|&id| scene.get_mut(id)) else { continue };
                let origin = MeshOrigin { scan, scans: polymix_segmentation::ScanPair { names: [a, b], ids: rec.ids }, made, save_dir: rec.dir };
                o.from_scan = Some(FromScan { origin, to_scene, moved, mesh: o.mesh.clone() });
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    fn origin(scan: u8, made: DMat4) -> MeshOrigin {
        MeshOrigin { scan, scans: polymix_segmentation::ScanPair { names: ["mri.nii".into(), "cbct.nii".into()], ids: [7, 9] }, made, save_dir: Some("/data/case 1".into()) }
    }

    /// A mesh made from a scan as Volumes makes it: `world` points (RAS) taken by `made`.
    fn made_mesh(made: DMat4) -> Mesh {
        let mut m = mm_core::primitives::icosphere(5.0, 2);
        m.transform(|p| made.transform_point3(p + DVec3::new(3.0, -2.0, 7.0)));
        m
    }

    /// Scan 1's mesh and scan 2's (placed on scan 1 by `pose`), arrived as the Mesh tab adds
    /// them (flipped to Y up).
    fn scene(pose: DMat4) -> (Scene, ObjectId, ObjectId) {
        let mut s = Scene::default();
        let to_scene = flip_zy_matrix();
        let mut ids = [0; 2];
        for (k, made) in [lps(), lps() * pose].into_iter().enumerate() {
            let mut m = made_mesh(made);
            m.transform(crate::app::flip_zy_in);
            let id = s.add(format!("lumen · scan {}", k + 1), m);
            let o = s.get_mut(id).unwrap();
            o.from_scan = Some(FromScan::new(origin(k as u8 + 1, made), to_scene, o.mesh.clone()));
            ids[k] = id;
        }
        (s, ids[0], ids[1])
    }

    fn moved(s: &mut Scene, id: ObjectId, m: DMat4) {
        s.get_mut(id).unwrap().mesh_mut().transform(|p| m.transform_point3(p));
        track(s);
    }

    #[test]
    fn the_flip_matrix_is_the_import_flip() {
        let p = DVec3::new(1.0, 2.0, 3.0);
        assert_eq!(flip_zy_matrix().transform_point3(p), crate::app::flip_zy_in(p));
        let a = Affine { m: DMat3::from_rotation_z(0.4) * 1.5, t: DVec3::new(1.0, -2.0, 3.0) };
        assert!((affine_matrix(&a).transform_point3(p) - a.apply(p)).length() < 1e-12);
    }

    #[test]
    fn moves_made_here_are_scan_2s_placement() {
        let pose = DMat4::from_rotation_translation(DQuat::from_rotation_y(0.1), DVec3::new(4.0, -1.0, 2.0));
        let (mut s, first, second) = scene(pose);
        track(&mut s);
        // Unmoved: the placement it was made with, from either mesh.
        for id in [first, second] {
            let p = placement(&s, id).unwrap();
            assert!(p.pose.abs_diff_eq(pose, 1e-9), "{:?}", p.pose);
            assert_eq!((&p.scans.names, p.scans.ids), (&["mri.nii".to_string(), "cbct.nii".to_string()], [7, 9]));
            assert_eq!(p.file_name, "cbct.nii to mri.nii.tfm");
        }
        // Scan 2's mesh moved and turned in the scene, in two steps, with an edit between.
        let a = DMat4::from_rotation_translation(DQuat::from_rotation_x(0.2), DVec3::new(1.0, 2.0, -3.0));
        let b = DMat4::from_rotation_translation(DQuat::from_rotation_z(-0.3), DVec3::new(-0.5, 0.0, 1.5));
        moved(&mut s, second, a);
        s.get_mut(second).unwrap().mesh_mut().set_vertex(0, DVec3::splat(9.0));
        track(&mut s);
        moved(&mut s, second, b);
        // In the scan's world: scene = flip · LPS · scan 1's world.
        let scene_of_first = flip_zy_matrix() * lps();
        let expected = scene_of_first.inverse() * b * a * scene_of_first * pose;
        let p = placement(&s, second).unwrap();
        assert!(p.pose.abs_diff_eq(expected, 1e-9), "{:?} vs {expected:?}", p.pose);
        // Moving scan 1's mesh the same way as well leaves the placement as it was.
        moved(&mut s, first, b * a);
        let p = placement(&s, first).unwrap();
        assert!(p.pose.abs_diff_eq(pose, 1e-9));
        // Undo brings back the place of the time (the record is part of the object).
        let mut h = crate::scene::History::default();
        h.push("before", &s);
        moved(&mut s, second, a);
        h.undo(&mut s);
        track(&mut s);
        assert!(placement(&s, second).unwrap().pose.abs_diff_eq(pose, 1e-9));
    }

    #[test]
    fn without_scan_1s_mesh_scan_1_is_where_its_meshes_arrive() {
        let pose = DMat4::from_translation(DVec3::new(2.0, 0.0, 0.0));
        let (mut s, first, second) = scene(pose);
        s.remove(first);
        let p = placement(&s, second).unwrap();
        assert!(p.pose.abs_diff_eq(pose, 1e-9));
        assert!(p.about.contains("none is here"), "{}", p.about);
    }

    #[test]
    fn meshes_of_one_scan_moved_apart_are_refused_unless_one_is_chosen() {
        let (mut s, first, second) = scene(DMat4::IDENTITY);
        let copy = s.add("lumen copy", (*s.get(second).unwrap().mesh).clone());
        let f = s.get(second).unwrap().from_scan.clone().unwrap();
        let o = s.get_mut(copy).unwrap();
        o.from_scan = Some(FromScan { mesh: o.mesh.clone(), ..f });
        moved(&mut s, copy, DMat4::from_translation(DVec3::X));
        assert!(placement(&s, first).unwrap_err().contains("moved apart"));
        assert!(placement(&s, second).is_ok() && placement(&s, copy).is_ok());
        // An object not made from a scan has no placement.
        let plain = s.add("plain", mm_core::primitives::cube(1.0, 1));
        assert!(placement(&s, plain).unwrap_err().contains("not made in Volumes"));
    }

    #[test]
    fn records_round_trip_through_a_project() {
        let pose = DMat4::from_rotation_translation(DQuat::from_rotation_y(0.1), DVec3::new(4.0, -1.0, 2.0));
        let (mut s, _, second) = scene(pose);
        let a = DMat4::from_rotation_translation(DQuat::from_rotation_x(0.2), DVec3::new(1.0, 2.0, -3.0));
        // Moved, not yet compared: the text counts it.
        s.get_mut(second).unwrap().mesh_mut().transform(|p| a.transform_point3(p));
        let text = to_text(s.objects.iter()).unwrap();
        let before = {
            track(&mut s);
            placement(&s, second).unwrap().pose
        };
        let mut t = Scene::default();
        let ids: Vec<ObjectId> = s.objects.iter().map(|o| t.add(o.name.clone(), (*o.mesh).clone())).collect();
        apply_text(&mut t, &ids, &text);
        let p = placement(&t, ids[1]).unwrap();
        assert!(p.pose.abs_diff_eq(before, 1e-9));
        assert_eq!(p.save_dir.as_deref(), Some(std::path::Path::new("/data/case 1")));
        assert!(to_text(Scene::default().objects.iter()).is_none());
    }
}

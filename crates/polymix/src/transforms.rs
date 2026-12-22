//! The Transforms browser's record: every move, turn and scale made to the Mesh tab's objects
//! while it is on (View → Track transforms), in order, whatever made it (Transform, a
//! registration, Align, the 3D mouse, an agent).
//!
//! Meshes hold their own world positions (objects have no transforms), so a transform is told
//! by comparing, as for Assembly parts ([`crate::link::placement`]): when an object holds
//! another mesh with the same triangles, every vertex moved by one affine map, that map is a
//! step. Anything else (an edit, a mirror) is not one. The record is part of the scene, so undo
//! takes a step back out of it and redo puts it back, and projects keep it (`transforms.txt`).

use crate::link::{self, Affine};
use crate::scene::{ObjectId, Scene, SceneObject};
use glam::{DQuat, DVec3};
use mm_core::Mesh;
use std::sync::Arc;

/// One transform made to an object.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The object (`None`: no longer there when the project was saved) and its name then.
    pub object: Option<ObjectId>,
    pub name: String,
    /// What made it: the undo step's name.
    pub how: String,
    pub map: Affine,
    /// The middle of the object before it, for saying how far it moved.
    pub about: DVec3,
}

/// The steps so far, and the mesh each object was last seen with.
#[derive(Clone, Default)]
pub struct TransformLog {
    pub steps: Vec<Arc<Step>>,
    seen: Vec<(ObjectId, Arc<Mesh>)>,
}

/// A map in words' terms: how far it takes a point, the turn, and the scale.
#[derive(Clone, Copy, Debug)]
pub struct Parts {
    pub shift: DVec3,
    pub axis: DVec3,
    pub angle_deg: f64,
    pub scale: f64,
    /// Scaled more one way than another (`scale` is then the mean).
    pub uneven: bool,
}

impl Parts {
    pub fn of(map: &Affine, about: DVec3) -> Self {
        let r = mm_core::linalg::closest_rotation(map.m);
        let (axis, angle) = DQuat::from_mat3(&r).normalize().to_axis_angle();
        // The turn the short way round.
        let (axis, angle) = if angle > std::f64::consts::PI { (-axis, std::f64::consts::TAU - angle) } else { (axis, angle) };
        let scale = map.m.determinant().abs().cbrt();
        let uneven = !(r.transpose() * map.m).abs_diff_eq(glam::DMat3::from_diagonal(DVec3::splat(scale)), 1e-6 * scale.max(1e-12));
        Self { shift: map.apply(about) - about, axis, angle_deg: angle.to_degrees(), scale, uneven }
    }

    /// "12.3 mm, 4.5°, × 1.02": what there is of it.
    pub fn text(&self) -> String {
        let mut out = vec![format!("{:.2} mm", self.shift.length())];
        if self.angle_deg > 5e-4 {
            out.push(format!("{:.2}°", self.angle_deg));
        }
        if self.uneven {
            out.push(format!("× {:.4} (unevenly)", self.scale));
        } else if (self.scale - 1.0).abs() > 1e-6 {
            out.push(format!("× {:.4}", self.scale));
        }
        out.join(", ")
    }
}

/// `a` as the rows of a 4×4 matrix, tab-separated.
pub fn matrix_text(a: &Affine) -> String {
    let m = crate::scan_place::affine_matrix(a).transpose().to_cols_array_2d();
    m.iter().map(|r| r.iter().map(|x| format!("{x:.9}")).collect::<Vec<_>>().join("\t")).collect::<Vec<_>>().join("\n")
}

impl TransformLog {
    /// The object's steps from number `from` (0 = the first of all) on, as one map, how many
    /// they are, and where its middle was before them.
    pub fn since(&self, id: ObjectId, from: usize) -> Option<(Affine, usize, DVec3)> {
        let mut own = self.steps.iter().skip(from).filter(|s| s.object == Some(id));
        let first = own.next()?;
        Some(own.fold((first.map, 1, first.about), |(m, n, about), s| (s.map.after(&m), n + 1, about)))
    }

    /// Everything as text: a line per step, then its matrix.
    pub fn text(&self) -> String {
        self.steps.iter().enumerate().map(|(k, s)| format!("{}\t{}\t{}\t{}\n{}\n", k + 1, s.name, s.how, Parts::of(&s.map, s.about).text(), matrix_text(&s.map))).collect()
    }
}

/// What the moves made with tracking off are said to be made by.
const UNTRACKED: &str = "Moved while not tracked";

/// Bring the record up to date with the scene's meshes: a move, turn or scale made since the
/// last call is a step, made by `how`. With tracking off (`on`) only objects already in the
/// record are followed, their moves then making one step ([`UNTRACKED`]): without it the steps
/// would not add up to where the object is. Others are taken as they are when it is turned on.
pub fn track(scene: &mut Scene, on: bool, how: &str) {
    let log = &mut scene.transforms;
    let objects = &scene.objects;
    let steps = &log.steps;
    log.seen.retain(|(id, _)| objects.iter().any(|o| o.id == *id) && (on || steps.iter().any(|s| s.object == Some(*id))));
    for o in objects {
        if !on && log.steps.iter().all(|s| s.object != Some(o.id)) {
            continue;
        }
        let Some((_, seen)) = log.seen.iter_mut().find(|(id, _)| *id == o.id) else {
            log.seen.push((o.id, o.mesh.clone()));
            continue;
        };
        if Arc::ptr_eq(seen, &o.mesh) {
            continue;
        }
        if let Some(map) = link::placement(seen, &o.mesh).filter(|m| !m.is_identity_on(seen, 1e-9 * seen.bounds().diagonal())) {
            let step = Step { object: Some(o.id), name: o.name.clone(), how: if on { how } else { UNTRACKED }.to_string(), map, about: seen.bounds().center() };
            let last = log.steps.iter_mut().rev().find(|s| s.object == Some(o.id));
            match last.filter(|s| !on && s.how == UNTRACKED) {
                Some(s) => *s = Arc::new(Step { map: map.after(&s.map), about: s.about, ..step }),
                None => log.steps.push(Arc::new(step)),
            }
        }
        *seen = o.mesh.clone();
    }
}

impl SceneObject {
    /// Move, turn or scale the whole object: its mesh, its frame and its pivots.
    pub fn place_by(&mut self, map: &Affine) {
        let turn = DQuat::from_mat3(&mm_core::linalg::closest_rotation(map.m)).normalize();
        self.mesh_mut().transform(|p| map.apply(p));
        self.frame = (turn * self.frame).normalize();
        for p in &mut self.pivots {
            p.position = map.apply(p.position);
            p.frame = (turn * p.frame).normalize();
        }
        self.touch_selection();
    }
}

/// The record as a project keeps it (`transforms.txt`; objects by index in `scene`), or `None`
/// with nothing recorded.
pub fn to_text(scene: &Scene) -> Option<String> {
    let steps = &scene.transforms.steps;
    if steps.is_empty() {
        return None;
    }
    let one_line = |x: &str| x.replace(['\n', '\r'], " ");
    let nums = |v: &[f64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
    let mut out = String::from("polymix-transforms 1\n");
    for s in steps {
        let index = s.object.and_then(|id| scene.objects.iter().position(|o| o.id == id)).map_or("-".into(), |i| i.to_string());
        out += &format!("object {index}\nname {}\nhow {}\nabout {}\nmap {}\nend\n", one_line(&s.name), one_line(&s.how), nums(&s.about.to_array()), nums(&s.map.to_array()));
    }
    Some(out)
}

/// Read a project's `transforms.txt` into the scene, its objects being `ids` in project order;
/// a step that cannot be read is passed by.
pub fn apply_text(scene: &mut Scene, ids: &[ObjectId], text: &str) {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("polymix-transforms 1") {
        return;
    }
    let nums = |rest: &str| -> Vec<f64> { rest.split_whitespace().filter_map(|x| x.parse().ok()).filter(|x: &f64| x.is_finite()).collect() };
    let (mut object, mut name, mut how, mut about, mut map) = (None, String::new(), String::new(), None, None);
    for line in lines {
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "object" => object = rest.trim().parse::<usize>().ok().and_then(|i| ids.get(i).copied()),
            "name" => name = rest.to_string(),
            "how" => how = rest.to_string(),
            "about" => about = <[f64; 3]>::try_from(nums(rest)).ok().map(DVec3::from),
            "map" => map = <[f64; 12]>::try_from(nums(rest)).ok().map(|a| Affine::from_array(&a)).filter(|a| a.m.determinant() > 0.0),
            "end" => {
                if let (Some(about), Some(map)) = (about.take(), map.take()) {
                    scene.transforms.steps.push(Arc::new(Step { object, name: std::mem::take(&mut name), how: std::mem::take(&mut how), map, about }));
                }
                object = None;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::History;
    use glam::DMat3;

    fn turn(deg: f64, t: DVec3) -> Affine {
        Affine { m: DMat3::from_rotation_z(deg.to_radians()), t }
    }

    #[test]
    fn moves_are_recorded_edits_are_not_and_undo_takes_them_back_out() {
        let (mut s, mut h) = (Scene::default(), History::default());
        let a = s.add("a", mm_core::primitives::icosphere(5.0, 2));
        let b = s.add("b", mm_core::primitives::cube(3.0, 2));
        track(&mut s, true, "Import");
        assert!(s.transforms.steps.is_empty(), "arriving is not a move");
        let start = s.get(a).unwrap().mesh.clone();
        let step = |s: &mut Scene, h: &mut History, id, m: &Affine, how: &str| {
            h.push(how, s);
            s.get_mut(id).unwrap().place_by(m);
            track(s, true, how);
        };
        let (m1, m2) = (turn(30.0, DVec3::new(1.0, 2.0, 3.0)), turn(-80.0, DVec3::X));
        step(&mut s, &mut h, a, &m1, "Transform");
        step(&mut s, &mut h, b, &m2, "Moved by hand");
        // An edit of the shape is no transform; the next move is told from the edited mesh.
        h.push("Sculpt", &s);
        s.get_mut(a).unwrap().mesh_mut().set_vertex(0, DVec3::splat(9.0));
        track(&mut s, true, "Sculpt");
        assert_eq!(s.transforms.steps.len(), 2);
        step(&mut s, &mut h, a, &m2, "Align");
        let hows: Vec<&str> = s.transforms.steps.iter().map(|x| x.how.as_str()).collect();
        assert_eq!(hows, ["Transform", "Moved by hand", "Align"]);
        let p = Parts::of(&s.transforms.steps[0].map, s.transforms.steps[0].about);
        assert!((p.angle_deg - 30.0).abs() < 1e-6 && (p.shift.length() - 14f64.sqrt()).abs() < 1e-6 && !p.uneven && (p.scale - 1.0).abs() < 1e-9, "{p:?}");
        // All of an object's steps as one.
        let (total, n, _) = s.transforms.since(a, 0).unwrap();
        assert_eq!(n, 2);
        let v = 7;
        assert!(total.apply(start.vertex(v)).distance(s.get(a).unwrap().mesh.vertex(v)) < 1e-9);
        // Undo takes the step out, redo puts it back; neither is a transform itself.
        h.undo(&mut s);
        track(&mut s, true, "x");
        assert_eq!(s.transforms.steps.len(), 2);
        h.redo(&mut s);
        track(&mut s, true, "x");
        assert_eq!(s.transforms.steps.len(), 3);
    }

    #[test]
    fn moves_made_while_it_is_off_are_recorded_only_to_make_the_steps_add_up() {
        let mut s = Scene::default();
        let a = s.add("a", mm_core::primitives::icosphere(5.0, 2));
        let m = turn(10.0, DVec3::Y);
        track(&mut s, true, "");
        track(&mut s, false, "");
        s.get_mut(a).unwrap().place_by(&m);
        track(&mut s, true, "");
        assert!(s.transforms.steps.is_empty());
        s.get_mut(a).unwrap().place_by(&m);
        track(&mut s, true, "");
        assert_eq!(s.transforms.steps.len(), 1);
        // From now on the object is in the record: what is done to it while it is off is one
        // step there, and all of them take it from where it was to where it is.
        let start = s.get(a).unwrap().mesh.clone();
        track(&mut s, false, "");
        for _ in 0..3 {
            s.get_mut(a).unwrap().place_by(&m);
            track(&mut s, false, "Transform");
        }
        track(&mut s, true, "");
        s.get_mut(a).unwrap().place_by(&m);
        track(&mut s, true, "Align");
        let hows: Vec<&str> = s.transforms.steps.iter().map(|x| x.how.as_str()).collect();
        assert_eq!(hows, ["", UNTRACKED, "Align"]);
        let (total, _, _) = s.transforms.since(a, 1).unwrap();
        assert!(total.apply(start.vertex(3)).distance(s.get(a).unwrap().mesh.vertex(3)) < 1e-9);
    }

    #[test]
    fn projects_keep_the_record() {
        let mut s = Scene::default();
        let a = s.add("CT\nlumen", mm_core::primitives::icosphere(5.0, 1));
        let b = s.add("gone", mm_core::primitives::icosphere(2.0, 1));
        assert!(to_text(&s).is_none());
        track(&mut s, true, "");
        for id in [a, b] {
            s.get_mut(id).unwrap().place_by(&Affine { m: DMat3::from_rotation_x(0.3) * 1.1, t: DVec3::new(0.1, 1.0 / 3.0, -7.0) });
        }
        track(&mut s, true, "Transform");
        s.remove(b);
        let text = to_text(&s).unwrap();
        let mut back = Scene::default();
        let id = back.add("CT lumen", mm_core::primitives::icosphere(5.0, 1));
        apply_text(&mut back, &[id], &text);
        let (x, y) = (&s.transforms.steps, &back.transforms.steps);
        assert_eq!(y.len(), 2);
        assert_eq!((y[0].object, y[0].name.as_str(), y[1].object), (Some(id), "CT lumen", None));
        assert!(x.iter().zip(y).all(|(p, q)| p.map == q.map && p.about == q.about && p.how == q.how));
        // A flat map, which nothing can be put back through, is passed by.
        apply_text(&mut back, &[id], "polymix-transforms 1\nobject 0\nabout 0 0 0\nmap 0 0 0 0 0 0 0 0 0 0 0 0\nend\n");
        apply_text(&mut back, &[id], "something else");
        assert_eq!(back.transforms.steps.len(), 2);
    }
}

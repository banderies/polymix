//! Where the scans lie relative to each other.
//!
//! Everything shown is placed in one space, the *room* (RAS mm). What is placed is not a scan
//! but a [`Frame`]: the space a scanner made its images in. Scans with the same DICOM frame of
//! reference share one, so they lie on each other by construction, and registering one of them
//! takes the others along. A window has no placement of its own.
//!
//! Frames registered to each other form a tree: a frame remembers which one it was registered
//! to, and moving a frame moves all that was registered to it. Frames of different trees are
//! only put near each other ([`Rough`]), and are said not to be registered.

use glam::{DMat4, DVec3};
use mm_volume::geometry::Geometry;
use mm_volume::model::Volume;
use polymix_imaging::image_ref::ImageKey;
use std::collections::HashMap;

pub type FrameId = usize;

/// How frames nobody registered were put near each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rough {
    /// By the positions in the files, which overlap.
    Scanner,
    /// Centre on centre: the scanners' spaces do not overlap.
    Centres,
}

/// How a frame was registered to its parent.
#[derive(Clone, Debug, PartialEq)]
pub enum How {
    /// By the images, with the measure's name.
    Images(&'static str),
    ByHand,
    /// From a transform file, or from the Volumes tab.
    Given(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Frame's world → room.
    pub pose: DMat4,
    /// The frame it was registered to, and how.
    pub parent: Option<(FrameId, How)>,
    /// How it was placed before anyone registered it (`None`: the first one).
    pub rough: Option<Rough>,
    /// Its pose when it was first placed.
    first: DMat4,
    uid: Option<String>,
}

/// What two scans have to do with each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// The same frame of reference (or the same grid): aligned by the scanner.
    Same,
    Registered,
    /// Only put near each other.
    Rough,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Placed {
    frames: Vec<Frame>,
    /// Which frame each image ever opened is in. Kept when it is closed: opened again it is
    /// where it was.
    of: HashMap<ImageKey, FrameId>,
}

/// Every frame, with undo.
#[derive(Default)]
pub struct Space {
    now: Placed,
    undo: Vec<Placed>,
    redo: Vec<Placed>,
}

const UNDO_KEPT: usize = 100;

fn centre(g: &Geometry) -> DVec3 {
    g.world(DVec3::from_array([0, 1, 2].map(|a| (g.dims[a].max(1) - 1) as f64 * 0.5)))
}

fn inside(g: &Geometry, p: DVec3) -> bool {
    let v = g.matrix().inverse().transform_point3(p);
    (0..3).all(|a| v[a] >= -0.5 && v[a] <= g.dims[a] as f64 - 0.5)
}

/// The same voxels in the same place: an image made from another (denoised, vesselness).
fn same_grid(a: &Geometry, b: &Geometry) -> bool {
    let (ma, mb) = (a.matrix().to_cols_array(), b.matrix().to_cols_array());
    a.dims[..3] == b.dims[..3] && ma.iter().zip(mb).all(|(x, y)| (x - y).abs() < 1e-3)
}

impl Space {
    /// The frame of `v`: the one it had, the one of its frame of reference, that of an open
    /// image on the same grid (`open`), or a new one near `near`.
    pub fn enter(&mut self, v: &Volume, open: &[(ImageKey, Geometry)], near: Option<&ImageKey>) -> FrameId {
        let key = ImageKey::of(v);
        if let Some(&f) = self.now.of.get(&key) {
            return f;
        }
        let by_uid = v.frame_of_reference.as_ref().and_then(|uid| self.now.frames.iter().position(|f| f.uid.as_ref() == Some(uid)));
        // (A file that names a frame of reference is believed: another's on the same numbers is
        // another examination by the same protocol.)
        let by_grid = || {
            let g = v.geometry.as_ref().filter(|_| v.frame_of_reference.is_none())?;
            open.iter().find(|(_, o)| same_grid(g, o)).and_then(|(k, _)| self.now.of.get(k).copied())
        };
        let f = by_uid.or_else(by_grid).unwrap_or_else(|| {
            let near = near.or(open.first().map(|o| &o.0)).and_then(|k| Some((self.now.of.get(k)?, &open.iter().find(|o| o.0 == *k)?.1)));
            let (pose, rough) = match (near, &v.geometry) {
                (Some((&n, there)), Some(g)) => {
                    let base = self.now.frames[n].pose;
                    if inside(there, centre(g)) || inside(g, centre(there)) {
                        (base, Some(Rough::Scanner))
                    } else {
                        (DMat4::from_translation(base.transform_point3(centre(there)) - centre(g)), Some(Rough::Centres))
                    }
                }
                _ => (DMat4::IDENTITY, None),
            };
            self.now.frames.push(Frame { pose, parent: None, rough, first: pose, uid: v.frame_of_reference.clone() });
            self.now.frames.len() - 1
        });
        self.now.of.insert(key, f);
        f
    }

    pub fn frame_of(&self, k: &ImageKey) -> Option<FrameId> {
        self.now.of.get(k).copied()
    }

    pub fn frame(&self, f: FrameId) -> &Frame {
        &self.now.frames[f]
    }

    /// `k`'s world → the room.
    pub fn pose(&self, k: &ImageKey) -> DMat4 {
        self.frame_of(k).map_or(DMat4::IDENTITY, |f| self.now.frames[f].pose)
    }

    /// `moving`'s world → `reference`'s.
    pub fn between(&self, moving: &ImageKey, reference: &ImageKey) -> DMat4 {
        self.pose(reference).inverse() * self.pose(moving)
    }

    fn root(&self, mut f: FrameId) -> FrameId {
        while let Some((p, _)) = &self.now.frames[f].parent {
            f = *p;
        }
        f
    }

    pub fn relation(&self, a: &ImageKey, b: &ImageKey) -> Relation {
        match (self.frame_of(a), self.frame_of(b)) {
            (Some(a), Some(b)) if a == b => Relation::Same,
            (Some(a), Some(b)) if self.root(a) == self.root(b) => Relation::Registered,
            _ => Relation::Rough,
        }
    }

    /// Whether `f` is `above`, or was registered to it (through others too).
    fn under(&self, mut f: FrameId, above: FrameId) -> bool {
        loop {
            if f == above {
                return true;
            }
            match &self.now.frames[f].parent {
                Some((p, _)) => f = *p,
                None => return false,
            }
        }
    }

    fn remember(&mut self) {
        self.undo.push(self.now.clone());
        if self.undo.len() > UNDO_KEPT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Whether registering `moving` to `reference` can move `moving`'s frame as a whole. Not
    /// when both are in it: then `moving` leaves it.
    pub fn moves_together(&self, moving: &ImageKey, reference: &ImageKey) -> bool {
        self.frame_of(moving) != self.frame_of(reference)
    }

    /// Place `moving` on `reference` (`pose`: its world → the reference's). The reference, and
    /// all that is not in or registered to `moving`'s frame, stays where it is. With `alone`,
    /// `moving` first leaves its frame. `new_step`: one more step to undo (off while a drag
    /// goes on).
    pub fn register(&mut self, moving: &ImageKey, reference: &ImageKey, pose: DMat4, how: How, alone: bool, new_step: bool) {
        let (Some(m), Some(r)) = (self.frame_of(moving), self.frame_of(reference)) else { return };
        if moving == reference || !pose.is_finite() {
            return;
        }
        if new_step {
            self.remember();
        }
        let shared = self.now.of.values().filter(|f| **f == m).count() > 1;
        let m = if m == r || (alone && shared) {
            let own = self.now.frames[m].clone();
            // (What was registered to the frame stays with those left in it.)
            self.now.frames.push(Frame { parent: None, uid: None, first: own.pose, ..own });
            let new = self.now.frames.len() - 1;
            self.now.of.insert(moving.clone(), new);
            new
        } else {
            m
        };
        let to = self.now.frames[r].pose * pose;
        let step = to * self.now.frames[m].pose.inverse();
        // The reference was itself registered to what moves: it lets go of it, and is where it
        // is by what that was registered to.
        if self.under(r, m) {
            let mut top = r;
            while let Some((p, _)) = self.now.frames[top].parent.clone().filter(|(p, _)| *p != m) {
                top = p;
            }
            self.now.frames[top].parent = self.now.frames[m].parent.clone();
        }
        self.now.frames[m].parent = None;
        let along: Vec<FrameId> = (0..self.now.frames.len()).filter(|&f| f != m && self.under(f, m)).collect();
        for f in along {
            self.now.frames[f].pose = step * self.now.frames[f].pose;
        }
        let f = &mut self.now.frames[m];
        f.pose = to;
        f.parent = Some((r, how));
    }

    /// Put `k`'s frame (and what was registered to it) back where it was first placed, not
    /// registered to anything.
    pub fn reset(&mut self, k: &ImageKey) {
        let Some(m) = self.frame_of(k) else { return };
        self.remember();
        // An image taken out of its frame of reference goes back into it.
        let step = self.now.frames[m].first * self.now.frames[m].pose.inverse();
        for f in (0..self.now.frames.len()).filter(|&f| self.under(f, m)).collect::<Vec<_>>() {
            self.now.frames[f].pose = step * self.now.frames[f].pose;
        }
        self.now.frames[m].parent = None;
    }

    /// Put `v` back into its own frame of reference, from which it was moved alone.
    pub fn rejoin(&mut self, v: &Volume) -> bool {
        let Some(home) = self.home(v) else { return false };
        self.remember();
        self.now.of.insert(ImageKey::of(v), home);
        true
    }

    /// The frame of reference `v` was moved out of.
    pub fn home(&self, v: &Volume) -> Option<FrameId> {
        let uid = v.frame_of_reference.as_ref()?;
        let home = self.now.frames.iter().position(|f| f.uid.as_ref() == Some(uid))?;
        (self.frame_of(&ImageKey::of(v)) != Some(home)).then_some(home)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Images opened since keep the frame they were given.
    fn go(&mut self, mut to: Placed) -> Placed {
        for (k, f) in &self.now.of {
            if !to.of.contains_key(k) {
                while to.frames.len() <= *f {
                    let mut new = self.now.frames[to.frames.len()].clone();
                    new.parent = new.parent.filter(|(p, _)| *p < to.frames.len());
                    to.frames.push(new);
                }
                to.of.insert(k.clone(), *f);
            }
        }
        std::mem::replace(&mut self.now, to)
    }

    pub fn undo(&mut self) -> bool {
        let Some(p) = self.undo.pop() else { return false };
        let was = self.go(p);
        self.redo.push(was);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(p) = self.redo.pop() else { return false };
        let was = self.go(p);
        self.undo.push(was);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::volume;

    fn at(s: &Space, v: &Volume) -> DVec3 {
        s.pose(&ImageKey::of(v)).transform_point3(DVec3::ZERO)
    }

    fn shift(x: f64) -> DMat4 {
        DMat4::from_translation(DVec3::new(x, 0.0, 0.0))
    }

    /// A space with the given images opened one after the other.
    fn opened(vs: &[&Volume]) -> Space {
        let mut s = Space::default();
        let mut open = Vec::new();
        for v in vs {
            s.enter(v, &open, None);
            open.push((ImageKey::of(v), v.geometry.clone().unwrap()));
        }
        s
    }

    #[test]
    fn registering_moves_the_frame_of_reference_and_nothing_else() {
        // A current study of two series, a prior of two, and a third examination.
        let (a1, a2, b1, b2, c) = (volume("a1", Some("A"), 0.0), volume("a2", Some("A"), 0.0), volume("b1", Some("B"), 0.0), volume("b2", Some("B"), 5.0), volume("c", Some("C"), 0.0));
        let mut s = opened(&[&a1, &a2, &b1, &b2, &c]);
        let k = ImageKey::of;
        assert_eq!(s.relation(&k(&a1), &k(&a2)), Relation::Same);
        assert_eq!(s.relation(&k(&a1), &k(&b1)), Relation::Rough);
        s.register(&k(&b1), &k(&a1), shift(7.0), How::ByHand, false, true);
        assert_eq!(s.relation(&k(&a2), &k(&b2)), Relation::Registered);
        assert_eq!([at(&s, &a1).x, at(&s, &a2).x, at(&s, &b1).x, at(&s, &b2).x, at(&s, &c).x], [0.0, 0.0, 7.0, 7.0, 0.0]);
        // What was registered to the prior goes with it when that is registered anew.
        s.register(&k(&c), &k(&b2), shift(1.0), How::ByHand, false, true);
        s.register(&k(&b2), &k(&a2), shift(10.0), How::ByHand, false, true);
        assert_eq!([at(&s, &a1).x, at(&s, &b1).x, at(&s, &c).x], [0.0, 10.0, 11.0]);
        assert!(s.undo() && s.undo() && s.undo() && !s.undo());
        assert_eq!([at(&s, &b1).x, at(&s, &c).x], [0.0, 0.0]);
        assert_eq!(s.relation(&k(&a1), &k(&b1)), Relation::Rough);
        assert!(s.redo());
        assert_eq!(at(&s, &b2).x, 7.0);
    }

    #[test]
    fn a_scan_registered_within_its_frame_leaves_it_alone() {
        let (a1, a2, a3) = (volume("a1", Some("A"), 0.0), volume("a2", Some("A"), 0.0), volume("a3", Some("A"), 0.0));
        let mut s = opened(&[&a1, &a2, &a3]);
        let k = ImageKey::of;
        assert!(!s.moves_together(&k(&a2), &k(&a1)));
        s.register(&k(&a2), &k(&a1), shift(2.0), How::ByHand, false, true);
        assert_eq!([at(&s, &a1).x, at(&s, &a2).x, at(&s, &a3).x], [0.0, 2.0, 0.0]);
        assert_eq!((s.relation(&k(&a2), &k(&a1)), s.relation(&k(&a3), &k(&a1))), (Relation::Registered, Relation::Same));
        // Again: it is moved, not split once more.
        s.register(&k(&a2), &k(&a1), shift(3.0), How::ByHand, false, true);
        assert_eq!((at(&s, &a2).x, s.now.frames.len()), (3.0, 2));
        assert!(s.home(&a2).is_some() && s.rejoin(&a2) && s.home(&a2).is_none());
        assert_eq!(s.relation(&k(&a2), &k(&a3)), Relation::Same);
    }

    #[test]
    fn one_scan_of_a_study_can_be_moved_alone() {
        let (a, b1, b2) = (volume("a", Some("A"), 0.0), volume("b1", Some("B"), 0.0), volume("b2", Some("B"), 0.0));
        let mut s = opened(&[&a, &b1, &b2]);
        let k = ImageKey::of;
        s.register(&k(&b1), &k(&a), shift(4.0), How::ByHand, true, true);
        assert_eq!([at(&s, &b1).x, at(&s, &b2).x], [4.0, 0.0]);
    }

    #[test]
    fn the_reference_stays_even_when_it_was_registered_to_what_moves() {
        let (a, b, c) = (volume("a", Some("A"), 0.0), volume("b", Some("B"), 0.0), volume("c", Some("C"), 0.0));
        let mut s = opened(&[&a, &b, &c]);
        let k = ImageKey::of;
        // c on b on a; then a on c.
        s.register(&k(&b), &k(&a), shift(1.0), How::ByHand, false, true);
        s.register(&k(&c), &k(&b), shift(1.0), How::ByHand, false, true);
        s.register(&k(&a), &k(&c), shift(-5.0), How::ByHand, false, true);
        assert_eq!([at(&s, &a).x, at(&s, &b).x, at(&s, &c).x], [-3.0, 1.0, 2.0]);
        for (x, y) in [(&a, &b), (&b, &c), (&a, &c)] {
            assert_eq!(s.relation(&k(x), &k(y)), Relation::Registered);
        }
    }

    #[test]
    fn scans_of_other_spaces_are_put_near_and_said_not_to_be_registered() {
        let (a, near, far, derived) = (volume("a", Some("A"), 0.0), volume("near", Some("B"), 3.0), volume("far", None, 900.0), volume("a denoised", None, 0.0));
        let mut s = opened(&[&a, &near, &far, &derived]);
        let k = ImageKey::of;
        let rough = |s: &Space, v| s.frame(s.frame_of(&k(v)).unwrap()).rough;
        assert_eq!((rough(&s, &near), rough(&s, &far)), (Some(Rough::Scanner), Some(Rough::Centres)));
        assert_eq!((at(&s, &near).x, at(&s, &far).x), (0.0, -900.0));
        assert_eq!(s.relation(&k(&derived), &k(&a)), Relation::Same);
        s.register(&k(&far), &k(&a), shift(-890.0), How::ByHand, false, true);
        s.reset(&k(&far));
        assert_eq!((at(&s, &far).x, s.relation(&k(&far), &k(&a))), (-900.0, Relation::Rough));
    }

    #[test]
    fn undo_keeps_images_opened_since() {
        let (a, b, c) = (volume("a", Some("A"), 0.0), volume("b", Some("B"), 0.0), volume("c", Some("C"), 0.0));
        let mut s = opened(&[&a, &b]);
        let k = ImageKey::of;
        s.register(&k(&b), &k(&a), shift(1.0), How::ByHand, false, true);
        s.enter(&c, &[(k(&a), a.geometry.clone().unwrap())], None);
        assert!(s.undo());
        assert_eq!((at(&s, &b).x, s.relation(&k(&c), &k(&b))), (0.0, Relation::Rough));
        assert!(s.frame_of(&k(&c)).is_some());
    }
}

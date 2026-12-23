//! Following a vessel: one slice view is its cross-section, the other two run along it, and all
//! three go along it together. Which view is across and how each is held is decided once, where
//! following starts; from there the planes are carried by the path's own frame
//! (`mm_segment::VesselPath`), so that the picture neither flips nor spins on a bend, and coming
//! back to a place shows the same picture.

use crate::vessel_path::{smallest, PathState};
use crate::SegmentationWorkspace;
use glam::{DQuat, DVec3};
use mm_segment::PathFrame;
use polymix_imaging::oblique::{vessel_frames, Frame};
use polymix_imaging::{Measurement, SliceResponse};

/// Two directions this close are one (as measurements on turned planes have it).
const SAME: f64 = 1.0 - 1e-6;

/// The planes going along the path shown.
#[derive(Clone, Debug)]
pub(crate) struct Following {
    /// The view across the vessel (index into the views).
    pub across: usize,
    /// Each view's right, down and normal in the path's frame: along the tangent, `u` and `v`.
    local: [Frame; 3],
    /// The planes and the crosshair (voxel) as they were last set: what differs from them was
    /// moved by something else.
    set: [Frame; 3],
    cursor: DVec3,
    /// The views that are to have the crosshair in their middle when next drawn.
    pub recentre: [bool; 3],
    /// What it was before the mouse button went down, for a drag that is taken back.
    rest: Option<Rest>,
}

#[derive(Clone, Copy, Debug)]
struct Rest {
    s: f64,
    local: [Frame; 3],
    set: [Frame; 3],
    cursor: DVec3,
    /// How the vessel view was turned.
    turn: f64,
}

/// `f` in the frame of the path at `at`.
fn local(f: &Frame, at: &PathFrame) -> Frame {
    f.map(|x| DVec3::new(x.dot(at.tangent), x.dot(at.u), x.dot(at.v)))
}

impl Following {
    /// From `frames` as they are shown at `at`, one of them across the vessel there.
    fn of(frames: [Frame; 3], across: usize, at: &PathFrame, cursor: DVec3) -> Self {
        Self { across, local: frames.map(|f| local(&f, at)), set: frames, cursor, recentre: [true; 3], rest: None }
    }

    /// Anew at `at`: the view most nearly across the vessel becomes its cross-section. One of the
    /// others shows the vessel as the vessel view has it, turned by `turn` (radians).
    fn start(at: &PathFrame, cursor: DVec3, turn: f64) -> Self {
        let (frames, across) = vessel_frames(at.tangent, at.dir(turn));
        Self::of(frames, across, at, cursor)
    }

    /// From planes that followed another path (another centerline's, the other scan's), turned
    /// as little as puts the one most nearly across this path across it: the picture stays as it
    /// was held.
    fn carried_on(frames: [Frame; 3], at: &PathFrame, cursor: DVec3) -> Self {
        let off = |j: usize| frames[j][2].dot(at.tangent).abs();
        let across = (0..3).max_by(|&a, &b| off(a).total_cmp(&off(b))).unwrap_or(0);
        let n = frames[across][2];
        let q = DQuat::from_rotation_arc(n.normalize(), at.tangent * n.dot(at.tangent).signum());
        Self::of(frames.map(|f| f.map(|x| (q * x).normalize())), across, at, cursor)
    }

    /// The three planes at `at`.
    fn frames(&self, at: &PathFrame) -> [Frame; 3] {
        self.local.map(|f| f.map(|l| at.tangent * l.x + at.u * l.y + at.v * l.z))
    }
}

/// How far a distance along the path is rounded: far below what is seen, so that steps there and
/// back add up to nothing.
fn rounded(mm: f64) -> f64 {
    const PER_MM: f64 = (1u64 << 20) as f64;
    (mm * PER_MM).round() / PER_MM
}

/// Whether `c` (RAS) lies near enough to the path at `s` (it is `off` from it) to be in the
/// vessel, or in the same one as another scan shows it.
fn near(p: &PathState, s: f64, off: f64) -> bool {
    off <= (2.0 * p.path.at(s).radius).max(3.0)
}

/// What the mouse did in one scan's slice views that moves the vessel followed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Went {
    /// Voxels along the vessel: the wheel and the left drag over its cross-section.
    along: f32,
    /// The view a button is down in.
    touched: Option<usize>,
    /// The drag was the first button of another one after all.
    undone: bool,
}

impl Went {
    pub fn of(responses: &[(mm_volume::slice::Plane, SliceResponse)]) -> Self {
        let on = |r: &SliceResponse| r.response.is_pointer_button_down_on() || r.response.clicked() || r.response.drag_stopped();
        Self {
            along: responses.iter().map(|(_, r)| r.along).sum(),
            touched: responses.iter().rev().find(|(_, r)| on(r)).and_then(|(plane, _)| crate::PLANES.iter().position(|p| p == plane)),
            undone: responses.iter().any(|(_, r)| r.along_undone),
        }
    }
}

/// Side by side, the vessel followed and shown in the vessel view is the scan in use's; while that
/// scan has no centerline, it goes on being the other scan's. That scan is lent to the workspace
/// for what is done along it.
impl SegmentationWorkspace {
    /// The scan (0 or 1) whose vessel is followed and shown.
    pub(crate) fn vessel_scan(&self) -> usize {
        let held = self.scans.editing_second as usize;
        let Some(o) = self.scans.other.as_deref().filter(|_| self.side_by_side()) else { return held };
        let traced = |n: usize| if n == held { self.vessels.result.is_some() } else { o.vessels.result.is_some() };
        let used = if self.scans.lent { 1 - held } else { held };
        if traced(used) || !traced(1 - used) { used } else { 1 - used }
    }

    /// It is the scan the workspace holds.
    pub(crate) fn leads_vessel(&self) -> bool {
        self.vessel_scan() == self.scans.editing_second as usize
    }

    /// Do `f` with that scan in the workspace.
    pub(crate) fn on_vessel<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.on_side(self.vessel_scan(), f)
    }

    /// Whether going to a place along the vessel turns the planes: one setting for both scans.
    pub(crate) fn set_align(&mut self, on: bool) {
        self.vessels.align = on;
        if let Some(o) = &mut self.scans.other {
            o.vessels.align = on;
        }
    }

    /// Its vessels.
    pub(crate) fn vessels_shown(&self) -> &crate::vessels::Vessels {
        match &self.scans.other {
            Some(o) if !self.leads_vessel() => &o.vessels,
            _ => &self.vessels,
        }
    }

    /// The view of the scan held that shows the cross-section of the vessel followed.
    pub(crate) fn cross_section(&self) -> Option<usize> {
        if self.leads_vessel() { self.across() } else { self.across_beside() }
    }

    /// Go to `mm` along the path shown. While the vessel is followed ([`crate::vessels::Vessels::align`])
    /// the planes go along; otherwise the crosshair alone does.
    pub(crate) fn go_along(&mut self, mm: f64) {
        self.sync_path();
        let (Some(vol), Some(p), true) = (&self.volume, &self.vessels.path, self.state.is_some()) else { return };
        let s = rounded(mm).clamp(0.0, p.path.length());
        let at = p.path.at(s);
        let cursor = vol.geometry.matrix().inverse().transform_point3(at.centre);
        self.vessels.s = s;
        self.vessels.away = false;
        if !self.vessels.align {
            self.vessels.following = None;
            self.vessels.seen = Some(cursor);
            self.state.as_mut().expect("checked").cursor = cursor;
            return;
        }
        let new = self.vessels.following.is_none();
        let f = self.vessels.following.get_or_insert_with(|| Following::start(&at, cursor, self.pane.turn_deg.to_radians()));
        (f.set, f.cursor, f.recentre) = (f.frames(&at), cursor, [true; 3]);
        self.put(new);
    }

    /// Show the planes and the crosshair as `following` has them; `new`: it has just begun.
    fn put(&mut self, new: bool) {
        let (Some(f), Some(st)) = (&self.vessels.following, &mut self.state) else { return };
        let turned = st.frames != Some(f.set);
        if turned || st.cursor != f.cursor {
            self.scans.pair.quick.went_along(self.scans.editing_second as usize, f.across);
        }
        (st.frames, st.cursor, st.resliced) = (Some(f.set), f.cursor, false);
        if new {
            // (The pan framed something else: the vessel would be beside the view.)
            self.views.iter_mut().for_each(|v| v.drop_pan());
        }
        if !self.in_mpr() {
            self.set_mpr(true);
        }
        // (What is being drawn is on the scan in use.)
        let used = self.scans.editing_second != self.scans.lent;
        self.on_side(used as usize, |ws| {
            if turned && (ws.stroke.is_some() || ws.sketch.as_ref().is_some_and(|s| s.dragging)) {
                ws.planes_moved();
            }
        });
    }

    /// Turn the two views along the vessel followed by `angle` (radians) about it.
    pub(crate) fn turn_following(&mut self, angle: f64) {
        let v = &mut self.vessels;
        let (Some(f), Some(p)) = (&mut v.following, &v.path) else { return };
        for j in (0..3).filter(|j| *j != f.across) {
            f.local[j] = polymix_imaging::oblique::rotated(f.local[j], DVec3::X, angle);
        }
        f.set = f.frames(&p.path.at(v.s));
        self.put(false);
    }

    /// `n` voxels on along the vessel (towards the path's end; fractions of one too).
    pub(crate) fn step_along(&mut self, n: f64) {
        let Some(vol) = &self.volume else { return };
        self.go_along(self.vessels.s + rounded(n * smallest(&vol.geometry)));
    }

    /// The view across the vessel followed.
    pub(crate) fn across(&self) -> Option<usize> {
        self.vessels.following.as_ref().map(|f| f.across)
    }

    /// The pointer is over the cross-section of the vessel followed.
    pub(crate) fn over_cross_section(&self) -> bool {
        self.cross_section().zip(self.hover).is_some_and(|(k, (plane, _))| crate::PLANES[k] == plane)
    }

    /// The planes of the scan held were set some other way: that ends following, also of the other
    /// scan's vessel while these go along with it.
    pub(crate) fn planes_let_go(&mut self, why: &str) {
        if self.leads_vessel() || self.across_beside().is_some() {
            self.on_vessel(|ws| ws.stop_following(why));
        }
    }

    /// End following, the planes staying as they are, and say why.
    pub(crate) fn stop_following(&mut self, why: &str) {
        if self.vessels.following.take().is_some() {
            self.say(why, false);
        }
    }

    /// Following goes on along another path: the one chosen now, or the same segment's extracted
    /// again. Where the two pass through the same place the crosshair stays there.
    pub(crate) fn follow_path(&mut self) {
        if self.vessels.following.is_none() {
            return;
        }
        let (Some(vol), Some(p), Some((frames, cursor))) = (&self.volume, &self.vessels.path, self.state.as_ref().and_then(|s| Some((s.frames?, s.cursor)))) else {
            self.vessels.following = None;
            return;
        };
        let at = p.path.at(self.vessels.s);
        let here = (vol.geometry.world(cursor) - at.centre).dot(at.tangent).abs() <= 0.5 * smallest(&vol.geometry) && near(p, at.s, vol.geometry.world(cursor).distance(at.centre));
        self.vessels.following = Some(Following::carried_on(frames, &at, cursor));
        if here {
            let f = self.vessels.following.as_mut().expect("just made");
            f.set = f.frames(&at);
            self.put(false);
        } else {
            self.go_along(self.vessels.s);
        }
    }

    /// Keep the planes with the vessel when something else moved them or the crosshair. In the
    /// cross-section the place stays; anywhere else it becomes the nearest one of the path, the
    /// crosshair staying where it was put (`moved_in`: the view it was moved in, where it stays
    /// under the pointer; the others show it in their middle). A turn within the cross-section
    /// is kept; any other ends following. `held`: a mouse button is down.
    pub(crate) fn follow_vessel(&mut self, moved_in: Option<usize>, held: bool) {
        self.sync_path();
        let v = &mut self.vessels;
        let Some(f) = &mut v.following else { return };
        let (Some(vol), Some(p), Some(st)) = (&self.volume, &v.path, &mut self.state) else {
            v.following = None;
            return;
        };
        let Some(now) = st.frames.filter(|_| st.mpr) else {
            v.following = None;
            return;
        };
        // A drag taken back (the other button joined it) puts all of it back.
        if let Some(r) = f.rest.filter(|r| held && (r.set, r.cursor) == (now, st.cursor)) {
            (v.s, f.local, f.set, f.cursor) = (r.s, r.local, r.set, r.cursor);
            self.pane.turn_deg = r.turn;
        }
        let at = p.path.at(v.s);
        if now != f.set {
            // (Against the vessel, not against the frame before: a slow turn is one too.)
            if now[f.across][2].dot(at.tangent).abs() < SAME - 1e-9 {
                return self.stop_following("Stopped following the vessel: its cross-section was tilted");
            }
            // (The vessel view turns with the two views along the vessel.)
            if let Some(j) = (0..3).find(|&j| j != f.across && now[j][2] != f.set[j][2]) {
                let (a, b) = (f.set[j][2], now[j][2]);
                self.pane.turn_by(a.cross(b).dot(at.tangent).atan2(a.dot(b)));
            }
            for j in (0..3).filter(|&j| now[j] != f.set[j]) {
                f.local[j] = local(&now[j], &at);
            }
            f.set = now;
        }
        if st.cursor != f.cursor {
            f.cursor = st.cursor;
            let c = vol.geometry.world(st.cursor);
            if (c - at.centre).dot(at.tangent).abs() > 0.5 * smallest(&vol.geometry) {
                v.s = rounded(p.path.nearest(c).0).clamp(0.0, p.path.length());
                f.set = f.frames(&p.path.at(v.s));
                st.frames = Some(f.set);
                f.recentre = std::array::from_fn(|j| Some(j) != moved_in);
            }
        }
        if !held {
            f.rest = Some(Rest { s: v.s, local: f.local, set: f.set, cursor: f.cursor, turn: self.pane.turn_deg });
        }
    }

    /// The slice views' mouse while a vessel is followed: the wheel and left drag over the
    /// cross-section go along it. (Either scan's views, side by side.)
    pub(crate) fn follow_input(&mut self, went: Went, ctx: &egui::Context) {
        if self.across().is_none() {
            let was = (self.vessels.s, self.vessels.away);
            self.sync_path();
            if was != (self.vessels.s, self.vessels.away) {
                ctx.request_repaint();
            }
            return;
        }
        let (was, held) = ((self.vessels.s, self.state.as_ref().and_then(|s| s.frames)), ctx.input(|i| i.pointer.any_down()));
        self.follow_vessel(went.touched, held);
        if let Some(r) = self.vessels.following.as_ref().and_then(|f| f.rest).filter(|_| went.undone) {
            self.go_along(r.s);
        }
        if went.along != 0.0 && self.vessels.following.is_some() {
            self.step_along(went.along as f64);
        }
        if was != (self.vessels.s, self.state.as_ref().and_then(|s| s.frames)) {
            ctx.request_repaint();
        }
    }

    /// The other scan has just come into the views, the planes carried over to it. If the vessel
    /// was followed in the one before (`followed`), it is followed on along this one's path, if
    /// that runs here. If it could not be followed there (`no_path`: that scan has no centerline)
    /// and the planes come back as they left, following goes on where it was. `still`: nothing
    /// may move now (the scans are side by side); the planes come square to this path when it is
    /// gone along.
    pub(crate) fn follow_into(&mut self, followed: bool, no_path: bool, still: bool) -> Option<&'static str> {
        let (old, old_s) = (self.vessels.following.take(), self.vessels.s);
        // (Not taken for a change of path: it is this scan's own.)
        self.sync_path();
        let (vol, st, p) = (self.volume.as_ref()?, self.state.as_mut()?, self.vessels.path.as_ref()?);
        let frames = st.frames.filter(|_| st.mpr)?;
        if !followed {
            let back = |o: &Following| o.set.iter().flatten().zip(frames.iter().flatten()).all(|(a, b)| a.distance(*b) < 1e-6);
            if let Some(o) = old.filter(|o| no_path && self.vessels.align && back(o)) {
                (self.vessels.s, self.vessels.away) = (old_s, false);
                st.frames = Some(o.set);
                if st.cursor.distance(o.cursor) < 1e-6 {
                    st.cursor = o.cursor;
                }
                self.vessels.following = Some(o);
            }
            return None;
        }
        let (s, off) = p.path.nearest(vol.geometry.world(st.cursor));
        if !near(p, s, off) {
            return Some("not following the vessel: this scan's centerline does not run here");
        }
        let s = rounded(s).clamp(0.0, p.path.length());
        let at = p.path.at(s);
        let mut f = Following::carried_on(frames, &at, st.cursor);
        f.set = if still { frames } else { f.frames(&at) };
        (self.vessels.s, self.vessels.away) = (s, false);
        if still {
            f.recentre = [false; 3];
            self.vessels.following = Some(f);
            return None;
        }
        self.vessels.following = Some(f);
        self.put(old.is_none());
        None
    }

    /// Go to measurement `m` (`voxel`: a point of it inside the image). One made on the planes
    /// of a vessel being followed is seen only on that very plane: the place where the planes
    /// are that one again is found. Where there is none, following ends and its plane is shown.
    /// (The vessel followed may be the other scan's: [`Self::vessel_scan`].)
    pub(crate) fn go_to_measurement(&mut self, k: Option<usize>, voxel: DVec3) {
        let made_on = |m: &Measurement| Some((crate::PLANES.iter().position(|p| *p == m.plane)?, m.frame?));
        let on = k.and_then(|k| self.measure.items.get(k)).and_then(made_on).filter(|_| self.vessels_shown().following.is_some());
        if let Some((view, stored)) = on.filter(|_| !self.leads_vessel()) {
            if self.across_beside().is_some() {
                return self.follow_beside(view, stored, voxel);
            }
            // (Not cut alike, this scan's planes are its own.)
            if let (Some(vol), Some(st)) = (&self.volume, self.state.as_mut().filter(|s| s.mpr)) {
                let now = st.frames.unwrap_or_else(|| polymix_imaging::grid_frames(vol));
                st.frames = Some(with_plane(now, view, stored));
                st.resliced = false;
                self.planes_moved();
            }
        }
        if let Some(st) = &mut self.state {
            st.cursor = voxel;
        }
        if let Some((view, stored)) = on.filter(|_| self.leads_vessel()) {
            self.follow_to(view, stored, voxel);
        }
    }

    /// The same for a plane and a place of the scan held, in the other scan, whose vessel both
    /// go along: this one's crosshair and planes come with it.
    fn follow_beside(&mut self, view: usize, stored: Frame, voxel: DVec3) {
        let (Some(to_voxel), to) = (self.other_to_voxel(), self.to_other_as_kept()) else { return };
        // (The plane there that is carried over to this one here, whatever the placement.)
        let here = crate::scans::carried([DVec3::X, DVec3::Y, DVec3::Z], &to.inverse());
        let there = stored.map(|x| DVec3::from_array(here.map(|h| h.dot(x))));
        self.on_vessel(|ws| {
            let at = to_voxel.transform_point3(voxel);
            if let Some(st) = &mut ws.state {
                st.cursor = at;
            }
            ws.follow_to(view, there, at);
        });
        self.link();
    }

    fn follow_to(&mut self, view: usize, stored: Frame, voxel: DVec3) {
        let (Some(vol), Some(p), Some(f)) = (&self.volume, &self.vessels.path, &mut self.vessels.following) else { return };
        let c = vol.geometry.world(voxel);
        let found = if view == f.across { place_of_plane(p, c, stored[2]) } else { place_of_side(p, f, view, c, stored[2]) };
        f.recentre = [true; 3];
        if let Some(s) = found {
            self.vessels.s = s;
            let at = p.path.at(s);
            let mut frames = f.frames(&at);
            if view == f.across {
                // (Held as it was: the other two turn along.)
                let (a, b) = (frames[view][0], stored[0]);
                let angle = a.cross(b).dot(at.tangent).atan2(a.dot(b));
                frames = frames.map(|x| polymix_imaging::oblique::rotated(x, at.tangent, angle));
                self.pane.turn_by(angle);
            }
            frames[view] = stored;
            f.local = frames.map(|x| local(&x, &at));
            (f.set, f.cursor) = (frames, voxel);
            return self.put(false);
        }
        (f.set, f.cursor) = (with_plane(f.set, view, stored), voxel);
        self.put(false);
        self.stop_following("Stopped following the vessel: this was measured on another plane");
    }
}

/// View `view` as `stored`, the other two to it as they are in `frames`.
fn with_plane(frames: [Frame; 3], view: usize, stored: Frame) -> [Frame; 3] {
    let from = glam::DMat3::from_cols(frames[view][0], frames[view][1], frames[view][2]);
    let turn = glam::DMat3::from_cols(stored[0], stored[1], stored[2]) * from.transpose();
    let mut frames = frames.map(|f| f.map(|x| (turn * x).normalize()));
    frames[view] = stored;
    frames
}

/// How far along a path to look for a plane from the point nearest to it: the planes across a
/// bent vessel meet beside it.
fn reach(p: &PathState, s: f64) -> f64 {
    (4.0 * p.path.at(s).radius).max(10.0)
}

/// Where the plane across the path holds `c` and has the normal `n` (either way round).
fn place_of_plane(p: &PathState, c: DVec3, n: DVec3) -> Option<f64> {
    let (near, step) = (p.path.nearest(c).0, p.path.step());
    let off = |s: f64| {
        let at = p.path.at(s);
        (c - at.centre).dot(at.tangent)
    };
    let (lo, hi) = ((near - reach(p, near)).max(0.0), (near + reach(p, near)).min(p.path.length()));
    let count = ((hi - lo) / step).ceil().max(1.0) as usize;
    let at = |k: usize| lo + (hi - lo) * k as f64 / count as f64;
    let mut best: Option<(f64, f64)> = None;
    for k in 0..count {
        let (mut a, mut b) = (at(k), at(k + 1));
        let first = off(a);
        if first * off(b) > 0.0 {
            continue;
        }
        for _ in 0..60 {
            let m = 0.5 * (a + b);
            if off(m) * first > 0.0 { a = m } else { b = m }
        }
        let s = 0.5 * (a + b);
        let same = p.path.at(s).tangent.dot(n).abs();
        if best.is_none_or(|x| same > x.1) {
            best = Some((s, same));
        }
    }
    best.filter(|x| x.1 > SAME).map(|x| x.0)
}

/// Where view `j`, one along the vessel, has the normal `n`: the place nearest to `c` of those.
fn place_of_side(p: &PathState, f: &Following, j: usize, c: DVec3, n: DVec3) -> Option<f64> {
    let (near, step) = (p.path.nearest(c).0, p.path.step());
    let same = |s: f64| f.frames(&p.path.at(s))[j][2].dot(n).abs();
    let (lo, hi) = ((near - reach(p, near)).max(0.0), (near + reach(p, near)).min(p.path.length()));
    let count = ((hi - lo) / step).ceil() as usize;
    let places: Vec<f64> = std::iter::once(near).chain((0..=count).map(|k| (lo + k as f64 * step).min(hi))).collect();
    let good = places.iter().copied().filter(|&s| same(s) > SAME).min_by(|a, b| (a - near).abs().total_cmp(&(b - near).abs()));
    good.or_else(|| {
        let best = places.into_iter().max_by(|&a, &b| same(a).total_cmp(&same(b)))?;
        let (mut a, mut b) = ((best - step).max(lo), (best + step).min(hi));
        for _ in 0..60 {
            let (x, y) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
            if same(x) < same(y) { a = x } else { b = y }
        }
        Some(0.5 * (a + b)).filter(|&s| same(s) > SAME)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::effects::Effect;
    use crate::scans::tests::{scan, source};
    use crate::vessel_path::tests::button;
    use crate::vessels::VesselResult;
    use egui::{pos2, vec2, Context, Event, Modifiers, MouseWheelUnit, PointerButton, Pos2, RawInput, Rect, Vec2};
    use glam::DMat4;
    use mm_segment::{Branch, CenterlinePoint, Centerlines, PathStart, VesselPath};
    use mm_volume::load::LoadedVolume;
    use polymix_imaging::ViewMap;

    /// A centerline as extracted, through `points` (RAS), the vessel 3 mm wide.
    pub(crate) fn line(vol: &LoadedVolume, points: &[DVec3], id: u64) -> VesselResult {
        let inverse = vol.geometry.matrix().inverse();
        let points: Vec<CenterlinePoint> = points.iter().map(|p| CenterlinePoint { voxel: inverse.transform_point3(*p).to_array(), ras: p.to_array(), radius_mm: 1.5 }).collect();
        let length_mm = points.windows(2).map(|w| DVec3::from(w[0].ras).distance(DVec3::from(w[1].ras))).sum();
        let tree = Centerlines { branches: vec![Branch { points, parent: None, length_mm }], left_out: 0.0 };
        VesselResult { id, label: 1, version: 0, tree, sections: vec![vec![]], narrowest: vec![None], diameters: vec![None] }
    }

    /// A vessel bending by 100 degrees, 18 mm around, up and then to the patient's left.
    fn bend() -> Vec<DVec3> {
        let t = DVec3::new(0.1, 0.2, 1.0).normalize();
        let n = (DVec3::new(-1.0, 0.3, 0.0) - t * DVec3::new(-1.0, 0.3, 0.0).dot(t)).normalize();
        (0..=200).map(|k| (k as f64 * 0.5).to_radians()).map(|a| (t * a.sin() + n * (1.0 - a.cos())) * 18.0 - (t + n) * 9.0).collect()
    }

    fn volume(name: &str, axes: [DVec3; 3]) -> LoadedVolume {
        scan(name, [64, 64, 64], 0.8, axes, DVec3::ZERO, DMat4::IDENTITY)
    }

    /// A workspace with the bent vessel's centerline (against the way it runs with `back`), and
    /// following it from `at` mm.
    fn following(ctx: &Context, back: bool, at: f64) -> SegmentationWorkspace {
        let mut ws = SegmentationWorkspace::new(ctx, None);
        ws.finish_loading(Ok(volume("a", [DVec3::X, DVec3::Y, DVec3::Z])), false);
        ws.source = Some(source("a"));
        let mut points = bend();
        if back {
            points.reverse();
        }
        ws.vessels.result = Some(line(ws.volume.as_ref().unwrap(), &points, 900 + back as u64));
        frame(&mut ws, ctx, vec![]);
        ws.go_along(at);
        frame(&mut ws, ctx, vec![]);
        frame(&mut ws, ctx, vec![]);
        ws
    }

    const SCREEN: Vec2 = vec2(1000.0, 800.0);

    /// A frame of the views, with the keys.
    fn frame(ws: &mut SegmentationWorkspace, ctx: &Context, events: Vec<Event>) {
        let input = RawInput { time: Some(ctx.input(|i| i.time) + 0.05), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)), events, ..Default::default() };
        let _ = ctx.run_ui(input, |ui| {
            ws.keys(ui.ctx());
            ws.views_ui(ui, None);
        });
    }

    fn map(ws: &SegmentationWorkspace, k: usize) -> ViewMap {
        ws.views[k].map_now(ws.volume.as_ref().unwrap(), ws.state.as_ref().unwrap(), ws.rects[[0, 2, 3][k]])
    }

    fn crosshair(ws: &SegmentationWorkspace, k: usize) -> Pos2 {
        map(ws, k).project(ws.state.as_ref().unwrap().cursor).0
    }

    fn world(ws: &SegmentationWorkspace) -> DVec3 {
        ws.volume.as_ref().unwrap().geometry.world(ws.state.as_ref().unwrap().cursor)
    }

    fn frames(ws: &SegmentationWorkspace) -> [Frame; 3] {
        ws.state.as_ref().unwrap().frames.expect("turned")
    }

    fn wheel(delta: f32, unit: MouseWheelUnit) -> Event {
        Event::MouseWheel { source: egui::MouseWheelSource::Wheel, unit, delta: vec2(0.0, delta), phase: egui::TouchPhase::Move, modifiers: Modifiers::NONE }
    }

    fn drag(ws: &mut SegmentationWorkspace, ctx: &Context, from: Pos2, to: Pos2) {
        frame(ws, ctx, vec![Event::PointerMoved(from)]);
        frame(ws, ctx, vec![button(from, true)]);
        for k in 1..=10 {
            frame(ws, ctx, vec![Event::PointerMoved(from.lerp(to, k as f32 / 10.0))]);
        }
    }

    /// The crosshair's line of plane `other` in view `k`: its direction on the screen, and its
    /// turning dot (84 points from the view's edge).
    fn dot(ws: &SegmentationWorkspace, k: usize, other: usize) -> Pos2 {
        let (f, m, c) = (frames(ws), map(ws, k), crosshair(ws, k));
        let d = f[k][2].cross(f[other][2]);
        let d = vec2(d.dot(f[k][0]) as f32, d.dot(f[k][1]) as f32).normalized();
        let far = |x: f32, d: f32, lo: f32, hi: f32| if d > 1e-6 { (hi - x) / d } else if d < -1e-6 { (lo - x) / d } else { f32::INFINITY };
        let end = far(c.x, d.x, m.rect.left(), m.rect.right()).min(far(c.y, d.y, m.rect.top(), m.rect.bottom()));
        c + d * (end - 84.0)
    }

    #[test]
    fn stepping_along_a_bend_turns_the_picture_no_more_than_the_vessel() {
        let helix: Vec<DVec3> = (0..=600).map(|k| k as f64 * 0.01).map(|a| DVec3::new(12.0 * a.cos(), 12.0 * a.sin(), 6.0 * a)).collect();
        for points in [bend(), helix] {
            for back in [false, true] {
                let mut points = points.clone();
                if back {
                    points.reverse();
                }
                let vol = volume("a", [DVec3::X, DVec3::Y, DVec3::Z]);
                let path = VesselPath::new(&line(&vol, &points, 1).tree.branches[0], 0.8).unwrap();
                let f = Following::start(&path.at(0.0), DVec3::ZERO, 0.0);
                let hand = |f: &Frame| f[0].cross(f[1]).dot(f[2]);
                let (mut was, mut t) = (f.frames(&path.at(0.0)), path.at(0.0).tangent);
                assert!(was[f.across][2].dot(t).abs() > SAME);
                let hands = was.map(|f| hand(&f).signum());
                for k in 1..=(path.length() / 0.3) as usize {
                    let at = path.at(k as f64 * 0.3);
                    let now = f.frames(&at);
                    let turned = |a: DVec3, b: DVec3| a.cross(b).length().atan2(a.dot(b));
                    for j in 0..3 {
                        assert!(turned(was[j][0], now[j][0]) <= turned(t, at.tangent) + 1e-6, "{k} {j}");
                        assert!((hand(&now[j]) - hands[j]).abs() < 1e-9);
                    }
                    assert!(now[f.across][2].dot(at.tangent).abs() > SAME);
                    (was, t) = (now, at.tangent);
                }
            }
        }
    }

    #[test]
    fn steps_there_and_back_show_the_same_and_keep_the_vessel_in_the_middle() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 4.0);
        // Zoomed and panned to something else before it began (the pan goes, the zoom stays).
        ws.set_mpr(false);
        frame(&mut ws, &ctx, vec![]);
        for v in &mut ws.views {
            (v.nav.zoom, v.nav.pan) = (4.0, vec2(600.0, -500.0));
        }
        frame(&mut ws, &ctx, vec![]);
        ws.go_along(4.0);
        frame(&mut ws, &ctx, vec![]);
        for k in 0..3 {
            assert!(crosshair(&ws, k).distance(map(&ws, k).rect.center()) < 0.5, "{k}: {} in {:?}", crosshair(&ws, k), map(&ws, k).rect);
            assert_eq!(ws.views[k].nav.zoom, 4.0);
        }
        // The user's own pan from now on is kept.
        ws.views[2].nav.pan = vec2(30.0, 12.0);
        let (start, cursor, s) = (frames(&ws), ws.state.as_ref().unwrap().cursor, ws.vessels.s);
        let mut seen = Vec::new();
        for n in 0..200 {
            ws.step_along(if n % 3 == 0 { 0.13 } else { 0.1 });
            frame(&mut ws, &ctx, vec![]);
            for k in 0..3 {
                let off = crosshair(&ws, k) - map(&ws, k).rect.center() - ws.views[k].nav.pan;
                assert!(off.length() < 0.5, "step {n}, view {k}: {off:?}");
            }
            seen.push(frames(&ws));
        }
        assert!((ws.vessels.s - s - (200.0 * 0.1 + 67.0 * 0.03) * 0.8).abs() < 1e-3, "{}", ws.vessels.s);
        for n in (0..200).rev() {
            assert_eq!(frames(&ws), seen[n]);
            ws.step_along(if n % 3 == 0 { -0.13 } else { -0.1 });
            frame(&mut ws, &ctx, vec![]);
        }
        assert_eq!((frames(&ws), ws.state.as_ref().unwrap().cursor, ws.vessels.s), (start, cursor, s));
        // 2D gets its zoom and pan back.
        ws.set_mpr(false);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.vessels.following.is_none());
        assert!(ws.views.iter().all(|v| (v.nav.zoom, v.nav.pan) == (4.0, vec2(600.0, -500.0))));
    }

    #[test]
    fn the_wheel_a_drag_and_the_arrows_over_the_cross_section_go_along() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 10.0);
        let across = ws.across().unwrap();
        assert_eq!(across, 0, "it runs up here: axial");
        let at = map(&ws, 0).rect.center() + vec2(25.0, 40.0);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(at)]);
        frame(&mut ws, &ctx, vec![wheel(1.0, MouseWheelUnit::Line)]);
        assert!((ws.vessels.s - 10.8).abs() < 1e-5, "a notch is a voxel: {}", ws.vessels.s);
        // A trackpad's half notches (of 24 points) count as such.
        frame(&mut ws, &ctx, vec![wheel(-12.0, MouseWheelUnit::Point)]);
        assert!((ws.vessels.s - 10.4).abs() < 1e-5, "{}", ws.vessels.s);
        frame(&mut ws, &ctx, vec![wheel(-12.0, MouseWheelUnit::Point)]);
        assert!((ws.vessels.s - 10.0).abs() < 1e-5, "{}", ws.vessels.s);
        let p = &ws.vessels.path.as_ref().unwrap().path;
        assert!(world(&ws).distance(p.at(10.0).centre) < 1e-5);
        // The arrows, by voxels.
        let key = |key| Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE };
        frame(&mut ws, &ctx, vec![key(egui::Key::ArrowUp)]);
        frame(&mut ws, &ctx, vec![key(egui::Key::ArrowUp)]);
        assert!((ws.vessels.s - 11.6).abs() < 1e-5, "{}", ws.vessels.s);
        frame(&mut ws, &ctx, vec![key(egui::Key::ArrowLeft)]);
        // A left drag upwards goes on; the right button joining it gives that back.
        let s = ws.vessels.s;
        drag(&mut ws, &ctx, at, at - vec2(0.0, 31.0));
        assert!((ws.vessels.s - s - 0.8 * 31.0 / 6.0).abs() < 1e-3, "{} from {s}", ws.vessels.s);
        let right = |pressed| Event::PointerButton { pos: at - vec2(0.0, 31.0), button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE };
        frame(&mut ws, &ctx, vec![right(true)]);
        frame(&mut ws, &ctx, vec![]);
        assert!((ws.vessels.s - s).abs() < 1e-5, "{} from {s}", ws.vessels.s);
        frame(&mut ws, &ctx, vec![right(false), button(at, false)]);
        // Over a view along the vessel the wheel moves that view's plane: the place stays.
        let (s, f, c) = (ws.vessels.s, frames(&ws), world(&ws));
        let over = map(&ws, 1).rect.center() + vec2(25.0, 40.0);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(over)]);
        frame(&mut ws, &ctx, vec![wheel(3.0, MouseWheelUnit::Line)]);
        frame(&mut ws, &ctx, vec![]);
        assert_eq!((ws.vessels.s, frames(&ws)), (s, f));
        assert!(((world(&ws) - c).dot(f[1][2]) - 2.4).abs() < 1e-6, "{}", world(&ws) - c);
        // The next scroll over the cross-section is on the vessel again, past its end too.
        frame(&mut ws, &ctx, vec![Event::PointerMoved(at)]);
        frame(&mut ws, &ctx, vec![wheel(100.0, MouseWheelUnit::Line)]);
        let p = &ws.vessels.path.as_ref().unwrap().path;
        assert_eq!(ws.vessels.s, p.length());
        assert!(world(&ws).distance(p.at(p.length()).centre) < 1e-9);
        assert_eq!(ws.across(), Some(0), "the same view, though the vessel runs to the left there");
    }

    #[test]
    fn a_drag_taken_back_at_the_path_s_end_goes_back_to_where_it_was_pressed() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 10.0);
        let length = ws.vessels.path.as_ref().unwrap().path.length();
        let at = map(&ws, 0).rect.center() + vec2(25.0, 40.0);
        // Dragged past the end by most of the way, from the very end and from a little before it.
        for (from, up) in [(length, -31.0), (rounded(length - 1.0), -31.0), (0.0, 31.0), (1.0, 31.0)] {
            ws.go_along(from);
            frame(&mut ws, &ctx, vec![]);
            let (from, to) = (ws.vessels.s, at + vec2(0.0, up));
            drag(&mut ws, &ctx, at, to);
            assert!(ws.vessels.s == length || ws.vessels.s == 0.0, "{}", ws.vessels.s);
            let right = |pressed| Event::PointerButton { pos: to, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE };
            frame(&mut ws, &ctx, vec![right(true)]);
            frame(&mut ws, &ctx, vec![Event::PointerMoved(to + vec2(15.0, 0.0))]);
            assert_eq!(ws.vessels.s, from);
            frame(&mut ws, &ctx, vec![right(false), button(to, false)]);
            frame(&mut ws, &ctx, vec![]);
        }
    }

    #[test]
    fn a_slow_tilt_ends_following_too() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 12.0);
        let across = ws.across().unwrap();
        let axis = frames(&ws)[across][0];
        let step = 0.03f64.to_radians();
        for k in 1..=10 {
            let f = frames(&ws).map(|f| polymix_imaging::oblique::rotated(f, axis, step));
            ws.state.as_mut().unwrap().frames = Some(f);
            frame(&mut ws, &ctx, vec![]);
            assert_eq!(ws.across().is_some(), k as f64 * 0.03 < 0.081, "after {k} steps");
        }
    }

    #[test]
    fn the_place_is_where_the_crosshair_is_put_while_the_planes_do_not_follow() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 6.0);
        ws.set_following(false);
        ws.set_mpr(false);
        frame(&mut ws, &ctx, vec![]);
        assert!((ws.vessels.s - 6.0).abs() < 1e-5 && !ws.vessels.away);
        // Scrolled up in the axial view, and clicked on the vessel there.
        let over = map(&ws, 0).rect.center() + vec2(25.0, 40.0);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(over)]);
        frame(&mut ws, &ctx, vec![wheel(9.0, MouseWheelUnit::Line)]);
        let vol = ws.volume.clone().unwrap();
        let voxel = |p: DVec3| vol.geometry.matrix().inverse().transform_point3(p);
        let z = ws.state.as_ref().unwrap().cursor.z;
        let p = ws.vessels.path.as_ref().unwrap().path.clone();
        let want = (0..300).map(|k| k as f64 * 0.1).min_by(|a, b| (voxel(p.at(*a).centre).z - z).abs().total_cmp(&(voxel(p.at(*b).centre).z - z).abs())).unwrap();
        assert!((want - 6.0).abs() > 5.0, "somewhere else: {want}");
        let click = |ws: &mut SegmentationWorkspace, to: Pos2| {
            frame(ws, &ctx, vec![Event::PointerMoved(to)]);
            frame(ws, &ctx, vec![button(to, true)]);
            frame(ws, &ctx, vec![button(to, false)]);
        };
        let on = map(&ws, 0).project(voxel(p.at(want).centre)).0;
        click(&mut ws, on);
        assert!((ws.vessels.s - want).abs() < 0.5 && !ws.vessels.away, "{} for {want}", ws.vessels.s);
        // Following starts from there, not from where it last was.
        let at = world(&ws);
        ws.set_following(true);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_some() && world(&ws).distance(at) < 1.5, "{} from {at}", world(&ws));
        // Off the vessel there is no place, and nothing jumps to one.
        ws.set_following(false);
        ws.set_mpr(false);
        frame(&mut ws, &ctx, vec![]);
        let off = map(&ws, 0).project(ws.state.as_ref().unwrap().cursor).0 + vec2(120.0, 60.0);
        (0..8).for_each(|_| frame(&mut ws, &ctx, vec![]));
        click(&mut ws, off);
        assert!(ws.vessels.away);
        let at = world(&ws);
        ws.set_following(true);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none() && world(&ws) == at && ws.message.as_ref().unwrap().0.contains("not in the vessel"));
        // The graph starts it.
        ws.go_along(20.0);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_some() && !ws.vessels.away);
    }

    #[test]
    fn painting_on_the_cross_section_and_scrolling_on_with_the_brush() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 10.0);
        let k = ws.seg.as_mut().unwrap().add_segment(Some("v".into())).unwrap();
        ws.seg.as_mut().unwrap().selected = Some(k);
        ws.effect = Some(Effect::Paint);
        let at = map(&ws, 0).rect.center() + vec2(20.0, 5.0);
        let painted = |ws: &SegmentationWorkspace| ws.seg.as_ref().unwrap().labels.iter().filter(|l| **l > 0).count();
        frame(&mut ws, &ctx, vec![]);
        drag(&mut ws, &ctx, at, at + vec2(0.0, 30.0));
        assert_eq!(ws.vessels.s, 10.0, "the left button is the brush's");
        frame(&mut ws, &ctx, vec![button(at + vec2(0.0, 30.0), false)]);
        let first = painted(&ws);
        assert!(first > 0);
        frame(&mut ws, &ctx, vec![wheel(4.0, MouseWheelUnit::Line)]);
        frame(&mut ws, &ctx, vec![]);
        assert!((ws.vessels.s - 13.2).abs() < 1e-5 && painted(&ws) == first);
        drag(&mut ws, &ctx, at, at + vec2(0.0, 30.0));
        frame(&mut ws, &ctx, vec![button(at + vec2(0.0, 30.0), false)]);
        let second = painted(&ws);
        assert!(second > first);
        // Two strokes, two steps to undo.
        assert!(ws.seg.as_mut().unwrap().undo() && painted(&ws) == first);
        assert!(ws.seg.as_mut().unwrap().undo() && painted(&ws) == 0);
        // Scrolled in the middle of a stroke: it ends there, and paints on only once pressed anew.
        drag(&mut ws, &ctx, at, at + vec2(0.0, 30.0));
        let first = painted(&ws);
        frame(&mut ws, &ctx, vec![wheel(1.0, MouseWheelUnit::Line)]);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(at + vec2(30.0, 30.0))]);
        assert_eq!(painted(&ws), first);
        frame(&mut ws, &ctx, vec![button(at, false)]);
        // The right button joining a stroke takes no scrolling back, followed or not: the stroke
        // scrolled nothing.
        for follow in [true, false] {
            if !follow {
                ws.set_following(false);
                ws.set_mpr(false);
                frame(&mut ws, &ctx, vec![]);
            }
            let (s, cursor) = (ws.vessels.s, ws.state.as_ref().unwrap().cursor);
            let to = at + vec2(0.0, 40.0);
            drag(&mut ws, &ctx, at, to);
            let right = |pressed| Event::PointerButton { pos: to, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE };
            frame(&mut ws, &ctx, vec![right(true)]);
            frame(&mut ws, &ctx, vec![]);
            assert_eq!((ws.vessels.s, ws.state.as_ref().unwrap().cursor), (s, cursor), "{follow}");
            frame(&mut ws, &ctx, vec![right(false), button(to, false)]);
        }
    }

    #[test]
    fn a_dot_turns_the_long_views_within_the_cross_section_and_a_tilt_ends_following() {
        for back in [false, true] {
            let ctx = Context::default();
            let mut ws = following(&ctx, back, 12.0);
            let across = ws.across().unwrap();
            let (i, j) = ((across + 1) % 3, (across + 2) % 3);
            let was = frames(&ws);
            let (c, from) = (crosshair(&ws, across), dot(&ws, across, i));
            let to = c + egui::emath::Rot2::from_angle(0.35) * (from - c);
            drag(&mut ws, &ctx, from, to);
            frame(&mut ws, &ctx, vec![button(to, false)]);
            assert_eq!(ws.across(), Some(across), "back {back}: {:?}", ws.message);
            let now = frames(&ws);
            assert_eq!(now[across], was[across]);
            for k in [i, j] {
                assert!((now[k][2].dot(was[k][2]) - 0.35f64.cos()).abs() < 1e-3, "back {back}, view {k}");
            }
            // It is kept along the way.
            ws.step_along(10.0);
            frame(&mut ws, &ctx, vec![]);
            ws.step_along(-10.0);
            frame(&mut ws, &ctx, vec![]);
            assert!(frames(&ws).iter().flatten().zip(now.iter().flatten()).all(|(a, b)| a.distance(*b) < 1e-9));
            // In a view along the vessel a dot tilts the cross-section.
            let (c, from) = (crosshair(&ws, i), dot(&ws, i, across));
            let to = c + egui::emath::Rot2::from_angle(0.2) * (from - c);
            drag(&mut ws, &ctx, from, to);
            assert!(ws.across().is_none());
            let tilted = frames(&ws);
            assert!((tilted[across][2].dot(now[across][2]) - 0.2f64.cos()).abs() < 1e-3, "as dragged");
            frame(&mut ws, &ctx, vec![button(to, false)]);
            assert_eq!(frames(&ws), tilted);
            assert!(ws.message.as_ref().unwrap().0.contains("tilted"));
        }
    }

    #[test]
    fn a_line_dragged_and_a_double_click_in_a_long_view_stay_under_the_pointer() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 10.0);
        ws.views[1].nav.zoom = 2.0;
        frame(&mut ws, &ctx, vec![]);
        // The cross-section's line in the sagittal view, held 40 points from the crosshair.
        let (f, c) = (frames(&ws), crosshair(&ws, 1));
        let d = f[1][2].cross(f[0][2]);
        let along = vec2(d.dot(f[1][0]) as f32, d.dot(f[1][1]) as f32).normalized();
        let across = vec2(-along.y, along.x);
        let from = c + along * 40.0;
        for sign in [1.0, -1.0] {
            let to = from + across * (60.0 * sign);
            drag(&mut ws, &ctx, from, to);
            for n in 0..20 {
                let (s, f) = (ws.vessels.s, frames(&ws));
                frame(&mut ws, &ctx, vec![]);
                assert!(n == 0 || (ws.vessels.s, frames(&ws)) == (s, f), "it does not swing: {n}");
            }
            let c = crosshair(&ws, 1);
            assert!((to - c).dot(across).abs() < 3.0, "the line is under the pointer: {:?}", to - c);
            assert!((ws.vessels.s - 10.0).abs() > 2.0 && ws.across() == Some(0), "{}", ws.vessels.s);
            assert!(crosshair(&ws, 0).distance(map(&ws, 0).rect.center()) < 1.0, "the cross-section shows it in its middle");
            // The other button gives the drag back.
            let right = |pressed| Event::PointerButton { pos: to, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE };
            frame(&mut ws, &ctx, vec![right(true)]);
            assert!(ws.vessels.s == 10.0 && ws.across() == Some(0), "{} {:?}", ws.vessels.s, ws.message);
            // (A window drag from here, and no click.)
            frame(&mut ws, &ctx, vec![Event::PointerMoved(to + vec2(20.0, 0.0))]);
            frame(&mut ws, &ctx, vec![right(false), button(to, false)]);
            frame(&mut ws, &ctx, vec![]);
            assert!(ws.vessels.s == 10.0 && ws.maximized.is_none());
            ws.go_along(10.0);
            frame(&mut ws, &ctx, vec![]);
        }
        // A click there: the place follows, the crosshair stays under the pointer; so the second
        // of a double click is on the same spot, and fills the area with the view.
        let to = pos2(c.x, c.y) + across * 50.0 + along * 6.0;
        frame(&mut ws, &ctx, vec![Event::PointerMoved(to)]);
        frame(&mut ws, &ctx, vec![button(to, true)]);
        frame(&mut ws, &ctx, vec![button(to, false)]);
        frame(&mut ws, &ctx, vec![]);
        let (s, at) = (ws.vessels.s, world(&ws));
        assert!((s - 10.0).abs() > 2.0 && crosshair(&ws, 1).distance(to) < 1.0, "{s}: {} {to}", crosshair(&ws, 1));
        frame(&mut ws, &ctx, vec![button(to, true)]);
        frame(&mut ws, &ctx, vec![button(to, false)]);
        frame(&mut ws, &ctx, vec![]);
        assert!((ws.vessels.s - s).abs() < 0.1 && world(&ws).distance(at) < 0.1, "{} {s}", ws.vessels.s);
        assert_eq!(ws.maximized, Some(2));
        // Going along while only that view is shown: the others show the vessel when they are back.
        ws.step_along(12.0);
        frame(&mut ws, &ctx, vec![]);
        ws.maximized = None;
        frame(&mut ws, &ctx, vec![]);
        for k in 0..3 {
            assert!(crosshair(&ws, k).distance(map(&ws, k).rect.center()) < 1.0, "{k}");
        }
    }

    #[test]
    fn the_other_scan_goes_on_along_its_own_centerline_with_the_picture_as_held() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 14.0);
        // The second scan's grid is turned, and its centerline runs the other way, traced a
        // little beside the first's.
        let turn = glam::DMat3::from_rotation_y(0.2);
        ws.finish_second(Ok(volume("b", [turn.x_axis, turn.y_axis, turn.z_axis])), source("b"));
        let other = ws.scans.other.as_mut().unwrap();
        let points: Vec<DVec3> = bend().into_iter().rev().map(|p| p + DVec3::new(0.3, -0.2, 0.1)).collect();
        other.vessels.result = Some(line(other.volume.as_ref().unwrap(), &points, 950));
        // (Turned within the cross-section too.)
        let across = ws.across().unwrap();
        let f = polymix_imaging::mpr::turned(frames(&ws), across, 0.5);
        ws.state.as_mut().unwrap().frames = Some(f);
        frame(&mut ws, &ctx, vec![]);
        let (was, at) = (frames(&ws), world(&ws));
        let tangent = |ws: &SegmentationWorkspace| ws.vessels.path.as_ref().unwrap().path.at(ws.vessels.s).tangent;
        let first = tangent(&ws);
        for round in 0..4 {
            ws.switch_scan().unwrap();
            frame(&mut ws, &ctx, vec![]);
            assert_eq!(ws.across(), Some(across), "round {round}: {:?}", ws.message);
            assert!(world(&ws).distance(at) < 1e-6, "the crosshair stays on the same anatomy");
            let bent = tangent(&ws).dot(first).abs().min(1.0).acos().to_degrees();
            for (a, b) in frames(&ws).iter().flatten().zip(was.iter().flatten()) {
                let turned = a.dot(*b).min(1.0).acos().to_degrees();
                assert!(turned < bent + 1.0, "round {round}: {turned} degrees, the vessels {bent}");
            }
        }
        // Stopped in one, it does not go on in the other.
        ws.set_following(false);
        ws.switch_scan().unwrap();
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none());
        // Turned on in the first: it is on in the other too, whatever that was left at, and off.
        ws.switch_scan().unwrap();
        for on in [true, false] {
            ws.set_following(on);
            frame(&mut ws, &ctx, vec![]);
            ws.scans.other.as_mut().unwrap().vessels.align = !on;
            ws.switch_scan().unwrap();
            frame(&mut ws, &ctx, vec![]);
            assert_eq!((ws.across().is_some(), ws.vessels.align), (on, on));
            if on {
                ws.step_along(2.0);
                assert!(ws.across().is_some());
                ws.step_along(-2.0);
            }
        }
        // A scan whose centerline is elsewhere, or that has none: the planes as they were carried.
        ws.switch_scan().unwrap();
        ws.set_following(true);
        frame(&mut ws, &ctx, vec![]);
        let (was, s) = (frames(&ws), ws.vessels.s);
        ws.scans.other.as_mut().unwrap().vessels.result = None;
        ws.switch_scan().unwrap();
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none() && frames(&ws).iter().flatten().zip(was.iter().flatten()).all(|(a, b)| a.distance(*b) < 1e-9));
        // And back: followed as before.
        ws.switch_scan().unwrap();
        frame(&mut ws, &ctx, vec![]);
        assert_eq!((ws.across(), frames(&ws), ws.vessels.s), (Some(across), was, s));
        let far = line(ws.scans.other_volume().unwrap(), &[DVec3::new(20.0, 20.0, -20.0), DVec3::new(20.0, 20.0, -10.0)], 951);
        ws.scans.other.as_mut().unwrap().vessels.result = Some(far);
        let said = ws.switch_scan().unwrap();
        assert!(said.contains("does not run here") && ws.across().is_none(), "{said}");
    }

    #[test]
    fn a_measurement_on_the_cross_section_is_found_again() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 14.0);
        let vol = ws.volume.clone().unwrap();
        let across = ws.across().unwrap();
        let voxel = |p: DVec3| vol.geometry.matrix().inverse().transform_point3(p);
        for view in 0..3 {
            let (f, c) = (frames(&ws), world(&ws));
            // Its first point well off the vessel's axis: the nearest place is another.
            let (a, b) = (voxel(c + f[view][0] * 4.0), voxel(c - f[view][0] * 3.0));
            let m = polymix_imaging::measure::measure_oblique(&vol, polymix_imaging::MeasureTool::Ruler, crate::PLANES[view], f[view], vec![a, b]);
            ws.measure.items = vec![m];
            ws.go_along(30.0);
            frame(&mut ws, &ctx, vec![]);
            assert!(frames(&ws)[view][2].dot(f[view][2]).abs() < SAME, "bent away: {view}");
            ws.go_to_measurement(Some(0), a);
            frame(&mut ws, &ctx, vec![]);
            assert!(ws.across() == Some(across) && frames(&ws)[view] == f[view], "view {view}: {:?}", ws.message);
            let on = map(&ws, view).project(b).1.abs();
            assert!(on < 1e-3, "on the plane shown: {on}");
            ws.go_along(14.0);
            frame(&mut ws, &ctx, vec![]);
        }
        // One made on a plane the vessel is nowhere across.
        let f = [DVec3::Y, (DVec3::X - DVec3::Z).normalize(), (DVec3::X + DVec3::Z).normalize()];
        let at = voxel(world(&ws));
        ws.measure.items = vec![polymix_imaging::measure::measure_oblique(&vol, polymix_imaging::MeasureTool::Ruler, crate::PLANES[across], f, vec![at, voxel(world(&ws) + DVec3::Y)])];
        ws.go_to_measurement(Some(0), at);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none() && frames(&ws)[across] == f);
    }

    #[test]
    fn marks_along_the_vessel_show_in_both_modes_and_stay_with_their_scan() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 12.0);
        ws.add_mark(crate::vessel_marks::Kind::Length, &[12.0, 20.0]).unwrap();
        // What is written over the views, and where.
        let shown = |ws: &mut SegmentationWorkspace, label: &str| -> Vec<Pos2> {
            let input = RawInput { time: Some(ctx.input(|i| i.time) + 0.05), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)), ..Default::default() };
            let out = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
            out.shapes.iter().filter_map(|s| if let egui::Shape::Text(t) = &s.shape { (t.galley.text() == label).then_some(t.pos) } else { None }).collect()
        };
        // At the end A all three planes cut it, beside the crosshair; B, 8 mm on, is not in the
        // cross-section.
        let near = |ws: &SegmentationWorkspace, at: &[Pos2], k: usize| at.iter().any(|p| p.distance(crosshair(ws, k)) < 40.0);
        for mpr in [true, false] {
            ws.set_mpr(mpr);
            if mpr {
                ws.set_following(true);
            }
            ws.go_along(12.0);
            let a = shown(&mut ws, "A");
            assert!((0..3).all(|k| near(&ws, &a, k)), "{mpr} {a:?}");
            let b = shown(&mut ws, "B");
            assert!(!mpr || !b.iter().any(|p| map(&ws, ws.across().unwrap()).rect.contains(*p)), "{b:?}");
        }
        // Hidden with the rest of what is written over the images.
        ws.info = false;
        let a = shown(&mut ws, "A");
        assert!(!(0..3).any(|k| near(&ws, &a, k)));
        // The other scan has none of them; back here they are as they were.
        ws.finish_second(Ok(volume("b", [DVec3::X, DVec3::Y, DVec3::Z])), source("b"));
        let items = ws.vessels.marks.items.clone();
        ws.switch_scan().unwrap();
        assert!(ws.vessels.marks.items.is_empty());
        ws.switch_scan().unwrap();
        assert_eq!(ws.vessels.marks.items, items);
    }

    #[test]
    fn another_path_is_followed_with_the_picture_held_as_it_was() {
        let ctx = Context::default();
        let mut ws = following(&ctx, false, 14.0);
        let (was, at) = (frames(&ws), world(&ws));
        // Extracted again, now running the other way: the same picture at the same place.
        let points: Vec<DVec3> = bend().into_iter().rev().collect();
        let r = line(ws.volume.as_ref().unwrap(), &points, 970);
        ws.vessels.take(r);
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across() == Some(0) && world(&ws).distance(at) < 1e-9);
        for (a, b) in frames(&ws).iter().flatten().zip(was.iter().flatten()) {
            assert!(a.dot(*b).min(1.0).acos().to_degrees() < 0.5, "{a} {b}");
        }
        assert!((ws.vessels.s - (31.4 - 14.0)).abs() < 0.2, "{}", ws.vessels.s);
        // Following goes with the planes back to straight, and with the centerline.
        ws.straighten();
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none() && ws.message.as_ref().unwrap().0.contains("no longer followed"));
        ws.go_along(5.0);
        ws.vessels.result = None;
        frame(&mut ws, &ctx, vec![]);
        assert!(ws.across().is_none() && ws.vessels.path.is_none());
        assert_eq!(ws.vessels.start, PathStart::Junction);
    }

    /// How long a step takes with two scans shown, one over the other. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn a_step_along_two_large_scans_takes() {
        let ctx = Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        let big = |name: &str| {
            let dims = [512, 512, 600];
            let g = mm_volume::geometry::Geometry::from_axes([dims[0], dims[1], dims[2], 1], [0.3; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::splat(-80.0));
            LoadedVolume::from_values(name, dims, (0..dims.iter().product::<usize>()).map(|k| (k % 997) as f32).collect(), g)
        };
        ws.finish_loading(Ok(big("a")), false);
        ws.source = Some(source("a"));
        ws.finish_second(Ok(big("b")), source("b"));
        ws.vessels.result = Some(line(ws.volume.as_ref().unwrap(), &bend(), 990));
        for zoom in [1.0, 4.0] {
            for two in [false, true] {
                ws.scans.show = two;
                ws.place_other();
                ws.go_along(5.0);
                ws.views.iter_mut().for_each(|v| v.nav.zoom = zoom);
                (0..3).for_each(|_| frame(&mut ws, &ctx, vec![]));
                let mut took: Vec<f64> = (0..40)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        ws.step_along(1.0);
                        frame(&mut ws, &ctx, vec![]);
                        start.elapsed().as_secs_f64() * 1000.0
                    })
                    .collect();
                took.sort_by(f64::total_cmp);
                eprintln!("zoom {zoom}, {} scan(s): {:.1} ms a step (fastest {:.1}, slowest {:.1})", 1 + two as usize, took[20], took[0], took[39]);
            }
        }
    }
}

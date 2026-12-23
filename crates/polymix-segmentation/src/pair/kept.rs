//! Side by side in projects, and the layout remembered between runs.

use super::{Links, Pair, PairLayout};
use crate::saved::nums;
use crate::SegmentationWorkspace;
use glam::DVec3;
use serde_json::{json, Value};
use std::hash::{Hash, Hasher};

/// Names of the planes in files, scripts and agents' actions, in the order of [`crate::PLANES`].
pub(crate) const PLANE_KEYS: [&str; 3] = ["axial", "sagittal", "coronal"];
/// A crosshair this many voxels away is not one anybody left there.
const FAR: f64 = 1e5;
/// Where the last layout is remembered.
const REMEMBERED: &str = "segmentation.pair";

impl Links {
    /// Each link's name in files and in what agents read, and whether it is on.
    pub(super) fn json(self) -> Value {
        json!({"position": self.place, "zoom": self.zoom, "angle": self.angle, "window": self.window})
    }

    fn read(v: &Value) -> Self {
        let d = Self::default();
        let on = |key: &str, d: bool| v[key].as_bool().unwrap_or(d);
        Self { place: on("position", d.place), zoom: on("zoom", d.zoom), angle: on("angle", d.angle), window: on("window", d.window) }
    }
}

impl Pair {
    /// For a project file.
    pub(crate) fn json(&self) -> Value {
        json!({
            "on": self.on,
            "layout": self.layout.key(),
            "plane": PLANE_KEYS[self.plane],
            "linked": self.linked,
            "links": self.links.json(),
            "offset_mm": self.offset.to_array(),
        })
    }

    /// Everything [`Self::json`] writes.
    pub(crate) fn hash(&self, h: &mut impl Hasher) {
        let l = self.links;
        (self.on, self.layout.key(), self.plane, self.linked, [l.place, l.zoom, l.angle, l.window]).hash(h);
        self.offset.to_array().map(f64::to_bits).hash(h);
    }

    /// One for other scans, with the layout this one has.
    pub(crate) fn like(&self) -> Self {
        Self { layout: self.layout, before: self.before, grid: self.grid, plane: self.plane, ..Self::default() }
    }

    /// The layout remembered from the last run.
    pub(crate) fn remembered(storage: Option<&dyn eframe::Storage>) -> Self {
        let key = storage.filter(|_| !polymix_workspace::scripted()).and_then(|s| s.get_string(REMEMBERED));
        let mut pair = Self::default();
        if let Some(l) = key.and_then(|k| PairLayout::of_key(&k)) {
            pair.show(l, 0);
        }
        pair
    }

    pub(crate) fn remember(&self, storage: &mut dyn eframe::Storage) {
        storage.set_string(REMEMBERED, self.layout.key().to_string());
    }
}

impl SegmentationWorkspace {
    /// The two scans just opened shown as a project (`work`) has them, after the one it was left in
    /// is in use. Nothing in it, as in older projects: one over the other.
    pub(crate) fn restore_pair(&mut self, work: &Value) {
        let about = &work["two_scans"]["side_by_side"];
        let Some((a, b)) = self.scan_pair() else { return };
        let of = Some([std::sync::Arc::downgrade(a), std::sync::Arc::downgrade(b)]);
        let pose = self.scans.pose;
        let pair = &mut self.scans.pair;
        if let Some(l) = about["layout"].as_str().and_then(PairLayout::of_key) {
            let plane = PLANE_KEYS.iter().position(|p| about["plane"] == *p).unwrap_or(0);
            pair.show(l, plane);
        }
        pair.links = Links::read(&about["links"]);
        pair.linked = about["linked"].as_bool().unwrap_or(true);
        pair.restart(pose);
        // (These are the scans it is of: the first look at them does not start over.)
        pair.of = of;
        let apart = nums::<3>(&about["offset_mm"]).map(DVec3::from_array).filter(|d| d.is_finite());
        pair.offset = apart.unwrap_or(DVec3::ZERO);
        // Not linked, how far apart they are is looked at anew.
        pair.strayed = pair.offset != DVec3::ZERO && !(pair.linked && pair.links.place);
        pair.on = about["on"] == true;
        if !pair.on {
            return;
        }
        // (To be put back in its scan should side by side end before it is drawn.)
        pair.drawn = true;
        self.drop_ours();
        // A crosshair may lie outside its scan, where the other goes on: the views open there.
        let at = [0, 1].map(|n| nums::<3>(&work["scans"][n]["cursor"]).map(DVec3::from_array).filter(|c| c.is_finite() && c.abs().max_element() < FAR));
        for (s, at) in self.sides().into_iter().flatten().zip(at) {
            s.state.cursor = at.unwrap_or(s.state.cursor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair::tests::Rig;
    use crate::saved::SavedWork;
    use egui::Key;
    use polymix_workspace::Workspace;
    use std::collections::BTreeMap;

    /// `w` as a project file has it, `change`d, and opened in another window.
    fn reopened(w: &SavedWork, change: &dyn Fn(&mut Value)) -> Rig {
        let mut entries = BTreeMap::new();
        w.write(&mut |n, b| {
            entries.insert(n.to_string(), b.to_vec());
            Ok(())
        })
        .unwrap();
        let about = entries.get_mut("segmentation/work.json").unwrap();
        let mut v: Value = serde_json::from_slice(about).unwrap();
        change(&mut v["two_scans"]);
        *about = serde_json::to_vec(&v).unwrap();
        let work = SavedWork::read(&mut |n| Ok(entries.get(n).cloned())).unwrap().unwrap();
        let mut rig = Rig::blank();
        let ctx = rig.ctx.clone();
        rig.ws.open_work(Some(work), None, &ctx);
        for _ in 0..4000 {
            rig.ws.tick(&ctx, true);
            if rig.ws.restoring.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        assert!(rig.ws.both_open());
        rig.idle(3);
        rig
    }

    fn how(p: &Pair) -> (bool, PairLayout, usize, bool, Links) {
        (p.on, p.layout, p.plane, p.linked, p.links)
    }

    #[test]
    fn a_project_opens_side_by_side_as_it_was() {
        for (in_use, mpr) in [(0, false), (1, false), (0, true)] {
            let mut rig = Rig::paired(PairLayout::Rows);
            // Each change is another state of the work as shown, but nothing to be asked about.
            let (mut version, content) = (rig.ws.work_version(), rig.ws.work().unwrap().content);
            let mut differs = |rig: &Rig, what: &str| {
                let now = rig.ws.work_version();
                assert!(now != version && rig.ws.work().unwrap().content == content, "{what}");
                version = now;
            };
            rig.ws.scans.pair.show(PairLayout::PlaneAnd3d, 1);
            differs(&rig, "layout");
            rig.ws.scans.pair.links.window = true;
            differs(&rig, "a link");
            rig.idle(2);
            if in_use == 1 {
                rig.ws.activate_other().unwrap();
            }
            rig.ws.set_mpr(mpr);
            rig.state(0).cursor = DVec3::new(20.0, 30.0, 17.0);
            rig.idle(2);
            // Kept apart since one was moved alone.
            rig.key(Key::L);
            let p = rig.view(1, 1).center();
            rig.wheel(p, 4.0);
            rig.key(Key::L);
            rig.idle(2);
            let apart = rig.ws.scans.pair.offset;
            assert!(apart.length() > 1.0);
            differs(&rig, "how far apart they are");
            let w = rig.ws.work().unwrap();
            let mut back = reopened(&w, &|_| {});
            assert_eq!(how(&back.ws.scans.pair), how(&rig.ws.scans.pair));
            assert!(back.ws.side_by_side() && back.ws.in_use() == in_use);
            assert!((back.ws.scans.pair.offset - apart).length() < 1e-9 && (back.apart() - apart.length()).abs() < 1e-6, "{} {apart}", back.apart());
            back.alike("opened");
            assert!(back.state(0).mpr == mpr && back.state(1).mpr == mpr);
            // (The scan in use is at a slice of its own then: half a slice at most from there.)
            for n in [0, 1] {
                let at = back.state(n).cursor.distance(rig.state(n).cursor);
                assert!(at < 1.0, "scan {}: {at}", n + 1);
            }
            assert_eq!(back.ws.work().unwrap().content, back.ws.work().unwrap().content);
        }
    }

    #[test]
    fn an_older_project_opens_in_one_view_and_a_damaged_one_in_what_can_be_read() {
        let mut rig = Rig::paired(PairLayout::Columns);
        rig.idle(1);
        let w = rig.ws.work().unwrap();
        let mut back = reopened(&w, &|v| {
            v.as_object_mut().unwrap().remove("side_by_side");
        });
        let pair = &back.ws.scans.pair;
        assert!(!pair.on && pair.linked && pair.links == Links::default() && pair.apart().is_none());
        assert!(back.ws.rects[0].is_positive() && !back.state(0).mpr);
        let mut back = reopened(&w, &|v| v["side_by_side"] = json!({"on": true, "layout": "spiral", "plane": 7, "linked": "yes", "links": [1], "offset_mm": [1, null, 2]}));
        assert_eq!(how(&back.ws.scans.pair), (true, PairLayout::Plane, 0, true, Links::default()));
        assert!(back.apart() < 1e-6 && back.ws.scans.pair.apart().is_none());
    }

    #[test]
    fn views_not_linked_stay_where_they_were() {
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.key(Key::L);
        let p = rig.view(1, 0).center();
        rig.wheel(p, 5.0);
        rig.idle(1);
        let apart = rig.apart();
        assert!(apart > 2.0);
        let mut back = reopened(&rig.ws.work().unwrap(), &|_| {});
        // (Each on its own slices then: about as far apart, to a voxel.)
        assert!(!back.ws.scans.pair.linked && (back.apart() - apart).abs() < 1.0, "{} {apart}", back.apart());
        assert!((back.ws.scans.pair.apart().unwrap() - back.apart()).abs() < 1e-6, "and said");
    }

    /// The scan in use covers less than the other, and its crosshair is on what only that shows.
    #[test]
    fn a_crosshair_outside_the_scan_in_use_is_still_there() {
        for (linked, mpr) in [(true, false), (true, true), (false, false)] {
            let mut rig = Rig::paired(PairLayout::Plane);
            rig.ws.set_mpr(mpr);
            rig.state(0).cursor = DVec3::new(2.0, 26.0, 20.0);
            rig.idle(2);
            rig.ws.activate_other().unwrap();
            rig.ws.scans.pair.linked = linked;
            if !linked {
                // Kept apart by what it was moved since.
                let p = rig.view(0, 0).center();
                rig.wheel(p, 3.0);
            }
            rig.idle(2);
            let at = [0, 1].map(|n| rig.state(n).cursor);
            let apart = rig.ws.scans.pair.offset;
            assert!(at[1].min_element() < -3.0 && (apart.length() > 1.0) != linked, "{at:?} {apart}");
            let mut back = reopened(&rig.ws.work().unwrap(), &|_| {});
            for n in [0, 1] {
                assert!(back.state(n).cursor.distance(at[n]) < 1.0, "scan {}, linked {linked}, mpr {mpr}: {} {}", n + 1, back.state(n).cursor, at[n]);
            }
            assert!(back.ws.scans.pair.offset.distance(apart) < 1.0, "{} {apart}", back.ws.scans.pair.offset);
            // One over the other, it is in its scan again, drawn or not.
            back.ws.set_side_by_side(false).unwrap();
            back.idle(1);
            assert!(back.state(1).cursor.min_element() >= 0.0);
        }
        // (Nonsense is not taken up.)
        let mut rig = Rig::paired(PairLayout::Plane);
        rig.state(1).cursor.x = 1e300;
        let mut back = reopened(&rig.ws.work().unwrap(), &|_| {});
        assert!(back.state(1).cursor.max_element() < 100.0, "{}", back.state(1).cursor);
    }

    #[test]
    fn the_layout_is_remembered() {
        #[derive(Default)]
        struct Memory(BTreeMap<String, String>);
        impl eframe::Storage for Memory {
            fn get_string(&self, key: &str) -> Option<String> {
                self.0.get(key).cloned()
            }
            fn set_string(&mut self, key: &str, value: String) {
                self.0.insert(key.into(), value);
            }
            fn remove_string(&mut self, key: &str) {
                self.0.remove(key);
            }
            fn flush(&mut self) {}
        }
        let mut m = Memory::default();
        assert_eq!(Pair::remembered(Some(&m)).layout, PairLayout::Plane);
        for l in PairLayout::ALL {
            let mut p = Pair::default();
            p.show(l, 2);
            p.remember(&mut m);
            let back = Pair::remembered(Some(&m));
            assert!(back.layout == l && !back.on);
            assert_eq!(back.like().layout, l);
        }
    }
}

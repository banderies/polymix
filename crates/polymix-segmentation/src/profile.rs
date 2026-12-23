//! The values along a distance drawn in the slice views (`polymix_imaging::profile`): of the
//! scan in the views, and of the image shown over it or of the other scan at the same place (as
//! [`SegmentationWorkspace::to_other_as_kept`]), also while it is faded out or hidden.

use crate::SegmentationWorkspace;
use glam::DVec3;
use mm_volume::load::LoadedVolume;
use mm_volume::slice::Plane;
use polymix_imaging::measure::Measurement;
use polymix_imaging::profile::{profiles, width, EdgeSetting, ProfileImage, Values, SECOND};
use polymix_imaging::{MeasureTool, ViewMap};
use polymix_workspace::agent::{round, Args};
use serde_json::{json, Value};

impl SegmentationWorkspace {
    /// The images graphed: the one in the views, and a second.
    pub(crate) fn profile_images(&self) -> Vec<ProfileImage> {
        let Some(vol) = &self.volume else { return Vec::new() };
        let unit = |s: Option<&crate::Source>| s.and_then(|s| s.image.as_deref()).map_or("", ProfileImage::unit_of);
        let label = self.source.as_ref().map_or_else(|| "This image".to_string(), |s| s.label.clone());
        let mut images = vec![ProfileImage::own(label, unit(self.source.as_ref()), vol.clone())];
        let shown = self.state.as_ref().and_then(|s| s.fusion.as_ref());
        if let Some(f) = shown.filter(|f| !self.scans.is_ours(f)) {
            images.push(ProfileImage::over(f, &self.overlay_choices));
        } else if let (Some(other), Some(to_voxel)) = (self.scans.other.as_ref(), self.other_to_voxel()) {
            if let Some(v) = &other.volume {
                // (The two scans may have the same name.)
                let key = format!("other {}", v.name);
                images.push(ProfileImage { label: other.label(), unit: unit(other.source.as_ref()), key, values: Values::Volume(v.clone()), to_voxel, colour: SECOND });
            }
        }
        images
    }

    /// The graphs' window, over the views once they are drawn; a click in a graph moves the
    /// crosshair there. (In a picture of the views, only what the graphs mark in them.)
    pub(crate) fn profile_window(&mut self, ui: &egui::Ui, vol: &LoadedVolume, maps: &[ViewMap]) {
        if !self.info_shown() || !self.measure.profile.open {
            return;
        }
        let images = self.profile_images();
        if self.pictured() {
            return self.measure.profile_marks(ui, vol, maps, &images);
        }
        if let (Some(at), Some(s)) = (self.measure.profile_ui(ui, vol, maps, &images), &mut self.state) {
            s.cursor = at;
        }
    }

    /// The scripts' steps: `seg.ruler:i,j,k,i,j,k` draws a distance in an axial slice;
    /// `seg.profile:<index|last|off>` graphs one; `seg.profile.edge:<percent>,<bright|dark>
    /// [,<base>,<peak>]` measures widths on it (at the line's own lowest and highest values
    /// unless they are given).
    pub(crate) fn profile_step(&mut self, step: &str, arg: &str) {
        let Some(vol) = self.volume.clone() else { return };
        let nums: Vec<f64> = arg.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        match step {
            "seg.ruler" => {
                if let [i, j, k, u, v, w] = nums[..] {
                    let points = vec![DVec3::new(i, j, k), DVec3::new(u, v, w)];
                    self.measure.items.push(polymix_imaging::measure::measure(&vol, MeasureTool::Ruler, Plane::Axial, k.max(0.0) as usize, points));
                }
            }
            "seg.profile" => match arg {
                "off" => self.measure.profile.open = false,
                "last" => self.measure.show_profile(self.measure.items.len().saturating_sub(1)),
                k => self.measure.show_profile(k.parse().unwrap_or(usize::MAX)),
            },
            _ => {
                let (Some(k), Some(&percent)) = (self.measure.profiled(), nums.first()) else { return };
                let images = self.profile_images();
                let m = &mut self.measure.items[k];
                let lines = profiles(&vol, &images, m.points[0], m.points[1]);
                for (i, line) in images.iter().zip(&lines) {
                    let set = EdgeSetting::from_line(line).map(|e| EdgeSetting {
                        percent,
                        dark: arg.split(',').any(|x| x.trim() == "dark"),
                        base: nums.get(1).copied().unwrap_or(e.base),
                        peak: nums.get(2).copied().unwrap_or(e.peak),
                    });
                    m.set_edge(&i.key, set.filter(EdgeSetting::valid));
                }
            }
        }
    }

    /// What the graphs show, for the log: the length, and per image the number of values and
    /// the width.
    pub(crate) fn profile_log(&self) -> String {
        let (Some(k), Some(vol)) = (self.measure.profiled(), &self.volume) else { return String::new() };
        let (m, images) = (&self.measure.items[k], self.profile_images());
        let lines = profiles(vol, &images, m.points[0], m.points[1]);
        let each: Vec<String> = images
            .iter()
            .zip(&lines)
            .map(|(i, l)| {
                let width = m.edge(&i.key).map_or(String::new(), |e| format!("/{}", width(l, &e).text(&e).replace(' ', "_")));
                format!("{}{width}", l.samples.iter().filter(|x| x.is_finite()).count())
            })
            .collect();
        format!(" profile={k}:{:.2}mm[{}]", lines.first().map_or(0.0, |l| l.length_mm), each.join(","))
    }

    /// Open or close the graphs, for agents: `which` is a measurement's index, or false.
    pub(crate) fn profile_act(&mut self, which: &Value) -> Result<String, String> {
        if which == false {
            self.measure.profile.open = false;
            return Ok("The graph of values is closed".into());
        }
        let k = which.as_u64().ok_or("profile is a measurement's index, or false")? as usize;
        ruler(self, k)?;
        self.measure.show_profile(k);
        self.info = true;
        Ok(format!("Showing the values along measurement {k} (read them with segmentation_profile)"))
    }
}

/// The levels set along a measurement, for a project.
pub(crate) fn edges_json(m: &Measurement) -> Value {
    m.edges.iter().map(|(image, e)| json!({"image": image, "base": e.base, "peak": e.peak, "percent": e.percent, "dark": e.dark})).collect()
}

/// As [`edges_json`] wrote them, into `m`.
pub(crate) fn read_edges(v: &Value, m: &mut Measurement) {
    for v in v.as_array().into_iter().flatten() {
        let e = Args(v);
        if let (Some(image), Some(base), Some(peak), Some(percent)) = (e.opt_str("image"), e.opt_f64("base"), e.opt_f64("peak"), e.opt_f64("percent")) {
            let set = EdgeSetting { base, peak, percent, dark: e.opt_bool("dark") == Some(true) };
            m.set_edge(image, Some(set).filter(EdgeSetting::valid));
        }
    }
}

/// Distance `k` of the measurements: its ends.
fn ruler(ws: &SegmentationWorkspace, k: usize) -> Result<[DVec3; 2], String> {
    let m = ws.measure.items.get(k).ok_or_else(|| format!("There is no measurement {k}: there are {}", ws.measure.items.len()))?;
    match (m.tool, &m.points[..]) {
        (MeasureTool::Ruler, [a, b]) => Ok([*a, *b]),
        _ => Err(format!("Measurement {k} is not a distance ({})", m.tool.label())),
    }
}

/// The tool `segmentation_profile`: the values along a line, and their width at a level when one
/// is given. It changes nothing in the window.
pub(crate) fn read(ws: &SegmentationWorkspace, args: &Value) -> Result<Value, String> {
    let a = Args(args);
    let vol = ws.volume.as_ref().ok_or("No volume is shown in the Volumes workspace")?;
    let [from, to] = match (a.opt_usize("measurement"), a.opt_point("from"), a.opt_point("to")) {
        (Some(k), None, None) => ruler(ws, k)?,
        (None, Some(p), Some(q)) => {
            let in_voxels = a.opt_bool("in_voxels") == Some(true);
            [p, q].map(|p| if in_voxels { DVec3::from(p) } else { vol.geometry.matrix().inverse().transform_point3(DVec3::from(p)) })
        }
        _ => return Err("Give `measurement` (the index of a distance), or `from` and `to`".into()),
    };
    if !(from.is_finite() && to.is_finite()) {
        return Err("`from` and `to` must be finite".into());
    }
    let edge = match args.get("edge").filter(|e| !e.is_null()) {
        Some(e) => {
            let e = Args(e);
            let set = EdgeSetting { base: e.f64("base")?, peak: e.f64("peak")?, percent: e.opt_f64("percent").unwrap_or(50.0), dark: e.opt_bool("dark") == Some(true) };
            Some(set).filter(EdgeSetting::valid).ok_or("edge.percent is between 0 and 100").map(Some)?
        }
        None => None,
    };
    let most = a.opt_usize("max_points").unwrap_or(200).clamp(2, 5000);
    let images = ws.profile_images();
    let lines = profiles(vol, &images, from, to);
    let n = lines[0].samples.len();
    // (Evenly thinned, both ends kept.)
    let kept: Vec<usize> = if n <= most { (0..n).collect() } else { (0..most).map(|k| k * (n - 1) / (most - 1)).collect() };
    let step = lines[0].step_mm;
    let each: Vec<Value> = images
        .iter()
        .zip(&lines)
        .map(|(i, l)| {
            let mut v = json!({
                "image": polymix_workspace::guard::scrub_paths(&i.label),
                "unit": if i.unit.is_empty() { Value::Null } else { json!(i.unit) },
                "values": kept.iter().map(|&k| l.samples[k]).map(|x| x.is_finite().then_some(x)).collect::<Vec<_>>(),
                "range": l.range().map(|(lo, hi)| [lo, hi]),
            });
            if let Some(e) = &edge {
                let w = width(l, e);
                v["width"] = json!({"from_mm": w.from_mm.map(|x| round(x, 3)), "to_mm": w.to_mm.map(|x| round(x, 3)), "width_mm": w.mm().map(|x| round(x, 3))});
            }
            v
        })
        .collect();
    Ok(json!({
        "length_mm": round(lines[0].length_mm, 3),
        "step_mm": round(step, 4),
        "distances_mm": kept.iter().map(|&k| round(k as f64 * step, 3)).collect::<Vec<_>>(),
        "images": each,
        "thinned": (n > most).then(|| format!("{most} of {n} values, evenly taken (max_points for more); widths are from all of them")),
        "note": "Interpolated between voxels, no slab; null: outside the image",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::Bench;
    use crate::scans::tests::{act, two_scans};
    use egui::PointerButton::Primary;
    use glam::DMat4;
    use polymix_imaging::Layout;

    /// Two scans, a distance drawn across the vessel of the first.
    fn measured() -> Bench {
        let mut b = Bench::new(two_scans());
        b.ws.scans.set_pose(DMat4::from_translation(DVec3::new(0.5, 0.0, 0.0)));
        let c = b.ws.state.as_ref().unwrap().cursor;
        let (p, q) = (b.axial(DVec3::new(6.0, c.y, c.z)), b.axial(DVec3::new(22.0, c.y, c.z)));
        b.ws.measure.choose(Some(MeasureTool::Ruler));
        b.settle();
        b.drag(Primary, p, q);
        b.ws.measure.choose(None);
        assert_eq!(b.ws.measure.items.len(), 1);
        b
    }

    #[test]
    fn the_graphs_move_no_view_and_go_with_everything_over_the_images() {
        let mut b = measured();
        for (layout, mpr) in [(Layout::FourUp, false), (Layout::Conventional, false), (Layout::Row, true)] {
            b.ws.layout = layout;
            b.ws.set_mpr(mpr);
            b.ws.measure.profile.open = false;
            b.settle();
            let before = b.ws.rects;
            assert!(!b.shows("Copy values"));
            b.ws.measure.show_profile(0);
            b.settle();
            assert_eq!(b.ws.rects, before);
            // Both scans, each with its own graph; no width until it is asked for.
            assert!(b.shows("Copy values") && b.shows("cbct") && !b.shows("50%"), "{layout:?}");
            b.key(egui::Key::Space);
            assert!(!b.ws.info && !b.shows("Copy values"));
            b.key(egui::Key::Space);
            assert!(b.shows("Copy values"));
        }
        // The other scan is graphed while it is hidden too, and as well with the scans swapped.
        b.ws.scans.show = false;
        b.settle();
        assert!(b.shows("cbct"));
        b.ws.switch_scan().unwrap();
        b.settle();
        assert!(!b.shows("Copy values"), "scan 2 has no distance graphed");
        b.ws.switch_scan().unwrap();
        b.settle();
        assert!(b.shows("Copy values"));
    }

    #[test]
    fn a_click_in_a_graph_moves_the_crosshair() {
        for mpr in [false, true] {
            let mut b = measured();
            if mpr {
                b.ws.set_mpr(true);
                b.ws.state.as_mut().unwrap().frames = b.ws.volume.as_deref().map(polymix_imaging::grid_frames);
            }
            b.ws.measure.show_profile(0);
            b.settle();
            // (The graph's letters, not the ones on the line in the views.)
            let row = b.find("mm").y;
            let letter = |t: &str| b.texts.iter().find(|x| x.0 == t && (x.1.center().y - row).abs() < 4.0).unwrap().1.center();
            let at = letter("A").lerp(letter("B"), 0.25) - egui::vec2(0.0, 40.0);
            b.click(at);
            let m = &b.ws.measure.items[0];
            let want = m.points[0].lerp(m.points[1], 0.25);
            let now = b.ws.state.as_ref().unwrap().cursor;
            assert!(now.distance(want) < 0.15, "{now} for {want}, mpr {mpr}");
            assert_eq!(b.ws.measure.items.len(), 1, "the click is the window's alone");
        }
    }

    #[test]
    fn agents_read_the_values_and_open_the_graph() {
        let mut b = measured();
        let ctx = b.ctx.clone();
        let read = |ws: &mut SegmentationWorkspace, args: Value| {
            let polymix_workspace::agent::AgentReply::Now(r) = crate::agent::call(ws, "segmentation_profile", &args, &ctx) else { panic!("now") };
            r
        };
        let r = read(&mut b.ws, json!({"measurement": 0})).unwrap();
        let images = r["images"].as_array().unwrap();
        assert_eq!((images.len(), &images[1]["image"]), (2, &json!("cbct")));
        assert!(images[0].get("width").is_none(), "only when asked");
        assert_eq!(images[0]["values"].as_array().unwrap().len(), r["distances_mm"].as_array().unwrap().len());
        // With a level, and thinned: the width is of all the values.
        let edge = json!({"base": 20, "peak": 300});
        let full = read(&mut b.ws, json!({"measurement": 0, "edge": edge})).unwrap();
        let thin = read(&mut b.ws, json!({"measurement": 0, "edge": edge, "max_points": 5})).unwrap();
        assert_eq!(full["images"][0]["width"], thin["images"][0]["width"]);
        assert!(full["images"][0]["width"]["width_mm"].as_f64().unwrap() > 1.0, "{full}");
        assert_eq!((thin["distances_mm"].as_array().unwrap().len(), full["thinned"].is_null(), thin["thinned"].is_string()), (5, true, true));
        assert_eq!(thin["distances_mm"][4], full["length_mm"]);
        assert!(b.ws.measure.items[0].edges.is_empty() && !b.ws.measure.profile.open, "reading shows nothing");
        for bad in [json!({}), json!({"measurement": 4}), json!({"from": [0, 0, 0]}), json!({"measurement": 0, "edge": {"base": 1}}), json!({"measurement": 0, "edge": {"base": 1, "peak": 2, "percent": 100}})] {
            assert!(read(&mut b.ws, bad.clone()).is_err(), "{bad}");
        }
        act(&mut b.ws, &ctx, "measure", json!({"profile": 0})).unwrap();
        assert_eq!(crate::agent::tests_state(&mut b.ws)["measurement_graphed"], 0);
        act(&mut b.ws, &ctx, "measure", json!({"profile": false})).unwrap();
        assert!(crate::agent::tests_state(&mut b.ws)["measurement_graphed"].is_null());
        assert!(act(&mut b.ws, &ctx, "measure", json!({"profile": 3})).is_err());
    }

    #[test]
    fn a_script_draws_graphs_and_measures() {
        let mut b = measured();
        b.ws.profile_step("seg.ruler", "6,13,10,22,13,10");
        b.ws.profile_step("seg.profile", "last");
        assert_eq!(b.ws.measure.profiled(), Some(1));
        b.ws.profile_step("seg.profile.edge", "30,dark,10,400");
        let e = b.ws.measure.items[1].edge("mri").unwrap();
        assert_eq!((e.base, e.peak, e.percent, e.dark), (10.0, 400.0, 30.0, true));
        assert!(b.ws.profile_log().starts_with(" profile=1:25.60mm["), "{}", b.ws.profile_log());
        b.ws.profile_step("seg.profile", "off");
        assert!(b.ws.profile_log().is_empty());
    }
}

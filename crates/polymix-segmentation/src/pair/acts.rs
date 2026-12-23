//! Side by side for agents and scripts: the arguments of `two_scans`, what
//! `segmentation_state` says of it, and one plane or the 3D view made large.

use super::kept::PLANE_KEYS;
use super::{Pair, PairLayout, Side};
use crate::SegmentationWorkspace;
use egui::Rect;
use glam::DVec3;
use polymix_workspace::agent::{arg, round, vec3, Args};
use serde_json::{json, Value};

/// The arguments of the agent's `two_scans`, with those about side by side.
pub(crate) fn with_args(mut args: Value) -> Value {
    let more = json!({
        "side_by_side": arg::boolean("true: each scan in views of its own, scan 1 at the left (or above); false: one over the other. show, compare and wipe apply only while it is off; fade then is the 3D view's. None of the side by side arguments goes with open or close"),
        "side_layout": arg::choice(&["plane", "plane_3d", "columns", "rows"], "Side by side: one plane of each, that over the 3D view, or all three planes in a column or a row for each scan"),
        "side_plane": arg::choice(&["axial", "sagittal", "coronal"], "Side by side: the plane where one is shown"),
        "linked": arg::boolean("Side by side: the scans' views move together (default); false: each alone. How far apart that leaves them (two_scans.side_by_side.apart_mm) is kept once linked again"),
        "link_position": arg::boolean("Both crosshairs at the same anatomy (default true)"),
        "link_zoom": arg::boolean("Zoom and pan of both (default true)"),
        "link_angle": arg::boolean("MPR, the planes' angle and the slab of both (default true)"),
        "link_window": arg::boolean("The same window in both (default false): for scans of one kind"),
        "align_again": arg::boolean("Side by side: no difference kept, both at the same anatomy as placed"),
        "offset_as_placement": arg::boolean("Side by side: move scan 2 so that the difference kept is in its placement (one undo step)"),
    });
    if let (Some(args), Value::Object(more)) = (args.as_object_mut(), more) {
        args.extend(more);
    }
    args
}

impl Pair {
    /// Link or unlink one thing (`position`, `zoom`, `angle` or `window`); whether there is such.
    pub(super) fn set_link(&mut self, what: &str, on: bool) -> bool {
        let l = &mut self.links;
        *(match what {
            "position" => &mut l.place,
            "zoom" => &mut l.zoom,
            "angle" => &mut l.angle,
            "window" => &mut l.window,
            _ => return false,
        }) = on;
        self.stood = None;
        true
    }

    /// As the single view's *maximize*: a plane alone in both scans, one plane over the 3D view,
    /// or (`none`) the last layout with all planes.
    fn maximize(&mut self, what: &str) {
        match (PLANE_KEYS.iter().position(|p| *p == what), what) {
            (Some(k), _) => self.show(PairLayout::Plane, k),
            (None, "3d") => self.show(PairLayout::PlaneAnd3d, self.plane),
            _ => self.show(self.grid, self.plane),
        }
    }
}

/// Of `two_scans`: another scan is opened or closed by itself, with nothing about side by side.
pub(crate) fn sent_alone(a: &Args) -> Result<(), String> {
    let about_pair = with_args(json!({}));
    let given: Vec<_> = about_pair.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).filter(|k| a.0.get(*k).is_some_and(|v| !v.is_null())).collect();
    if given.is_empty() { Ok(()) } else { Err(format!("Send {} by itself afterwards (once the scan is open: app_wait), not with open or close", given.join(", "))) }
}

impl SegmentationWorkspace {
    /// Maximize `what` with the scans side by side; whether they are.
    pub(crate) fn pair_maximize(&mut self, what: &str) -> bool {
        let on = self.side_by_side();
        if on {
            self.scans.pair.maximize(what);
        }
        on
    }

    /// The arguments of the agent's `two_scans` that are about side by side: what was done.
    pub(crate) fn pair_act(&mut self, a: &Args) -> Result<Vec<String>, String> {
        let mut done = Vec::new();
        let layout = a.opt_str("side_layout").map(|k| PairLayout::of_key(k).ok_or("side_layout must be plane, plane_3d, columns or rows")).transpose()?;
        let plane = a.opt_str("side_plane").map(|k| PLANE_KEYS.iter().position(|p| *p == k).ok_or("side_plane must be axial, sagittal or coronal")).transpose()?;
        if let Some(on) = a.opt_bool("side_by_side") {
            self.set_side_by_side(on)?;
            done.push(if on { "the scans are side by side" } else { "the scans are shown one over the other" }.to_string());
        }
        let later = if self.side_by_side() { "" } else { " (once side_by_side is on)" };
        if layout.is_some() || plane.is_some() {
            let pair = &self.scans.pair;
            self.show_pair(layout.unwrap_or(pair.layout), plane.unwrap_or(pair.plane));
            let pair = &self.scans.pair;
            done.push(format!("side by side as {}, {}{later}", pair.layout.key(), PLANE_KEYS[pair.plane]));
        }
        let pair = &mut self.scans.pair;
        if let Some(on) = a.opt_bool("linked") {
            pair.linked = on;
            done.push(format!("the views {}linked{later}", if on { "" } else { "not " }));
        }
        for (key, what) in [("link_position", "position"), ("link_zoom", "zoom"), ("link_angle", "angle"), ("link_window", "window")] {
            if let Some(on) = a.opt_bool(key) {
                pair.set_link(what, on);
                done.push(format!("{what} {}linked{later}", if on { "" } else { "not " }));
            }
        }
        for key in ["align_again", "offset_as_placement"] {
            if a.opt_bool(key) != Some(true) {
                continue;
            }
            if !self.side_by_side() {
                return Err(format!("{key} is for the scans side by side: side_by_side first"));
            }
            if key == "align_again" {
                self.align_again();
                done.push("the scans show the same anatomy again, as placed".into());
            } else {
                done.push(self.offset_as_placement()?);
            }
        }
        Ok(done)
    }

    /// [`Self::scans_json`], with how the scans are side by side.
    pub(crate) fn scans_state(&mut self) -> Value {
        let mut v = self.scans_json();
        v["side_by_side"] = self.pair_json();
        v
    }

    fn pair_json(&mut self) -> Value {
        if !self.both_open() {
            return Value::Null;
        }
        let on = self.side_by_side();
        let pair = &self.scans.pair;
        let rects = pair.rects;
        let mut v = json!({
            "on": on,
            "layout": pair.layout.key(),
            "plane": PLANE_KEYS[pair.plane],
            "linked": pair.linked,
            "links": pair.links.json(),
        });
        if !on {
            return v;
        }
        v["scan_in_use"] = (self.in_use() + 1).into();
        v["apart_mm"] = json!(vec3(self.scans.pair.offset.to_array(), 3));
        let sides = self.sides().map(|s| s.into_iter().zip(rects).map(|(s, rects)| side_json(s, rects)).collect::<Vec<_>>());
        v["scans"] = json!(sides);
        v
    }
}

/// Where one scan's crosshair is, how far (mm) its planes are past its edge (0: they cut it), and
/// how large it is shown (points per millimetre; the planes shown).
fn side_json(s: Side, rects: [Rect; 3]) -> Value {
    let at = s.state.cursor;
    let inside = (0..3).all(|a| at[a] >= -0.5 && at[a] <= s.vol.dims[a] as f64 - 0.5);
    let anywhere = Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::splat(100.0));
    let per_plane = |f: &mut dyn FnMut(usize) -> Value| PLANE_KEYS.iter().enumerate().map(|(k, p)| (p.to_string(), f(k))).collect::<serde_json::Map<_, _>>();
    let ends = per_plane(&mut |k| round(s.views[k].map_now(s.vol, s.state, anywhere).gap, 2).into());
    let shown = per_plane(&mut |k| rects[k].is_positive().then(|| round(s.views[k].sight(s.vol, s.state, rects[k]).ppm as f64, 3)).into());
    json!({
        "crosshair_voxel": vec3(DVec3::to_array(&at), 2),
        "crosshair_ras_mm": vec3(s.vol.geometry.world(at).to_array(), 3),
        "crosshair_in_the_scan": inside,
        "past_its_edge_mm": ends,
        "points_per_mm": shown,
        "resliced_to_the_other_scan": s.state.resliced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair::tests::Rig;
    use crate::scans::tests::act;

    fn two_scans(rig: &mut Rig, args: Value) -> Result<Value, String> {
        let ctx = rig.ctx.clone();
        act(&mut rig.ws, &ctx, "two_scans", args)
    }

    fn state(rig: &mut Rig) -> Value {
        crate::agent::tests_state(&mut rig.ws)["two_scans"]["side_by_side"].clone()
    }

    fn numbers(v: &Value) -> DVec3 {
        DVec3::from_array([0, 1, 2].map(|k| v[k].as_f64().unwrap()))
    }

    #[test]
    fn an_agent_puts_the_scans_side_by_side_and_reads_where_they_are() {
        let mut rig = Rig::new(crate::look::Look::Current);
        let ctx = rig.ctx.clone();
        assert_eq!(state(&mut rig)["on"], false);
        assert!(two_scans(&mut rig, json!({"align_again": true})).unwrap_err().contains("side_by_side first"));
        two_scans(&mut rig, json!({"side_by_side": true, "side_layout": "columns", "side_plane": "sagittal", "link_window": true})).unwrap();
        rig.idle(2);
        let s = state(&mut rig);
        assert_eq!((&s["on"], &s["layout"], &s["plane"], &s["links"]["window"], &s["scan_in_use"]), (&json!(true), &json!("columns"), &json!("sagittal"), &json!(true), &json!(1)));
        // Moved, the other scan is there at once, before anything is drawn.
        for n in [1, 2] {
            two_scans(&mut rig, json!({"switch_to": n})).unwrap();
            act(&mut rig.ws, &ctx, "go_to", json!({"at": [4.0, -3.0, 2.0]})).unwrap();
            let s = state(&mut rig);
            let at = [0, 1].map(|k| numbers(&s["scans"][k]["crosshair_ras_mm"]));
            assert!(at[n - 1].distance(DVec3::new(4.0, -3.0, 2.0)) < 0.8, "to half a voxel of the coarser scan: {at:?}");
            assert!(rig.ws.scans.pose.transform_point3(at[1]).distance(at[0]) < 0.8 && rig.apart() < 1e-6, "{at:?}");
            assert!(s["scan_in_use"] == n && s["scans"][0]["crosshair_in_the_scan"] == true);
            assert_eq!(s["scans"][0]["points_per_mm"]["axial"], s["scans"][1]["points_per_mm"]["axial"]);
        }
        two_scans(&mut rig, json!({"switch_to": 1})).unwrap();
        // Turned and in a slab: both.
        act(&mut rig.ws, &ctx, "display", json!({"turn": {"view": "axial", "degrees": 20}, "slab": "max", "slab_mm": 5})).unwrap();
        let slab = rig.state(0).slab;
        assert!(rig.state(1).mpr && rig.state(1).slab == slab && slab.mm == 5.0);
        act(&mut rig.ws, &ctx, "display", json!({"mpr": false})).unwrap();
        assert!(!rig.state(1).mpr && rig.state(1).resliced);
        // Past the end of scan 2.
        act(&mut rig.ws, &ctx, "two_scans", json!({"shift_mm": [0.0, 0.0, 300.0]})).unwrap();
        let s = state(&mut rig);
        assert!(s["scans"][1]["past_its_edge_mm"]["axial"].as_f64().unwrap() > 100.0 && s["scans"][1]["crosshair_in_the_scan"] == false, "{s}");
        assert_eq!(s["scans"][0]["past_its_edge_mm"]["axial"], 0.0);
        two_scans(&mut rig, json!({"undo": true})).unwrap();
        // Not linked, one moves; how far apart is kept, used as the placement, or dropped.
        for keep in [true, false] {
            two_scans(&mut rig, json!({"linked": false})).unwrap();
            let pose = rig.ws.scans.pose;
            act(&mut rig.ws, &ctx, "go_to", json!({"at": [4.0, -3.0, -6.0]})).unwrap();
            two_scans(&mut rig, json!({"linked": true})).unwrap();
            let apart = numbers(&state(&mut rig)["apart_mm"]);
            assert!(apart.length() > 5.0, "{apart}");
            two_scans(&mut rig, if keep { json!({"offset_as_placement": true}) } else { json!({"align_again": true}) }).unwrap();
            assert_eq!(rig.ws.scans.pose != pose, keep);
            assert!(rig.apart() < 1e-6 && numbers(&state(&mut rig)["apart_mm"]) == DVec3::ZERO);
            act(&mut rig.ws, &ctx, "go_to", json!({"at": [4.0, -3.0, 2.0]})).unwrap();
        }
        assert!(two_scans(&mut rig, json!({"offset_as_placement": true})).is_err());
        two_scans(&mut rig, json!({"side_by_side": false})).unwrap();
        rig.idle(1);
        assert!(!rig.ws.side_by_side() && state(&mut rig)["on"] == false);
        assert!(two_scans(&mut rig, json!({"side_layout": "spiral"})).is_err());
    }

    #[test]
    fn side_by_side_and_a_switch_in_one_call_are_both_done() {
        let mut rig = Rig::new(crate::look::Look::Current);
        let said = two_scans(&mut rig, json!({"side_by_side": true, "side_layout": "columns", "switch_to": 2})).unwrap().to_string();
        assert!(["side by side", "columns", "Scan 2 is in use"].iter().all(|t| said.contains(t)), "{said}");
        assert!(rig.ws.side_by_side() && rig.ws.in_use() == 1 && rig.ws.scans.pair.layout == PairLayout::Columns);
        let said = two_scans(&mut rig, json!({"switch_to": 2, "linked": false, "fade": 0.25})).unwrap().to_string();
        assert!(said.contains("not linked") && said.contains("already") && !rig.ws.scans.pair.linked && rig.ws.scans.look.fade == 0.25, "{said}");
        // Refused, nothing is done.
        assert!(two_scans(&mut rig, json!({"switch_to": 3, "linked": true})).is_err() && !rig.ws.scans.pair.linked);
        for with in ["open", "close"] {
            let mut args = json!({"side_layout": "rows", "linked": true});
            args[with] = if with == "open" { json!("cbct") } else { json!(true) };
            let e = two_scans(&mut rig, args).unwrap_err();
            assert!(e.contains("side_layout") && e.contains("linked") && e.contains("afterwards"), "{e}");
        }
        assert!(rig.ws.both_open() && !rig.ws.scans.pair.linked && rig.ws.scans.pair.layout == PairLayout::Columns);
    }

    #[test]
    fn maximizing_is_of_both_scans_for_agents_and_scripts() {
        let mut rig = Rig::paired(PairLayout::Rows);
        let ctx = rig.ctx.clone();
        for script in [false, true] {
            let large = |rig: &mut Rig, what: &str| {
                if script {
                    polymix_workspace::Workspace::script_push(&mut rig.ws, format!("seg.maximize:{what}"));
                    polymix_workspace::Workspace::tick(&mut rig.ws, &ctx, true);
                } else {
                    act(&mut rig.ws, &ctx, "display", json!({"maximize": what})).unwrap();
                }
                rig.idle(1);
                (rig.ws.scans.pair.layout, rig.ws.scans.pair.plane)
            };
            assert_eq!(large(&mut rig, "coronal"), (PairLayout::Plane, 2));
            assert!(rig.view(0, 2).is_positive() && rig.view(1, 2).is_positive() && !rig.view(0, 0).is_positive());
            assert_eq!(large(&mut rig, "3d"), (PairLayout::PlaneAnd3d, 2));
            assert_eq!(large(&mut rig, "sagittal"), (PairLayout::Plane, 1));
            assert_eq!(large(&mut rig, "none"), (PairLayout::Rows, 1));
            assert!(rig.ws.maximized.is_none(), "the single view's is as it was");
        }
        let e = act(&mut rig.ws, &ctx, "display", json!({"layout": "row", "opacity": 0.9})).unwrap_err();
        assert!(e.contains("side_layout") && rig.ws.opacity != 0.9, "{e}");
        rig.ws.set_side_by_side(false).unwrap();
        act(&mut rig.ws, &ctx, "display", json!({"maximize": "3d", "layout": "row"})).unwrap();
        act(&mut rig.ws, &ctx, "display", json!({"maximize": "3d"})).unwrap();
        assert_eq!(rig.ws.maximized, Some(1));
    }
}

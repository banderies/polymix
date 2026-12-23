//! The 3D view as a way around the images: a click in it brings the slices to what is seen
//! there, and the slice planes and the crosshair are shown in it (`polymix_imaging::pick3d`,
//! `polymix_imaging::planes3d`).

use crate::effects::Effect;
use crate::SegmentationWorkspace;
use egui::{Pos2, Rect};
use glam::DVec3;
use mm_volume::load::LoadedVolume;
use polymix_imaging::render3d::{Mode3d, VolumeView3d};
use polymix_imaging::{Hit, LabelOverlay, Over, Picked};
use polymix_workspace::agent::{round, vec3, Args};
use serde_json::{json, Value};

/// How the modes are called outside the window.
fn mode_key(m: Mode3d) -> &'static str {
    match m {
        Mode3d::Mip => "mip",
        Mode3d::Volume => "volume",
        Mode3d::Surface => "surface",
    }
}

/// A 3D view that shows the slice planes as they were last chosen to be.
pub(crate) fn remembered(storage: Option<&dyn eframe::Storage>) -> VolumeView3d {
    let mut v = VolumeView3d::new();
    v.planes = storage.filter(|_| !polymix_workspace::scripted()).and_then(|s| s.get_string("segmentation.planes3d")).is_none_or(|v| v != "off");
    v
}

impl SegmentationWorkspace {
    /// A click in the 3D view is a tool's or an effect's: it does not move the crosshair.
    pub(crate) fn clicks_in_3d(&self) -> bool {
        let effect = match self.effect {
            Some(Effect::Paint | Effect::Erase | Effect::FloodFill) => true,
            Some(Effect::Islands) => self.settings.as_ref().is_some_and(|s| s.islands.by_click()),
            Some(e) => e.takes_points(),
            None => false,
        };
        effect || self.measure.tool.is_some() || self.vessels.placing || (self.scans.move_tool && self.scans.other.is_some())
    }

    /// Do `f` with what the 3D view shows: the segments, and the other scan faded over it.
    fn shown_3d<R>(&mut self, f: impl FnOnce(&Self, Option<&LabelOverlay>, Option<&Over>) -> R) -> R {
        let colours = self.view_colours();
        let to_world = self.scans.to_other_world();
        let shown = self.state.as_ref().and_then(|s| s.fusion.as_ref());
        let opacity = shown.filter(|f| self.scans.is_ours(f)).map_or(0.0, crate::scans::fade_3d);
        // (Lent for the call: the other scan's view is not drawn meanwhile.)
        let mut other = self.scans.other.take();
        let r = {
            let labels = self.seg.as_ref().filter(|s| !s.segments.is_empty()).map(|s| LabelOverlay { labels: &s.labels, colours: &colours, opacity: 1.0, version: s.version_3d });
            let theirs = other.as_ref().and_then(|o| o.seg.as_ref()).map(|s| s.colours()).unwrap_or_default();
            let over = other.as_mut().and_then(|o| {
                let labels = o.seg.as_ref().filter(|s| !s.segments.is_empty()).map(|s| LabelOverlay { labels: &s.labels, colours: &theirs, opacity: 1.0, version: s.version_3d });
                Some(Over { view: &mut o.view3d, volume: o.volume.as_ref()?, window: o.state.as_ref()?.window, labels, to_world, opacity })
            });
            f(self, labels.as_ref(), over.as_ref())
        };
        self.scans.other = other;
        r
    }

    /// What is seen at `p` in the 3D view drawn in `rect`.
    pub(crate) fn seen_3d(&mut self, vol: &LoadedVolume, rect: Rect, p: Pos2) -> Option<Picked> {
        self.shown_3d(|ws, labels, over| ws.view3d.pick_at(vol, ws.state.as_ref()?, labels, over, rect, p))
    }

    /// A click in the 3D view no tool wants: the slices go to what is seen there.
    pub(crate) fn go_to_seen(&mut self, vol: &LoadedVolume, rect: Rect, p: Pos2) -> Option<Picked> {
        let picked = self.seen_3d(vol, rect, p)?;
        let v = picked.voxel;
        // (Of the other scan, beside this one.)
        if (0..3).any(|a| v[a] < -0.5 || v[a] > vol.dims[a] as f64 - 0.5) {
            self.say("That point of the other scan lies outside this one: the crosshair stays", false);
            return Some(picked);
        }
        self.state.as_mut()?.cursor = polymix_imaging::slice_view::within(vol, v);
        self.planes_moved();
        Some(picked)
    }

    /// The slice planes and the crosshair over the 3D view (with the lines in the slices, and
    /// everything drawn over the images).
    pub(crate) fn paint_planes_3d(&mut self, ui: &egui::Ui, vol: &LoadedVolume, rect: Rect) {
        if self.info && self.crosshair && self.view3d.planes {
            self.shown_3d(|ws, labels, over| {
                if let Some(state) = &ws.state {
                    ws.view3d.paint_planes(ui, vol, state, labels, over, rect);
                }
            });
        }
    }

    /// The scripts' steps: `seg.pick3d:<x>,<y>` clicks in the 3D view (0 to 1 from its left and
    /// top), `seg.planes3d:<on|off>`, `seg.view3d:<mip|volume|surface>[,<yaw>,<pitch>,<zoom>]`.
    pub(crate) fn view3d_step(&mut self, step: &str, arg: &str) {
        let nums: Vec<f32> = arg.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        match step {
            "seg.planes3d" => self.view3d.planes = arg != "off",
            "seg.view3d" => {
                if let Some(m) = Mode3d::ALL.into_iter().find(|m| Some(mode_key(*m)) == arg.split(',').next()) {
                    self.view3d.mode = m;
                }
                if let [yaw, pitch, zoom] = nums[..] {
                    self.view3d.set_aim(yaw, pitch, zoom);
                }
            }
            _ => {
                let (Some(vol), &[x, y]) = (self.volume.clone(), &nums[..]) else { return };
                let rect = self.rects[1];
                let hit = self.go_to_seen(&vol, rect, rect.min + egui::vec2(x, y) * rect.size());
                println!("[segmentation] pick3d {}", hit.map_or("nothing".into(), |h| format!("{:?} at {:.1},{:.1},{:.1}", h.hit, h.voxel.x, h.voxel.y, h.voxel.z)));
            }
        }
    }

    /// How the 3D view shows the volume, for agents.
    pub(crate) fn view3d_state(&self) -> Value {
        let v = &self.view3d;
        let (yaw, pitch, zoom) = v.aim();
        json!({
            "mode": mode_key(v.mode),
            "threshold": v.threshold,
            "opacity": round(v.opacity as f64, 2),
            "segments": v.show_labels,
            "smoothing": v.label_smoothing,
            "planes": v.planes,
            "yaw_deg": round(yaw.to_degrees() as f64, 1),
            "pitch_deg": round(pitch.to_degrees() as f64, 1),
            "zoom": round(zoom as f64, 2),
        })
    }

    /// The action `view_3d`.
    pub(crate) fn view3d_act(&mut self, a: &Args) -> Result<String, String> {
        let v = &mut self.view3d;
        if let Some(m) = a.opt_str("mode") {
            v.mode = Mode3d::ALL.into_iter().find(|x| mode_key(*x) == m).ok_or("mode is mip, volume or surface")?;
        }
        if let Some(t) = a.opt_f64("threshold") {
            v.threshold = Some(t);
        }
        if let Some(o) = a.opt_f64("opacity") {
            v.opacity = (o as f32).clamp(0.1, 5.0);
        }
        if let Some(on) = a.opt_bool("segments") {
            v.show_labels = on;
        }
        if let Some(n) = a.opt_usize("smoothing") {
            v.label_smoothing = n.min(8) as u8;
        }
        if let Some(on) = a.opt_bool("planes") {
            v.planes = on;
        }
        let (yaw, pitch, zoom) = v.aim();
        let angle = |k: &str, now: f32| a.opt_f64(k).map_or(now, |x| (x as f32).to_radians());
        v.set_aim(angle("yaw_deg", yaw), angle("pitch_deg", pitch), a.opt_f64("zoom").map_or(zoom, |x| x as f32));
        Ok(format!("The 3D view: {}", self.view3d_state()))
    }

    /// The action `pick_3d`.
    pub(crate) fn pick3d_act(&mut self, vol: &LoadedVolume, a: &Args) -> Result<String, String> {
        let rect = self.rects[1];
        if !rect.is_positive() {
            return Err("The 3D view is not shown: display maximize none (or 3d)".into());
        }
        let (x, y) = (a.f64("x")?, a.f64("y")?);
        if !((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)) {
            return Err("x and y are from 0 to 1 across the 3D view, from its left and top".into());
        }
        let p = rect.min + egui::vec2(x as f32, y as f32) * rect.size();
        let moves = a.opt_bool("move").unwrap_or(true);
        let picked = if moves { self.go_to_seen(vol, rect, p) } else { self.seen_3d(vol, rect, p) }.ok_or("Nothing under that point")?;
        Ok(format!("{}: {}", if moves { "The crosshair goes to" } else { "There" }, self.seen_text(vol, &picked)))
    }

    /// What was hit and where, in words.
    fn seen_text(&self, vol: &LoadedVolume, p: &Picked) -> String {
        let what = match p.hit {
            Hit::Segment(l) => {
                let seg = if p.other { self.scans.other.as_ref().and_then(|o| o.seg.as_ref()) } else { self.seg.as_ref() };
                let name = seg.and_then(|s| s.index_of(l).map(|k| s.segments[k].name.clone())).unwrap_or_default();
                format!("segment {name} (label {l}){}", if p.other { " of the other scan" } else { "" })
            }
            Hit::Surface => "the surface at the threshold".into(),
            Hit::Opacity => "what gives the pixel most of what is seen".into(),
            Hit::Brightest => "the brightest value behind the pixel".into(),
        };
        let v = p.voxel;
        let i = [0, 1, 2].map(|a| v[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
        let ras: DVec3 = vol.geometry.world(v);
        format!("{what}, voxel ({:.1}, {:.1}, {:.1}), RAS {} mm, value {}", v.x, v.y, v.z, vec3(ras.to_array(), 2), round(vol.get(i[0], i[1], i[2]) as f64, 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::Bench;
    use crate::scans::tests::two_scans;
    use polymix_imaging::{mpr::mpr_colour, plane_colour, MeasureTool, PLANES};

    fn act(b: &mut Bench, action: &str, args: Value) -> Result<String, String> {
        let ctx = b.ctx.clone();
        crate::scans::tests::act(&mut b.ws, &ctx, action, args).map(|v| v.to_string())
    }

    fn cursor(b: &Bench) -> DVec3 {
        b.ws.state.as_ref().unwrap().cursor
    }

    /// A tab with two scans, the first in the views, its 3D view showing the vessel's surface.
    fn bench() -> Bench {
        let mut ws = two_scans();
        ws.view3d.mode = Mode3d::Surface;
        ws.view3d.show_labels = false;
        Bench::new(ws)
    }

    /// How many outlines of the slice planes the 3D view has.
    fn planes_shown(b: &Bench) -> usize {
        let mine = |c: egui::Color32| PLANES.iter().any(|p| [plane_colour(*p), mpr_colour(*p)].iter().any(|k| k.gamma_multiply(0.7) == c));
        b.lines.iter().filter(|(c, l)| mine(*c) && b.ws.rects[1].contains(l[0].lerp(l[1], 0.5))).count()
    }

    #[test]
    fn a_click_in_3d_takes_the_slices_to_what_is_seen_there() {
        for mpr in [false, true] {
            let mut b = bench();
            b.ws.set_mpr(mpr);
            if mpr {
                let vol = b.ws.volume.clone().unwrap();
                b.ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 1, 0.4));
            }
            b.settle();
            let (rect, vol) = (b.ws.rects[1], b.ws.volume.clone().unwrap());
            let frames = b.ws.state.as_ref().unwrap().frames;
            // Somewhere on the vessel.
            let spots = (1..20).flat_map(|i| (1..20).map(move |j| (i, j)));
            let at = spots.map(|(i, j)| rect.min + egui::vec2(i as f32, j as f32) / 20.0 * rect.size()).find(|p| b.ws.seen_3d(&vol, rect, *p).is_some_and(|h| h.voxel.distance(cursor(&b)) > 3.0)).expect("a vessel");
            let seen = b.ws.seen_3d(&vol, rect, at).unwrap();
            assert_eq!(seen.hit, Hit::Surface);
            b.click(at);
            assert!(cursor(&b).distance(seen.voxel) < 0.51 * 3f64.sqrt(), "MPR {mpr}: {} is not {}", cursor(&b), seen.voxel);
            assert_eq!(b.ws.state.as_ref().unwrap().frames, frames, "the planes keep their angles");
            // Beside everything: it stays.
            let here = cursor(&b);
            b.click(rect.right_bottom() - egui::vec2(6.0, 6.0));
            assert_eq!(cursor(&b), here);
            // Turning the view is no click.
            b.drag(egui::PointerButton::Primary, at, at + egui::vec2(60.0, 10.0));
            assert_eq!(cursor(&b), here);
            assert_ne!(b.ws.view3d.aim().0, 0.0);
        }
    }

    #[test]
    fn a_click_that_is_a_tools_leaves_the_crosshair() {
        let mut b = bench();
        let (rect, vol) = (b.ws.rects[1], b.ws.volume.clone().unwrap());
        let at = (1..400).map(|k| rect.min + egui::vec2((k % 20) as f32, (k / 20) as f32) / 20.0 * rect.size()).find(|p| b.ws.seen_3d(&vol, rect, *p).is_some_and(|h| h.voxel.distance(cursor(&b)) > 3.0)).unwrap();
        let here = cursor(&b);
        let stays = |b: &mut Bench, what: &str| {
            b.settle();
            assert!(b.ws.clicks_in_3d(), "{what}");
            b.click(at);
            assert_eq!(cursor(b), here, "{what}");
        };
        for e in [Effect::Paint, Effect::Erase, Effect::FloodFill, Effect::ThresholdGrow] {
            b.ws.effect = Some(e);
            b.ws.follow_effect();
            stays(&mut b, "an effect");
        }
        b.ws.effect = None;
        b.ws.follow_effect();
        b.ws.measure.tool = Some(MeasureTool::Ruler);
        stays(&mut b, "a ruler");
        b.ws.measure.tool = None;
        b.ws.vessels.placing = true;
        stays(&mut b, "placing");
        b.ws.vessels.placing = false;
        b.ws.scans.move_tool = true;
        stays(&mut b, "moving a scan");
        b.ws.scans.move_tool = false;
        b.settle();
        // With ⌘: nothing. Then a plain one.
        b.modifiers = egui::Modifiers::COMMAND;
        b.click(at);
        assert_eq!(cursor(&b), here);
        b.modifiers = egui::Modifiers::NONE;
        b.click(at);
        assert_ne!(cursor(&b), here);
    }

    #[test]
    fn a_double_click_still_fills_the_view_area() {
        let mut b = bench();
        let small = b.ws.rects[1];
        b.double_click(small.center());
        assert!(b.ws.rects[1].width() > 1.5 * small.width());
        b.double_click(b.ws.rects[1].center());
        assert_eq!(b.ws.rects[1], small);
    }

    #[test]
    fn the_planes_go_with_the_lines_and_their_check_box() {
        for mpr in [false, true] {
            let mut b = bench();
            b.ws.set_mpr(mpr);
            b.settle();
            assert!(planes_shown(&b) >= 12, "MPR {mpr}: {}", planes_shown(&b));
            b.ws.info = false;
            b.settle();
            assert_eq!(planes_shown(&b), 0);
            b.ws.info = true;
            b.ws.crosshair = false;
            b.settle();
            assert_eq!(planes_shown(&b), 0);
            b.ws.crosshair = true;
            b.settle();
            b.click_on("Planes");
            assert!(!b.ws.view3d.planes);
            assert_eq!(planes_shown(&b), 0);
            // Switching scans keeps what was chosen.
            b.ws.switch_scan().unwrap();
            b.settle();
            assert_eq!(planes_shown(&b), 0);
            b.click_on("Planes");
            b.ws.switch_scan().unwrap();
            b.settle();
            assert!(planes_shown(&b) >= 12);
        }
    }

    #[test]
    fn agents_pick_in_3d_and_say_how_it_shows() {
        let mut b = bench();
        act(&mut b, "view_3d", json!({"mode": "surface", "yaw_deg": 90, "pitch_deg": 0, "zoom": 2, "planes": false, "opacity": 100})).unwrap();
        let s = b.ws.view3d_state();
        assert!(s["mode"] == "surface" && s["yaw_deg"] == 90.0 && s["zoom"] == 2.0 && s["planes"] == false && s["opacity"] == 5.0, "{s}");
        assert!(act(&mut b, "view_3d", json!({"mode": "x-ray"})).is_err());
        act(&mut b, "view_3d", json!({"yaw_deg": 0, "zoom": 1})).unwrap();
        let (vol, rect, here) = (b.ws.volume.clone().unwrap(), b.ws.rects[1], cursor(&b));
        let (x, y) = (1..400).map(|k| ((k % 20) as f32 / 20.0, (k / 20) as f32 / 20.0)).find(|(x, y)| b.ws.seen_3d(&vol, rect, rect.min + egui::vec2(*x, *y) * rect.size()).is_some_and(|h| h.voxel.distance(here) > 3.0)).unwrap();
        let said = act(&mut b, "pick_3d", json!({"x": x, "y": y, "move": false})).unwrap();
        assert!(said.contains("surface") && cursor(&b) == here, "{said}");
        act(&mut b, "pick_3d", json!({"x": x, "y": y})).unwrap();
        assert_ne!(cursor(&b), here);
        assert_eq!(act(&mut b, "pick_3d", json!({"x": 0.99, "y": 0.99})).unwrap_err(), "Nothing under that point");
        assert!(act(&mut b, "pick_3d", json!({"x": 3, "y": 0.5})).is_err());
        b.ws.maximized = Some(0);
        b.settle();
        assert!(act(&mut b, "pick_3d", json!({"x": 0.5, "y": 0.5})).unwrap_err().contains("not shown"));
    }
}

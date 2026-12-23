//! The 3D view as a way around the images: a click in it brings the slices to what is seen
//! there, and the slice planes and the crosshair are shown in it (`polymix_imaging::pick3d`,
//! `polymix_imaging::planes3d`).

use crate::effects::Effect;
use crate::SegmentationWorkspace;
use egui::{Pos2, Rect};
use glam::{DMat4, DVec3};
use mm_volume::load::LoadedVolume;
use polymix_imaging::render3d::{Mode3d, VolumeView3d};
use polymix_imaging::{crop3d, Crop3d, CropBox, Cut, Hit, LabelOverlay, Over, Picked, SlabMode, ViewState, PLANES};
use rayon::prelude::*;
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

/// What stays as it is in the 3D view when the other scan comes into the views: the planes'
/// check box, the crop (placed in that scan's world), and the thickness of a slab cut.
pub(crate) struct Shown {
    planes: bool,
    crop: Crop3d,
    slab_mm: Option<f64>,
}

/// The view (of [`PLANES`]) called `name`: axial, sagittal or coronal.
fn view_named(name: &str) -> Option<usize> {
    PLANES.iter().position(|p| p.label().eq_ignore_ascii_case(name))
}

/// Whether voxel coordinates `v` lie in the image. (What is seen of the other scan need not.
/// What is seen at the image's own edge does, whatever rounding makes of it.)
fn inside(vol: &LoadedVolume, v: DVec3) -> bool {
    (0..3).all(|a| v[a] >= -0.5 - 1e-3 && v[a] <= vol.dims[a] as f64 - 0.5 + 1e-3)
}

fn numbers<const N: usize>(v: &Value) -> Option<[f64; N]> {
    let v: Vec<f64> = v.as_array()?.iter().map(Value::as_f64).collect::<Option<_>>()?;
    v.try_into().ok().filter(|v: &[f64; N]| v.iter().all(|x| x.is_finite()))
}

/// Three axes at right angles, of unit length.
fn axes(v: &Value) -> Option<[DVec3; 3]> {
    let f: Vec<DVec3> = v.as_array()?.iter().map(|v| numbers::<3>(v).map(DVec3::from)).collect::<Option<_>>()?;
    let f: [DVec3; 3] = f.try_into().ok()?;
    (0..3).all(|a| (f[a].length() - 1.0).abs() < 1e-3 && f[a].dot(f[(a + 1) % 3]).abs() < 1e-3).then_some(f)
}

fn crop_json(c: &Crop3d) -> Value {
    let (cut, view, flip) = match c.cut {
        Cut::None => ("none", None, false),
        Cut::Slab { view } => ("slab", Some(view), false),
        Cut::Plane { view, flip } => ("plane", Some(view), flip),
    };
    json!({
        "box": c.bounds.map(|b| json!({"frame": b.frame.map(|v| v.to_array()), "centre": b.centre.to_array(), "half": b.half.to_array()})),
        "cut": cut,
        "view": view.map(|v| PLANES[v].label().to_lowercase()),
        "flip": flip,
    })
}

/// What [`crop_json`] wrote; what cannot be is left out.
fn read_crop(v: &Value) -> Crop3d {
    let b = &v["box"];
    let bounds = (|| Some(CropBox { frame: axes(&b["frame"])?, centre: numbers::<3>(&b["centre"])?.into(), half: numbers::<3>(&b["half"])?.into() }))();
    let cut = match (v["cut"].as_str(), v["view"].as_str().and_then(view_named)) {
        (Some("slab"), Some(view)) => Cut::Slab { view },
        (Some("plane"), Some(view)) => Cut::Plane { view, flip: v["flip"] == true },
        _ => Cut::None,
    };
    Crop3d { bounds: bounds.filter(CropBox::valid), cut }
}

/// How the 3D view shows a scan, for its project. (Not where it is looked at from.)
pub(crate) fn saved_json(v: &VolumeView3d) -> Value {
    json!({
        "mode": mode_key(v.mode),
        "threshold": v.threshold,
        "opacity": v.opacity,
        "segments": v.show_labels,
        "smoothing": v.label_smoothing,
        "planes": v.planes,
        "crop": crop_json(&v.crop),
    })
}

/// Show in `v` what [`saved_json`] wrote; what is missing or cannot be stays.
pub(crate) fn read_saved(about: &Value, v: &mut VolumeView3d) {
    v.mode = Mode3d::ALL.into_iter().find(|m| about["mode"] == mode_key(*m)).unwrap_or(v.mode);
    v.threshold = about["threshold"].as_f64().filter(|t| t.is_finite());
    v.opacity = about["opacity"].as_f64().map_or(v.opacity, |o| (o as f32).clamp(0.1, 5.0));
    v.show_labels = about["segments"].as_bool().unwrap_or(v.show_labels);
    v.label_smoothing = about["smoothing"].as_u64().map_or(v.label_smoothing, |n| n.min(8) as u8);
    v.planes = about["planes"].as_bool().unwrap_or(v.planes);
    v.crop = read_crop(&about["crop"]);
}

/// How the slice planes lie: MPR, their angles and the slab (a crop may follow them).
pub(crate) fn planes_json(s: &ViewState) -> Value {
    json!({
        "mpr": s.mpr,
        "frames": s.frames.filter(|_| !s.resliced).map(|f| f.map(|f| f.map(|v| v.to_array()))),
        "slab": {"mode": s.slab.mode.key(), "mm": s.slab.mm},
    })
}

pub(crate) fn read_planes(about: &Value, s: &mut ViewState) {
    let frames: Option<Vec<[DVec3; 3]>> = about["frames"].as_array().and_then(|f| f.iter().map(axes).collect());
    s.frames = frames.and_then(|f| f.try_into().ok());
    s.mpr = about["mpr"] == true || s.frames.is_some();
    s.slab.mode = SlabMode::ALL.into_iter().find(|m| about["slab"]["mode"] == m.key()).unwrap_or(s.slab.mode);
    s.slab.mm = about["slab"]["mm"].as_f64().filter(|mm| mm.is_finite()).map_or(s.slab.mm, |mm| mm.clamp(0.1, 500.0));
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

    /// How much of the other scan the 3D view shows (0 to 1): as over the slices, or as its own
    /// slider says with the scans side by side.
    pub(crate) fn other_in_3d(&self) -> f32 {
        if self.side_by_side() {
            return self.pair_fade();
        }
        let shown = self.state.as_ref().and_then(|s| s.fusion.as_ref());
        shown.filter(|f| self.scans.is_ours(f)).map_or(0.0, crate::scans::fade_3d)
    }

    /// Do `f` with what the 3D view shows: the segments, and the other scan faded over it.
    fn shown_3d<R>(&mut self, f: impl FnOnce(&Self, Option<&LabelOverlay>, Option<&Over>) -> R) -> R {
        let colours = self.view_colours();
        let to_world = self.scans.to_other_world();
        let opacity = self.other_in_3d();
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

    /// A click in the 3D view no tool wants: the slices go to what is seen there. (Not where
    /// only the other scan reaches: [`inside`].)
    pub(crate) fn go_to_seen(&mut self, vol: &LoadedVolume, rect: Rect, p: Pos2) -> Option<Picked> {
        let picked = self.seen_3d(vol, rect, p)?;
        if !inside(vol, picked.voxel) {
            self.say("That point of the other scan lies outside this one: the crosshair stays", false);
            return Some(picked);
        }
        self.state.as_mut()?.cursor = polymix_imaging::slice_view::within(vol, picked.voxel);
        self.planes_moved();
        Some(picked)
    }

    /// Remember, before anything of the frame is drawn, whether the left button goes down while
    /// a menu is open: that click closes it (the Crop menu lies over the 3D view), and must not
    /// take the slices elsewhere too.
    pub(crate) fn note_open_menus(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.pointer.primary_pressed()) {
            self.press_closes_menu = egui::Popup::is_any_open(ctx);
        }
    }

    /// The slice planes and the crosshair over the 3D view (with the lines in the slices, and
    /// everything drawn over the images).
    pub(crate) fn paint_planes_3d(&mut self, ui: &egui::Ui, vol: &LoadedVolume, rect: Rect) {
        if self.info_shown() && self.crosshair && self.view3d.planes {
            self.shown_3d(|ws, labels, over| {
                if let Some(state) = &ws.state {
                    ws.view3d.paint_planes(ui, vol, state, labels, over, rect);
                }
            });
        }
    }

    /// What the 3D view keeps showing in the other scan's world (`to_other`: this one's → its).
    pub(crate) fn shown_in_3d(&self, to_other: &DMat4) -> Shown {
        let mut crop = self.view3d.crop;
        crop.bounds = crop.bounds.map(|b| b.placed(to_other, |f| crate::scans::carried(f, to_other)));
        let slab_mm = self.state.as_ref().map(|s| s.slab.mm).filter(|_| matches!(crop.cut, Cut::Slab { .. }));
        Shown { planes: self.view3d.planes, crop, slab_mm }
    }

    pub(crate) fn show_in_3d(&mut self, shown: Shown) {
        (self.view3d.planes, self.view3d.crop) = (shown.planes, shown.crop);
        if let (Some(s), Some(mm)) = (&mut self.state, shown.slab_mm) {
            s.slab.mm = mm;
        }
    }

    /// With a crop on: whether it leaves the voxel at an index of `vol`, for the brush in the 3D
    /// view (see [`Self::leave_cropped`]).
    pub(crate) fn shown_by_crop(&self, vol: &LoadedVolume) -> Option<impl Fn(usize) -> bool + use<>> {
        let state = self.state.as_ref().filter(|_| self.view3d.crop.is_on())?;
        let shown = crop3d::kept(vol, &self.view3d.crop.planes(vol, state));
        let [nx, ny, _] = vol.dims;
        Some(move |i: usize| shown(DVec3::new((i % nx) as f64, (i / nx % ny) as f64, (i / (nx * ny)) as f64)))
    }

    /// Take out of `mask` the voxels the 3D view's crop hides: Scissors there change only what
    /// is seen.
    pub(crate) fn leave_cropped(&self, vol: &LoadedVolume, mask: &mut mm_segment::Mask) {
        let Some(state) = self.state.as_ref().filter(|_| self.view3d.crop.is_on()) else { return };
        let shown = crop3d::kept(vol, &self.view3d.crop.planes(vol, state));
        let [nx, ny, _] = vol.dims;
        mask.data.par_chunks_mut(nx.max(1)).enumerate().for_each(|(r, row)| {
            let (j, k) = ((r % ny) as f64, (r / ny) as f64);
            for (i, m) in row.iter_mut().enumerate().filter(|(_, m)| **m != 0) {
                *m = shown(DVec3::new(i as f64, j, k)) as u8;
            }
        });
    }

    /// The script's `seg.crop:<what>`: `off`; `whole` (a box around everything);
    /// `box,<R>,<A>,<S>,<x>,<y>,<z>` (centre and size, mm); `slab,<view>`;
    /// `plane,<view>,<letter of the side hidden>`.
    fn crop_step(&mut self, arg: &str) {
        let Some(vol) = self.volume.clone() else { return };
        let parts: Vec<&str> = arg.split(',').map(str::trim).collect();
        let n: Vec<f64> = parts.iter().filter_map(|x| x.parse().ok()).collect();
        let args = match (parts[0], &n[..]) {
            ("off", _) => json!({"off": true}),
            ("whole", _) => json!({"box": "whole"}),
            ("box", [r, a, s, x, y, z]) => json!({"centre_ras_mm": [r, a, s], "size_mm": [x, y, z]}),
            ("slab", _) => json!({"cut": "slab", "view": parts.get(1)}),
            ("plane", _) => json!({"cut": "plane", "view": parts.get(1), "hide_towards": parts.get(2)}),
            _ => return,
        };
        println!("[segmentation] crop {}", self.crop3d_act(&vol, &Args(&args)).unwrap_or_else(|e| e));
    }

    /// The action `crop_3d`.
    pub(crate) fn crop3d_act(&mut self, vol: &LoadedVolume, a: &Args) -> Result<String, String> {
        let mut crop = if a.opt_bool("off") == Some(true) { Crop3d::default() } else { self.view3d.crop };
        let state = self.state.as_mut().ok_or("Open an image first")?;
        match a.opt_str("box") {
            Some("none") => crop.bounds = None,
            Some("whole") => crop.bounds = Some(CropBox::whole(vol)),
            _ => {}
        }
        if a.has("centre_ras_mm") || a.has("size_mm") || a.has("along") {
            let mut b = crop.bounds.unwrap_or_else(|| CropBox::whole(vol));
            match a.opt_str("along") {
                Some("grid") => b.frame = CropBox::whole(vol).frame,
                Some("planes") => b.along_slices(vol, state),
                _ => {}
            }
            if a.has("centre_ras_mm") {
                b.centre = a.point("centre_ras_mm")?.into();
            }
            if a.has("size_mm") {
                let size = a.point("size_mm")?;
                if size.iter().any(|s| !(*s >= 1.0)) {
                    return Err("The box's sides are at least 1 mm".into());
                }
                size.into_iter().enumerate().for_each(|(k, s)| b.set_size(k, s));
            }
            crop.bounds = Some(b);
        }
        let now = match crop.cut {
            Cut::Slab { view } | Cut::Plane { view, .. } => Some(view),
            Cut::None => None,
        };
        let view = match a.opt_str("view") {
            Some(name) => Some(view_named(name).ok_or("view is axial, sagittal or coronal")?),
            None => now,
        };
        let kind = a.opt_str("cut").unwrap_or(match crop.cut {
            Cut::None => "none",
            Cut::Slab { .. } => "slab",
            Cut::Plane { .. } => "plane",
        });
        crop.cut = match (kind, view) {
            ("none", _) => Cut::None,
            (_, None) => return Err("Which slice does the cut follow? view: axial, sagittal or coronal".into()),
            ("slab", Some(view)) => Cut::Slab { view },
            (_, Some(view)) => {
                let flip = matches!(crop.cut, Cut::Plane { flip: true, .. });
                let flip = match a.opt_str("hide_towards") {
                    Some(l) => crop3d::flip_to_hide(vol, state, view, l).ok_or_else(|| format!("The {} slice does not face {l}: name a side it has", PLANES[view].label().to_lowercase()))?,
                    None => flip,
                };
                Cut::Plane { view, flip }
            }
        };
        if let Some(mm) = a.opt_f64("slab_mm") {
            state.slab.mm = mm.clamp(0.1, 500.0);
        }
        self.view3d.crop = crop;
        Ok(format!("The 3D view shows {}", self.crop_text(vol)))
    }

    /// What the crop leaves, in words.
    fn crop_text(&self, vol: &LoadedVolume) -> String {
        let (Some(state), crop) = (&self.state, self.view3d.crop) else { return String::new() };
        let mut parts = Vec::new();
        if let Some(b) = crop.bounds {
            parts.push(format!("a box of {} mm (R–L, A–P, S–I) around RAS {} mm", vec3((b.half * 2.0).to_array(), 1), vec3(b.centre.to_array(), 1)));
        }
        match crop.cut {
            Cut::None => {}
            Cut::Slab { view } => parts.push(format!("the {:.1} mm slab at the {} slice (its thickness is the slices' slab too)", crop3d::slab_mm(vol, state, view), PLANES[view].label().to_lowercase())),
            Cut::Plane { view, flip } => parts.push(format!("one side of the {} slice (the side towards {} is hidden)", PLANES[view].label().to_lowercase(), crop3d::hidden_side(vol, state, view, flip))),
        }
        if parts.is_empty() { "the whole volume".into() } else { parts.join(", and ") }
    }

    /// The scripts' steps: `seg.pick3d:<x>,<y>` clicks in the 3D view (0 to 1 from its left and
    /// top), `seg.planes3d:<on|off>`, `seg.view3d:<mip|volume|surface>[,<yaw>,<pitch>,<zoom>]`.
    pub(crate) fn view3d_step(&mut self, step: &str, arg: &str) {
        let nums: Vec<f32> = arg.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        match step {
            "seg.crop" => self.crop_step(arg),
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
            "crop": v.crop.is_on().then(|| crop_json(&v.crop)),
            "shows": self.volume.as_ref().filter(|_| v.crop.is_on()).map(|vol| self.crop_text(vol)),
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
        let here = match (moves, inside(vol, picked.voxel)) {
            (false, _) => "There",
            (true, true) => "The crosshair goes to",
            (true, false) => "The crosshair stays where it is; there",
        };
        Ok(format!("{here}: {}", self.seen_text(vol, &picked)))
    }

    /// What was hit and where, in words.
    fn seen_text(&self, vol: &LoadedVolume, p: &Picked) -> String {
        let what = match p.hit {
            Hit::Segment(l) => {
                let seg = if p.other { self.scans.other.as_ref().and_then(|o| o.seg.as_ref()) } else { self.seg.as_ref() };
                let name = seg.and_then(|s| s.index_of(l).map(|k| s.segments[k].name.clone())).unwrap_or_default();
                format!("segment {name} (label {l})")
            }
            Hit::Surface => "the surface at the threshold".into(),
            Hit::Opacity => "what gives the pixel most of what is seen".into(),
            Hit::Brightest => "the brightest value behind the pixel".into(),
        };
        let v = p.voxel;
        let at = if inside(vol, v) { format!("voxel ({:.1}, {:.1}, {:.1})", v.x, v.y, v.z) } else { "outside the scan in the views".into() };
        let ras: DVec3 = vol.geometry.world(v);
        // (The value of the image that was hit, which is not the one in the views for the other
        // scan.)
        let value = |vol: &LoadedVolume, v: DVec3| {
            let i = [0, 1, 2].map(|a| v[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
            round(vol.get(i[0], i[1], i[2]) as f64, 4)
        };
        let (whose, value) = match self.scans.other_volume().filter(|_| p.other) {
            // (In this view it is where the placement has it.)
            Some(other) => (" of the other scan", value(other, other.geometry.matrix().inverse().transform_point3(self.scans.to_other_world().transform_point3(ras)))),
            None => ("", value(vol, v)),
        };
        format!("{what}{whose}, {at}, RAS {} mm, value {value}{}", vec3(ras.to_array(), 2), if p.other { " in the other scan" } else { "" })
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

    fn view_index(name: &str) -> usize {
        view_named(name).unwrap()
    }

    #[test]
    fn a_crop_is_carried_to_the_other_scan_and_back() {
        let mut b = bench();
        b.ws.scans.set_pose(DMat4::from_translation(DVec3::new(3.0, -4.0, 2.0)) * DMat4::from_axis_angle(DVec3::new(1.0, 2.0, 0.5).normalize(), 0.3));
        let vol = b.ws.volume.clone().unwrap();
        let mut bounds = CropBox::whole(&vol);
        bounds.half = DVec3::new(9.0, 8.0, 7.0);
        b.ws.view3d.crop = Crop3d { bounds: Some(bounds), cut: Cut::Slab { view: view_index("coronal") } };
        b.ws.view3d.planes = false;
        b.ws.state.as_mut().unwrap().slab.mm = 13.0;
        let to_other = b.ws.scans.to_other_world();
        let before = b.ws.view3d.crop;
        b.ws.switch_scan().unwrap();
        let there = b.ws.view3d.crop.bounds.unwrap();
        // The same places in space.
        assert!((there.centre - to_other.transform_point3(bounds.centre)).length() < 1e-9 && there.half == bounds.half);
        for a in 0..3 {
            assert!((there.frame[a] - to_other.transform_vector3(bounds.frame[a])).length() < 1e-9);
        }
        assert_eq!((b.ws.view3d.crop.cut, b.ws.state.as_ref().unwrap().slab.mm), (before.cut, 13.0));
        assert_eq!(b.ws.state.as_ref().unwrap().slab.mode, SlabMode::Off, "the slices stay thin");
        b.ws.switch_scan().unwrap();
        let back = b.ws.view3d.crop.bounds.unwrap();
        assert!((back.centre - bounds.centre).length() < 1e-6 && (0..3).all(|a| (back.frame[a] - bounds.frame[a]).length() < 1e-9));
        assert!(!b.ws.view3d.planes);
    }

    #[test]
    fn another_image_is_not_cropped_where_the_last_was() {
        let mut ws = two_scans();
        ws.close_second().unwrap();
        let first = ws.volume.clone().unwrap();
        ws.view3d.crop.bounds = Some(CropBox::whole(&first));
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        let open = |ws: &mut SegmentationWorkspace, n: usize| ws.finish_loading(Ok(crate::scans::tests::scan("new", [n, 26, 20], 1.6, axes, DVec3::ZERO, DMat4::IDENTITY)), n == 28);
        open(&mut ws, 28);
        assert!(ws.view3d.crop.is_on(), "on the same grid it means the same");
        open(&mut ws, 30);
        assert_eq!(ws.view3d.crop, Crop3d::default());
    }

    /// Scissors and paint in the 3D view reach only what the crop leaves.
    #[test]
    fn scissors_in_3d_leave_what_is_cropped_away() {
        let mut b = bench();
        let vol = b.ws.volume.clone().unwrap();
        b.ws.view3d.show_labels = true;
        b.ws.effect = Some(Effect::Scissors);
        b.ws.follow_effect();
        b.ws.settings.as_mut().unwrap().scissors_op = crate::effects::ScissorsOp::EraseInside;
        b.ws.state.as_mut().unwrap().cursor = DVec3::new(14.0, 13.0, 10.0);
        b.ws.view3d.crop.cut = Cut::Plane { view: view_index("axial"), flip: false };
        b.settle();
        let before = b.ws.seg.as_ref().unwrap().labels.clone();
        // A shape around the whole view.
        b.ws.settings.as_mut().unwrap().scissors_shape = crate::effects::ScissorsShape::Rectangle;
        b.modifiers = egui::Modifiers::COMMAND;
        let r = b.ws.rects[1].shrink(3.0);
        let (from, to) = (r.left_top() + egui::vec2(0.0, 30.0), r.right_bottom());
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::COMMAND };
        b.frame(vec![egui::Event::PointerMoved(from)]);
        b.frame(vec![button(from, true)]);
        // (Little by little, as a hand does: the shape starts where the drag is first seen.)
        for t in [0.01, 0.02, 0.5, 1.0] {
            b.frame(vec![egui::Event::PointerMoved(from.lerp(to, t))]);
        }
        b.frame(vec![button(to, false)]);
        b.settle();
        b.modifiers = egui::Modifiers::NONE;
        let after = b.ws.seg.as_ref().unwrap().labels.clone();
        let slice = vol.dims[0] * vol.dims[1];
        assert!(before[..slice * 11].iter().any(|l| *l != 0) && before[slice * 11..].iter().any(|l| *l != 0));
        assert!(after[..slice * 11].iter().all(|l| *l == 0), "what is shown is cut");
        assert_eq!(after[slice * 11..], before[slice * 11..], "what is hidden stays");
        b.ws.seg.as_mut().unwrap().undo();
        assert_eq!(b.ws.seg.as_ref().unwrap().labels, before);
    }

    /// A brush in the 3D view is a ball about a place on the cut face: the half of it that the
    /// crop hides changes nothing.
    #[test]
    fn the_brush_in_3d_leaves_what_is_cropped_away() {
        let mut b = bench();
        let vol = b.ws.volume.clone().unwrap();
        let seg = b.ws.seg.as_mut().unwrap();
        seg.labels.fill(1);
        seg.changed(true);
        b.ws.view3d.show_labels = true;
        b.ws.state.as_mut().unwrap().cursor = DVec3::new(14.0, 13.0, 10.0);
        b.ws.view3d.crop.cut = Cut::Plane { view: view_index("axial"), flip: false };
        // From above, onto the cut.
        b.ws.view3d.set_aim(0.0, 1.5, 1.0);
        b.ws.effect = Some(Effect::Erase);
        b.ws.follow_effect();
        b.ws.settings.as_mut().unwrap().brush_mm = 5.0;
        b.settle();
        let before = b.ws.seg.as_ref().unwrap().labels.clone();
        let slice = vol.dims[0] * vol.dims[1];
        let at = b.ws.rects[1].center();
        b.modifiers = egui::Modifiers::COMMAND;
        b.drag(egui::PointerButton::Primary, at, at + egui::vec2(30.0, 0.0));
        b.modifiers = egui::Modifiers::NONE;
        let after = &b.ws.seg.as_ref().unwrap().labels;
        assert!(after[slice * 8..slice * 11].iter().filter(|l| **l == 0).count() > 20, "what is shown is erased");
        assert_eq!(after[slice * 11..], before[slice * 11..], "what is hidden stays");
        // A brush in a slice view knows nothing of the crop.
        b.ws.brush(&vol, Some(mm_volume::slice::Plane::Axial), DVec3::new(14.0, 13.0, 15.0), true);
        b.ws.end_stroke();
        assert_ne!(b.ws.seg.as_ref().unwrap().labels[slice * 15..slice * 16], before[slice * 15..slice * 16]);
    }

    /// The Crop menu lies over the 3D view: the click beside it that closes it does only that.
    #[test]
    fn closing_the_crop_menu_leaves_the_crosshair() {
        let mut b = bench();
        let (rect, vol) = (b.ws.rects[1], b.ws.volume.clone().unwrap());
        // On the vessel, right of or below the menu.
        let at = (1..400).rev().map(|k| rect.min + egui::vec2((k % 20) as f32, (k / 20) as f32) / 20.0 * rect.size()).find(|p| b.ws.seen_3d(&vol, rect, *p).is_some_and(|h| h.voxel.distance(cursor(&b)) > 3.0)).unwrap();
        let here = cursor(&b);
        b.click_on("Crop");
        let menu = b.texts.iter().filter(|t| t.0.starts_with("Cut along") || t.0.starts_with("Show everything")).fold(Rect::NOTHING, |r, t| r.union(t.1));
        assert!(menu.is_positive() && !menu.expand(12.0).contains(at), "{menu:?} {at}");
        b.click(at);
        assert!(!b.shows("Cut along"), "it closed");
        assert_eq!(cursor(&b), here);
        // The next one is a click like any other.
        b.click(at);
        assert_ne!(cursor(&b), here);
    }

    /// What an agent is told of a place in the other scan is that scan's; and where only that
    /// one reaches, that the crosshair stays.
    #[test]
    fn agents_are_told_of_which_scan_they_picked() {
        let mut b = bench();
        // Its values are another image's: 1000 more than here.
        let o = b.ws.scans.other.as_mut().unwrap();
        let theirs = o.volume.as_ref().unwrap();
        o.volume = Some(std::sync::Arc::new(LoadedVolume::from_values("cbct", theirs.dims, theirs.values.iter().map(|v| v + 1000.0).collect(), theirs.geometry.clone())));
        o.view3d.threshold = Some(990.0);
        // (Shown anew: until now it was the image just replaced.)
        b.ws.state.as_mut().unwrap().fusion = None;
        b.ws.scans.look.fade = 1.0;
        b.settle();
        let here = cursor(&b);
        let said = act(&mut b, "pick_3d", json!({"x": 0.5, "y": 0.5})).unwrap();
        assert!(said.contains("The crosshair goes to") && said.contains("surface at the threshold of the other scan") && said.contains("voxel ("), "{said}");
        let value: f64 = said.split("value ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        assert!(value >= 990.0 && said.contains("in the other scan"), "{said}");
        assert_ne!(cursor(&b), here);
        // Moved far to the side: seen, but beside the scan in the views.
        let here = cursor(&b);
        b.ws.scans.set_pose(DMat4::from_translation(DVec3::new(0.0, 0.0, 60.0)));
        b.ws.view3d.set_aim(0.0, 0.0, 0.3);
        b.settle();
        let vol = b.ws.volume.clone().unwrap();
        let rect = b.ws.rects[1];
        let y = (1..40).map(|k| k as f32 / 40.0).find(|y| b.ws.seen_3d(&vol, rect, rect.min + egui::vec2(0.5, *y) * rect.size()).is_some()).unwrap();
        let said = act(&mut b, "pick_3d", json!({"x": 0.5, "y": y})).unwrap();
        assert!(said.contains("The crosshair stays") && said.contains("outside the scan in the views"), "{said}");
        assert_eq!(cursor(&b), here);
        // The image's own edge is no outside.
        assert!(inside(&vol, DVec3::new(-0.5 - 1e-9, 3.0, vol.dims[2] as f64 - 0.5 + 1e-9)));
    }

    #[test]
    fn the_box_goes_with_the_lines_and_the_crop_stays() {
        let mut b = bench();
        let vol = b.ws.volume.clone().unwrap();
        b.ws.view3d.crop.bounds = Some(CropBox::whole(&vol));
        b.ws.view3d.planes = false;
        b.settle();
        let outline = |b: &Bench| b.lines.iter().filter(|(_, l)| b.ws.rects[1].contains(l[0].lerp(l[1], 0.5))).count();
        assert!(outline(&b) >= 12);
        b.key(egui::Key::Space);
        assert!(!b.ws.info && outline(&b) == 0);
        assert!(b.ws.view3d.crop.is_on() && b.shows("Cropped"), "it says so still");
        b.key(egui::Key::Space);
        assert!(outline(&b) >= 12);
    }

    #[test]
    fn agents_crop_with_a_box_a_slab_and_a_side() {
        let mut b = bench();
        let crop = |b: &Bench| b.ws.view3d.crop;
        let said = act(&mut b, "crop_3d", json!({"centre_ras_mm": [10, 12, 14], "size_mm": [20, 16, 8.5]})).unwrap();
        assert!(said.contains("box of") && said.contains("8.5"), "{said}");
        let bounds = crop(&b).bounds.unwrap();
        assert_eq!((bounds.centre, bounds.half), (DVec3::new(10.0, 12.0, 14.0), DVec3::new(10.0, 8.0, 4.25)));
        act(&mut b, "crop_3d", json!({"cut": "slab", "view": "sagittal", "slab_mm": 6})).unwrap();
        assert_eq!(crop(&b), Crop3d { bounds: Some(bounds), cut: Cut::Slab { view: view_index("sagittal") } });
        assert_eq!(b.ws.state.as_ref().unwrap().slab.mm, 6.0);
        act(&mut b, "crop_3d", json!({"cut": "plane", "view": "axial", "hide_towards": "I", "box": "none"})).unwrap();
        assert_eq!(crop(&b), Crop3d { bounds: None, cut: Cut::Plane { view: 0, flip: true } });
        assert!(act(&mut b, "crop_3d", json!({"hide_towards": "R"})).unwrap_err().contains("does not face R"));
        assert!(act(&mut b, "crop_3d", json!({"size_mm": [0, 3, 3]})).is_err());
        assert_eq!(b.ws.view3d_state()["crop"]["cut"], "plane");
        act(&mut b, "crop_3d", json!({"off": true})).unwrap();
        assert_eq!(crop(&b), Crop3d::default());
        assert!(act(&mut b, "crop_3d", json!({"cut": "slab"})).is_err(), "of which slice?");
        // The scripts' step.
        b.ws.view3d_step("seg.crop", "box,1,2,3,10,11,12");
        assert_eq!(crop(&b).bounds.unwrap().half, DVec3::new(5.0, 5.5, 6.0));
        b.ws.view3d_step("seg.crop", "plane,coronal,A");
        assert_eq!(crop(&b).cut, Cut::Plane { view: view_index("coronal"), flip: false });
    }

    #[test]
    fn what_a_project_says_of_the_view_is_checked() {
        let vol = two_scans().volume.unwrap();
        let mut v = VolumeView3d::new();
        (v.mode, v.threshold, v.opacity, v.show_labels, v.label_smoothing, v.planes) = (Mode3d::Mip, Some(12.5), 2.0, false, 5, false);
        v.crop = Crop3d { bounds: Some(CropBox::whole(&vol)), cut: Cut::Plane { view: 2, flip: true } };
        let text = saved_json(&v).to_string();
        let mut back = VolumeView3d::new();
        read_saved(&serde_json::from_str(&text).unwrap(), &mut back);
        assert_eq!(saved_json(&back), saved_json(&v));
        assert_eq!(back.crop, v.crop);
        // From a project of before, or one that was changed by hand.
        let mut plain = VolumeView3d::new();
        read_saved(&Value::Null, &mut plain);
        assert_eq!(saved_json(&plain), saved_json(&VolumeView3d::new()));
        for bad in [json!([[1, 0, 0], [1, 0, 0], [0, 0, 1]]), json!([[2, 0, 0], [0, 1, 0], [0, 0, 1]]), json!("no")] {
            assert_eq!(read_crop(&json!({"box": {"frame": bad, "centre": [0, 0, 0], "half": [1, 1, 1]}, "cut": "slab", "view": "oblique"})), Crop3d::default());
        }
        let straight = json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
        assert_eq!(read_crop(&json!({"box": {"frame": straight, "centre": [0, 0, 0], "half": [1, 0, 1]}})), Crop3d::default());
        let mut s = ViewState::new(&vol);
        read_planes(&json!({"mpr": false, "frames": [straight, straight], "slab": {"mode": "max", "mm": -4}}), &mut s);
        assert!(!s.mpr && s.frames.is_none() && s.slab.mode == SlabMode::Max && s.slab.mm == 0.1);
    }
}

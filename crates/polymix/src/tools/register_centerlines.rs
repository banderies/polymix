//! Register Centerlines (Edit, Vessel): move and turn the active vessel model so its
//! centerlines lie on those of another model of the same vessels. For scans too unlike to
//! register any other way (a T1 post-contrast MRI, and a cone-beam CT that may show nothing
//! but the dural venous sinuses): both lumens are traced with nothing to pick
//! ([`centerline::trace_whole`]) and matched wherever and whichever way round they lie
//! ([`mm_edit::register_curves`]). The ways they fit are listed, best first, each previewed
//! when chosen, with what speaks against it.
//!
//! Models made in Segmentation from two scans: the scan's other meshes can move along, and
//! the placement go back to Segmentation, on Accept.

use super::*;
use crate::centerline::{self, WholeCenterlines};
use crate::jobs::Job;
use crate::ui_util;
use glam::{DMat4, DQuat};
use mm_edit::{CurveFit, CurveParams};
use std::sync::Arc;

const MOVING: egui::Color32 = egui::Color32::from_rgb(240, 150, 60);
const FIXED: egui::Color32 = egui::Color32::from_rgb(90, 180, 240);
const CAUTION: egui::Color32 = egui::Color32::from_rgb(240, 170, 90);

/// A model with more of its surface than this in pieces that could not be traced is said.
const UNTRACED: f64 = 0.1;
/// How long a fit must have been on screen to be applied by going on to something else.
const LOOKED_AT: std::time::Duration = std::time::Duration::from_secs(1);

/// A mesh's centerlines, by the mesh's shape version.
type Traced = (u64, Arc<WholeCenterlines>);

struct Found {
    /// The moving object's centerlines and the fixed one's.
    traced: [Traced; 2],
    fits: Vec<CurveFit>,
}

pub struct RegisterCenterlinesTool {
    object: Option<ObjectId>,
    name: String,
    source: Arc<Mesh>,
    frame: DQuat,
    /// The object that stays put, and its mesh when it was registered to.
    onto: Option<ObjectId>,
    onto_mesh: Option<Arc<Mesh>>,
    params: CurveParams,
    /// Move the other meshes of the object's scan along.
    along: bool,
    /// Send the placement to Segmentation on Accept.
    send: bool,
    job: Option<Job<Option<Found>>>,
    /// Centerlines traced so far, kept for the next registration.
    traced: Vec<Traced>,
    fits: Vec<CurveFit>,
    chosen: usize,
    preview: Option<Mesh>,
    /// When the fits were found; `None` once one of them was chosen by hand.
    found_at: Option<std::time::Instant>,
    message: Option<String>,
}

/// The object to register `id` to: the other scan's mesh, when `id` was made from one of two
/// scans; else the target; else another visible object (the largest).
fn default_onto(scene: &Scene, id: ObjectId) -> Option<ObjectId> {
    let others = || scene.objects.iter().filter(|o| o.id != id && o.visible && !o.reference);
    let largest = |a: &&crate::scene::SceneObject, b: &&crate::scene::SceneObject| a.mesh.triangle_count().cmp(&b.mesh.triangle_count());
    let from = scene.get(id).and_then(|o| o.from_scan.as_ref());
    let pair = from.and_then(|f| others().filter(|o| o.from_scan.as_ref().is_some_and(|g| g.origin.scans == f.origin.scans && g.origin.scan != f.origin.scan)).max_by(largest));
    pair.map(|o| o.id).or_else(|| scene.target.filter(|&t| t != id && scene.get(t).is_some())).or_else(|| others().max_by(largest).map(|o| o.id))
}

fn matrix(f: &CurveFit) -> DMat4 {
    DMat4::from_scale_rotation_translation(DVec3::splat(f.scale), f.rotation, f.translation)
}

impl RegisterCenterlinesTool {
    pub fn new(cx: &mut ToolCx) -> Self {
        // Meshes from two scans: where each lies now.
        crate::scan_place::track(cx.scene);
        let o = cx.scene.active();
        let (object, name, source, frame) = o.map_or_else(|| (None, String::new(), Arc::new(Mesh::new()), DQuat::IDENTITY), |o| (Some(o.id), o.name.clone(), o.mesh.clone(), o.frame));
        Self {
            object,
            name,
            source,
            frame,
            onto: object.and_then(|id| default_onto(cx.scene, id)),
            onto_mesh: None,
            params: CurveParams::default(),
            along: true,
            send: false,
            job: None,
            traced: Vec::new(),
            fits: Vec::new(),
            chosen: 0,
            preview: None,
            found_at: None,
            message: None,
        }
    }

    fn fit(&self) -> Option<&CurveFit> {
        self.fits.get(self.chosen)
    }

    fn forget(&mut self) {
        self.fits.clear();
        self.chosen = 0;
        self.preview = None;
        self.message = None;
    }

    /// A setting changed: what was found no longer goes with it, and is found again.
    fn changed(&mut self, cx: &mut ToolCx) {
        let had = !self.fits.is_empty();
        self.forget();
        if had {
            self.start(cx);
        }
    }

    fn set_onto(&mut self, id: ObjectId, scene: &Scene) -> Result<(), String> {
        if Some(id) == self.object {
            return Err("that is the object being moved: choose another".into());
        }
        scene.get(id).ok_or_else(|| format!("there is no object {id}"))?;
        if self.onto != Some(id) {
            self.onto = Some(id);
            self.forget();
        }
        Ok(())
    }

    fn start(&mut self, cx: &mut ToolCx) {
        self.forget();
        let Some(fixed) = self.onto.and_then(|id| cx.scene.get(id)).map(|o| o.mesh.clone()) else {
            self.message = Some("Choose the object to register it to first.".into());
            return;
        };
        self.onto_mesh = Some(fixed.clone());
        let meshes = [self.source.clone(), fixed];
        let known = meshes.clone().map(|m| self.traced.iter().find(|t| t.0 == m.shape_version()).cloned());
        let (params, names) = (self.params, [self.name.clone(), self.onto_name(cx.scene)]);
        self.job = Some(Job::spawn("Register Centerlines", cx.egui.clone(), move |progress| {
            let mut traced = Vec::with_capacity(2);
            for (k, (mesh, known)) in meshes.iter().zip(known).enumerate() {
                traced.push(match known {
                    Some(t) => t,
                    None => {
                        let going = |x: f32| progress(0.35 * (k as f32 + x));
                        let t = centerline::trace_whole(mesh, &going).map_err(|e| anyhow::anyhow!("{}: {e:#}", names[k]))?;
                        let Some(t) = t else { return Ok(None) };
                        (mesh.shape_version(), Arc::new(t))
                    }
                });
            }
            let fits = mm_edit::register_curves(&traced[0].1.lines, &traced[1].1.lines, &params, Some(&|x| progress(0.7 + 0.3 * x)))?;
            let Some(fits) = fits else { return Ok(None) };
            let [a, b] = <[Traced; 2]>::try_from(traced).map_err(|_| anyhow::anyhow!("a centerline is missing"))?;
            Ok(Some(Found { traced: [a, b], fits }))
        }));
    }

    fn poll(&mut self, cx: &mut ToolCx) {
        let Some(r) = self.job.as_ref().and_then(|j| j.poll()) else { return };
        self.job = None;
        match r {
            Ok(Some(f)) => {
                for t in f.traced {
                    self.traced.retain(|k| k.0 != t.0);
                    self.traced.push(t);
                }
                // The last few meshes tried.
                let n = self.traced.len().saturating_sub(4);
                self.traced.drain(..n);
                self.fits = f.fits;
                if self.fits.is_empty() {
                    self.message = Some("Found no match between the centerlines.".into());
                } else {
                    self.choose(0);
                    self.found_at = Some(std::time::Instant::now());
                    let doubts = self.doubts();
                    let more = if doubts.is_empty() { String::new() } else { format!(". Check it: {}", doubts[0]) };
                    *cx.status = format!("Register Centerlines: {}{more}", self.summary());
                }
            }
            Ok(None) => {}
            Err(e) => self.message = Some(format!("{e:#}")),
        }
    }

    /// Preview fit `k`.
    fn choose(&mut self, k: usize) {
        let Some(f) = self.fits.get(k).copied() else { return };
        self.chosen = k;
        self.found_at = None;
        let mut m = self.preview.take().unwrap_or_else(|| (*self.source).clone());
        transform_from(&mut m, &self.source, |p| f.apply(p));
        self.preview = Some(m);
    }

    fn onto_name(&self, scene: &Scene) -> String {
        self.onto.and_then(|id| scene.get(id)).map_or_else(String::new, |o| o.name.clone())
    }

    fn summary(&self) -> String {
        self.fit().map_or_else(String::new, |f| format!("{:.0} % of the shorter centerline matched, {:.2} mm apart (median), turned {:.0}°", 100.0 * f.share(), f.median_mm, f.turn_deg))
    }

    fn traced(&self, m: &Arc<Mesh>) -> Option<&Arc<WholeCenterlines>> {
        self.traced.iter().find(|t| t.0 == m.shape_version()).map(|t| &t.1)
    }

    /// What speaks against the fit chosen.
    fn doubts(&self) -> Vec<String> {
        let mut out = mm_edit::curve_doubts(&self.fits, self.chosen, &self.params);
        if self.fit().is_some() {
            for (what, mesh) in [("the moving model", Some(&self.source)), ("the other model", self.onto_mesh.as_ref())] {
                let Some(t) = mesh.and_then(|m| self.traced(m)).filter(|t| t.untraced > UNTRACED) else { continue };
                out.push(format!("{:.0} % of {what} took no part: no centerline was found there ({}).", 100.0 * t.untraced, t.why.as_deref().unwrap_or("not traced")));
            }
        }
        out
    }

    /// The object and the one it is registered to were made from the two scans of one pair.
    fn is_pair(&self, scene: &Scene) -> bool {
        let of = |id: Option<ObjectId>| id.and_then(|id| scene.get(id)).and_then(|o| o.from_scan.as_ref());
        of(self.object).zip(of(self.onto)).is_some_and(|(a, b)| a.origin.scans == b.origin.scans && a.origin.scan != b.origin.scan)
    }

    fn moved_along(&self, scene: &Scene) -> Vec<ObjectId> {
        match self.object {
            Some(id) if self.along => crate::scan_place::lying_with(scene, id, self.onto),
            _ => Vec::new(),
        }
    }

    fn commit(&mut self, cx: &mut ToolCx) -> bool {
        let (Some(id), Some(f)) = (self.object, self.fit().copied()) else { return true };
        let same = |o: Option<ObjectId>, m: &Arc<Mesh>| o.and_then(|id| cx.scene.get(id)).is_some_and(|o| Arc::ptr_eq(&o.mesh, m));
        if !same(self.object, &self.source) || !self.onto_mesh.as_ref().is_some_and(|m| same(self.onto, m)) {
            *cx.status = "Register Centerlines cancelled: an object changed while the tool was open.".into();
            return true;
        }
        let Some(m) = self.preview.take() else { return true };
        let (along, pair) = (self.moved_along(cx.scene), self.is_pair(cx.scene));
        let doubts = self.doubts();
        cx.history.push("Register Centerlines", cx.scene);
        let mut own = Some(m);
        for &i in std::iter::once(&id).chain(&along) {
            let Some(o) = cx.scene.get_mut(i) else { continue };
            match own.take() {
                Some(m) => {
                    o.mesh = Arc::new(m);
                    o.frame = (f.rotation * self.frame).normalize();
                }
                None => {
                    o.mesh_mut().transform(|p| f.apply(p));
                    o.frame = (f.rotation * o.frame).normalize();
                }
            }
            o.touch_selection();
            // Pivots ride along with the object.
            for p in &mut o.pivots {
                p.position = f.apply(p.position);
                p.frame = (f.rotation * p.frame).normalize();
            }
        }
        let mut said = format!("{} registered to {}: {}", self.name, self.onto_name(cx.scene), self.summary());
        if !along.is_empty() {
            said += &format!("; {} more of its scan's meshes moved along", along.len());
        }
        if pair && self.send {
            crate::scan_place::track(cx.scene);
            match crate::scan_place::placement_of(cx.scene, id, self.onto.unwrap_or(id)) {
                Ok(p) => {
                    cx.scene.send_placement = Some(p);
                    said += "; sending the placement to Segmentation";
                }
                Err(e) => said += &format!("; the placement was not sent to Segmentation: {e}"),
            }
        } else if pair {
            said += " (right-click it → Send placement to Segmentation)";
        }
        for d in doubts {
            said += &format!(" ⚠ {d}");
        }
        *cx.status = said;
        true
    }
}

impl Tool for RegisterCenterlinesTool {
    fn name(&self) -> &'static str {
        "Register Centerlines"
    }

    fn panel(&mut self, ui: &mut egui::Ui, cx: &mut ToolCx) -> ToolOutcome {
        ui_util::section(ui, "Register Centerlines");
        if self.object.is_none() {
            ui.label("No active object: select the vessel model to move first.");
            return if ui.button("Close").clicked() { ToolOutcome::Close } else { ToolOutcome::Continue };
        }
        self.poll(cx);
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(MOVING, "Moving");
            ui.label(egui::RichText::new(&self.name).strong());
        });
        let idle = self.job.is_none();
        let mut changed = false;
        // A slider's change counts once it is let go (or typed).
        let settled = |r: egui::Response| r.drag_stopped() || (r.changed() && !r.dragged());
        ui.add_enabled_ui(idle, |ui| {
            let mut pick = None;
            ui.horizontal(|ui| {
                ui.colored_label(FIXED, "Onto");
                let shown = if self.onto.is_some() { self.onto_name(cx.scene) } else { "(choose an object)".into() };
                egui::ComboBox::from_id_salt("register_onto").selected_text(shown).show_ui(ui, |ui| {
                    for o in cx.scene.objects.iter().filter(|o| Some(o.id) != self.object) {
                        if ui.selectable_label(self.onto == Some(o.id), &o.name).clicked() {
                            pick = Some(o.id);
                        }
                    }
                });
            });
            if let Some(id) = pick {
                self.message = self.set_onto(id, cx.scene).err();
            }
            ui.small("The other model of the same vessels, which stays put (or Shift+click it). Either may show vessels the other does not.");
            changed |= ui.checkbox(&mut self.params.search, "Search everywhere").on_hover_text("Look for the match wherever the model lies. Off: only refine it from where it lies now").changed();
            ui.add_enabled_ui(self.params.search, |ui| {
                let r = ui.add(egui::Slider::new(&mut self.params.max_turn_deg, 5.0..=180.0).step_by(5.0).suffix("°").text("turned at most"));
                changed |= settled(r.on_hover_text("From how it lies now. 60° suits scans whose patient orientation is right, and rules out the sinuses matched the wrong way round; 180° for a scan with none. A better match beyond it is said"));
            });
            changed |= ui.checkbox(&mut self.params.scale, "Scale it evenly too").on_hover_text("Also scale it by one factor (0.8 to 1.25), for a cone-beam CT whose magnification is off. Off: only moved and turned").changed();
            let r = ui.add(egui::Slider::new(&mut self.params.agree_mm, 0.25..=5.0).logarithmic(true).suffix(" mm").text("expected to agree"));
            changed |= settled(r.on_hover_text("How closely the two centerlines should agree where they show the same vessel. Larger for rough segmentations"));
        });
        if changed {
            self.changed(cx);
        }
        if ui.add_enabled(self.job.is_none() && self.onto.is_some(), egui::Button::new(if self.fits.is_empty() { "Register" } else { "Register again" })).clicked() {
            self.start(cx);
        }
        if self.job.is_some() {
            polymix_workspace::spinner(ui);
        }
        if !self.fits.is_empty() {
            ui_util::section(ui, "Fits");
            let mut choose = None;
            egui::Grid::new("centerline_fits").num_columns(4).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                for h in ["Fit", "Matched", "Apart", "Turned"] {
                    ui.weak(h);
                }
                ui.end_row();
                for (k, f) in self.fits.iter().enumerate() {
                    if ui.selectable_label(k == self.chosen, format!("{}{}", k + 1, if f.turn_deg > self.params.max_turn_deg { " ↻" } else { "" })).on_hover_text("Show this one").clicked() {
                        choose = Some(k);
                    }
                    ui.label(format!("{:.0} mm, {:.0} %", f.matched[0], 100.0 * f.share())).on_hover_text("Length of the moving centerline lying along the other, and its share of the shorter of the two");
                    ui.label(format!("{:.2} mm", f.median_mm)).on_hover_text("Median distance between the centerlines where they match");
                    ui.label(format!("{:.0}°", f.turn_deg));
                    ui.end_row();
                }
            });
            if let Some(k) = choose {
                self.choose(k);
            }
            if let Some(f) = self.fit().filter(|_| self.params.scale) {
                ui.label(format!("Scaled × {:.4}", f.scale));
            }
            let doubts = self.doubts();
            for d in &doubts {
                ui.colored_label(CAUTION, format!("⚠ {d}"));
            }
            if doubts.is_empty() {
                ui.colored_label(egui::Color32::from_rgb(120, 210, 130), format!("✓ {}", mm_edit::no_curve_doubts(&self.params)));
            }
            ui.small("Check it in the view. Edit → Align To Target can then fit it by the whole surface.");
        }
        if let Some(m) = &self.message {
            ui.colored_label(CAUTION, m);
        }
        let others = self.object.map_or(0, |id| crate::scan_place::lying_with(cx.scene, id, self.onto).len());
        if others > 0 {
            ui.checkbox(&mut self.along, format!("Move its scan's other meshes along ({others})")).on_hover_text("The meshes made in Segmentation from the same scan that lie as this one does");
        }
        if self.is_pair(cx.scene) {
            ui.checkbox(&mut self.send, "Then send the placement to Segmentation").on_hover_text("On Accept: place scan 2 on scan 1 in Segmentation's Two scans as the meshes then lie (undoable there), and show it");
        }
        let (accept, cancel) = ui_util::accept_cancel(ui, self.fit().is_some());
        if accept && self.commit(cx) {
            return ToolOutcome::Close;
        }
        if cancel {
            return ToolOutcome::Close;
        }
        ToolOutcome::Continue
    }

    fn pointer(&mut self, input: &PointerInput, cx: &mut ToolCx) {
        let Some(pos) = input.pos.filter(|_| input.clicked && input.shift && self.job.is_none()) else { return };
        let ids: Vec<ObjectId> = cx.scene.objects.iter().filter(|o| o.visible && Some(o.id) != self.object).map(|o| o.id).collect();
        let hit = ids.into_iter().filter_map(|id| cx.pick(pos, Some(id))).min_by(|a, b| a.1.t.total_cmp(&b.1.t));
        match hit {
            Some((id, _)) => self.message = self.set_onto(id, cx.scene).err(),
            None => *cx.status = "Shift+click the other vessel model (the one that stays put)".into(),
        }
    }

    fn paint(&mut self, painter: &egui::Painter, cx: &mut ToolCx) {
        // Both centerlines on top of the surfaces (they lie inside them).
        let of = |m: &Arc<Mesh>| self.traced(m).cloned();
        let Some(f) = self.fit().copied() else { return };
        let draw = |c: Option<Arc<WholeCenterlines>>, colour, place: &dyn Fn(DVec3) -> DVec3| {
            for l in c.iter().flat_map(|c| &c.lines) {
                let pts: Vec<egui::Pos2> = l.iter().filter_map(|&p| cx.project(place(p))).collect();
                painter.add(egui::Shape::line(pts, egui::Stroke::new(2.5, colour)));
            }
        };
        draw(self.onto_mesh.as_ref().and_then(of), FIXED, &|p| p);
        draw(of(&self.source), MOVING, &|p| f.apply(p));
    }

    fn preview(&self) -> Option<(ObjectId, &Mesh)> {
        Some((self.object?, self.preview.as_ref()?))
    }

    fn preview_transform(&self) -> Option<DMat4> {
        self.preview.as_ref().and(self.fit()).map(matrix)
    }

    fn busy(&self) -> Option<(String, f32)> {
        self.job.as_ref().map(|j| (j.label.clone(), j.progress()))
    }

    fn accept(&mut self, cx: &mut ToolCx) -> bool {
        self.job.is_none() && self.fit().is_some() && self.commit(cx)
    }

    /// Going on to another tool applies a fit only when nothing speaks against it and it was
    /// there to be looked at: it is a guess among several, and its cautions may well be why
    /// Point Pairs is opened next.
    fn leave(&mut self, cx: &mut ToolCx) -> bool {
        if self.job.is_some() || self.fit().is_none() {
            return false;
        }
        let seen = self.found_at.is_none_or(|t| t.elapsed() >= LOOKED_AT);
        if seen && self.doubts().is_empty() {
            return self.commit(cx);
        }
        *cx.status = format!("Register Centerlines closed, {} not moved: {}", self.name, if seen { "the fit has cautions (open it again, and Accept to apply one anyway)" } else { "its fit had only just been found" });
        false
    }

    fn accepts_when_done(&self) -> bool {
        false
    }

    /// Test scripts: `register`, `onto:<index in the object list>`, `choose:<fit>`, `send`.
    fn script(&mut self, cmd: &str, cx: &mut ToolCx) {
        let (cmd, arg) = cmd.split_once(':').unwrap_or((cmd, ""));
        let n = arg.trim().parse::<usize>().ok();
        match (cmd, n) {
            ("register", _) => self.start(cx),
            ("send", _) => self.send = true,
            ("onto", Some(i)) => {
                if let Some(id) = cx.scene.objects.get(i).map(|o| o.id) {
                    self.message = self.set_onto(id, cx.scene).err();
                }
            }
            ("choose", Some(k)) => self.choose(k.wrapping_sub(1)),
            _ => {}
        }
    }

    fn copy_text(&self) -> Option<String> {
        self.fit()?;
        let rows: Vec<String> = self.fits.iter().enumerate().map(|(k, f)| format!("{}\t{:.1}\t{:.0}\t{:.3}\t{:.1}\t{:.4}\t{:.1}", k + 1, f.matched[0], 100.0 * f.share(), f.median_mm, f.turn_deg, f.scale, f.slack_mm)).collect();
        Some(format!("fit\tmatched (mm)\tmatched (%)\tapart, median (mm)\tturned (°)\tscale\tcould move (mm)\n{}", rows.join("\n")))
    }

    fn settings(&self) -> Option<serde_json::Value> {
        let p = &self.params;
        Some(serde_json::json!({"search": p.search, "max_turn_deg": p.max_turn_deg, "scale": p.scale, "agree_mm": p.agree_mm, "move_scan_along": self.along, "send_placement": self.send}))
    }

    fn settings_schema(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"type": "object", "properties": {
            "search": {"type": "boolean", "description": "Look for the match wherever the object lies; off: only refine it from where it lies"},
            "max_turn_deg": {"type": "number", "description": "How far it may be turned from how it lies, degrees (5 to 180; 180 for a scan whose patient orientation is unknown). A better match beyond it is listed after the others"},
            "scale": {"type": "boolean", "description": "Also scale it evenly (0.8 to 1.25), for a cone-beam CT whose magnification is off"},
            "agree_mm": {"type": "number", "description": "How closely the centerlines should agree where they show the same vessel, mm (0.25 to 5)"},
            "move_scan_along": {"type": "boolean", "description": "Move the other meshes made in Segmentation from the same scan along"},
            "send_placement": {"type": "boolean", "description": "On accept, also send the placement to Segmentation's Two scans (meshes made from two scans only)"},
        }}))
    }

    fn set_settings(&mut self, changes: &serde_json::Value, cx: &mut ToolCx) -> Result<(), String> {
        if self.job.is_some() {
            return Err("registering: app_wait first".into());
        }
        let mut v = self.settings().unwrap_or_default();
        merge_settings(&mut v, changes)?;
        let a = Args(&v);
        let flag = |k: &str| a.opt_bool(k).ok_or_else(|| format!("{k} must be true or false"));
        let within = |k: &str, lo: f64, hi: f64| a.opt_f64(k).filter(|x| (lo..=hi).contains(x)).ok_or_else(|| format!("{k} must be from {lo} to {hi}"));
        let p = CurveParams { search: flag("search")?, max_turn_deg: within("max_turn_deg", 5.0, 180.0)?, scale: flag("scale")?, agree_mm: within("agree_mm", 0.25, 5.0)? };
        (self.along, self.send) = (flag("move_scan_along")?, flag("send_placement")?);
        if p != self.params {
            self.params = p;
            self.changed(cx);
        }
        Ok(())
    }

    fn state(&self, scene: &Scene) -> serde_json::Value {
        use polymix_workspace::agent::{round, vec3};
        use serde_json::json;
        let traced = |m: &Arc<Mesh>| self.traced(m).map(|t| json!({"centerline_mm": round(t.length(), 1), "branches": t.lines.len(), "pieces": t.pieces, "pieces_left_out": t.left_out, "untraced_share": round(t.untraced, 3), "untraced_why": t.why}));
        json!({
            "object": self.object,
            "fixed": self.onto,
            "from_two_scans": self.is_pair(scene),
            "moved_along": self.moved_along(scene),
            "registering": self.job.is_some(),
            "traced": {"object": traced(&self.source), "fixed": self.onto_mesh.as_ref().and_then(traced)},
            "fits": self.fits.iter().enumerate().map(|(k, f)| json!({
                "fit": k + 1,
                "chosen": k == self.chosen,
                "matched_mm": round(f.matched[0], 1),
                "matched_share_of_shorter": round(f.share(), 3),
                "median_apart_mm": round(f.median_mm, 3),
                "turned_deg": round(f.turn_deg, 1),
                "beyond_max_turn": f.turn_deg > self.params.max_turn_deg,
                "could_move_mm": round(f.slack_mm, 1),
                "scale": round(f.scale, 5),
                "score_mm": round(f.score, 1),
                "moves_centre_to_mm": vec3(f.apply(self.source.bounds().center()).to_array(), 3),
            })).collect::<Vec<_>>(),
            "cautions": self.doubts(),
            "searched_everywhere": self.params.search,
            "message": self.message,
            "next": if self.job.is_some() { "app_wait" } else if self.fit().is_some() { "read the cautions, look at it (choose another fit if it is wrong), then accept (mesh_tool accept)" } else if self.onto.is_some() { "register" } else { "set_fixed" },
        })
    }

    fn actions(&self) -> Vec<Action> {
        use serde_json::json;
        vec![
            Action::new("set_fixed", "Choose the object to register to, which stays put", json!({"object": arg::integer("The other object's id")})).required(&["object"]),
            Action::plain("register", "Trace both objects' centerlines and find how they fit (in the background)"),
            Action::new("choose", "Preview another of the fits found; accept keeps the one shown", json!({"fit": arg::integer("Fit number (1 = the best)")})).required(&["fit"]),
        ]
    }

    fn act(&mut self, action: &str, args: &serde_json::Value, cx: &mut ToolCx) -> Result<String, String> {
        let a = Args(args);
        self.poll(cx);
        if self.job.is_some() {
            return Err("registering: app_wait first".into());
        }
        match action {
            "set_fixed" => {
                self.set_onto(a.usize("object")? as ObjectId, cx.scene)?;
                Ok(format!("Registering to {}", self.onto_name(cx.scene)))
            }
            "register" => {
                self.start(cx);
                match &self.message {
                    Some(m) if self.job.is_none() => Err(m.clone()),
                    _ => Ok("Registering; app_wait, then read the fits".into()),
                }
            }
            "choose" => {
                let k = a.usize("fit")?;
                if !(1..=self.fits.len()).contains(&k) {
                    return Err(format!("there is no fit {k} ({} found)", self.fits.len()));
                }
                self.choose(k - 1);
                Ok(format!("Fit {k}: {}", self.summary()))
            }
            _ => Err(format!("Register Centerlines has no action {action}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan_place::{flip_zy_matrix, placement, track, FromScan};
    use mm_core::primitives;
    use polymix_segmentation::MeshOrigin;
    use std::sync::OnceLock;

    /// A curve through `pts` (Catmull–Rom), 24 points a span.
    fn curve(pts: &[[f64; 3]]) -> Vec<DVec3> {
        let p: Vec<DVec3> = pts.iter().map(|&q| q.into()).collect();
        let at = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
        let mut out = vec![p[0]];
        for i in 0..p.len() as isize - 1 {
            let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            out.extend((1..=24).map(|k| k as f64 / 24.0).map(|t| 0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)));
        }
        out
    }

    const SAGITTAL: [[f64; 3]; 7] = [[1.0, -78.0, 30.0], [0.0, -60.0, 62.0], [-1.0, -20.0, 88.0], [0.0, 25.0, 86.0], [1.0, 62.0, 58.0], [0.0, 80.0, 20.0], [-2.0, 78.0, 0.0]];
    const STRAIGHT: [[f64; 3]; 4] = [[0.0, 28.0, 26.0], [0.0, 48.0, 18.0], [-1.0, 66.0, 6.0], [-2.0, 78.0, 0.0]];
    const RIGHT: [[f64; 3]; 7] = [[-2.0, 78.0, 0.0], [-25.0, 72.0, -3.0], [-48.0, 50.0, -4.0], [-58.0, 26.0, -8.0], [-50.0, 12.0, -24.0], [-38.0, 8.0, -36.0], [-30.0, -2.0, -42.0]];
    const LEFT: [[f64; 3]; 7] = [[-2.0, 78.0, 0.0], [22.0, 74.0, 3.0], [46.0, 54.0, 4.0], [57.0, 32.0, 0.0], [52.0, 16.0, -16.0], [40.0, 9.0, -30.0], [31.0, 2.0, -36.0]];

    /// Tubes joined into closed surfaces, as Make mesh gives a segment's.
    fn lumen(tubes: &[(Vec<DVec3>, f64)]) -> Mesh {
        let mut raw = Mesh::new();
        for (c, r) in tubes {
            raw.append_mesh(&primitives::tube_along(c, &vec![*r; c.len()], 20), 0);
        }
        mm_solid::make_solid(&raw, &mm_solid::MakeSolidParams::from_sliders(&raw, 0.35, 0.4), None).unwrap()
    }

    /// The MRI's dural venous sinuses, all of them; and a cone-beam CT's in the same place: the
    /// right side and the back of the sagittal sinus, which a filling gap parts, narrower and
    /// rough.
    fn models() -> &'static (Mesh, Mesh) {
        static MODELS: OnceLock<(Mesh, Mesh)> = OnceLock::new();
        MODELS.get_or_init(|| {
            let mri = lumen(&[(curve(&SAGITTAL), 4.5), (curve(&STRAIGHT), 3.0), (curve(&RIGHT), 4.5), (curve(&LEFT), 3.2)]);
            let sagittal = curve(&SAGITTAL);
            let mut ct = lumen(&[(sagittal[60..100].to_vec(), 3.4), (sagittal[108..].to_vec(), 3.4), (curve(&RIGHT), 3.6)]);
            ct.transform(|p| p + DVec3::new((p.y * 0.9).sin(), (p.z * 1.1).sin(), (p.x * 0.8 + p.y * 0.3).sin()) * 0.5);
            (mri, ct)
        })
    }

    /// Where the CT is laid: turned and far off.
    fn laid() -> (DQuat, DVec3) {
        (DQuat::from_axis_angle(DVec3::new(0.3, 1.0, -0.4).normalize(), 0.6), DVec3::new(80.0, -40.0, 150.0))
    }

    fn finish(t: &mut RegisterCenterlinesTool, cx: &mut ToolCx) {
        let start = std::time::Instant::now();
        while t.job.is_some() {
            assert!(start.elapsed().as_secs() < 120, "registering takes too long");
            std::thread::sleep(std::time::Duration::from_millis(5));
            t.poll(cx);
        }
    }

    /// The tool open on the CT's model (laid away from the MRI's), with both made from two
    /// scans, and a second mesh of the CT's.
    fn with_tool(test: impl FnOnce(&mut RegisterCenterlinesTool, &mut ToolCx, [ObjectId; 3])) {
        let (mri, ct) = models();
        let (r, shift) = laid();
        let lay = |m: &Mesh| {
            let mut m = m.clone();
            m.transform(|p| r * p + shift);
            m
        };
        let mut scene = Scene::default();
        let fixed = scene.add("lumen · scan 1", mri.clone());
        let mut bead = primitives::icosphere(2.0, 2);
        bead.transform(|p| p + DVec3::new(-20.0, 60.0, 0.0));
        let second = scene.add("clot · scan 2", lay(&bead));
        let id = scene.add("lumen · scan 2", lay(ct));
        let lps = DMat4::from_scale(DVec3::new(-1.0, -1.0, 1.0));
        for o in scene.objects.iter_mut() {
            let origin = MeshOrigin { scan: if o.id == fixed { 1 } else { 2 }, scans: ["mri".into(), "cbct".into()], made: lps, save_dir: None };
            o.from_scan = Some(FromScan::new(origin, flip_zy_matrix(), o.mesh.clone()));
        }
        scene.active = Some(id);
        let (mut history, mut camera, mut status, ctx) = (History::default(), Camera::default(), String::new(), egui::Context::default());
        let vp = Viewport { rect: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)) };
        let mut cx = ToolCx { scene: &mut scene, history: &mut history, camera: &mut camera, status: &mut status, egui: &ctx, vp, brush_scroll: crate::navigation::BrushScroll::Shift };
        let mut t = RegisterCenterlinesTool::new(&mut cx);
        test(&mut t, &mut cx, [id, fixed, second]);
    }

    #[test]
    fn a_ct_showing_part_of_the_sinuses_lands_on_the_mri_and_its_placement_follows() {
        with_tool(|t, cx, [id, fixed, second]| {
            assert_eq!(t.onto, Some(fixed), "the other scan's mesh");
            let start = std::time::Instant::now();
            t.act("register", &serde_json::json!({}), cx).unwrap();
            assert!(t.busy().is_some() && !t.accept(cx), "not before it is done");
            finish(t, cx);
            let took = start.elapsed();
            let (r, shift) = laid();
            let state = t.state(cx.scene);
            assert_eq!(state["traced"]["object"]["pieces"], 2, "{state}");
            let truth = &models().1;
            let away = |m: &Mesh| m.vertex_ids().map(|v| m.vertex(v).distance(truth.vertex(v))).fold(0.0, f64::max);
            let e = away(t.preview().unwrap().1);
            eprintln!("{e:.2} mm at worst in {took:.2?}: {} {:?}", t.summary(), t.doubts());
            assert!(e < 1.5, "{e:.2} mm off at worst");
            assert!(t.doubts().is_empty(), "{:?}", t.doubts());
            assert_eq!(t.moved_along(cx.scene), vec![second]);
            t.set_settings(&serde_json::json!({"send_placement": true}), cx).unwrap();
            let f = *t.fit().unwrap();
            assert!(t.accept(cx));
            let sent = cx.scene.send_placement.clone().unwrap();
            assert!(cx.status.contains("sending the placement"), "{}", cx.status);
            assert_eq!(cx.history.undo_label(), Some("Register Centerlines"));
            assert!(away(&cx.scene.get(id).unwrap().mesh) < 1.5);
            // The CT's other mesh went along.
            assert!(cx.scene.get(second).unwrap().mesh.bounds().center().distance(DVec3::new(-20.0, 60.0, 0.0)) < 1.5);
            // Scan 2's placement is the move, in the scans' world.
            track(cx.scene);
            let p = placement(cx.scene, id).unwrap();
            let scene = flip_zy_matrix() * DMat4::from_scale(DVec3::new(-1.0, -1.0, 1.0));
            assert!(p.pose.abs_diff_eq(scene.inverse() * matrix(&f) * scene, 1e-5), "{:?}", p.pose);
            assert_eq!(sent.0, p.scans);
            assert!(sent.1.abs_diff_eq(p.pose, 1e-9));
            // Undoing a later step does not ask for it again: the snapshot had caught it.
            cx.history.push("Duplicate", cx.scene);
            cx.scene.send_placement = None;
            cx.history.undo(cx.scene).unwrap();
            assert!(cx.scene.send_placement.is_none());
            let back = DMat4::from_rotation_translation(r, shift).inverse();
            assert!(matrix(&f).transform_point3(shift).distance(back.transform_point3(shift)) < 1.5);
        });
    }

    #[test]
    fn settings_find_again_and_wrong_ones_are_refused() {
        with_tool(|t, cx, [id, fixed, _]| {
            assert!(t.act("set_fixed", &serde_json::json!({"object": id}), cx).unwrap_err().contains("being moved"));
            assert!(t.act("choose", &serde_json::json!({"fit": 1}), cx).is_err());
            assert!(t.set_settings(&serde_json::json!({"max_turn_deg": 500}), cx).is_err());
            t.act("set_fixed", &serde_json::json!({"object": fixed}), cx).unwrap();
            t.set_settings(&serde_json::json!({"max_turn_deg": 20}), cx).unwrap();
            assert!(t.job.is_none(), "nothing found yet to find again");
            t.act("register", &serde_json::json!({}), cx).unwrap();
            assert!(t.act("register", &serde_json::json!({}), cx).unwrap_err().contains("app_wait"));
            finish(t, cx);
            // It lies 34° turned: within 20° nothing fits as well, and the better one is said.
            assert!(t.fits[0].turn_deg <= 20.0 + 1e-3);
            assert!(t.doubts().iter().any(|d| d.contains("beyond the 20°")), "{:?}", t.doubts());
            let k = t.fits.iter().position(|f| f.turn_deg > 20.0).unwrap();
            t.act("choose", &serde_json::json!({"fit": k + 1}), cx).unwrap();
            // Beyond what is allowed is said of the one shown, too, and leaving does not apply it.
            assert!(t.doubts()[0].contains("beyond the 20°"), "{:?}", t.doubts());
            let held = cx.scene.get(id).unwrap().mesh.clone();
            assert!(!t.leave(cx) && cx.status.contains("not moved"), "{}", cx.status);
            assert!(Arc::ptr_eq(&held, &cx.scene.get(id).unwrap().mesh));
            let truth = &models().1;
            let m = t.preview().unwrap().1;
            assert!(m.vertex_ids().all(|v| m.vertex(v).distance(truth.vertex(v)) < 1.5));
            // Allowed further, it is found again from the centerlines already traced, first.
            t.set_settings(&serde_json::json!({"max_turn_deg": 90}), cx).unwrap();
            assert!(t.fits.is_empty() && t.preview().is_none() && t.job.is_some());
            finish(t, cx);
            assert!((t.fits[0].turn_deg - 34.4).abs() < 2.0, "{:?}", t.fits);
            // The fixed object changed meanwhile: nothing is moved.
            cx.scene.get_mut(fixed).unwrap().mesh_mut().transform(|p| p + DVec3::X);
            let before = cx.scene.get(id).unwrap().mesh.clone();
            assert!(t.accept(cx) && cx.status.contains("cancelled"), "{}", cx.status);
            assert!(Arc::ptr_eq(&before, &cx.scene.get(id).unwrap().mesh));
        });
    }

    #[test]
    fn whole_models_are_traced_cut_ends_cavities_and_specks_and_all() {
        let (mri, _) = models();
        let clean = centerline::trace_whole(mri, &|_| true).unwrap().unwrap();
        let drawn: f64 = [&SAGITTAL[..], &STRAIGHT, &RIGHT, &LEFT].iter().map(|c| curve(c).windows(2).map(|w| w[0].distance(w[1])).sum::<f64>()).sum();
        assert!((clean.length() / drawn - 1.0).abs() < 0.12, "{:.0} mm traced of {drawn:.0}", clean.length());
        // Every point of it near a drawn line.
        let lines: Vec<DVec3> = [&SAGITTAL[..], &STRAIGHT, &RIGHT, &LEFT].iter().flat_map(|c| curve(c)).collect();
        let far = clean.lines.iter().flatten().map(|p| lines.iter().map(|q| p.distance(*q)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
        assert!(far < 4.0, "{far:.2} mm off a drawn line");
        // A cavity in the lumen (its wall facing in) and specks are left out.
        let mut m = mri.clone();
        let mut hole = primitives::icosphere(2.0, 2);
        hole.transform(|p| p * DVec3::new(1.0, 6.0, 1.0) + DVec3::new(-1.0, 0.0, 87.5));
        hole.reverse_orientation();
        m.append_mesh(&hole, 0);
        m.append_mesh(&primitives::icosphere(0.5, 1), 0);
        let t = centerline::trace_whole(&m, &|_| true).unwrap().unwrap();
        assert_eq!((t.pieces, t.left_out), (1, 2));
        assert!(t.untraced < 0.02, "a cavity is not missed, a speck hardly: {:.3}", t.untraced);
        // A blob no centerline fits in, beside a vessel: said, not passed over.
        let mut m = mri.clone();
        let mut ball = primitives::icosphere(30.0, 5);
        ball.transform(|p| p + DVec3::new(150.0, 0.0, 0.0));
        m.append_mesh(&ball, 0);
        let t = centerline::trace_whole(&m, &|_| true).unwrap().unwrap();
        assert!(t.pieces == 2 || (t.untraced > UNTRACED && t.why.is_some()), "{} pieces, {:?}", t.pieces, t.why);
        // An open tube (cut ends).
        let c = curve(&RIGHT);
        let t = centerline::trace_whole(&primitives::tube_along(&c, &vec![4.0; c.len()], 24), &|_| true).unwrap().unwrap();
        let long = c.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>();
        assert!((t.length() / long - 1.0).abs() < 0.05, "{:.0} of {long:.0} mm", t.length());
        assert!(centerline::trace_whole(&Mesh::new(), &|_| true).is_err());
        assert!(centerline::trace_whole(mri, &|_| false).unwrap().is_none());
    }
}

//! Text Label (Sculpt → Text Label, Edit → Text Label): text raised on (or cut into) a flat
//! face on the object, to label a printed model. Type the text, click the object where the
//! label goes: the face is a rectangle (the text plus a margin) in the plane through the
//! clicked point square to the surface there, the text reading upright in the view (along the
//! vessel where the surface runs one way). Drag the text line's ends to turn it (or set its
//! angle in the panel, flip it, turn it 5° at a time), drag the centre or click elsewhere to
//! move it; tilt the face and move it out of or into the wall in the panel. Inside the face's
//! outline the surface becomes the face: filled up to it, cut down to it (never more than
//! [`mm_edit::stand::PLUG_SHARE`] of the way through the wall). Accept makes it so (or
//! appends the label as it is, or makes it a new object), the face and its plate in face
//! group label_N and the letters in label_N_text.
//!
//! The label is planned and built as it changes (`mm_edit::label`, milliseconds) and shown on
//! the object at once; the object with the label (booleans over the whole object, up to a
//! second on a big one) is worked out in the background and shown when ready, and Accept uses
//! it. While an end, the centre or a number in the panel is dragged only the outlines follow.

use super::stand::Combine;
use super::*;
use crate::jobs::Job;
use crate::ui_util;
use mm_core::Bvh;
use mm_edit::{LabelParams, LabelPlan, LabelPose, LabelRelief};
use std::sync::Arc;

/// Everything the label is made from: when any of it changes it is planned and built again.
#[derive(Clone, Debug, PartialEq)]
struct Spec {
    center: DVec3,
    pose: LabelPose,
    text: String,
    params: LabelParams,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Center,
    /// The text line's end at its start (0) or its end (1).
    End(usize),
}

/// The object with the label (or the label as a new object): the mesh and the label's face
/// groups in it (the face and plate, the letters).
struct Made {
    mesh: Arc<Mesh>,
    groups: [i32; 2],
}

/// Screen distance (points) within which a handle is grabbed.
const GRAB: f32 = 10.0;

pub struct LabelTool {
    object: Option<ObjectId>,
    source: Arc<Mesh>,
    bvh: Arc<Bvh>,
    /// The clicked point, on the object's surface (`None` until the object is clicked).
    center: Option<DVec3>,
    pose: LabelPose,
    text: String,
    params: LabelParams,
    combine: Combine,
    plan: Option<(Spec, Result<LabelPlan, String>)>,
    /// The label on its own.
    built: Option<(Spec, Result<Arc<Mesh>, String>)>,
    /// The object with the label: being worked out, and the last one worked out.
    job: Option<(Spec, Combine, Job<Made>)>,
    made: Option<(Spec, Combine, Result<Made, String>)>,
    /// Accept was asked for: done once the object with the label is ready.
    accepting: bool,
    preview: Option<Mesh>,
    /// What the preview shows: the mesh shown (by address), none for the object alone.
    preview_key: Option<Option<usize>>,
    drag: Option<Drag>,
    /// A number in the panel being dragged (see [`LabelTool::held`]).
    panel_held: bool,
    pressed_at: Option<egui::Pos2>,
    error: Option<String>,
}

/// An angle (degrees) brought into (−180, 180].
fn wrap(deg: f64) -> f64 {
    let a = deg.rem_euclid(360.0);
    if a > 180.0 {
        a - 360.0
    } else {
        a
    }
}

impl LabelTool {
    pub fn new(cx: &mut ToolCx) -> Self {
        let (object, source, bvh) = match cx.scene.active.and_then(|id| cx.scene.get_mut(id)) {
            Some(o) => (Some(o.id), o.mesh.clone(), o.bvh()),
            None => (None, Arc::new(Mesh::new()), Arc::new(Bvh::build(&Mesh::new()))),
        };
        Self {
            object,
            source,
            bvh,
            center: None,
            pose: LabelPose::default(),
            text: "LABEL".into(),
            params: LabelParams::default(),
            combine: Combine::Boolean,
            plan: None,
            built: None,
            job: None,
            made: None,
            accepting: false,
            preview: None,
            preview_key: None,
            drag: None,
            panel_held: false,
            pressed_at: None,
            error: None,
        }
    }

    fn spec(&self) -> Option<Spec> {
        Some(Spec { center: self.center?, pose: self.pose, text: self.text.clone(), params: self.params })
    }

    /// The label's plan for it as it is now (none before it is placed, or when it cannot be
    /// planned).
    fn current_plan(&self) -> Option<&LabelPlan> {
        let spec = self.spec()?;
        self.plan.as_ref().filter(|(s, _)| *s == spec).and_then(|(_, p)| p.as_ref().ok())
    }

    /// The latest plan made, current or not (for handles and outlines while it catches up).
    fn any_plan(&self) -> Option<&LabelPlan> {
        self.plan.as_ref().and_then(|(_, p)| p.as_ref().ok())
    }

    /// Whether an edit is under way, a handle dragged in the view or a number dragged in the
    /// panel: the plan (and so the outlines) follows it, while the meshes wait for it to end.
    fn held(&self) -> bool {
        self.panel_held || self.drag.is_some()
    }

    /// The label on its own, built for it as it is now, if it can be made.
    fn current_mesh(&self) -> Option<&Arc<Mesh>> {
        let spec = self.spec()?;
        self.current_plan().filter(|p| p.ok())?;
        self.built.as_ref().filter(|(s, _)| *s == spec).and_then(|(_, m)| m.as_ref().ok())
    }

    /// The object with the label as it is now and combined as set, if worked out.
    fn current_made(&self) -> Option<&Result<Made, String>> {
        let spec = self.spec()?;
        self.made.as_ref().filter(|(s, c, _)| *s == spec && *c == self.combine).map(|(_, _, m)| m)
    }

    /// Bring the plan, the label, the object with it (started in the background) and the
    /// preview up to date (while an edit is under way ([`LabelTool::held`]) only the plan).
    fn refresh(&mut self, cx: &ToolCx) {
        if self.object.is_none() {
            return;
        }
        let Some(spec) = self.spec() else {
            self.plan = None;
            self.refresh_preview();
            return;
        };
        if self.plan.as_ref().is_none_or(|(s, _)| *s != spec) {
            let pl = mm_edit::plan_label(&self.source, &self.bvh, spec.center, &spec.pose, &spec.text, &spec.params).map_err(|e| e.to_string());
            self.plan = Some((spec.clone(), pl));
        }
        if self.held() {
            return;
        }
        if self.built.as_ref().is_none_or(|(s, _)| *s != spec) {
            if let Some(plan) = self.current_plan().filter(|p| p.ok()) {
                let m = mm_edit::label_mesh(plan).map(Arc::new).map_err(|e| e.to_string());
                self.built = Some((spec.clone(), m));
            }
        }
        // The object with the label, in the background (only when asked for if it is not
        // what the preview shows).
        if self.combine == Combine::Boolean || self.accepting {
            self.start_making(cx);
        }
        self.refresh_preview();
    }

    /// Start working out the object with the label as it is now, unless done or under way.
    fn start_making(&mut self, cx: &ToolCx) {
        let Some(spec) = self.spec() else { return };
        if self.current_made().is_some() || self.job.as_ref().is_some_and(|(s, c, _)| *s == spec && *c == self.combine) {
            return;
        }
        let Some(plan) = self.current_plan().filter(|p| p.ok()).cloned() else { return };
        let Some(label) = self.current_mesh().cloned() else { return };
        let (source, combine) = (self.source.clone(), self.combine);
        let job = Job::spawn("Text Label", cx.egui.clone(), move |progress| {
            if !progress(0.1) {
                anyhow::bail!("cancelled");
            }
            Ok(match combine {
                Combine::Boolean => {
                    let (mesh, groups) = mm_edit::apply_label(&source, &plan).map_err(|e| anyhow::anyhow!("{e}"))?;
                    Made { mesh: Arc::new(mesh), groups }
                }
                Combine::Append => {
                    let mut m = (*source).clone();
                    let group = m.max_group_id() + 1;
                    m.append_mesh(&label, group);
                    Made { mesh: Arc::new(m), groups: [group, group + 1] }
                }
                Combine::NewObject => Made { mesh: label, groups: [0, 1] },
            })
        });
        self.job = Some((spec, combine, job));
    }

    fn refresh_preview(&mut self) {
        // The object with the label when it is ready, else the label shown on the object.
        let made = match self.current_made() {
            Some(Ok(m)) if self.combine == Combine::Boolean => Some(m.mesh.clone()),
            _ => None,
        };
        let label = if made.is_none() { self.current_mesh().cloned() } else { None };
        let key = made.as_ref().or(label.as_ref()).map(|m| Arc::as_ptr(m) as usize);
        if self.preview_key == Some(key) {
            return;
        }
        self.preview = match (made, label) {
            (Some(m), _) => Some((*m).clone()),
            (None, Some(l)) => {
                let mut prev = (*self.source).clone();
                prev.append_mesh(&l, prev.max_group_id() + 1);
                Some(prev)
            }
            _ => None,
        };
        self.preview_key = Some(key);
    }

    /// Collect the object with the label once it is worked out; apply it if Accept was asked
    /// for. True when the tool is done.
    fn poll(&mut self, cx: &mut ToolCx) -> bool {
        if let Some(r) = self.job.as_ref().and_then(|(_, _, j)| j.poll()) {
            let (spec, combine, _) = self.job.take().unwrap();
            self.made = Some((spec, combine, r.map_err(|e| format!("{e:#}"))));
            self.refresh_preview();
        }
        if !self.accepting {
            return false;
        }
        match self.current_made() {
            Some(Ok(_)) => {
                self.accepting = false;
                let Some((_, _, Ok(made))) = self.made.take() else { return false };
                if let Some(id) = self.object.filter(|_| self.source_is_current(cx)) {
                    self.apply(cx, id, made);
                }
                true
            }
            Some(Err(e)) => {
                let hint = if self.combine == Combine::Boolean { " — use Combine Mode: Append, or make the object solid first" } else { "" };
                self.error = Some(format!("{e}{hint}"));
                self.accepting = false;
                false
            }
            None => {
                // Changed since Accept (or not started): work it out now.
                self.start_making(cx);
                if self.job.is_none() {
                    self.accepting = false;
                }
                false
            }
        }
    }

    /// What to point out about the label: (note, whether it stops the label being made).
    fn notes(&self) -> Vec<(String, bool)> {
        let Some(spec) = self.spec() else { return Vec::new() };
        let mut out = Vec::new();
        match &self.plan {
            Some((s, Err(e))) if *s == spec => out.push((e.clone(), true)),
            Some((s, Ok(p))) if *s == spec => {
                if let Some((b, Err(e))) = &self.built {
                    if *b == spec {
                        out.push((format!("could not be built: {e}"), true));
                    }
                }
                if let Some(Err(e)) = self.current_made() {
                    out.push((format!("could not be joined to the object: {e}"), true));
                }
                if p.buried {
                    out.push(("another part of the object lies over the face or rises through it: move it, turn it, or make the text smaller".into(), true));
                }
                if p.cuts_through {
                    let left = p.wall_left.map(|w| format!(" ({w:.2} mm of wall left)")).unwrap_or_default();
                    out.push((format!("face cuts more than {:.0}% of the way through the wall{left}: move it out (offset) or tilt it less", 100.0 * mm_edit::stand::PLUG_SHARE), true));
                }
                if p.too_deep {
                    out.push((format!("letters cut more than {:.0}% of the way through the wall: make them shallower or move the face out", 100.0 * mm_edit::stand::PLUG_SHARE), true));
                }
                if p.overhang > 0.05 {
                    out.push((
                        format!("face is wider than the surface under it ({:.0}% overhangs): the plate goes straight down past the surface there (turn it along the vessel, or make the text smaller)", 100.0 * p.overhang),
                        false,
                    ));
                }
                if p.cut > 0.0 && self.combine != Combine::Boolean {
                    out.push(("is not cut into the object with Append or New Object: where the surface rises over the face it covers the label".into(), false));
                }
            }
            _ => {}
        }
        out
    }

    /// The angle that sets the text upright in the view, or (`along`) running along the way
    /// the surface runs, whichever way round reads better in the view. None before the label
    /// is planned.
    fn upright(&self, cx: &ToolCx, along: bool) -> Option<f64> {
        let p = self.any_plan()?;
        let (up, right) = (cx.camera.up(), cx.camera.right());
        let (r, b) = (p.reference, p.normal.cross(p.reference));
        // At angle θ the text's up (across) is b cos θ − r sin θ.
        if along {
            // Upright, else left to right, else reading up the screen.
            let score = up.dot(b) + 0.5 * right.dot(r) + 0.25 * up.dot(r);
            Some(if score >= 0.0 { 0.0 } else { 180.0 })
        } else {
            let (c, s) = (up.dot(b), -up.dot(r));
            (c.hypot(s) > 1e-6).then(|| wrap(s.atan2(c).to_degrees()))
        }
    }

    /// Put the label at `at` (on the surface); the first time, turned to read upright in the
    /// view.
    fn place(&mut self, at: DVec3, cx: &ToolCx) {
        let first = self.center.is_none();
        self.center = Some(at);
        if first {
            self.pose.angle_deg = 0.0;
            let was = self.drag;
            self.drag = Some(Drag::Center);
            self.refresh(cx);
            self.drag = was;
            let follows = self.any_plan().is_some_and(|p| p.follows_surface);
            if let Some(a) = self.upright(cx, follows) {
                self.pose.angle_deg = a;
            }
        }
    }

    /// Whether the object still has the mesh the label was made for (otherwise the tool's work
    /// is dropped, with a message, rather than combined with another mesh).
    fn source_is_current(&self, cx: &mut ToolCx) -> bool {
        let current = self.object.and_then(|id| cx.scene.get(id)).is_some_and(|o| Arc::ptr_eq(&o.mesh, &self.source));
        if !current {
            *cx.status = "Text Label cancelled: the object changed while the tool was open.".into();
        }
        current
    }

    /// Ask for the label to be made: at once if the object with it is ready, else once it is
    /// ([`LabelTool::poll`]). False with an error to show when it cannot be made.
    fn commit(&mut self, cx: &mut ToolCx) -> bool {
        if self.object.is_none() {
            return false;
        }
        if self.center.is_none() {
            self.error = Some("Click the object where the label goes first.".into());
            return false;
        }
        self.panel_held = false;
        self.drag = None;
        self.refresh(cx);
        if let Some((note, _)) = self.notes().into_iter().find(|n| n.1) {
            self.error = Some(format!("The label: {note}"));
            return false;
        }
        if self.current_mesh().is_none() {
            self.error = Some("The label could not be made here.".into());
            return false;
        }
        self.error = None;
        self.accepting = true;
        self.start_making(cx);
        true
    }

    fn apply(&mut self, cx: &mut ToolCx, id: ObjectId, made: Made) {
        cx.history.push("Text Label", cx.scene);
        let mesh = Arc::try_unwrap(made.mesh).unwrap_or_else(|m| (*m).clone());
        let target = match self.combine {
            Combine::NewObject => {
                let name = cx.scene.get(id).map(|o| format!("{} label", o.name)).unwrap_or_else(|| "label".into());
                cx.scene.add(name, mesh)
            }
            _ => {
                if let Some(o) = cx.scene.get_mut(id) {
                    o.set_mesh(mesh);
                }
                id
            }
        };
        if let Some(o) = cx.scene.get_mut(target) {
            let name = super::vessel::next_name(&o.group_names, "label");
            let present: std::collections::HashSet<i32> = o.mesh.triangle_ids().map(|t| o.mesh.tri_group(t)).collect();
            for (g, n) in made.groups.into_iter().zip([name.clone(), format!("{name}_text")]) {
                if present.contains(&g) {
                    o.group_names.insert(g, n);
                }
            }
        }
        let size = self.any_plan().map(|p| format!(", its face {:.1} × {:.1} mm", p.size.0, p.size.1)).unwrap_or_default();
        *cx.status = match self.combine {
            Combine::Boolean => format!("Text Label: made on the object{size}"),
            Combine::Append => format!("Text Label: added to the object{size}"),
            Combine::NewObject => format!("Text Label: a new object{size}"),
        };
    }

    /// The handle under `pos`.
    fn handle_at(&self, cx: &ToolCx, pos: egui::Pos2) -> Option<Drag> {
        let plan = self.any_plan()?;
        let (a, b) = plan.ends();
        let mut best: Option<(Drag, f32)> = None;
        for (what, p) in [(Drag::Center, plan.top_center()), (Drag::End(0), a), (Drag::End(1), b)] {
            if let Some(d) = cx.project(p).map(|q| q.distance(pos)).filter(|d| *d < GRAB) {
                if best.is_none_or(|b| d < b.1) {
                    best = Some((what, d));
                }
            }
        }
        best.map(|(what, _)| what)
    }

    /// The angle that points the text line's end `end` at the screen point `pos` (seen on the
    /// plane square to the surface's normal through the clicked point).
    fn angle_at(&self, cx: &ToolCx, pos: egui::Pos2, end: usize) -> Option<f64> {
        let p = self.any_plan()?;
        let ray = cx.ray_at(pos);
        let denom = ray.dir.dot(p.normal);
        if denom.abs() <= 1e-6 {
            return None;
        }
        let t = (p.anchor - ray.origin).dot(p.normal) / denom;
        let on = (t > 0.0).then(|| ray.at(t))?;
        let v = on - p.anchor;
        let (x, y) = (v.dot(p.reference), v.dot(p.normal.cross(p.reference)));
        (x.hypot(y) > 1e-9).then(|| wrap(y.atan2(x).to_degrees() + if end == 0 { 180.0 } else { 0.0 }))
    }

    /// The text and its sizes; true while one of its numbers is being dragged.
    fn text_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut held = false;
        fn size(v: &mut f64, min: f64) -> egui::DragValue<'_> {
            egui::DragValue::new(v).speed(0.05).range(min..=1e3).min_decimals(1).max_decimals(2).suffix(" mm").update_while_editing(false)
        }
        ui_util::section(ui, "Text");
        ui.add(egui::TextEdit::multiline(&mut self.text).desired_rows(2).desired_width(f32::INFINITY).hint_text("Text"))
            .on_hover_text("Capitals, digits and - . + / : (lower case is drawn as capitals). Enter starts a new line");
        let p = &mut self.params;
        egui::Grid::new("label_text").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            ui.label("Letter height").on_hover_text("The capital letters' height");
            held |= ui.add(size(&mut p.letter_height, 0.5)).dragged();
            ui.end_row();
            ui.label("Letters");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut p.relief, LabelRelief::Raised, "Raised").on_hover_text("The letters stand up off the face");
                ui.selectable_value(&mut p.relief, LabelRelief::Engraved, "Engraved").on_hover_text("The letters are cut into the face");
            });
            ui.end_row();
            ui.label(if p.relief == LabelRelief::Raised { "Raised by" } else { "Cut" }).on_hover_text("How far the letters stand off the face, or are cut into it");
            held |= ui.add(size(&mut p.depth, 0.05)).dragged();
            ui.end_row();
            ui.label("Margin").on_hover_text("The face's border round the text");
            held |= ui.add(egui::DragValue::new(&mut p.margin).speed(0.05).range(0.0..=1e3).min_decimals(1).max_decimals(2).suffix(" mm").update_while_editing(false)).dragged();
            ui.end_row();
        });
        held
    }

    /// The face's direction, tilt and offset; true while one of them is being dragged.
    fn face_ui(&mut self, ui: &mut egui::Ui, cx: &ToolCx) -> bool {
        ui_util::section(ui, "Face");
        let mut held = false;
        let along = self.any_plan().is_none_or(|p| p.follows_surface);
        let max = LabelPose::MAX_TILT;
        let pose = &mut self.pose;
        egui::Grid::new("label_face").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            ui.label("Angle").on_hover_text(if along { "The text's direction about the face's normal, from the way the vessel runs (0°: along it)" } else { "The text's direction about the face's normal, from a world axis (the surface here runs no way in particular)" });
            ui.horizontal(|ui| {
                held |= ui.add(egui::DragValue::new(&mut pose.angle_deg).speed(0.5).range(-180.0..=180.0).max_decimals(1).suffix("°").update_while_editing(false)).dragged();
                if ui.small_button("⟲").on_hover_text("5° counter-clockwise, seen from outside").clicked() {
                    pose.angle_deg = wrap(pose.angle_deg + 5.0);
                }
                if ui.small_button("⟳").on_hover_text("5° clockwise").clicked() {
                    pose.angle_deg = wrap(pose.angle_deg - 5.0);
                }
                if ui.small_button("Flip").on_hover_text("Turn the text half a turn").clicked() {
                    pose.angle_deg = wrap(pose.angle_deg + 180.0);
                }
            });
            ui.end_row();
            ui.label("Tilt, top").on_hover_text("The face turned about the text's line: positive tips its top edge out from the surface");
            held |= ui.add(egui::DragValue::new(&mut pose.tilt_deg[0]).speed(0.5).range(-max..=max).max_decimals(1).suffix("°").update_while_editing(false)).dragged();
            ui.end_row();
            ui.label("Tilt, end").on_hover_text("The face turned about the line across the text: positive tips the text's end out from the surface");
            held |= ui.add(egui::DragValue::new(&mut pose.tilt_deg[1]).speed(0.5).range(-max..=max).max_decimals(1).suffix("°").update_while_editing(false)).dragged();
            ui.end_row();
            ui.label("Offset").on_hover_text("The face moved along its normal from the clicked point: positive out of the wall (the plate fills more), negative into it (the wall is cut down to it)");
            held |= ui.add(egui::DragValue::new(&mut pose.offset).speed(0.02).range(-1e3..=1e3).min_decimals(1).max_decimals(2).suffix(" mm").update_while_editing(false)).dragged();
            ui.end_row();
        });
        ui.horizontal_wrapped(|ui| {
            if along && ui.button("Along the vessel").on_hover_text("The text along the way the vessel runs, the way round that reads better in the view").clicked() {
                if let Some(a) = self.upright(cx, true) {
                    self.pose.angle_deg = a;
                }
            }
            if ui.button("Upright in the view").on_hover_text("The text's letters upright as the object is seen now").clicked() {
                if let Some(a) = self.upright(cx, false) {
                    self.pose.angle_deg = a;
                }
            }
            if ui.button("Through the point").on_hover_text("No tilt and no offset: the face through the clicked point, square to the surface").clicked() {
                self.pose.tilt_deg = [0.0; 2];
                self.pose.offset = 0.0;
            }
        });
        held
    }
}

impl Tool for LabelTool {
    fn name(&self) -> &'static str {
        "Text Label"
    }

    fn settings(&self) -> Option<serde_json::Value> {
        use polymix_workspace::agent::vec3;
        let p = &self.params;
        let combine = match self.combine {
            Combine::Boolean => "boolean",
            Combine::Append => "append",
            Combine::NewObject => "new_object",
        };
        let relief = match p.relief {
            LabelRelief::Raised => "raised",
            LabelRelief::Engraved => "engraved",
        };
        Some(serde_json::json!({
            "center_mm": self.center.map(|c| vec3(c.to_array(), 5)),
            "angle_deg": self.pose.angle_deg,
            "tilt_top_deg": self.pose.tilt_deg[0],
            "tilt_end_deg": self.pose.tilt_deg[1],
            "offset_mm": self.pose.offset,
            "text": self.text,
            "letter_height_mm": p.letter_height, "relief": relief, "depth_mm": p.depth, "margin_mm": p.margin,
            "combine": combine,
        }))
    }

    fn settings_schema(&self) -> Option<serde_json::Value> {
        let mm = |about: &str| serde_json::json!({"type": "number", "exclusiveMinimum": 0, "description": about});
        let tilt = |about: &str| serde_json::json!({"type": "number", "minimum": -LabelPose::MAX_TILT, "maximum": LabelPose::MAX_TILT, "description": about});
        Some(serde_json::json!({"type": "object", "properties": {
            "center_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "The clicked point the face goes through (moved onto the nearest point of the surface); null: not placed"},
            "angle_deg": {"type": "number", "minimum": -180, "maximum": 180, "description": "The text's direction about the face's normal from the way the vessel runs at the point (0 along it), counter-clockwise seen from outside; from a world axis where the surface runs no way in particular"},
            "tilt_top_deg": tilt("The face turned about the text's line (positive: its top edge out from the surface)"),
            "tilt_end_deg": tilt("The face turned about the line across the text (positive: its end out from the surface)"),
            "offset_mm": {"type": "number", "description": "The face moved along its normal from the point: positive out of the wall (filled up to it), negative into it (cut down to it)"},
            "text": {"type": "string", "description": "The label's text: capitals, digits and - . + / : (lower case is drawn as capitals); line breaks start new lines"},
            "letter_height_mm": mm("The capital letters' height"),
            "relief": {"type": "string", "enum": ["raised", "engraved"], "description": "raised: the letters stand off the face; engraved: they are cut into it"},
            "depth_mm": mm("How far the letters stand off the face or are cut into it"),
            "margin_mm": {"type": "number", "minimum": 0, "description": "The face's border round the text"},
            "combine": {"type": "string", "enum": ["boolean", "append", "new_object"], "description": "boolean: the face cut and filled into the object, the letters on it (needs a closed object); append: the label as a separate shell of the object, the object not cut; new_object: the label as an object of its own"},
        }}))
    }

    fn set_settings(&mut self, changes: &serde_json::Value, cx: &mut ToolCx) -> Result<(), String> {
        let mut v = self.settings().unwrap_or_default();
        merge_settings(&mut v, changes)?;
        self.accepting = false;
        let a = Args(&v);
        let positive = |k: &str| a.f64(k).and_then(|x| if x > 0.0 && x.is_finite() { Ok(x) } else { Err(format!("{k} must be positive")) });
        let margin = a.f64("margin_mm")?;
        if !(margin >= 0.0 && margin.is_finite()) {
            return Err("margin_mm must be 0 or more".into());
        }
        let relief = match v["relief"].as_str() {
            Some("raised") => LabelRelief::Raised,
            Some("engraved") => LabelRelief::Engraved,
            _ => return Err("relief must be raised or engraved".into()),
        };
        let tilt = |k: &str| a.f64(k).and_then(|x| if x.abs() <= LabelPose::MAX_TILT { Ok(x) } else { Err(format!("{k} must be between −{0} and {0}", LabelPose::MAX_TILT)) });
        let (angle, offset) = (a.f64("angle_deg")?, a.f64("offset_mm")?);
        if !angle.is_finite() || !offset.is_finite() {
            return Err("angle_deg and offset_mm must be numbers".into());
        }
        self.pose = LabelPose { angle_deg: wrap(angle), tilt_deg: [tilt("tilt_top_deg")?, tilt("tilt_end_deg")?], offset };
        self.params = LabelParams { letter_height: positive("letter_height_mm")?, depth: positive("depth_mm")?, relief, margin };
        self.text = v["text"].as_str().ok_or("text must be a string")?.to_string();
        self.center = match a.opt_point("center_mm") {
            Some(p) => Some(self.bvh.nearest(&self.source, DVec3::from_array(p), f64::INFINITY).map(|h| h.point).ok_or("the object has no surface")?),
            None => None,
        };
        self.combine = match v["combine"].as_str() {
            Some("boolean") => Combine::Boolean,
            Some("append") => Combine::Append,
            Some("new_object") => Combine::NewObject,
            _ => return Err("combine must be boolean, append or new_object".into()),
        };
        self.refresh(cx);
        Ok(())
    }

    fn state(&self, _scene: &Scene) -> serde_json::Value {
        use polymix_workspace::agent::{round, vec3};
        let mut j = serde_json::json!({
            "object": self.object,
            "placed": self.center.is_some(),
            "notes": self.notes().into_iter().map(|n| n.0).collect::<Vec<_>>(),
            "preview_ready": self.current_mesh().is_some(),
            "result_ready": matches!(self.current_made(), Some(Ok(_))),
            "working_out_result": self.job.is_some(),
            "accepting": self.accepting,
            "error": self.error,
            "next": if self.center.is_none() { "place (as clicking the object does), then accept (mesh_tool accept)" } else { "accept (mesh_tool accept) to make the label" },
        });
        if let Some(p) = self.current_plan() {
            j["point_mm"] = vec3(p.anchor.to_array(), 4);
            j["face_center_mm"] = vec3(p.origin.to_array(), 4);
            j["face_normal"] = vec3(p.axis.to_array(), 5);
            j["surface_normal"] = vec3(p.normal.to_array(), 5);
            j["text_along"] = vec3(p.along.to_array(), 5);
            j["text_up"] = vec3(p.across.to_array(), 5);
            j["angle_from"] = if p.follows_surface { "the way the vessel runs" } else { "a world axis" }.into();
            j["face_mm"] = serde_json::json!([round(p.size.0, 3), round(p.size.1, 3)]);
            j["text_mm"] = serde_json::json!([round(p.text_size.x, 3), round(p.text_size.y, 3)]);
            j["filled_up_to_mm"] = round(p.fill, 3).into();
            j["cut_down_by_mm"] = round(p.cut, 3).into();
            j["wall_left_mm"] = p.wall_left.map(|w| round(w, 3)).into();
            j["overhang_fraction"] = round(p.overhang, 3).into();
            j["triangles"] = self.current_mesh().map(|m| m.triangle_count()).into();
        }
        j
    }

    fn actions(&self) -> Vec<Action> {
        use serde_json::json;
        vec![
            Action::new("place", "Put the label at the surface point nearest `at` (as clicking the object does; the first time it is turned to read upright in the view)", json!({"at": arg::point("A point on or near the object's surface, mm")})).required(&["at"]),
            Action::new("turn", "Turn the text about the face's normal by `deg` degrees (counter-clockwise seen from outside)", json!({"deg": arg::number("Degrees")})).required(&["deg"]),
            Action::plain("flip", "Turn the text half a turn"),
            Action::plain("upright", "Turn the text upright in the view"),
            Action::plain("along_vessel", "Turn the text along the way the vessel runs, the way round that reads better in the view"),
            Action::plain("through_point", "No tilt and no offset: the face through the clicked point, square to the surface"),
        ]
    }

    fn act(&mut self, action: &str, args: &serde_json::Value, cx: &mut ToolCx) -> Result<String, String> {
        let a = Args(args);
        self.accepting = false;
        let r = match action {
            "place" => {
                let p = a.point("at")?;
                let at = self.bvh.nearest(&self.source, DVec3::from_array(p), f64::INFINITY).map(|h| h.point).ok_or("the object has no surface")?;
                self.place(at, cx);
                Ok("Label placed".to_string())
            }
            "turn" => {
                self.pose.angle_deg = wrap(self.pose.angle_deg + a.f64("deg")?);
                Ok(format!("The text is at {:.1}°", self.pose.angle_deg))
            }
            "flip" => {
                self.pose.angle_deg = wrap(self.pose.angle_deg + 180.0);
                Ok(format!("The text is at {:.1}°", self.pose.angle_deg))
            }
            "upright" | "along_vessel" => {
                self.pose.angle_deg = self.upright(cx, action == "along_vessel").ok_or("place the label first")?;
                Ok(format!("The text is at {:.1}°", self.pose.angle_deg))
            }
            "through_point" => {
                self.pose.tilt_deg = [0.0; 2];
                self.pose.offset = 0.0;
                Ok("The face goes through the clicked point".into())
            }
            _ => return Err(format!("Text Label has no action {action}")),
        };
        self.refresh(cx);
        r
    }

    fn panel(&mut self, ui: &mut egui::Ui, cx: &mut ToolCx) -> ToolOutcome {
        ui_util::section(ui, "Text Label");
        if self.object.is_none() {
            ui.label("No active object.");
            return if ui.button("Close").clicked() { ToolOutcome::Close } else { ToolOutcome::Continue };
        }
        if self.poll(cx) {
            return ToolOutcome::Close;
        }
        let accepting = self.accepting;
        ui.small(if self.center.is_none() {
            "Type the text, then click the object where the label goes: its face goes through that point."
        } else {
            "Drag the text line's ends to turn it; drag the centre (or click elsewhere) to move the label."
        });
        ui.add_enabled_ui(!accepting, |ui| {
            let text_held = self.text_ui(ui);
            let face_held = self.face_ui(ui, cx);
            self.panel_held = text_held || face_held;
            ui.add_space(4.0);
            egui::ComboBox::from_label("Combine mode")
                .selected_text(match self.combine {
                    Combine::Boolean => "Boolean",
                    Combine::Append => "Append",
                    Combine::NewObject => "New Object",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.combine, Combine::Boolean, "Boolean").on_hover_text("Cut and fill the face into the object, the letters on it (needs a closed object)");
                    ui.selectable_value(&mut self.combine, Combine::Append, "Append").on_hover_text("Add the label to the object as a separate shell (the object is not cut)");
                    ui.selectable_value(&mut self.combine, Combine::NewObject, "New Object").on_hover_text("The label as an object of its own");
                });
        });
        self.refresh(cx);
        if let Some(p) = self.current_plan() {
            ui.small(format!("Face {:.1} × {:.1} mm.", p.size.0, p.size.1));
            if p.fill > 0.01 {
                ui.small(format!("Filled up to {:.2} mm under the face.", p.fill));
            }
            if p.cut > 0.0 {
                let left = p.wall_left.map(|w| format!(", {w:.2} mm of wall left under it")).unwrap_or_default();
                ui.small(format!("The wall is cut down by up to {:.2} mm to the face{left}.", p.cut));
            }
            if self.combine == Combine::Boolean && p.ok() && self.job.is_some() {
                ui.horizontal(|ui| {
                    polymix_workspace::spinner(ui);
                    ui.small("Working out the object with the label…");
                });
            }
        }
        for (note, serious) in self.notes() {
            let colour = if serious { egui::Color32::from_rgb(240, 110, 90) } else { egui::Color32::from_rgb(230, 170, 70) };
            ui.colored_label(colour, format!("The label: {note}"));
        }
        if let Some(e) = &self.error {
            ui.colored_label(egui::Color32::from_rgb(240, 110, 90), e);
        }
        if accepting {
            ui.horizontal(|ui| {
                polymix_workspace::spinner(ui);
                ui.label("Making the label…");
            });
        }
        let blocked = self.center.is_none() || self.notes().iter().any(|n| n.1);
        let (accept, cancel) = ui_util::accept_cancel(ui, !accepting && !blocked);
        if accept {
            self.commit(cx);
        }
        if cancel {
            return ToolOutcome::Close;
        }
        ToolOutcome::Continue
    }

    fn pointer(&mut self, input: &PointerInput, cx: &mut ToolCx) {
        let Some(pos) = input.pos else { return };
        if self.accepting {
            return;
        }
        if input.pressed {
            self.pressed_at = Some(pos);
            self.drag = self.handle_at(cx, pos);
        }
        if input.down {
            match self.drag {
                Some(Drag::Center) => {
                    if let Some((_, hit)) = cx.pick(pos, self.object) {
                        self.center = Some(hit.point);
                    }
                }
                Some(Drag::End(e)) => {
                    if let Some(a) = self.angle_at(cx, pos, e) {
                        self.pose.angle_deg = a;
                    }
                }
                None => {}
            }
        }
        if input.released {
            let clicked = self.pressed_at.take().is_some_and(|p| p.distance(pos) < 5.0);
            if self.drag.take().is_none() && clicked {
                if let Some((_, hit)) = cx.pick(pos, self.object) {
                    self.place(hit.point, cx);
                }
            }
        }
        self.refresh(cx);
    }

    fn overlay(&mut self, ov: &mut Overlay, _cx: &mut ToolCx) {
        let Some(spec) = self.spec() else { return };
        let Some((s, Ok(p))) = &self.plan else { return };
        let stale = *s != spec;
        let serious = self.notes().iter().any(|n| n.1);
        let colour = if serious {
            Vec4::new(1.0, 0.35, 0.3, 1.0)
        } else if !self.notes().is_empty() {
            Vec4::new(1.0, 0.65, 0.25, 1.0)
        } else {
            Vec4::new(0.35, 0.65, 0.95, if stale { 0.5 } else { 0.9 })
        };
        let text_colour = if serious { colour } else { Vec4::new(1.0, 0.85, 0.2, 1.0) };
        let loop_lines = |ov: &mut Overlay, pts: &[DVec3], c: Vec4| {
            for k in 0..pts.len() {
                ov.line(pts[k], pts[(k + 1) % pts.len()], c);
            }
        };
        loop_lines(ov, &p.corners(), colour);
        loop_lines(ov, &p.footprint(), colour);
        for l in p.text_outlines() {
            loop_lines(ov, &l, text_colour);
        }
    }

    fn paint(&mut self, painter: &egui::Painter, cx: &mut ToolCx) {
        let Some(p) = self.any_plan() else { return };
        let outline = egui::Stroke::new(1.5, egui::Color32::from_gray(20));
        let fill = |d: Drag| if self.drag == Some(d) { ui_util::ACCENT } else { egui::Color32::from_rgb(90, 160, 230) };
        if let Some(c) = cx.project(p.top_center()) {
            painter.circle(c, 6.0, fill(Drag::Center), outline);
        }
        let (a, b) = p.ends();
        for (e, q) in [a, b].into_iter().enumerate() {
            if let Some(q) = cx.project(q) {
                // The text's end larger than its start: the way it reads.
                let side = if e == 1 { 12.0 } else { 9.0 };
                painter.rect(egui::Rect::from_center_size(q, egui::vec2(side, side)), 1.0, fill(Drag::End(e)), outline, egui::StrokeKind::Middle);
            }
        }
    }

    fn preview(&self) -> Option<(ObjectId, &Mesh)> {
        Some((self.object?, self.preview.as_ref()?))
    }

    fn accept(&mut self, cx: &mut ToolCx) -> bool {
        if !self.accepting && !self.commit(cx) {
            return false;
        }
        // At once if the object with the label is ready.
        self.poll(cx)
    }

    fn busy(&self) -> Option<(String, f32)> {
        self.accepting.then(|| ("Text Label".to_string(), self.job.as_ref().map_or(1.0, |(_, _, j)| j.progress())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hollow vessel (an open tube along x of radius 3, thickened outward to 4.5) seen
    /// from above (+z), with the tool open on it.
    fn with_tool(test: impl FnOnce(&mut LabelTool, &mut ToolCx, ObjectId)) {
        let points: Vec<DVec3> = (0..=120).map(|k| DVec3::new(-15.0 + 0.25 * k as f64, 0.0, 0.0)).collect();
        let tube = mm_core::primitives::tube_along(&points, &vec![3.0; points.len()], 48);
        let shell = mm_edit::thicken(&tube, &mm_edit::ThickenParams { thickness: 1.5, ..Default::default() }, None).unwrap().mesh;
        let mut scene = Scene::default();
        let id = scene.add("vessel", shell);
        scene.active = Some(id);
        let mut camera = crate::camera::Camera::default();
        camera.look_along(-DVec3::Z);
        camera.focus(&scene.bounds().expanded(5.0));
        let (mut history, mut status, ctx) = (History::default(), String::new(), egui::Context::default());
        let vp = Viewport { rect: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)) };
        let mut cx = ToolCx { scene: &mut scene, history: &mut history, camera: &mut camera, status: &mut status, egui: &ctx, vp, brush_scroll: crate::navigation::BrushScroll::Shift };
        let mut t = LabelTool::new(&mut cx);
        t.set_settings(&serde_json::json!({"text": "R1", "letter_height_mm": 3.0, "depth_mm": 0.6, "margin_mm": 1.0}), &mut cx).unwrap();
        test(&mut t, &mut cx, id);
    }

    /// Draw the panel until it closes the tool (or `frames` run out). True if it closed.
    fn run_panel(t: &mut LabelTool, cx: &mut ToolCx, frames: usize) -> bool {
        let ctx = cx.egui.clone();
        for _ in 0..frames {
            let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 1200.0))), ..Default::default() };
            let mut closed = false;
            // The frame's texture changes are not shown anywhere: dropped on purpose.
            ctx.run_ui(raw, |ui| closed = matches!(t.panel(ui, cx), ToolOutcome::Close)).textures_delta.clear();
            if closed {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        false
    }

    /// Draw the panel until the object with the label is worked out.
    fn until_made(t: &mut LabelTool, cx: &mut ToolCx) {
        for _ in 0..30_000 {
            if t.current_made().is_some() {
                return;
            }
            assert!(!run_panel(t, cx, 1));
        }
        panic!("never worked out");
    }

    fn press(pos: egui::Pos2) -> PointerInput {
        PointerInput { pos: Some(pos), pressed: true, down: true, ..Default::default() }
    }
    fn hold(pos: egui::Pos2) -> PointerInput {
        PointerInput { pos: Some(pos), down: true, ..Default::default() }
    }
    fn release(pos: egui::Pos2) -> PointerInput {
        PointerInput { pos: Some(pos), released: true, ..Default::default() }
    }

    #[test]
    fn a_click_puts_the_face_through_the_point_reading_along_the_vessel_and_its_ends_turn_it() {
        with_tool(|t, cx, _| {
            assert!(t.preview.is_none() && t.center.is_none());
            let at = cx.project(DVec3::new(2.0, 0.0, 4.5)).unwrap();
            t.pointer(&press(at), cx);
            t.pointer(&release(at), cx);
            let c = t.center.expect("placed");
            assert!(c.distance(DVec3::new(2.0, 0.0, 4.5)) < 0.1, "on the vessel's top: {c}");
            let plan = t.current_plan().unwrap().clone();
            assert_eq!(plan.origin, plan.anchor, "the face through the clicked point");
            // Along the vessel, reading left to right and upright in the view.
            assert!(plan.along.dot(cx.camera.right()) > 0.99, "along: {}", plan.along);
            assert!(plan.across.dot(cx.camera.up()) > 0.99, "up: {}", plan.across);
            assert!(t.current_mesh().is_some() && t.preview.is_some(), "built and shown");
            // Drag the text's end round to point up the screen: the text turns about the face's
            // normal (reading up), nothing is built until it is let go.
            let key = t.preview_key;
            let (_, end) = plan.ends();
            let from = cx.project(end).unwrap();
            t.pointer(&press(from), cx);
            assert_eq!(t.drag, Some(Drag::End(1)));
            let to = cx.project(c + cx.camera.up() * 4.0).unwrap();
            t.pointer(&hold(to), cx);
            assert!(t.preview_key == key, "nothing built while dragging");
            t.pointer(&release(to), cx);
            assert!(t.current_plan().unwrap().along.dot(cx.camera.up()) > 0.99, "{}", t.current_plan().unwrap().along);
            assert!(t.preview_key != key, "built when let go");
            // Flipped, it reads down; upright, across again.
            t.act("flip", &serde_json::json!({}), cx).unwrap();
            assert!(t.current_plan().unwrap().along.dot(cx.camera.up()) < -0.99);
            t.act("upright", &serde_json::json!({}), cx).unwrap();
            assert!(t.current_plan().unwrap().across.dot(cx.camera.up()) > 0.99);
            // Drag the centre along the vessel.
            let from = cx.project(t.current_plan().unwrap().top_center()).unwrap();
            t.pointer(&press(from), cx);
            assert_eq!(t.drag, Some(Drag::Center));
            let to = cx.project(DVec3::new(-5.0, 0.0, 4.5)).unwrap();
            t.pointer(&hold(to), cx);
            t.pointer(&release(to), cx);
            assert!(t.center.unwrap().distance(DVec3::new(-5.0, 0.0, 4.5)) < 0.3, "{}", t.center.unwrap());
        });
    }

    #[test]
    fn the_object_with_the_label_is_shown_when_ready_and_accept_uses_it() {
        with_tool(|t, cx, id| {
            assert!(!t.accept(cx) && t.error.is_some(), "nothing to accept before the label is placed");
            t.act("place", &serde_json::json!({"at": [0.0, 0.0, 6.0]}), cx).unwrap();
            // Sunk into the wall: cut down to the face.
            t.set_settings(&serde_json::json!({"offset_mm": -0.4}), cx).unwrap();
            let state = t.state(cx.scene);
            assert_eq!(state["preview_ready"], true, "{state}");
            assert!(state["notes"].as_array().unwrap().is_empty(), "{state}");
            assert!((state["cut_down_by_mm"].as_f64().unwrap() - 0.4).abs() < 0.02, "{state}");
            until_made(t, cx);
            let made = match t.current_made() {
                Some(Ok(m)) => m.mesh.clone(),
                other => panic!("{:?}", other.map(|r| r.as_ref().err())),
            };
            assert!(std::ptr::eq(t.preview.as_ref().unwrap(), t.preview.as_ref().unwrap()) && t.preview.as_ref().unwrap().triangle_count() == made.triangle_count(), "the preview shows it");
            assert!(t.busy().is_none(), "working it out does not hold the view");
            // Accept: at once, with what was worked out.
            assert!(t.accept(cx), "made at once");
            assert_eq!(cx.history.labels().0, vec!["Text Label"]);
            let o = cx.scene.get(id).unwrap();
            assert!(Arc::ptr_eq(&o.mesh, &made) || o.mesh.triangle_count() == made.triangle_count());
            assert!(o.mesh.is_closed());
            assert_eq!(mm_core::topology::connected_components(&o.mesh).len(), 1, "one piece");
            let names: Vec<&String> = o.group_names.values().collect();
            assert!(names.contains(&&"label_1".to_string()) && names.contains(&&"label_1_text".to_string()), "{names:?}");
            assert!(cx.status.starts_with("Text Label: made"), "{}", cx.status);
        });
    }

    #[test]
    fn accept_before_it_is_worked_out_waits_for_it() {
        with_tool(|t, cx, id| {
            t.set_settings(&serde_json::json!({"combine": "append"}), cx).unwrap();
            t.act("place", &serde_json::json!({"at": [0.0, 0.0, 6.0]}), cx).unwrap();
            assert!(t.job.is_none(), "appended, nothing worked out before Accept");
            let before = cx.scene.get(id).unwrap().mesh.triangle_count();
            if !t.accept(cx) {
                assert!(t.busy().is_some());
                assert!(run_panel(t, cx, 30_000), "the tool closes once it is done");
            }
            let o = cx.scene.get(id).unwrap();
            assert!(o.mesh.triangle_count() > before);
            assert_eq!(mm_core::topology::connected_components(&o.mesh).len(), 2, "a separate shell");
        });
    }

    #[test]
    fn a_face_cut_too_deep_or_text_the_font_cannot_draw_blocks_accept() {
        with_tool(|t, cx, _| {
            t.act("place", &serde_json::json!({"at": [0.0, 0.0, 6.0]}), cx).unwrap();
            t.set_settings(&serde_json::json!({"text": "R1 ✓"}), cx).unwrap();
            let state = t.state(cx.scene);
            assert!(state["notes"][0].as_str().unwrap().contains("no ✓"), "{state}");
            assert!(!t.accept(cx) && t.error.as_deref().is_some_and(|e| e.contains("no ✓")), "{:?}", t.error);
            // Sunk through most of the 1.5 mm wall.
            t.set_settings(&serde_json::json!({"text": "R1", "offset_mm": -1.0}), cx).unwrap();
            assert!(t.state(cx.scene)["notes"][0].as_str().unwrap().contains("through the wall"), "{}", t.state(cx.scene));
            assert!(!t.accept(cx));
            t.act("through_point", &serde_json::json!({}), cx).unwrap();
            assert_eq!(t.state(cx.scene)["preview_ready"], true);
            // Tilted: still through the point at its centre.
            t.set_settings(&serde_json::json!({"tilt_top_deg": 15.0}), cx).unwrap();
            let p = t.current_plan().unwrap();
            assert!(p.ok() && (p.axis.dot(p.normal) - 15f64.to_radians().cos()).abs() < 1e-9);
            assert!(t.set_settings(&serde_json::json!({"tilt_end_deg": 75.0}), cx).is_err());
        });
    }

    #[test]
    fn settings_round_trip() {
        with_tool(|t, cx, _| {
            t.act("place", &serde_json::json!({"at": [0.0, 0.0, 6.0]}), cx).unwrap();
            t.act("turn", &serde_json::json!({"deg": 200.0}), cx).unwrap();
            assert!(t.pose.angle_deg > -180.0 && t.pose.angle_deg <= 180.0, "{}", t.pose.angle_deg);
            t.set_settings(&serde_json::json!({"tilt_top_deg": 5.0, "offset_mm": 0.3}), cx).unwrap();
            let s = t.settings().unwrap();
            t.set_settings(&s, cx).unwrap();
            assert_eq!(t.settings().unwrap(), s, "unchanged");
            assert!(t.set_settings(&serde_json::json!({"relief": "embossed"}), cx).is_err());
            assert!(t.set_settings(&serde_json::json!({"margin_mm": -1.0}), cx).is_err());
            t.set_settings(&serde_json::json!({"center_mm": null}), cx).unwrap();
            assert!(t.center.is_none() && t.preview.is_none());
        });
    }
}

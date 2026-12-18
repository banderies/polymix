//! Point Pairs (Edit > Point Pairs): move and turn the active object so points clicked on it
//! land on matching points Shift+clicked on another object (landmark registration). The k-th
//! point on the object goes with the k-th on the other; the fit is the least-squares one over
//! the pairs (Kabsch, with an even scale when asked), previewed as points are added. Three
//! pairs or more that are not in a line also turn it; one or two only move it.

use super::*;
use crate::ui_util;
use glam::{DMat3, DQuat};
use std::sync::Arc;

/// The least-squares fit of point pairs: `x ↦ scale · rotation · x + translation`.
#[derive(Clone, Debug, PartialEq)]
pub struct PairFit {
    pub rotation: DQuat,
    pub scale: f64,
    pub translation: DVec3,
    /// Turned as well as moved (three pairs or more, not in a line).
    pub turned: bool,
    /// How far each pair's points are apart after the fit, mm.
    pub residuals: Vec<f64>,
    pub rms: f64,
}

impl PairFit {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        self.rotation * x * self.scale + self.translation
    }

    pub fn invert(&self, y: DVec3) -> DVec3 {
        self.rotation.inverse() * ((y - self.translation) / self.scale)
    }
}

/// The fit taking `moving[k]` onto `fixed[k]` (the pairs both lists have), `None` with no
/// pair. With fewer than three pairs, or pairs in a line, only a move (no turn, no scale).
pub fn fit_pairs(moving: &[DVec3], fixed: &[DVec3], scale: bool) -> Option<PairFit> {
    let n = moving.len().min(fixed.len());
    if n == 0 {
        return None;
    }
    let (a, b) = (&moving[..n], &fixed[..n]);
    let ca = a.iter().sum::<DVec3>() / n as f64;
    let cb = b.iter().sum::<DVec3>() / n as f64;
    // The spread of the moving points: in a line when its second axis is next to nothing.
    let mut cov = [[0.0; 3]; 3];
    for p in a {
        let d = *p - ca;
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, c) in row.iter_mut().enumerate() {
                *c += d[i] * d[j];
            }
        }
    }
    let (vals, _) = mm_core::linalg::sym_eigen3(cov);
    let mut sorted = vals;
    sorted.sort_by(f64::total_cmp);
    let turned = n >= 3 && sorted[1] > 1e-9 * sorted[2].max(1e-300) && sorted[2] > 0.0;
    let (rotation, s) = if turned {
        let m = a.iter().zip(b).fold(DMat3::ZERO, |acc, (p, q)| {
            let (p, q) = (*p - ca, *q - cb);
            acc + DMat3::from_cols(q * p.x, q * p.y, q * p.z)
        });
        let r = DQuat::from_mat3(&mm_core::linalg::closest_rotation(m)).normalize();
        let s = if scale {
            let num: f64 = a.iter().zip(b).map(|(p, q)| (*q - cb).dot(r * (*p - ca))).sum();
            let den: f64 = a.iter().map(|p| (*p - ca).length_squared()).sum();
            if den > 0.0 && num > 0.0 { num / den } else { 1.0 }
        } else {
            1.0
        };
        (r, s)
    } else {
        (DQuat::IDENTITY, 1.0)
    };
    let mut f = PairFit { rotation, scale: s, translation: cb - rotation * ca * s, turned, residuals: Vec::new(), rms: 0.0 };
    f.residuals = a.iter().zip(b).map(|(p, q)| (f.apply(*p) - *q).length()).collect();
    f.rms = (f.residuals.iter().map(|r| r * r).sum::<f64>() / n as f64).sqrt();
    Some(f)
}

pub struct PointPairsTool {
    object: Option<ObjectId>,
    name: String,
    source: Arc<Mesh>,
    bvh: Arc<mm_core::Bvh>,
    frame: DQuat,
    /// Points on the object (its coordinates when the tool opened) and on the other objects.
    moving: Vec<DVec3>,
    fixed: Vec<DVec3>,
    /// The order points were added in (true: on the object), for Undo last point.
    added: Vec<bool>,
    scale: bool,
    fit: Option<PairFit>,
    preview: Option<Mesh>,
    pressed_at: Option<egui::Pos2>,
}

const MOVING: egui::Color32 = egui::Color32::from_rgb(240, 150, 60);
const FIXED: egui::Color32 = egui::Color32::from_rgb(90, 180, 240);

impl PointPairsTool {
    pub fn new(cx: &mut ToolCx) -> Self {
        let empty = || (None, String::new(), Arc::new(Mesh::new()), Arc::new(mm_core::Bvh::build(&Mesh::new())), DQuat::IDENTITY);
        let (object, name, source, bvh, frame) = match cx.scene.active.and_then(|id| cx.scene.get_mut(id)) {
            Some(o) => (Some(o.id), o.name.clone(), o.mesh.clone(), o.bvh(), o.frame),
            None => empty(),
        };
        Self { object, name, source, bvh, frame, moving: Vec::new(), fixed: Vec::new(), added: Vec::new(), scale: false, fit: None, preview: None, pressed_at: None }
    }

    fn rebuild(&mut self) {
        self.fit = fit_pairs(&self.moving, &self.fixed, self.scale);
        match &self.fit {
            Some(f) => {
                let mut m = self.preview.take().unwrap_or_else(|| (*self.source).clone());
                transform_from(&mut m, &self.source, |p| f.apply(p));
                self.preview = Some(m);
            }
            None => self.preview = None,
        }
    }

    /// Where a point of the object (as it was) shows now.
    fn shown(&self, p: DVec3) -> DVec3 {
        self.fit.as_ref().map_or(p, |f| f.apply(p))
    }

    /// The object's point under `pos`, as shown, in its coordinates when the tool opened.
    fn pick_moving(&self, cx: &ToolCx, pos: egui::Pos2) -> Option<DVec3> {
        let ray = cx.ray_at(pos);
        let ray = match &self.fit {
            Some(f) => Ray::new(f.invert(ray.origin), f.rotation.inverse() * ray.dir),
            None => ray,
        };
        self.bvh.raycast(&self.source, &ray).map(|h| h.point)
    }

    /// The nearest point under `pos` on another visible object.
    fn pick_fixed(&self, cx: &mut ToolCx, pos: egui::Pos2) -> Option<DVec3> {
        let ids: Vec<ObjectId> = cx.scene.objects.iter().filter(|o| o.visible && Some(o.id) != self.object).map(|o| o.id).collect();
        ids.into_iter().filter_map(|id| cx.pick(pos, Some(id)).map(|(_, h)| h)).min_by(|a, b| a.t.total_cmp(&b.t)).map(|h| h.point)
    }

    fn add(&mut self, on_object: bool, p: DVec3) {
        if on_object { &mut self.moving } else { &mut self.fixed }.push(p);
        self.added.push(on_object);
        self.rebuild();
    }

    fn undo_point(&mut self) {
        if let Some(on_object) = self.added.pop() {
            if on_object { &mut self.moving } else { &mut self.fixed }.pop();
            self.rebuild();
        }
    }

    /// Take out pair `k` (either point of it that there is).
    fn remove_pair(&mut self, k: usize) {
        for (list, on_object) in [(&mut self.moving, true), (&mut self.fixed, false)] {
            if k < list.len() {
                list.remove(k);
                // The latest addition of that list goes from the order (the order of the rest
                // is kept).
                if let Some(i) = self.added.iter().rposition(|&a| a == on_object) {
                    self.added.remove(i);
                }
            }
        }
        self.rebuild();
    }

    fn clear(&mut self) {
        self.moving.clear();
        self.fixed.clear();
        self.added.clear();
        self.rebuild();
    }

    fn commit(&mut self, cx: &mut ToolCx) -> bool {
        let (Some(id), Some(f)) = (self.object, self.fit.clone()) else { return true };
        if !cx.scene.get(id).is_some_and(|o| Arc::ptr_eq(&o.mesh, &self.source)) {
            *cx.status = "Point Pairs cancelled: the object changed while the tool was open.".into();
            return true;
        }
        let Some(m) = self.preview.take() else { return true };
        cx.history.push("Point Pairs", cx.scene);
        if let Some(o) = cx.scene.get_mut(id) {
            let sel = o.selection.clone();
            o.mesh = Arc::new(m);
            o.frame = (f.rotation * self.frame).normalize();
            o.selection = sel;
            o.touch_selection();
            // Pivots ride along with the object.
            for p in &mut o.pivots {
                p.position = f.apply(p.position);
                p.frame = (f.rotation * p.frame).normalize();
            }
        }
        *cx.status = format!("Point Pairs: {} moved by {} pairs, {} apart (RMS)", self.name, f.residuals.len(), mm(f.rms));
        true
    }

    /// The pairs for agents and the copy text: each pair's points (as shown) and how far apart.
    fn pairs_json(&self) -> serde_json::Value {
        use polymix_workspace::agent::vec3;
        let n = self.moving.len().max(self.fixed.len());
        (0..n)
            .map(|k| {
                serde_json::json!({
                    "pair": k + 1,
                    "on_object_mm": self.moving.get(k).map(|p| vec3(self.shown(*p).to_array(), 3)),
                    "on_fixed_mm": self.fixed.get(k).map(|p| vec3(p.to_array(), 3)),
                    "apart_mm": self.fit.as_ref().and_then(|f| f.residuals.get(k)).map(|r| (r * 1000.0).round() / 1000.0),
                })
            })
            .collect()
    }
}

fn mm(x: f64) -> String {
    if x < 0.1 { format!("{:.3} mm", x) } else { format!("{:.2} mm", x) }
}

impl Tool for PointPairsTool {
    fn name(&self) -> &'static str {
        "Point Pairs"
    }

    fn panel(&mut self, ui: &mut egui::Ui, cx: &mut ToolCx) -> ToolOutcome {
        ui_util::section(ui, "Point Pairs");
        if self.object.is_none() {
            ui.label("No active object: select the object to move first.");
            return if ui.button("Close").clicked() { ToolOutcome::Close } else { ToolOutcome::Continue };
        }
        ui.label(egui::RichText::new(format!("Moving {}", self.name)).strong());
        ui.small("Click a point on it, then Shift+click the same place on the other object, which stays put; repeat, spread apart. The 1st point on each goes with the 1st, and so on. Three pairs or more also turn it; one or two only move it.");
        if ui.checkbox(&mut self.scale, "Scale it evenly too").on_hover_text("Also scale it by one factor (rigid + scale). Off: only moved and turned").changed() {
            self.rebuild();
        }
        let n = self.moving.len().max(self.fixed.len());
        let mut remove = None;
        if n > 0 {
            egui::Grid::new("point_pairs").num_columns(4).spacing([10.0, 2.0]).show(ui, |ui| {
                ui.weak("Pair");
                ui.weak("Points");
                ui.weak("Apart");
                ui.weak("");
                ui.end_row();
                for k in 0..n {
                    ui.label((k + 1).to_string());
                    ui.horizontal(|ui| {
                        ui.colored_label(if k < self.moving.len() { MOVING } else { egui::Color32::GRAY }, if k < self.moving.len() { "● on it" } else { "○ on it" });
                        ui.colored_label(if k < self.fixed.len() { FIXED } else { egui::Color32::GRAY }, if k < self.fixed.len() { "● fixed" } else { "○ fixed" });
                    });
                    match self.fit.as_ref().and_then(|f| f.residuals.get(k)) {
                        Some(r) => ui.label(mm(*r)),
                        None => ui.weak("–"),
                    };
                    if ui.small_button("×").on_hover_text("Take this pair out").clicked() {
                        remove = Some(k);
                    }
                    ui.end_row();
                }
            });
        }
        if let Some(k) = remove {
            self.remove_pair(k);
        }
        match &self.fit {
            Some(f) => {
                let mut s = format!("{} apart (RMS) over {} pair{}", mm(f.rms), f.residuals.len(), if f.residuals.len() == 1 { "" } else { "s" });
                if !f.turned {
                    s += ": only moved (three pairs not in a line also turn it)";
                } else if self.scale {
                    s += &format!(", scaled × {:.4}", f.scale);
                }
                ui.label(s);
            }
            None => {
                ui.weak("No pair yet.");
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.added.is_empty(), egui::Button::new("Undo last point")).on_hover_text("⌫").clicked() {
                self.undo_point();
            }
            if ui.add_enabled(!self.added.is_empty(), egui::Button::new("Clear")).clicked() {
                self.clear();
            }
        });
        ui.small("Edit → Align To Target then fits it by the whole surface.");
        let (accept, cancel) = ui_util::accept_cancel(ui, self.fit.is_some());
        if accept && self.commit(cx) {
            return ToolOutcome::Close;
        }
        if cancel {
            return ToolOutcome::Close;
        }
        ToolOutcome::Continue
    }

    fn pointer(&mut self, input: &PointerInput, cx: &mut ToolCx) {
        let Some(pos) = input.pos else { return };
        if input.pressed {
            self.pressed_at = Some(pos);
        }
        if input.released {
            let clicked = self.pressed_at.take().is_some_and(|p| p.distance(pos) < 5.0);
            if !clicked {
                return;
            }
            if input.shift {
                match self.pick_fixed(cx, pos) {
                    Some(p) => self.add(false, p),
                    None => *cx.status = "Shift+click a point on another object (the fixed one)".into(),
                }
            } else {
                match self.pick_moving(cx, pos) {
                    Some(p) => self.add(true, p),
                    None => *cx.status = format!("Click a point on {} (Shift+click for the fixed object)", self.name),
                }
            }
        }
    }

    fn paint(&mut self, painter: &egui::Painter, cx: &mut ToolCx) {
        let n = self.moving.len().max(self.fixed.len());
        let font = egui::FontId::proportional(12.0);
        let shown: Vec<Option<egui::Pos2>> = self.moving.iter().map(|p| cx.project(self.shown(*p))).collect();
        let fixed: Vec<Option<egui::Pos2>> = self.fixed.iter().map(|p| cx.project(*p)).collect();
        for k in 0..n {
            if let (Some(Some(a)), Some(Some(b))) = (shown.get(k), fixed.get(k)) {
                painter.line_segment([*a, *b], egui::Stroke::new(1.5, egui::Color32::from_white_alpha(200)));
            }
        }
        for (points, colour) in [(&shown, MOVING), (&fixed, FIXED)] {
            for (k, p) in points.iter().enumerate() {
                let Some(p) = *p else { continue };
                painter.circle(p, 5.0, colour, egui::Stroke::new(1.5, egui::Color32::BLACK));
                painter.text(p + egui::vec2(7.0, -7.0), egui::Align2::LEFT_BOTTOM, (k + 1).to_string(), font.clone(), colour);
            }
        }
    }

    fn preview(&self) -> Option<(ObjectId, &Mesh)> {
        Some((self.object?, self.preview.as_ref()?))
    }

    fn keys(&mut self, input: &egui::InputState, _cx: &mut ToolCx) -> bool {
        if input.key_pressed(egui::Key::Backspace) && !self.added.is_empty() {
            self.undo_point();
            return true;
        }
        false
    }

    fn accept(&mut self, cx: &mut ToolCx) -> bool {
        self.fit.is_some() && self.commit(cx)
    }

    /// Test scripts: `pair:x,y,z,x,y,z` adds a pair as the agents' add_pair does.
    fn script(&mut self, cmd: &str, cx: &mut ToolCx) {
        let Some(rest) = cmd.strip_prefix("pair:") else { return };
        let v: Vec<f64> = rest.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if let [a, b, c, d, e, f] = v[..] {
            if let Err(err) = self.act("add_pair", &serde_json::json!({"on_object": [a, b, c], "on_fixed": [d, e, f]}), cx) {
                *cx.status = err;
            }
        }
    }

    fn copy_text(&self) -> Option<String> {
        let f = self.fit.as_ref()?;
        let rows: Vec<String> = f.residuals.iter().enumerate().map(|(k, r)| format!("{}\t{r:.3}", k + 1)).collect();
        Some(format!("pair\tapart (mm)\n{}\nRMS\t{:.3}", rows.join("\n"), f.rms))
    }

    fn settings(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"scale": self.scale}))
    }

    fn settings_schema(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"type": "object", "properties": {
            "scale": {"type": "boolean", "description": "Also scale the object evenly (rigid + scale); off: only moved and turned"},
        }}))
    }

    fn set_settings(&mut self, changes: &serde_json::Value, _cx: &mut ToolCx) -> Result<(), String> {
        let mut v = self.settings().unwrap_or_default();
        merge_settings(&mut v, changes)?;
        self.scale = Args(&v).opt_bool("scale").unwrap_or(false);
        self.rebuild();
        Ok(())
    }

    fn state(&self, _scene: &Scene) -> serde_json::Value {
        serde_json::json!({
            "object": self.object,
            "pairs": self.pairs_json(),
            "rms_mm": self.fit.as_ref().map(|f| (f.rms * 1000.0).round() / 1000.0),
            "turned": self.fit.as_ref().map(|f| f.turned),
            "scale_factor": self.fit.as_ref().map(|f| f.scale),
            "next": if self.fit.is_some() { "accept (mesh_tool accept) to move the object, or add more pairs" } else { "add_pair: a point on the object and the same place on the other object" },
        })
    }

    fn actions(&self) -> Vec<Action> {
        use serde_json::json;
        vec![
            Action::new(
                "add_pair",
                "Add a pair: the object's surface point nearest `on_object` (its position before this tool moves it) and the surface point of another visible object nearest `on_fixed`",
                json!({"on_object": arg::point("A point on or near the object, mm"), "on_fixed": arg::point("The same place on another object, mm")}),
            )
            .required(&["on_object", "on_fixed"]),
            Action::new("remove_pair", "Take a pair out", json!({"pair": arg::integer("Pair number (1 = first)")})).required(&["pair"]),
            Action::plain("clear", "Take every pair out"),
        ]
    }

    fn act(&mut self, action: &str, args: &serde_json::Value, cx: &mut ToolCx) -> Result<String, String> {
        let a = Args(args);
        match action {
            "add_pair" => {
                let at = DVec3::from_array(a.point("on_object")?);
                let on = self.bvh.nearest(&self.source, at, f64::INFINITY).ok_or("the object has no surface")?.point;
                let to = DVec3::from_array(a.point("on_fixed")?);
                let mut best: Option<(f64, DVec3)> = None;
                for o in cx.scene.objects.iter_mut().filter(|o| o.visible && Some(o.id) != self.object) {
                    let bvh = o.bvh();
                    if let Some(h) = bvh.nearest(&o.mesh, to, f64::INFINITY) {
                        if best.is_none_or(|b| h.dist_sq < b.0) {
                            best = Some((h.dist_sq, h.point));
                        }
                    }
                }
                let (_, fixed) = best.ok_or("there is no other visible object")?;
                // Pairs are matched by order: a point without its partner goes first.
                let k = self.moving.len().min(self.fixed.len());
                if self.moving.len() != self.fixed.len() {
                    self.moving.truncate(k);
                    self.fixed.truncate(k);
                    self.added = (0..k).flat_map(|_| [true, false]).collect();
                }
                self.add(true, on);
                self.add(false, fixed);
            }
            "remove_pair" => {
                let k = a.usize("pair")?;
                if !(1..=self.moving.len().max(self.fixed.len())).contains(&k) {
                    return Err(format!("there is no pair {k}"));
                }
                self.remove_pair(k - 1);
            }
            "clear" => self.clear(),
            _ => return Err(format!("Point Pairs has no action {action}")),
        }
        Ok(match &self.fit {
            Some(f) => format!("{} pair(s), {} apart (RMS){}", f.residuals.len(), mm(f.rms), if f.turned { "" } else { "; only moved so far" }),
            None => "No pair".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mm_core::primitives;

    fn turn() -> (DQuat, DVec3) {
        (DQuat::from_euler(glam::EulerRot::XYZ, 0.3, -0.2, 0.5), DVec3::new(12.0, -4.0, 7.5))
    }

    #[test]
    fn a_turn_and_shift_are_recovered_from_three_pairs_or_more() {
        let (r, t) = turn();
        let a = [DVec3::new(0.0, 0.0, 0.0), DVec3::new(10.0, 0.0, 0.0), DVec3::new(0.0, 8.0, 1.0), DVec3::new(3.0, 2.0, 9.0)];
        let b: Vec<DVec3> = a.iter().map(|p| r * *p + t).collect();
        for n in [3, 4] {
            let f = fit_pairs(&a[..n], &b[..n], false).unwrap();
            assert!(f.turned && f.rms < 1e-9, "{f:?}");
            assert!(f.rotation.angle_between(r) < 1e-9 && (f.translation - t).length() < 1e-9);
            assert!((f.invert(f.apply(a[1])) - a[1]).length() < 1e-9);
        }
        // With a scale, only when asked.
        let c: Vec<DVec3> = a.iter().map(|p| r * *p * 1.05 + t).collect();
        let f = fit_pairs(&a, &c, true).unwrap();
        assert!((f.scale - 1.05).abs() < 1e-9 && f.rms < 1e-9);
        let f = fit_pairs(&a, &c, false).unwrap();
        assert!(f.scale == 1.0 && f.rms > 0.05);
        // Noise: the least-squares fit, each pair a little apart.
        let noisy: Vec<DVec3> = b.iter().enumerate().map(|(k, p)| *p + DVec3::new(0.1, -0.1, 0.05) * if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let f = fit_pairs(&a, &noisy, false).unwrap();
        assert!(f.rms > 0.0 && f.rms < 0.2 && f.rotation.angle_between(r) < 0.02, "{f:?}");
    }

    #[test]
    fn fewer_than_three_pairs_or_a_line_only_move() {
        let a = [DVec3::ZERO, DVec3::X * 5.0, DVec3::X * 9.0];
        let b: Vec<DVec3> = a.iter().map(|p| DQuat::from_rotation_z(0.4) * *p + DVec3::Y).collect();
        for n in [1, 2, 3] {
            let f = fit_pairs(&a[..n], &b[..n], true).unwrap();
            assert!(!f.turned && f.rotation == DQuat::IDENTITY && f.scale == 1.0, "{n}: {f:?}");
            let ca = a[..n].iter().sum::<DVec3>() / n as f64;
            let cb = b[..n].iter().sum::<DVec3>() / n as f64;
            assert!((f.apply(ca) - cb).length() < 1e-9, "the middles meet");
        }
        assert!(fit_pairs(&a, &[], false).is_none());
    }

    /// A ball (moving) and a copy turned and moved (fixed), with the tool open on the ball.
    fn with_tool(test: impl FnOnce(&mut PointPairsTool, &mut ToolCx, ObjectId)) {
        let mut scene = Scene::default();
        let mut ball = primitives::icosphere(10.0, 3);
        // Not round: points on it are told apart.
        ball.transform(|p| DVec3::new(p.x * 1.6, p.y, p.z * 0.7));
        let (r, t) = turn();
        let mut target = ball.clone();
        target.transform(|p| r * p + t);
        scene.add("fixed", target);
        let id = scene.add("moving", ball);
        scene.active = Some(id);
        let mut camera = crate::camera::Camera::default();
        camera.focus(&scene.bounds());
        let (mut history, mut status, ctx) = (History::default(), String::new(), egui::Context::default());
        let vp = Viewport { rect: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)) };
        let mut cx = ToolCx { scene: &mut scene, history: &mut history, camera: &mut camera, status: &mut status, egui: &ctx, vp, brush_scroll: crate::navigation::BrushScroll::Shift };
        let mut t = PointPairsTool::new(&mut cx);
        test(&mut t, &mut cx, id);
    }

    #[test]
    fn pairs_added_by_agents_move_the_object_onto_the_other_and_undo() {
        with_tool(|t, cx, id| {
            let (r, tr) = turn();
            let on = [DVec3::new(16.0, 0.0, 0.0), DVec3::new(0.0, 10.0, 0.0), DVec3::new(0.0, 0.0, 7.0), DVec3::new(-16.0, 0.0, 0.0)];
            for p in on {
                t.act("add_pair", &serde_json::json!({"on_object": p.to_array(), "on_fixed": (r * p + tr).to_array()}), cx).unwrap();
            }
            let f = t.fit.clone().unwrap();
            assert!(f.turned && f.rms < 0.05, "{f:?}");
            assert_eq!(t.state(cx.scene)["pairs"].as_array().unwrap().len(), 4);
            // Undo last point leaves three pairs and a fourth point on the object.
            t.undo_point();
            assert_eq!((t.moving.len(), t.fixed.len()), (4, 3));
            t.remove_pair(3);
            assert_eq!((t.moving.len(), t.fixed.len()), (3, 3));
            assert!(t.accept(cx));
            let o = cx.scene.get(id).unwrap();
            let p = o.mesh.vertex(o.mesh.vertex_ids().next().unwrap());
            let q = cx.scene.objects.iter().find(|o| o.name == "fixed").unwrap();
            let q = q.mesh.vertex(q.mesh.vertex_ids().next().unwrap());
            assert!((p - q).length() < 0.05, "the object lies on the other: {p} vs {q}");
            assert_eq!(cx.history.undo_label(), Some("Point Pairs"));
            assert!(cx.status.contains("3 pairs"), "{}", cx.status);
        });
    }

    #[test]
    fn a_scan_2_mesh_moved_by_point_pairs_gives_its_placement() {
        use crate::scan_place::{flip_zy_matrix, placement, track, FromScan};
        use polymix_segmentation::MeshOrigin;
        with_tool(|t, cx, id| {
            // The ball is scan 2's mesh, the fixed one scan 1's, both arrived unmoved.
            let lps = glam::DMat4::from_scale(DVec3::new(-1.0, -1.0, 1.0));
            let pair = ["mri".to_string(), "cbct".to_string()];
            for o in cx.scene.objects.iter_mut() {
                let scan = if o.id == id { 2 } else { 1 };
                let origin = MeshOrigin { scan, scans: pair.clone(), made: lps, save_dir: None };
                o.from_scan = Some(FromScan::new(origin, flip_zy_matrix(), o.mesh.clone()));
            }
            let (r, tr) = turn();
            for p in [DVec3::new(16.0, 0.0, 0.0), DVec3::new(0.0, 10.0, 0.0), DVec3::new(0.0, 0.0, 7.0)] {
                t.act("add_pair", &serde_json::json!({"on_object": p.to_array(), "on_fixed": (r * p + tr).to_array()}), cx).unwrap();
            }
            assert!(t.accept(cx));
            track(cx.scene);
            let p = placement(cx.scene, id).unwrap();
            // Scan 2's world → scene → (the move) → scene → scan 1's world.
            let scene = flip_zy_matrix() * lps;
            let expected = scene.inverse() * glam::DMat4::from_rotation_translation(r, tr) * scene;
            assert!(p.pose.abs_diff_eq(expected, 0.01), "{:?} vs {expected:?}", p.pose);
        });
    }
}

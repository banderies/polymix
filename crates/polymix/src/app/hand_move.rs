//! Moving the active object with the 3D mouse: while a key (M unless changed) or a 3D mouse
//! button given to it is held, the cap moves and turns the object, all six ways at once,
//! instead of the view. Letting go keeps it as one undo step; Esc puts it back.
//!
//! While it is held the object is only drawn moved (its mesh is not touched), so it stays
//! fluid on large models. With Transform open its own preview is moved instead.

use super::*;
use crate::link::Affine;
use crate::spacemouse::Motion;
use glam::{DMat3, DMat4, DQuat};

/// Preferences → 3D mouse → Move the object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct HandSettings {
    /// The key that moves the object while held (`None`: only a 3D mouse button does).
    pub key: Option<Key>,
    /// Share of the view's orbit and pan speeds the object moves at.
    pub speed: f32,
    /// Meshes from the same scan that lie alike move along.
    pub along: bool,
}

pub(super) const HAND_SPEED: std::ops::RangeInclusive<f32> = 0.02..=2.0;

impl Default for HandSettings {
    fn default() -> Self {
        Self { key: Some(Key::M), speed: 0.35, along: true }
    }
}

impl HandSettings {
    pub fn to_pref(self) -> String {
        format!("{} {} {}", self.key.map_or("none", |k| k.name()), self.speed, self.along as u8)
    }

    pub fn from_pref(s: &str) -> Option<Self> {
        let f: Vec<&str> = s.split_whitespace().collect();
        let [key, speed, along] = f[..] else { return None };
        let key = if key == "none" { None } else { Some(Key::from_name(key)?) };
        let speed = speed.parse::<f32>().ok().filter(|v| v.is_finite())?.clamp(*HAND_SPEED.start(), *HAND_SPEED.end());
        Some(Self { key, speed, along: along == "1" })
    }
}

/// What the cap moves while the key is held.
#[derive(Clone, Debug, PartialEq)]
enum Holding {
    /// These objects (the active one first), drawn moved.
    Objects(Vec<ObjectId>),
    /// The open tool's preview (Transform).
    Tool,
    /// Nothing: why is in the status line. Also after Esc, until it is let go.
    Nothing,
}

pub(super) struct HandMove {
    holding: Holding,
    turn: DQuat,
    shift: DVec3,
    /// What the move going on turns about, where it is now.
    centre: DVec3,
}

impl HandMove {
    fn matrix(&self) -> DMat4 {
        DMat4::from_rotation_translation(self.turn, self.shift)
    }

    /// The objects drawn moved, and how.
    pub fn moved(&self) -> Vec<(ObjectId, DMat4)> {
        match &self.holding {
            Holding::Objects(ids) => ids.iter().map(|&id| (id, self.matrix())).collect(),
            _ => Vec::new(),
        }
    }
}

/// The step `dt` seconds of cap `motion` moves an object by, as seen: pushed right it goes
/// right on the screen, pulled up it comes nearer, turned it turns with the cap about `centre`
/// (at `speed` times the view's speeds, a push covering the same share of the view at every
/// zoom). `x ↦ centre + turn (x − centre) + shift`.
pub(super) fn step(camera: &Camera, motion: Motion, s: &spacemouse::Settings, speed: f32, dt: f64, centre: DVec3) -> (DQuat, DVec3) {
    let (right, up, back) = (camera.right(), camera.up(), -camera.forward());
    // (`first`: the axes' place among the settings' six.)
    let view = |v: [f32; 3], first: usize| {
        let [x, y, z] = [0, 1, 2].map(|i| if s.invert[first + i] { -v[i] as f64 } else { v[i] as f64 });
        right * x + up * y + back * z
    };
    let depth = (centre - camera.eye()).dot(camera.forward());
    let height = if camera.orthographic || depth <= 0.0 { camera.pixel_size_at_target(1.0) } else { 2.0 * depth * (camera.fov_y * 0.5).tan() };
    let shift = if s.lock_translation { DVec3::ZERO } else { view(motion.t, 0) * height * spacemouse::PAN_RATE * (s.pan_speed * speed) as f64 * dt };
    let turn = if s.lock_rotation { DQuat::IDENTITY } else { DQuat::from_scaled_axis(view(motion.r, 3) * spacemouse::ORBIT_RATE * (s.orbit_speed * speed) as f64 * dt) };
    (turn, shift)
}

impl MeshWorkspace {
    /// The key or a 3D mouse button for moving the object is held. (It does not start in the
    /// middle of a drag, nor while typing.)
    pub(super) fn holding_object(&self, ctx: &egui::Context) -> bool {
        if self.assembly_mode || self.hand_key_capture || self.space_key_capture.is_some() {
            return false;
        }
        let (_, buttons) = self.space.raw();
        let button = self.space_buttons.iter().any(|(b, a)| *a == spacemouse::ButtonAction::MoveObject && *b < 32 && buttons & (1 << b) != 0);
        let typing = ctx.egui_wants_keyboard_input();
        let (key, dragging) = ctx.input(|i| (self.hand_cfg.key.is_some_and(|k| i.key_down(k)) && !i.modifiers.command && !typing, i.pointer.any_down()));
        (key || button || self.script_hold) && (self.hand.is_some() || !dragging)
    }

    /// The key went down: what the cap moves until it is let go.
    fn take_hold(&mut self) -> HandMove {
        let none = |why: String| (Holding::Nothing, why);
        let (holding, said) = match self.scene.active() {
            None => none("Select the object to move first".into()),
            Some(o) if !o.visible => none(format!("{} is hidden: show it to move it", o.name)),
            Some(o) if self.tools.last().is_some_and(|t| t.can_move_by()) => (Holding::Tool, format!("The 3D mouse moves {}", o.name)),
            Some(o) => match self.tools.iter().find(|t| !t.survives_scene_change()) {
                Some(t) => none(format!("Accept or cancel {} first, then move {} with the 3D mouse", t.name(), o.name)),
                None => {
                    let along = if self.hand_cfg.along { crate::scan_place::lying_with(&self.scene, o.id, None) } else { Vec::new() };
                    let more = if along.is_empty() { String::new() } else { format!(" and {} more of its scan's meshes", along.len()) };
                    let said = format!("The 3D mouse moves {}{more}: let go to keep it, Esc to put it back", o.name);
                    (Holding::Objects(std::iter::once(o.id).chain(along).collect()), said)
                }
            },
        };
        self.status = said;
        self.space_moving = false;
        HandMove { holding, turn: DQuat::IDENTITY, shift: DVec3::ZERO, centre: DVec3::ZERO }
    }

    /// Move the held object for `dt` seconds of cap `motion`; true if it moved.
    pub(super) fn hand_motion(&mut self, motion: Motion, dt: f64, vp: Viewport) -> bool {
        let mut hand = match self.hand.take() {
            Some(h) => h,
            None => {
                crate::scan_place::track(&mut self.scene);
                self.take_hold()
            }
        };
        let moving = !motion.is_zero() && hand.holding != Holding::Nothing;
        if moving {
            if !self.space_moving {
                // Where the object is now: what is in view of it to turn about.
                let at = match hand.holding {
                    Holding::Tool => self.tools.last().map_or(DMat4::IDENTITY, |t| t.moved_by()),
                    _ => hand.matrix(),
                };
                hand.centre = self.hand_centre(at, vp);
            }
            let (turn, shift) = step(&self.camera, motion, &self.space_cfg, self.hand_cfg.speed, dt, hand.centre);
            // x ↦ turn x + by.
            let by = hand.centre - turn * hand.centre + shift;
            hand.centre += shift;
            match hand.holding {
                Holding::Tool => {
                    if let Some(t) = self.tools.last_mut() {
                        t.move_by(turn, by);
                    }
                }
                _ => {
                    hand.turn = (turn * hand.turn).normalize();
                    hand.shift = turn * hand.shift + by;
                    if let Some(o) = self.scene.active() {
                        let map = Affine { m: DMat3::from_quat(hand.turn), t: hand.shift };
                        self.status = format!("{} moved {}: let go to keep it, Esc to put it back", o.name, crate::transforms::Parts::of(&map, o.bounds().center()).text());
                    }
                }
            }
            if self.space_cfg.show_centre && !self.space_cfg.lock_rotation {
                self.space_marker = Some((hand.centre, std::time::Instant::now()));
            }
        }
        self.space_moving = moving;
        self.hand = Some(hand);
        moving
    }

    /// What a move of the active object, now placed by `at`, turns about: its centre of mass,
    /// or, zoomed in on part of it, what is in view of it (see [`spacemouse::Centre`]).
    fn hand_centre(&mut self, at: DMat4, vp: Viewport) -> DVec3 {
        let in_view = match (self.space_cfg.centre, self.scene.active) {
            (spacemouse::Centre::View, Some(id)) => self.centre_in_view(vp, Some((id, at))),
            _ => None,
        };
        in_view.or_else(|| self.center_of_mass().map(|c| at.transform_point3(c))).unwrap_or(self.camera.target)
    }

    /// The key was let go (or the tab is left): the move is kept, as one undo step. The view
    /// then stays still until the cap has come to rest.
    pub(super) fn let_go(&mut self) {
        let Some(hand) = self.hand.take() else { return };
        self.space_moving = false;
        self.space_centre = None;
        self.space_wait_rest = true;
        let Holding::Objects(ids) = hand.holding else { return };
        let map = Affine { m: DMat3::from_quat(hand.turn), t: hand.shift };
        if map == Affine::IDENTITY || !ids.iter().any(|&id| self.scene.get(id).is_some()) {
            return;
        }
        self.history.push("Move by 3D mouse", &self.scene);
        let mut said = String::new();
        for &id in &ids {
            let Some(o) = self.scene.get_mut(id) else { continue };
            if said.is_empty() {
                said = format!("Moved {} {}", o.name, crate::transforms::Parts::of(&map, o.bounds().center()).text());
            }
            o.place_by(&map);
        }
        if ids.len() > 1 {
            said += &format!(", with {} more of its scan's meshes", ids.len() - 1);
        }
        self.status = said;
        // Told now, not with the next frame's changes: it is a transform of its own.
        self.sync_links(true, None);
    }

    /// Esc while it is held: the object goes back, and the cap moves nothing until it is let go.
    pub(super) fn drop_hold(&mut self) {
        if let Some(h) = self.hand.as_mut().filter(|h| matches!(h.holding, Holding::Objects(_))) {
            h.holding = Holding::Nothing;
            self.status = "Put back where it was".into();
        }
    }

    /// Preferences → 3D mouse → Move the object.
    pub(super) fn hand_settings_ui(&mut self, ui: &mut egui::Ui) {
        ui_util::section(ui, "Move the object");
        ui.small("While this key is held (Mesh tab), the 3D mouse moves and turns the active object instead of the view. A 3D mouse button can do the same: give it “Hold to move the object” below.");
        if self.hand_key_capture {
            let typed = ui.input(|i| i.events.iter().find_map(|e| if let egui::Event::Key { key, pressed: true, .. } = e { Some(*key) } else { None }));
            if let Some(key) = typed {
                if key != Key::Escape {
                    self.hand_cfg.key = Some(key);
                }
                self.hand_key_capture = false;
            }
        }
        ui.horizontal(|ui| {
            ui.label("Hold");
            let label = if self.hand_key_capture { "Type the key…".to_string() } else { self.hand_cfg.key.map_or("(no key)".into(), |k| k.symbol_or_name().to_string()) };
            if ui.selectable_label(self.hand_key_capture, label).on_hover_text("Click, then type the key to hold. One no tool uses is best: while it is held, other keys do nothing").clicked() {
                self.hand_key_capture = !self.hand_key_capture;
            }
            if self.hand_cfg.key.is_some() && ui.small_button("×").on_hover_text("No key").clicked() {
                self.hand_cfg.key = None;
            }
            if self.hand_cfg != HandSettings::default() && ui.small_button("Defaults").clicked() {
                self.hand_cfg = HandSettings::default();
            }
        });
        ui.add(egui::Slider::new(&mut self.hand_cfg.speed, HAND_SPEED).logarithmic(true).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)).custom_parser(|s| s.trim().trim_end_matches('%').parse::<f64>().ok().map(|v| v / 100.0)).text("of the view's speeds"))
            .on_hover_text("Lower for finer alignment");
        ui.checkbox(&mut self.hand_cfg.along, "Move its scan's other meshes along").on_hover_text("Meshes made in Segmentation from the same one of two scans, which lie as it does, stay together (so the scan's placement can go back to Segmentation)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::command::MeshCommand as C;
    use std::sync::Arc;

    const DT: f64 = 1.0 / 60.0;

    #[test]
    fn an_object_turns_and_moves_on_screen_as_the_view_makes_it_seem_to() {
        let settings = spacemouse::Settings { near_speed: 1.0, ..Default::default() };
        let mut cam = Camera { free_orbit: true, ..Default::default() };
        cam.look_along(DVec3::new(0.3, -0.5, -1.0));
        let centre = cam.target;
        let inverted = spacemouse::Settings { invert: [true, false, true, false, true, true], ..settings.clone() };
        let motions = [Motion { t: [0.0; 3], r: [0.7, -0.4, 0.9] }, Motion { t: [0.6, 0.0, 0.0], r: [0.0; 3] }, Motion { t: [0.0, -0.8, 0.0], r: [0.0; 3] }];
        for (m, settings) in motions.iter().flat_map(|m| [(*m, &settings), (*m, &inverted)]) {
            let mut turned = cam.clone();
            spacemouse::apply(&mut turned, m, settings, DT, 800.0, centre, None);
            let (turn, shift) = step(&cam, m, settings, 1.0, DT, centre);
            for q in [DVec3::new(1.0, 2.0, 0.5), DVec3::new(-2.0, 0.3, 1.0)] {
                let p = centre + q * cam.distance * 0.05;
                let object = cam.project(centre + turn * (p - centre) + shift, 1.3).unwrap();
                let view = turned.project(p, 1.3).unwrap();
                assert!((object - view).truncate().length() < 2e-4, "{m:?}: {object} {view}");
            }
        }
        // Pulled toward the viewer it comes nearer, along the line of sight.
        let (_, shift) = step(&cam, Motion { t: [0.0, 0.0, 1.0], r: [0.0; 3] }, &settings, 1.0, DT, centre);
        assert!(shift.normalize().dot(-cam.forward()) > 1.0 - 1e-9);
        let locked = spacemouse::Settings { lock_rotation: true, lock_translation: true, ..settings };
        assert_eq!(step(&cam, Motion { t: [1.0; 3], r: [1.0; 3] }, &locked, 1.0, DT, centre), (DQuat::IDENTITY, DVec3::ZERO));
    }

    fn all_six() -> Motion {
        Motion { t: [0.5, -0.2, 0.3], r: [0.3, 0.8, -0.4] }
    }

    #[test]
    fn holding_moves_the_object_not_the_view_and_letting_go_is_one_step() {
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let mut m = mm_core::primitives::icosphere(5.0, 3);
        m.transform(|p| p * DVec3::new(1.0, 2.0, 0.5));
        let id = ws.scene.add("CT", m);
        ws.execute(C::TrackTransforms(true), &ctx, vp).unwrap();
        ws.focus_scene();
        let (eye, before) = (ws.camera.eye(), ws.scene.get(id).unwrap().mesh.clone());
        for _ in 0..30 {
            assert!(ws.hand_motion(all_six(), DT, vp));
        }
        // Held: drawn moved, the mesh and the view untouched, nothing to undo yet.
        let drawn = ws.hand.as_ref().unwrap().moved();
        assert_eq!(drawn.len(), 1);
        assert!(Arc::ptr_eq(&before, &ws.scene.get(id).unwrap().mesh) && ws.camera.eye() == eye && !ws.history.can_undo());
        ws.let_go();
        let after = ws.scene.get(id).unwrap().mesh.clone();
        assert!(before.vertex_ids().all(|v| after.vertex(v).distance(drawn[0].1.transform_point3(before.vertex(v))) < 1e-9), "kept as it was drawn");
        assert!(after.vertex(0).distance(before.vertex(0)) > 0.1);
        assert_eq!(ws.history.labels().0, ["Move by 3D mouse"]);
        assert!(ws.space_wait_rest, "the view waits for the cap to rest");
        // It is in the Transforms browser, and goes out of it with undo.
        ws.sync_links(false, None);
        assert_eq!(ws.scene.transforms.steps.len(), 1);
        assert_eq!(ws.scene.transforms.steps[0].how, "Move by 3D mouse");
        ws.execute(C::Undo, &ctx, vp).unwrap();
        ws.sync_links(false, None);
        assert!(ws.scene.transforms.steps.is_empty() && Arc::ptr_eq(&before, &ws.scene.get(id).unwrap().mesh));
        // Esc puts it back; letting go then leaves no step. Nor does holding without moving.
        ws.hand_motion(all_six(), DT, vp);
        ws.drop_hold();
        assert!(!ws.hand_motion(all_six(), DT, vp) && ws.hand.as_ref().unwrap().moved().is_empty());
        ws.let_go();
        ws.hand_motion(Motion::default(), DT, vp);
        ws.let_go();
        assert!(!ws.history.can_undo());
    }

    #[test]
    fn transform_takes_the_move_and_other_tools_refuse_it() {
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let id = ws.scene.add("CT", mm_core::primitives::cube(10.0, 3));
        ws.focus_scene();
        let before = ws.scene.get(id).unwrap().mesh.clone();
        ws.execute(C::OpenTool("transform".into()), &ctx, vp).unwrap();
        for _ in 0..20 {
            ws.hand_motion(all_six(), DT, vp);
        }
        ws.let_go();
        assert!(!ws.history.can_undo(), "Transform's to accept");
        ws.execute(C::AcceptTool, &ctx, vp).unwrap();
        let after = ws.scene.get(id).unwrap().mesh.clone();
        assert!(crate::link::placement(&before, &after).is_some_and(|m| crate::transforms::Parts::of(&m, DVec3::ZERO).angle_deg > 1.0));
        ws.execute(C::OpenTool("remesh".into()), &ctx, vp).unwrap();
        assert!(!ws.hand_motion(all_six(), DT, vp));
        assert!(ws.status.contains("Accept or cancel Remesh first"), "{}", ws.status);
        ws.let_go();
        assert!(Arc::ptr_eq(&after, &ws.scene.get(id).unwrap().mesh));
    }

    #[test]
    fn with_transform_the_object_turns_about_where_it_is_now() {
        for then in [serde_json::json!({}), serde_json::json!({"space": "world"}), serde_json::json!({"space": "local"}), serde_json::json!({"scale": [1.0, 2.0, 1.0]})] {
            let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
            ws.scene.add("CT", mm_core::primitives::icosphere(10.0, 3));
            ws.focus_scene();
            // (Not about the part of it in view.)
            ws.space_cfg.centre = spacemouse::Centre::Object;
            ws.execute(C::OpenTool("transform".into()), &ctx, vp).unwrap();
            ws.execute(C::ToolSettings(serde_json::json!({"translate_mm": [30.0, 0.0, 0.0]})), &ctx, vp).unwrap();
            ws.execute(C::ToolSettings(then.clone()), &ctx, vp).unwrap();
            for _ in 0..40 {
                ws.hand_motion(Motion { t: [0.0; 3], r: [0.3, 0.8, -0.4] }, DT, vp);
            }
            ws.execute(C::AcceptTool, &ctx, vp).unwrap();
            let at = ws.scene.active().unwrap().bounds().center();
            assert!(at.distance(DVec3::new(30.0, 0.0, 0.0)) < 0.5, "{then}: {at}");
        }
    }

    #[test]
    fn transform_opened_while_holding_starts_from_where_the_object_was_moved_to() {
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let id = ws.scene.add("CT", mm_core::primitives::icosphere(10.0, 3));
        ws.focus_scene();
        ws.hand_motion(all_six(), DT, vp);
        let moved = ws.hand.as_ref().unwrap().moved()[0].1;
        ws.switch_to(SwitchTo::Tool("transform".into()), &ctx, vp);
        ws.let_go();
        ws.execute(C::ToolSettings(serde_json::json!({"space": "world", "translate_mm": [30.0, 0.0, 0.0]})), &ctx, vp).unwrap();
        ws.execute(C::AcceptTool, &ctx, vp).unwrap();
        let at = ws.scene.get(id).unwrap().bounds().center();
        assert!(at.distance(moved.transform_point3(DVec3::ZERO) + DVec3::X * 30.0) < 0.05, "{at}: {}", ws.status);
    }

    #[test]
    fn a_step_is_put_back_with_what_an_open_tool_was_moving() {
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let id = ws.scene.add("CT", mm_core::primitives::icosphere(10.0, 3));
        ws.execute(C::TrackTransforms(true), &ctx, vp).unwrap();
        ws.focus_scene();
        let start = ws.scene.get(id).unwrap().mesh.vertex(3);
        ws.hand_motion(all_six(), 0.05, vp);
        ws.let_go();
        ws.execute(C::OpenTool("transform".into()), &ctx, vp).unwrap();
        ws.execute(C::ToolSettings(serde_json::json!({"translate_mm": [0.0, 30.0, 0.0]})), &ctx, vp).unwrap();
        ws.execute(C::PutBackBefore(0), &ctx, vp).unwrap();
        ws.sync_links(false, None);
        assert!(ws.scene.get(id).unwrap().mesh.vertex(3).distance(start) < 1e-9);
        let hows: Vec<&str> = ws.scene.transforms.steps.iter().map(|s| s.how.as_str()).collect();
        assert_eq!(hows, ["Move by 3D mouse", "Transform", "Put back before transform 1"]);
    }

    #[test]
    fn the_first_move_after_opening_a_project_is_recorded() {
        let dir = std::env::temp_dir().join(format!("polymix-first-move-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.polymix");
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let object = |m: mm_core::Mesh| crate::project::ProjectObject { name: "CT".into(), mesh: m, visible: true, color: glam::Vec4::ONE, material: 0, frame: DQuat::IDENTITY, group_names: Vec::new(), uvs: None, pivots: Vec::new(), texture: None, reference: false };
        crate::project::save(&path, &crate::project::Project { objects: vec![object(mm_core::primitives::icosphere(5.0, 2))], ..Default::default() }).unwrap();
        ws.execute(C::TrackTransforms(true), &ctx, vp).unwrap();
        ws.apply_project((crate::project::load(&path).unwrap(), Vec::new()), path);
        ws.scene.active = ws.scene.objects.first().map(|o| o.id);
        for n in 1..3 {
            ws.hand_motion(all_six(), 0.05, vp);
            ws.let_go();
            ws.sync_links(false, None);
            assert_eq!(ws.scene.transforms.steps.len(), n);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn steps_can_be_put_back_and_used_on_another_object() {
        let (mut ws, ctx, vp) = crate::app::command::tests::workspace();
        let a = ws.scene.add("a", mm_core::primitives::icosphere(5.0, 2));
        let b = ws.scene.add("b", mm_core::primitives::icosphere(5.0, 2));
        ws.execute(C::TrackTransforms(true), &ctx, vp).unwrap();
        ws.scene.active = Some(a);
        ws.focus_scene();
        let at = |ws: &MeshWorkspace, id| ws.scene.get(id).unwrap().mesh.vertex(3);
        let mut places = vec![at(&ws, a)];
        for _ in 0..3 {
            ws.hand_motion(all_six(), 0.05, vp);
            ws.let_go();
            ws.sync_links(false, None);
            places.push(at(&ws, a));
        }
        ws.execute(C::PutBackBefore(1), &ctx, vp).unwrap();
        ws.sync_links(false, None);
        assert!(at(&ws, a).distance(places[1]) < 1e-9);
        assert_eq!(ws.scene.transforms.steps.len(), 4, "itself a step");
        ws.execute(C::ApplyTransform { step: 0, to: b }, &ctx, vp).unwrap();
        assert!(at(&ws, b).distance(places[1]) < 1e-9);
        assert!(ws.execute(C::PutBackBefore(9), &ctx, vp).is_err());
    }

    #[test]
    fn settings_round_trip() {
        for s in [HandSettings::default(), HandSettings { key: None, speed: 0.1, along: false }] {
            assert_eq!(HandSettings::from_pref(&s.to_pref()), Some(s));
        }
        assert_eq!(HandSettings::from_pref("M x 1"), None);
        assert_eq!(HandSettings::from_pref("M 90 1").map(|s| s.speed), Some(2.0));
    }
}

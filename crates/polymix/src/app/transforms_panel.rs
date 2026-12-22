//! The Transforms browser, under the object browser (View → Track transforms): the moves,
//! turns and scales made to the objects, newest first (see [`crate::transforms`]).

use super::*;
use crate::transforms::{matrix_text, Parts};

impl MeshWorkspace {
    pub(super) fn track_transforms(&mut self, on: bool) {
        // What was moved until now, as it was tracked until now.
        self.sync_links(true, None);
        self.tracking = on;
        let (mesh, _) = self.scenes_mut();
        // From where the objects are now.
        crate::transforms::track(mesh, on, "");
    }

    /// Apply `map` to an object as one undo step.
    pub(super) fn place_object(&mut self, id: ObjectId, map: &crate::link::Affine, label: String, ctx: &egui::Context, vp: Viewport) -> Result<String, String> {
        if !self.accept_tools_for_command(ctx, vp) {
            return Err(self.status.clone());
        }
        // (An accepted tool's move is a transform of its own.)
        self.sync_links(true, None);
        let name = self.object(id)?.name.clone();
        self.history.push(label.clone(), &self.scene);
        if let Some(o) = self.scene.get_mut(id) {
            o.place_by(map);
        }
        self.scene_changed(ctx, vp);
        self.status = format!("{label}: {name}");
        Ok(self.status.clone())
    }

    /// The list's content.
    pub(super) fn transforms_panel(&mut self, ui: &mut egui::Ui, vp: Viewport) {
        let ctx = ui.ctx().clone();
        let mut run = None;
        let mut clear = false;
        let log = &self.scene.transforms;
        let active = self.scene.active();
        if let Some((o, (total, n, about))) = active.and_then(|o| Some((o, log.since(o.id, 0)?))) {
            let hint = format!("Its {n} transform(s) in the list, as one");
            ui.add(egui::Label::new(RichText::new(format!("{} in all", o.name)).strong()).truncate()).on_hover_text(&hint);
            ui.horizontal(|ui| {
                ui.label(Parts::of(&total, about).text()).on_hover_text(&hint);
                if ui.small_button("Copy").on_hover_text("Copy it as a 4×4 matrix (by rows, mm, in this scene's coordinates)").clicked() {
                    ctx.copy_text(matrix_text(&total));
                }
            });
            ui.separator();
        }
        if log.steps.is_empty() {
            ui.weak("Moves, turns and scales of the objects are listed here as they are made.");
            return;
        }
        for (k, s) in log.steps.iter().enumerate().rev() {
            ui.push_id(k, |ui| {
                let p = Parts::of(&s.map, s.about);
                let there = s.object.filter(|&id| self.scene.get(id).is_some());
                let name = there.and_then(|id| self.scene.get(id)).map_or(&s.name, |o| &o.name);
                let what = p.text();
                // The panel is as wide as the object browser: a long name gives way.
                let room = (ui.available_width() / 6.5) as usize;
                let title = RichText::new(format!("{}  {} · {what}", k + 1, shortened(name, room.saturating_sub(what.chars().count() + 6))));
                let title = if there.is_some() && there == self.scene.active { title.strong() } else { title };
                let r = egui::CollapsingHeader::new(title).id_salt("step").show(ui, |ui| {
                    ui.label(&s.how);
                    egui::Grid::new("parts").num_columns(2).show(ui, |ui| {
                        let v = |v: DVec3, d: usize| format!("{:.d$}, {:.d$}, {:.d$}", v.x, v.y, v.z);
                        ui.weak("Moved").on_hover_text("How far the object's middle went (mm)");
                        ui.label(v(p.shift, 2));
                        ui.end_row();
                        ui.weak("Turned");
                        ui.label(if p.angle_deg > 5e-4 { format!("{:.3}° about {}", p.angle_deg, v(p.axis, 3)) } else { "–".into() });
                        ui.end_row();
                        ui.weak("Scaled");
                        ui.label(format!("× {:.5}{}", p.scale, if p.uneven { " (unevenly)" } else { "" }));
                        ui.end_row();
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Copy matrix").on_hover_text("As a 4×4 matrix (by rows, mm, in this scene's coordinates)").clicked() {
                            ctx.copy_text(matrix_text(&s.map));
                        }
                        if let Some(id) = there {
                            if ui.small_button("Put back before").on_hover_text("Put the object back where it was before this transform, keeping edits of its shape made since (undoable)").clicked() {
                                run = Some((id, MeshCommand::PutBackBefore(k)));
                            }
                        }
                        if let Some(o) = active.filter(|o| Some(o.id) != there) {
                            if ui.small_button("Apply to active").on_hover_text(format!("Move {} by this transform too (undoable)", o.name)).clicked() {
                                run = Some((o.id, MeshCommand::ApplyTransform { step: k, to: o.id }));
                            }
                        }
                    });
                });
                r.header_response.on_hover_text(&s.how);
            });
        }
        ui.horizontal(|ui| {
            if ui.small_button("Copy all").on_hover_text("Every transform with its matrix, as text").clicked() {
                ctx.copy_text(log.text());
            }
            clear = ui.small_button("Clear").on_hover_text("Empty the list (the objects stay where they are; undoable)").clicked();
        });
        if clear {
            self.history.push("Clear transforms", &self.scene);
            self.scene.transforms.steps.clear();
        }
        if let Some((_, cmd)) = run {
            self.run(cmd, &ctx, vp);
        }
    }
}

/// `name` in at most `n` characters (no fewer than 7), its start and end kept: names of one
/// scan's or another's objects often differ only there.
fn shortened(name: &str, n: usize) -> String {
    let (len, n) = (name.chars().count(), n.max(7));
    if len <= n {
        return name.to_string();
    }
    let (head, tail) = (n / 2, n - n / 2 - 1);
    name.chars().take(head).chain(std::iter::once('…')).chain(name.chars().skip(len - tail)).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn long_names_keep_their_start_and_end() {
        use super::shortened;
        assert_eq!(shortened("sinuses · scan 2", 16), "sinuses · scan 2");
        assert_eq!(shortened("sinuses · scan 2", 9), "sinu…an 2");
        assert_eq!(shortened("sinuses · scan 2", 0), "sin…n 2");
        assert_eq!(shortened("", 0), "");
    }
}

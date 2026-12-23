//! The redesigns' layouts. Each arranges the same parts: the segments, the tools, the card of
//! the tool in use, and the sections for aligning, analysing and exporting.

use super::*;
use crate::segmentation::Status;
use crate::SegmentationWorkspace;
use egui::{Align, Layout, Panel, ScrollArea, UiBuilder};
use mm_volume::load::LoadedVolume;
use std::sync::Arc;

/// Tools offered when none is in use.
const STARTERS: [Effect; 4] = [Effect::Threshold, Effect::ThresholdGrow, Effect::GuidedVessel, Effect::Paint];
const ROW: f32 = 30.0;

impl SegmentationWorkspace {
    /// The strip that switches between the looks (only while they are being compared).
    pub(crate) fn look_strip(&mut self, ui: &mut Ui) {
        let before = self.look.look;
        Panel::top("segmentation.look").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.weak("Layout");
                for l in Look::ALL {
                    ui.selectable_value(&mut self.look.look, l, l.label()).on_hover_text(l.about());
                }
            });
        });
        if self.look.look != before {
            // The segment being renamed has its field in the other look.
            self.renaming = None;
        }
        self.look.look.set(ui.ctx());
    }

    /// Everything around the views, in the look chosen (not [`Look::Current`]).
    pub(crate) fn look_panels(&mut self, ui: &mut Ui) {
        let p = palette(ui.visuals().dark_mode);
        let frame = |x, y| egui::Frame::new().fill(p.panel).inner_margin(egui::Margin::symmetric(x, y));
        if self.look.follow(self.effect) {
            // These take the mouse from the tool just chosen, and may be on a tab not shown.
            self.vessels.placing = false;
            self.scans.move_tool = false;
        }
        Panel::top("segmentation.toolbar.look").frame(frame(8, 6)).show(ui, |ui| {
            apply_style(ui);
            self.look_toolbar(ui);
        });
        self.read_back();
        Panel::bottom("segmentation.status.look").frame(frame(8, 3)).show(ui, |ui| {
            apply_style(ui);
            self.status(ui);
        });
        match self.look.look {
            Look::Current => {}
            Look::Sections | Look::Stages => {
                Panel::left("segmentation.editor.look").frame(frame(8, 8)).resizable(true).default_size(360.0).min_size(330.0).show(ui, |ui| {
                    apply_style(ui);
                    pinned(ui, |ui| {
                        let Some(vol) = self.ready(ui) else { return };
                        self.look_history(ui);
                        if self.look.look == Look::Sections {
                            self.sections(ui, &vol);
                        } else {
                            self.stages(ui, &vol);
                        }
                    });
                });
            }
            Look::Workbench => {
                Panel::left("segmentation.rail").frame(frame(6, 8)).resizable(false).exact_size(76.0).show(ui, |ui| {
                    apply_style(ui);
                    let on = self.seg.is_some();
                    ui.add_enabled_ui(on, |ui| self.rail(ui));
                });
                Panel::left("segmentation.inspector").frame(frame(8, 8)).resizable(true).default_size(312.0).min_size(290.0).show(ui, |ui| {
                    apply_style(ui);
                    pinned(ui, |ui| {
                        let Some(vol) = self.ready(ui) else { return };
                        self.look_history(ui);
                        ScrollArea::vertical().id_salt("inspector").auto_shrink([false, false]).show(ui, |ui| self.tool_or_starters(ui, &vol));
                    });
                });
                Panel::right("segmentation.results").frame(frame(8, 8)).resizable(true).default_size(344.0).min_size(320.0).show(ui, |ui| {
                    apply_style(ui);
                    pinned(ui, |ui| {
                        let Some(vol) = self.volume.clone().filter(|_| self.seg.is_some()) else { return };
                        self.segment_list(ui, &vol);
                        ui.add_space(4.0);
                        // Segmenting has the left side: its tab is not among these. (B's
                        // comes back as it was.)
                        let segmenting = self.look.stage == Stage::Segment;
                        if segmenting {
                            self.look.stage = Stage::Analyze;
                        }
                        self.stage_tabs(ui, &Stage::ALL[1..]);
                        self.stage_body(ui);
                        if segmenting && self.look.stage == Stage::Analyze {
                            self.look.stage = Stage::Segment;
                        }
                    });
                });
            }
        }
    }

    /// The volume, once it can be segmented; says how to get there until then.
    fn ready(&self, ui: &mut Ui) -> Option<Arc<LoadedVolume>> {
        let vol = self.volume.clone().filter(|_| self.seg.is_some() && self.settings.is_some());
        if vol.is_none() {
            card(ui, |ui| {
                title(ui, "No image yet");
                ui.label("Select a volume in the Browser tab (⌘1) to segment it.");
            });
        }
        vol
    }

    /// Undo and redo, and what is running or was last done: at one height, so nothing below it
    /// moves (but an error, which is written out in full, also while something runs).
    fn look_history(&mut self, ui: &mut Ui) {
        let mut cancel = false;
        // (It may name a file saved before identifiers were hidden.)
        let message = self.message.as_ref().map(|(m, error)| ((self.pictures.mask)(m), *error));
        ui.horizontal(|ui| {
            ui.set_min_height(26.0);
            let idle = self.running.is_none();
            if let Some(seg) = &mut self.seg {
                if ui.add_enabled(idle && seg.can_undo(), egui::Button::new("⟲ Undo")).on_hover_text("Undo the last change to the segments (⌘Z)").clicked() {
                    seg.undo();
                }
                if ui.add_enabled(idle && seg.can_redo(), egui::Button::new("⟳ Redo")).on_hover_text("Redo the last change to the segments (⇧⌘Z)").clicked() {
                    seg.redo();
                }
            }
            if let Some(r) = &self.running {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    cancel = ui.button("Cancel").clicked();
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        polymix_workspace::spinner(ui);
                        ui.add(egui::Label::new(format!("{}…", r.what)).truncate());
                    });
                });
            } else if let Some((m, false)) = &message {
                // Up to two small lines beside the buttons; the tooltip has all of it.
                let mut job = egui::text::LayoutJob::simple(m.clone(), TextStyle::Small.resolve(ui.style()), colours(ui).hint, 0.0);
                job.wrap.max_rows = 2;
                ui.add(egui::Label::new(job).wrap()).on_hover_text(m);
            }
        });
        if let Some((m, true)) = &message {
            ui.colored_label(warn(ui), format!("⚠ {m}"));
        }
        if cancel {
            self.running = None;
            self.agent_op = false;
        }
        ui.add_space(2.0);
    }

    // ------------------------------------------------------------------ A

    fn sections(&mut self, ui: &mut Ui, vol: &Arc<LoadedVolume>) {
        ScrollArea::vertical().id_salt("sections").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 8.0;
            self.segment_list(ui, vol);
            // The tools; folded to a line while one is in use, so its card is right below.
            let id = egui::Id::NULL.with("segmentation.look.tools_open");
            let mut open = self.effect.is_none() || ui.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
            let before = self.effect;
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    title(ui, "Tools");
                    if self.effect.is_some() {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button(if open { "Show fewer" } else { "Change tool" }).clicked() {
                                open = !open;
                            }
                        });
                    }
                });
                if open {
                    for g in Group::ALL {
                        group_title(ui, g);
                        self.tool_grid(ui, Effect::LISTED.into_iter().filter(|e| e.group() == g));
                    }
                }
            });
            if self.effect != before {
                open = false;
            }
            ui.data_mut(|d| d.insert_temp(id, open && self.effect.is_some()));
            if let Some(e) = self.effect {
                self.effect_card(ui, vol, e);
            }
            self.scans_section(ui);
            self.statistics_section(ui);
            self.vessels_section(ui);
            self.compare_section(ui);
            self.measurements_section(ui);
            self.export_cards(ui);
        });
    }

    // ------------------------------------------------------------------ B

    fn stages(&mut self, ui: &mut Ui, vol: &Arc<LoadedVolume>) {
        self.segment_list(ui, vol);
        ui.add_space(2.0);
        self.stage_tabs(ui, &Stage::ALL);
        if self.look.stage != Stage::Segment {
            self.stage_body(ui);
            return;
        }
        ScrollArea::vertical().id_salt("stage.segment").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 8.0;
            card(ui, |ui| self.tool_picker(ui));
            if let Some(e) = self.effect {
                self.effect_card(ui, vol, e);
            } else {
                hint(ui, "Choose a tool: its steps open here, in order.");
            }
        });
    }

    /// The tools of one kind at a time, or those that match the search.
    /// While a tool is in use they shrink to icons, so its steps have the room.
    fn tool_picker(&mut self, ui: &mut Ui) {
        let small = self.effect.is_some();
        if small {
            self.look.find.clear();
        }
        if !small {
            self.tool_search(ui);
        }
        let needle = self.look.find.trim().to_lowercase();
        let mut shown = self.look.group.unwrap_or(Group::Image);
        let kinds = Group::ALL.len() as f32;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let w = ((ui.available_width() - 4.0 * (kinds - 1.0)) / kinds).floor();
            for g in Group::ALL {
                let on = needle.is_empty() && shown == g;
                let c = hue(ui, g);
                let r = tab(ui, on, short_label(g), c, egui::vec2(w, 26.0), c);
                if r.on_hover_text(format!("{}: {}", g.label(), g.hint())).clicked() {
                    shown = g;
                    self.look.group = Some(g);
                    self.look.find.clear();
                }
            }
        });
        let found: Vec<Effect> = Effect::LISTED.into_iter().filter(|e| if needle.is_empty() { e.group() == shown } else { e.label().to_lowercase().contains(&needle) || e.summary().to_lowercase().contains(&needle) }).collect();
        if found.is_empty() {
            hint(ui, "No tool with that in its name or description.");
        }
        let before = self.effect;
        if small {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for e in found {
                    self.choose_tool(ui, e, egui::vec2(32.0, 28.0), false);
                }
            });
        } else {
            self.tool_grid(ui, found.into_iter());
        }
        if self.effect != before {
            self.look.find.clear();
        }
    }

    fn tool_search(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            title(ui, "Tools");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.look.find).hint_text("Find a tool").desired_width(130.0));
            });
        });
    }

    // ------------------------------------------------------------------ C

    /// Every tool as an icon, always in the same place.
    fn rail(&mut self, ui: &mut Ui) {
        ScrollArea::vertical().id_salt("rail").auto_shrink([false, false]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
            for (n, g) in Group::ALL.into_iter().enumerate() {
                if n > 0 {
                    ui.add_space(8.0);
                }
                ui.vertical_centered(|ui| ui.label(RichText::new(short_label(g)).small().strong().color(hue(ui, g)))).inner.on_hover_text(format!("{}: {}", g.label(), g.hint()));
                let tools: Vec<Effect> = Effect::LISTED.into_iter().filter(|e| e.group() == g).collect();
                for pair in tools.chunks(2) {
                    ui.horizontal(|ui| {
                        for &e in pair {
                            self.choose_tool(ui, e, egui::vec2(31.0, 30.0), false);
                        }
                    });
                }
            }
        });
    }

    fn tool_or_starters(&mut self, ui: &mut Ui, vol: &Arc<LoadedVolume>) {
        if let Some(e) = self.effect {
            self.effect_card(ui, vol, e);
            return;
        }
        card(ui, |ui| {
            title(ui, "No tool in use");
            hint(ui, "Choose one on the left: its steps open here. Good places to start:");
            for e in STARTERS {
                self.choose_tool(ui, e, egui::vec2(ui.available_width(), 28.0), true);
                ui.horizontal(|ui| {
                    ui.add_space(27.0);
                    ui.vertical(|ui| hint(ui, e.summary()));
                });
            }
        });
    }

    // ------------------------------------------------------------------ parts

    fn choose_tool(&mut self, ui: &mut Ui, e: Effect, size: egui::Vec2, named: bool) {
        let on = self.effect == Some(e);
        let r = tool_button(ui, e, on, size, named);
        // (The second click of a double click does not put it away again.)
        if r.clicked() && !r.double_clicked() && !r.triple_clicked() {
            self.effect = (!on).then_some(e);
        }
    }

    /// Tools in two columns, named.
    fn tool_grid(&mut self, ui: &mut Ui, tools: impl Iterator<Item = Effect>) {
        let tools: Vec<Effect> = tools.collect();
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);
        let w = ((ui.available_width() - 4.0) * 0.5).floor();
        for pair in tools.chunks(2) {
            ui.horizontal(|ui| {
                for &e in pair {
                    self.choose_tool(ui, e, egui::vec2(w, 26.0), true);
                }
            });
        }
    }

    fn stage_tabs(&mut self, ui: &mut Ui, stages: &[Stage]) {
        let p = colours(ui);
        let n = stages.len() as f32;
        let w = (ui.available_width() / n).floor();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for &s in stages {
                if tab(ui, self.look.stage == s, s.label(), p.text, egui::vec2(w, 30.0), p.accent).on_hover_text(s.about()).clicked() {
                    self.look.stage = s;
                }
            }
        });
        // A tool stays in use under the other tabs: it still takes the mouse in the views.
        if let (Some(e), true) = (self.effect, self.look.look == Look::Stages && self.look.stage != Stage::Segment) {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(18.0, TARGET), Sense::hover());
                icons::tool(ui.painter(), Rect::from_center_size(rect.center(), egui::Vec2::splat(15.0)), e, hue(ui, e.group()));
                ui.label(format!("{} is still in use", e.label()));
                if ui.button("Put away").clicked() {
                    self.effect = None;
                }
            });
        }
        // So do these, whose buttons are on a tab: say so while it is not shown.
        let moving = self.scans.move_tool && self.scans.other.is_some();
        for (on, home, text) in [(self.vessels.placing, Stage::Analyze, "Placing centerline ends"), (moving, Stage::Align, "Moving the other scan")] {
            if on && self.look.stage != home {
                ui.horizontal(|ui| {
                    ui.colored_label(warn(ui), format!("⚠ {text}: tools wait"));
                    if ui.button("Stop").on_hover_text("Esc").clicked() {
                        match home {
                            Stage::Analyze => self.vessels.placing = false,
                            _ => self.scans.move_tool = false,
                        }
                    }
                });
            }
        }
    }

    /// The stages other than Segment.
    fn stage_body(&mut self, ui: &mut Ui) {
        let stage = self.look.stage;
        ScrollArea::vertical().id_salt(("stage", stage.key())).auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 8.0;
            match stage {
                Stage::Segment => {}
                Stage::Align => self.scans_section(ui),
                Stage::Analyze => {
                    self.statistics_section(ui);
                    self.vessels_section(ui);
                    self.compare_section(ui);
                    self.measurements_section(ui);
                }
                Stage::Export => self.export_cards(ui),
            }
        });
    }

    fn export_cards(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        card(ui, |ui| {
            title(ui, "Mesh");
            hint(ui, "The surface of the selected segment, for the Mesh tab.");
            self.mesh_controls(ui, &ctx);
        });
        card(ui, |ui| {
            title(ui, "Segmentation file");
            self.file_controls(ui, &ctx);
        });
        card(ui, |ui| {
            title(ui, "Project");
            hint(ui, "The segments and the objects of Mesh and Assembly, in one file.");
            self.project_controls(ui);
        });
    }

    /// The segments: a row each, the selected one filled.
    fn segment_list(&mut self, ui: &mut Ui, vol: &LoadedVolume) {
        let Some(seg) = &mut self.seg else { return };
        let ml_per_voxel = vol.geometry.spacing.iter().product::<f64>() / 1000.0;
        let counts = seg.counts().to_vec();
        let (mut redraw, mut restyle) = (false, false);
        card(ui, |ui| {
            ui.horizontal(|ui| {
                title(ui, "Segments");
                if !seg.segments.is_empty() {
                    ui.weak(seg.segments.len().to_string());
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("+ Add").on_hover_text("Add a segment").clicked() && seg.add_segment(None).is_none() {
                        self.message = Some(("All 255 segment labels are in use".into(), true));
                    }
                    if ui.add_enabled(seg.selected.is_some(), egui::Button::new("Remove")).on_hover_text("Remove the selected segment and its voxels").clicked() {
                        if let Some(k) = seg.selected {
                            seg.remove_segment(k);
                        }
                    }
                });
            });
            if seg.segments.is_empty() {
                hint(ui, "None yet: Add one, start with Threshold or Paint, or load a segmentation file.");
                return;
            }
            if seg.segments.len() > 4 || !self.filter.0.is_empty() || self.filter.1.is_some() {
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.filter.0).hint_text("Filter").desired_width(130.0));
                    egui::ComboBox::from_id_salt("segmentation.look.status_filter").selected_text(self.filter.1.map_or("Any status", |s| s.label())).width(110.0).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.filter.1, None, "Any status");
                        for st in Status::ALL {
                            ui.selectable_value(&mut self.filter.1, Some(st), st.label());
                        }
                    });
                });
            }
            let needle = self.filter.0.to_lowercase();
            let moved = self.look.selected != seg.selected;
            self.look.selected = seg.selected;
            // A long list scrolls on its own, so what is below stays in reach.
            ScrollArea::vertical().id_salt("segments").max_height(ROW * 7.0).auto_shrink([false, true]).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                for k in 0..seg.segments.len() {
                    let s = &seg.segments[k];
                    if !s.name.to_lowercase().contains(&needle) || self.filter.1.is_some_and(|f| f != s.status) {
                        continue;
                    }
                    let renaming = self.renaming.as_ref().is_some_and(|r| r.0 == k);
                    let ml = counts[s.label as usize] as f64 * ml_per_voxel;
                    let r = segment_row(ui, &mut seg.segments[k], seg.selected == Some(k), ml, renaming.then_some(&mut self.renaming));
                    if moved && seg.selected == Some(k) {
                        ui.scroll_to_rect(r.rect, None);
                    }
                    redraw |= r.redraw;
                    restyle |= r.restyle;
                    if r.clicked {
                        seg.selected = Some(k);
                    }
                    if r.rename {
                        self.renaming = Some((k, seg.segments[k].name.clone(), false));
                    }
                }
            });
        });
        if redraw {
            seg.changed(true);
        }
        if restyle {
            seg.restyled();
        }
    }

    /// The toolbar in groups: the image, how it is shown, the views, measuring.
    fn look_toolbar(&mut self, ui: &mut Ui) {
        let was_open = std::mem::take(&mut self.overlay_menu_open);
        ui.horizontal_wrapped(|ui| {
            let paired = self.side_by_side();
            if paired {
                self.pair_heading(ui);
            }
            let Some(src) = &self.source else {
                ui.weak("No volume");
                return;
            };
            let mut about = String::new();
            if let Some(v) = &self.volume {
                let g = &v.geometry;
                about = format!("{} × {} × {} voxels of {:.2} × {:.2} × {:.2} mm · {}", v.dims[0], v.dims[1], v.dims[2], g.spacing[0], g.spacing[1], g.spacing[2], g.orientation());
                if src.volumes > 1 {
                    about += &format!(" · first of {} volumes", src.volumes);
                }
            }
            if !paired {
                title(ui, &src.label).on_hover_text(&about);
            }
            if let Some(v) = self.volume.as_ref().filter(|_| !paired) {
                let [x, y, z] = [0, 1, 2].map(|k| format!("{:.2}", v.geometry.spacing[k]));
                hint(ui, if x == y && y == z { format!("{x} mm") } else { format!("{x} × {y} × {z} mm") }).on_hover_text(&about);
            }
            if src.missing && !paired {
                ui.colored_label(warn(ui), "⚠ image not found").on_hover_text("The project's segments are here, on an empty image of the same grid. To bring the image back, add its folder in the Browser tab and select it (scan 2: Replace scan 2)");
            }
            if let Some(o) = self.volume.as_ref().map(|v| v.geometry.obliquity_deg()).filter(|o| *o > 1.0 && !paired) {
                ui.colored_label(warn(ui), format!("⚠ oblique {o:.0}°")).on_hover_text("The views follow the voxel grid: each shows the patient plane nearest to it");
            }
            self.loading_bar(ui);
            if self.volume.is_none() || self.state.is_none() {
                return;
            }
            ui.separator();
            self.mpr_switch(ui);
            let (Some(v), Some(state)) = (&self.volume, &mut self.state) else { return };
            ui.separator();
            // (The slab's thickness keeps its room while there is none, and as it grows: a slab
            // opened by its triangles must not wrap the toolbar and move the views meanwhile.)
            let width = std::mem::replace(&mut ui.spacing_mut().interact_size.x, 66.0);
            polymix_imaging::layers::display_controls(ui, "segmentation", state, v);
            if state.slab.mode == polymix_imaging::SlabMode::Off {
                ui.add_enabled(false, egui::DragValue::new(&mut state.slab.mm.clone()).suffix(" mm")).on_disabled_hover_text("Slab thickness: choose how the slab is combined first");
            }
            ui.spacing_mut().interact_size.x = width;
            self.overlay_menu(ui, was_open);
            ui.weak("Segments").on_hover_text("How solid the segments' colours are in the slice views (0: hidden)");
            ui.spacing_mut().slider_width = 70.0;
            ui.add(egui::Slider::new(&mut self.opacity, 0.0..=1.0).custom_formatter(|v, _| format!("{:.0} %", v * 100.0)));
            ui.separator();
            if ui.button("Fit").on_hover_text("Fit every view to the image (zoom and pan back to the start)").clicked() {
                for view in &mut self.views {
                    view.fit();
                }
                (0..3).for_each(|k| self.fit_pair(k));
                self.view3d.reset_camera();
            }
            if !paired {
                egui::ComboBox::from_id_salt("segmentation.look.layout").selected_text(self.layout.label()).width(110.0).show_ui(ui, |ui| {
                    for l in polymix_imaging::Layout::ALL {
                        if ui.selectable_value(&mut self.layout, l, l.label()).clicked() {
                            self.maximized = None;
                        }
                    }
                });
            }
            self.pair_button(ui);
            polymix_imaging::layers::info_button(ui, &mut self.info);
            self.picture_menu(ui);
            ui.checkbox(&mut self.crosshair, "Crosshair").on_hover_text("Show where the other two planes cut each view");
            ui.checkbox(&mut self.smooth, "Smooth").on_hover_text("Interpolate between voxels (off: each voxel is a sharp square)");
            ui.separator();
            self.measure.tool_buttons(ui);
        });
        self.pair_row(ui);
        self.fusion_bar(ui);
    }
}

/// Warnings: amber, dark enough to read on the light theme.
fn warn(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode {
        crate::WARN
    } else {
        Color32::from_rgb(140, 72, 0)
    }
}

fn group_title(ui: &mut Ui, g: Group) {
    ui.add_space(7.0);
    let c = hue(ui, g);
    ui.label(RichText::new(g.label()).small().strong().color(c)).on_hover_text(g.hint());
}

/// One of a row of tabs: `text` on `size`, underlined with `mark` when `on`.
fn tab(ui: &mut Ui, on: bool, text: &str, colour: Color32, size: egui::Vec2, mark: Color32) -> Response {
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, text));
    let p = colours(ui);
    let fill = ui.visuals().widgets.inactive.weak_bg_fill;
    if on || r.hovered() || r.has_focus() {
        ui.painter().rect_filled(rect, egui::CornerRadius { nw: 5, ne: 5, sw: 0, se: 0 }, if on { fill } else { fill.gamma_multiply(0.5) });
    }
    let line = Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - if on { 3.0 } else { 1.0 }), rect.max);
    ui.painter().rect_filled(line, 0.0, if on { mark } else { p.line });
    let text = RichText::new(text).color(if on { p.title } else { colour });
    let text = if on { text.strong() } else { text };
    let galley = egui::WidgetText::from(text).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, TextStyle::Body);
    ui.painter().galley(rect.center() - galley.size() * 0.5, galley, p.text);
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// What a segment's row asked for.
struct RowDid {
    rect: Rect,
    clicked: bool,
    rename: bool,
    /// Shown or hidden; or only its colour, status or name changed.
    redraw: bool,
    restyle: bool,
}

/// A segment: shown or not, its colour, its name, its status and volume. The whole row selects
/// it. `renaming`: its name is being typed.
fn segment_row(ui: &mut Ui, s: &mut crate::segmentation::Segment, selected: bool, ml: f64, renaming: Option<&mut Option<(usize, String, bool)>>) -> RowDid {
    let (rect, row) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ROW), Sense::click());
    let mut did = RowDid { rect, clicked: row.clicked(), rename: row.double_clicked(), redraw: false, restyle: false };
    row.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), selected, &s.name));
    let p = colours(ui);
    // Where the keyboard is, as on the tools.
    let focus = |ui: &Ui, r: &Response, at: Rect| {
        if r.has_focus() {
            ui.painter().rect_stroke(at, 5.0, Stroke::new(1.5, p.title), egui::StrokeKind::Inside);
        }
    };
    if selected {
        ui.painter().rect_filled(rect, 5.0, p.accent.gamma_multiply(0.35));
        ui.painter().rect_filled(Rect::from_min_size(rect.min, egui::vec2(3.0, rect.height())), 1.5, p.accent);
    } else if row.contains_pointer() {
        ui.painter().rect_filled(rect, 5.0, ui.visuals().widgets.inactive.weak_bg_fill.gamma_multiply(0.5));
    }
    focus(ui, &row, rect);
    if renaming.is_none() {
        row.on_hover_text("Click: select · double-click: rename");
    }
    let icon = egui::vec2(TARGET, TARGET);
    ui.scope_builder(UiBuilder::new().max_rect(rect.shrink2(egui::vec2(7.0, 0.0))).layout(Layout::left_to_right(Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let (at, eye) = ui.allocate_exact_size(icon, Sense::click());
        eye.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), s.visible, format!("Show {}", s.name)));
        icons::eye(ui.painter(), Rect::from_center_size(at.center(), egui::Vec2::splat(16.0)), s.visible, if s.visible || eye.hovered() { p.title } else { p.hint });
        focus(ui, &eye, at);
        if eye.on_hover_text(if s.visible { "Shown: click to hide" } else { "Hidden: click to show" }).clicked() {
            s.visible = !s.visible;
            did.redraw = true;
        }
        let mut c = [s.colour.r(), s.colour.g(), s.colour.b()];
        let changed = ui
            .scope(|ui| {
                ui.spacing_mut().interact_size = egui::vec2(20.0, 20.0);
                ui.color_edit_button_srgb(&mut c).on_hover_text("Colour").changed()
            })
            .inner;
        if changed {
            s.colour = Color32::from_rgb(c[0], c[1], c[2]);
            did.restyle = true;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let volume = RichText::new(format!("{ml:.2} mL")).small().color(if selected { p.text } else { p.hint });
            ui.add(egui::Label::new(volume).selectable(false).sense(Sense::hover()));
            let (at, flag) = ui.allocate_exact_size(icon, Sense::click());
            flag.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), format!("Status of {}: {}", s.name, s.status.label())));
            let c = if s.status == Status::NotStarted { p.hint } else { s.status.colour().lerp_to_gamma(p.title, if ui.visuals().dark_mode { 0.0 } else { 0.35 }) };
            icons::status(ui.painter(), Rect::from_center_size(at.center(), egui::Vec2::splat(15.0)), s.status, c);
            focus(ui, &flag, at);
            if flag.on_hover_text(format!("{} (click for the next status)", s.status.label())).clicked() {
                s.status = s.status.next();
                did.restyle = true;
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| match renaming {
                Some(r) => did.restyle |= crate::panel::rename_field(ui, r, &mut s.name, ui.available_width() - 8.0),
                None => {
                    let c = if selected { p.title } else if s.visible { p.text } else { p.hint };
                    let name = RichText::new(&s.name).color(c);
                    ui.add(egui::Label::new(if selected { name.strong() } else { name }).truncate().selectable(false).sense(Sense::hover()));
                }
            });
        });
    });
    did
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, Pos2};

    /// A frame of the panels in `look`: the texts drawn and where, and what is left for the
    /// views.
    fn frame(ws: &mut SegmentationWorkspace, ctx: &egui::Context, size: egui::Vec2, events: Vec<egui::Event>) -> (Vec<(String, Pos2)>, Rect) {
        fn texts(s: &egui::Shape, out: &mut Vec<(String, Pos2)>) {
            match s {
                egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect().center())),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let time = ctx.input(|i| i.time) + 0.5;
        let input = egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
        let (mut out, mut views) = (Vec::new(), Rect::NOTHING);
        let shown = ctx.run_ui(input, |ui| {
            ws.keys(&ui.ctx().clone());
            ws.look_strip(ui);
            ws.look_panels(ui);
            views = ui.available_rect_before_wrap();
        });
        shown.shapes.iter().for_each(|s| texts(&s.shape, &mut out));
        (out, views)
    }

    fn click_at(ws: &mut SegmentationWorkspace, ctx: &egui::Context, size: egui::Vec2, at: Pos2) {
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(ws, ctx, size, vec![egui::Event::PointerMoved(at)]);
        frame(ws, ctx, size, vec![button(true)]);
        frame(ws, ctx, size, vec![button(false)]);
        frame(ws, ctx, size, vec![]);
    }

    fn at(texts: &[(String, Pos2)], text: &str) -> Pos2 {
        texts.iter().find(|t| t.0 == text).unwrap_or_else(|| panic!("no {text:?} in {texts:?}")).1
    }

    #[test]
    fn the_views_stay_put_whatever_tool_or_stage_is_shown() {
        let size = vec2(1440.0, 900.0);
        for look in [Look::Sections, Look::Stages, Look::Workbench] {
            let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
            ws.look.look = look;
            // (Panels settle on their size in the first frames.)
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            let views = frame(&mut ws, &ctx, size, vec![]).1;
            assert!(views.width() > 600.0, "{look:?}: {views:?}");
            for effect in Effect::ALL.map(Some).into_iter().chain([None]) {
                ws.effect = effect;
                for stage in Stage::ALL {
                    frame(&mut ws, &ctx, size, vec![]);
                    ws.look.stage = stage;
                    for _ in 0..2 {
                        assert_eq!(frame(&mut ws, &ctx, size, vec![]).1, views, "{look:?} {effect:?} {stage:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn mpr_and_back_is_in_every_look_and_leaves_the_views_in_place() {
        let widths = (0..12).map(|n| 1100.0 + 40.0 * n as f32);
        for (look, w) in [Look::Sections, Look::Stages, Look::Workbench].into_iter().flat_map(|l| widths.clone().map(move |w| (l, w))) {
            let size = vec2(w, 900.0);
            let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
            ws.source = Some(crate::images::tests::source("scan"));
            ws.look.look = look;
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            let (t, views) = frame(&mut ws, &ctx, size, vec![]);
            click_at(&mut ws, &ctx, size, at(&t, "MPR"));
            assert!(ws.in_mpr(), "{look:?}");
            let (t, now) = frame(&mut ws, &ctx, size, vec![]);
            assert_eq!(now, views, "{look:?} {w}");
            for mm in [0.5, 8.0, 12.5, 150.0] {
                let slab = &mut ws.state.as_mut().unwrap().slab;
                (slab.mode, slab.mm) = (polymix_imaging::SlabMode::Max, mm);
                assert_eq!([(); 2].map(|_| frame(&mut ws, &ctx, size, vec![]).1), [views; 2], "{look:?} {w}: a slab of {mm} mm");
            }
            click_at(&mut ws, &ctx, size, at(&t, "2D"));
            assert!(!ws.in_mpr(), "{look:?}");
        }
    }

    #[test]
    fn registering_a_second_scan_is_in_every_look() {
        let size = vec2(1440.0, 6000.0);
        for look in [Look::Sections, Look::Stages, Look::Workbench] {
            let ctx = egui::Context::default();
            let mut ws = crate::images::tests::two(&ctx).0;
            ws.look.look = look;
            ws.look.stage = Stage::Align;
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            let (mut t, _) = frame(&mut ws, &ctx, size, vec![]);
            if look == Look::Sections && !t.iter().any(|t| t.0 == "Try every method") {
                let fold = t.iter().find(|t| t.0.starts_with("Two scans")).expect("its card").1;
                click_at(&mut ws, &ctx, size, fold);
                for _ in 0..4 {
                    t = frame(&mut ws, &ctx, size, vec![]).0;
                }
            }
            for text in ["Try every method", "Register by images", "Match points"] {
                assert!(t.iter().any(|t| t.0 == text), "{look:?}: no {text:?}");
            }
        }
    }

    #[test]
    fn tools_and_segments_answer_clicks_in_every_look() {
        let size = vec2(1440.0, 1300.0);
        for look in [Look::Sections, Look::Stages, Look::Workbench] {
            let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
            ws.look.look = look;
            ws.effect = None;
            let seg = ws.seg.as_mut().unwrap();
            let k = seg.segments.len();
            seg.add_segment(Some("Second".into()));
            seg.selected = Some(0);
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            let (t, _) = frame(&mut ws, &ctx, size, vec![]);
            // The row's name selects it, its eye only hides it.
            let name = at(&t, "Second");
            click_at(&mut ws, &ctx, size, name);
            assert_eq!(ws.seg.as_ref().unwrap().selected, Some(k), "{look:?}");
            ws.seg.as_mut().unwrap().selected = Some(0);
            assert!(ws.seg.as_ref().unwrap().segments[k].visible);
            let title = t.iter().filter(|t| t.0 == "Segments").map(|t| t.1).max_by(|a, b| a.y.total_cmp(&b.y)).unwrap();
            // The eye is the first thing in the row, under the card's title.
            click_at(&mut ws, &ctx, size, pos2(title.x - 12.0, name.y));
            let seg = ws.seg.as_ref().unwrap();
            assert_eq!((seg.segments[k].visible, seg.selected), (false, Some(0)), "{look:?}");
            // A tool by its name; × puts it away.
            let (t, _) = frame(&mut ws, &ctx, size, vec![]);
            click_at(&mut ws, &ctx, size, at(&t, "Threshold"));
            assert_eq!(ws.effect, Some(Effect::Threshold), "{look:?}");
            let (t, _) = frame(&mut ws, &ctx, size, vec![]);
            assert!(t.iter().any(|t| t.0 == "Range of values"), "{look:?}: the tool's steps show");
            click_at(&mut ws, &ctx, size, at(&t, "×"));
            assert_eq!(ws.effect, None, "{look:?}");
        }
    }

    #[test]
    fn the_segment_selected_is_scrolled_to() {
        let size = vec2(1440.0, 1000.0);
        let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
        ws.look.look = Look::Stages;
        let seg = ws.seg.as_mut().unwrap();
        for k in 0..20 {
            seg.add_segment(Some(format!("Segment no. {k}")));
        }
        seg.selected = Some(0);
        for _ in 0..5 {
            frame(&mut ws, &ctx, size, vec![]);
        }
        // (Rows scrolled out of the list are not drawn.)
        let shown = |t: &[(String, Pos2)]| t.iter().any(|t| t.0 == "Segment no. 19");
        assert!(!shown(&frame(&mut ws, &ctx, size, vec![]).0));
        ws.seg.as_mut().unwrap().selected = Some(22);
        for _ in 0..30 {
            frame(&mut ws, &ctx, size, vec![]);
        }
        assert!(shown(&frame(&mut ws, &ctx, size, vec![]).0));
    }

    #[test]
    fn a_double_click_renames_a_segment() {
        let size = vec2(1440.0, 1000.0);
        let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
        ws.look.look = Look::Stages;
        ws.seg.as_mut().unwrap().segments[0].name = "Old".into();
        for _ in 0..3 {
            frame(&mut ws, &ctx, size, vec![]);
        }
        let at = at(&frame(&mut ws, &ctx, size, vec![]).0, "Old");
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(&mut ws, &ctx, size, vec![egui::Event::PointerMoved(at)]);
        frame(&mut ws, &ctx, size, vec![button(true), button(false), button(true), button(false)]);
        assert!(ws.renaming.is_some());
        frame(&mut ws, &ctx, size, vec![]);
        ws.renaming.as_mut().unwrap().1 = "New".into();
        frame(&mut ws, &ctx, size, vec![egui::Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }]);
        frame(&mut ws, &ctx, size, vec![]);
        assert_eq!(ws.seg.as_ref().unwrap().segments[0].name, "New");
        assert!(ws.renaming.is_none());
        // Esc keeps the old name, and the tool in use.
        ws.effect = Some(Effect::Paint);
        ws.renaming = Some((0, "New".into(), false));
        for _ in 0..3 {
            frame(&mut ws, &ctx, size, vec![]);
        }
        ws.renaming.as_mut().unwrap().1 = "Half typ".into();
        let esc = egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        frame(&mut ws, &ctx, size, vec![esc.clone()]);
        frame(&mut ws, &ctx, size, vec![]);
        assert_eq!((ws.seg.as_ref().unwrap().segments[0].name.as_str(), ws.effect), ("New", Some(Effect::Paint)));
        assert!(ws.renaming.is_none());
        // The next one puts the tool away.
        frame(&mut ws, &ctx, size, vec![esc]);
        assert_eq!(ws.effect, None);
    }

    #[test]
    fn what_takes_the_mouse_is_said_on_other_tabs_and_ends_with_a_new_tool() {
        let size = vec2(1440.0, 1000.0);
        let says = |t: &[(String, Pos2)]| t.iter().any(|t| t.0.contains("Placing centerline ends"));
        for (look, other) in [(Look::Stages, Stage::Segment), (Look::Workbench, Stage::Export)] {
            let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
            ws.look.look = look;
            ws.effect = Some(Effect::Paint);
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            ws.vessels.placing = true;
            ws.look.stage = Stage::Analyze;
            assert!(!says(&frame(&mut ws, &ctx, size, vec![]).0), "{look:?}: its own tab has the button");
            ws.look.stage = other;
            assert!(says(&frame(&mut ws, &ctx, size, vec![]).0) && ws.vessels.placing, "{look:?}");
            ws.effect = Some(Effect::Erase);
            assert!(!says(&frame(&mut ws, &ctx, size, vec![]).0) && !ws.vessels.placing, "{look:?}");
        }
    }

    #[test]
    fn errors_are_written_out_and_c_leaves_bs_tab_alone() {
        let size = vec2(1440.0, 1000.0);
        let (mut ws, ctx) = (crate::tests::painting_ws(), egui::Context::default());
        for look in [Look::Stages, Look::Workbench, Look::Stages] {
            ws.look.look = look;
            for _ in 0..3 {
                frame(&mut ws, &ctx, size, vec![]);
            }
            assert_eq!(ws.look.stage, Stage::Segment, "{look:?}");
        }
        ws.message = Some(("could not save".into(), true));
        assert!(frame(&mut ws, &ctx, size, vec![]).0.iter().any(|t| t.0.contains("could not save")));
    }
}

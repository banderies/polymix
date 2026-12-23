//! The 2D / MPR switch, and the bar of viewer controls under each slice view, as in Visage 7:
//! window / level, what the view shows (2D, or MPR thin or as a slab), the slab's thickness and
//! the zoom. MPR's lines and handles are the views' own ([`polymix_imaging::mpr`]).

use crate::{SegmentationWorkspace, PLANES};
use egui::{Color32, Rect, RichText};
use mm_volume::slice::plane_axes;
use polymix_imaging::{layers, SlabMode};

/// The bar's height.
pub(crate) const BAR: f32 = 22.0;
/// Slab thicknesses offered (mm).
const THICKNESSES: [f64; 7] = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0];
const TO_2D: &str = "Back to the stock 2D views (M): planes along the scan's slices, thin, with the zoom and pan from before MPR";
const TO_MPR: &str = "MPR (M): drag the coloured lines to move the planes, their dots to turn them, the triangles for a slab";
const STRAIGHTEN: &str = "Reset slice orientations (R): the planes straight again, still in MPR";

/// How the image is shown, in a toolbar that wraps. The slab's thickness keeps its room while
/// there is none, and as it grows: a slab opened by its triangles must not wrap the toolbar and
/// move the views meanwhile.
pub(crate) fn display_in_a_row(ui: &mut egui::Ui, state: &mut polymix_imaging::ViewState, vol: &mm_volume::load::LoadedVolume) {
    let width = std::mem::replace(&mut ui.spacing_mut().interact_size.x, 66.0);
    layers::display_controls(ui, "segmentation", state, vol);
    if state.slab.mode == SlabMode::Off {
        ui.add_enabled(false, egui::DragValue::new(&mut state.slab.mm.clone()).suffix(" mm")).on_disabled_hover_text("Slab thickness: choose how the slab is combined first");
    }
    ui.spacing_mut().interact_size.x = width;
}

/// A choice in a viewer bar.
enum Pick {
    To2d,
    Mpr(SlabMode),
    Straighten,
    Thickness(f64),
    Zoom(f32),
    Fit,
}

impl SegmentationWorkspace {
    pub(crate) fn in_mpr(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.mpr)
    }

    /// MPR on, or back to the stock 2D views.
    pub(crate) fn set_mpr(&mut self, on: bool) {
        let Some(s) = &mut self.state else { return };
        let turned = s.frames.is_some();
        if on {
            // MPR is worked by its lines; 2D gets the crosshair back as it was.
            if !s.mpr {
                self.crosshair_2d = Some(self.crosshair);
            }
            s.mpr = true;
            self.crosshair = true;
        } else {
            s.to_2d();
            self.stop_following("Back to 2D: the vessel is no longer followed");
            self.crosshair = self.crosshair_2d.take().unwrap_or(self.crosshair);
            if turned {
                self.planes_moved();
            }
        }
    }

    /// The planes straight again (along the voxel grid), still in MPR.
    pub(crate) fn straighten(&mut self) {
        if self.state.as_mut().and_then(|s| {
            s.resliced = false;
            s.frames.take()
        }).is_some() {
            self.stop_following("The planes are straight again: the vessel is no longer followed");
            self.planes_moved();
        }
    }

    /// The planes were turned: a brush stroke or a dragged shape is over, and the button has to
    /// be pressed anew. (An outline half drawn goes only if its own plane turned:
    /// [`crate::sketch::Sketch::follow`].)
    pub(crate) fn planes_moved(&mut self) {
        self.end_stroke();
        self.press_again = true;
        self.sketch.take_if(|s| s.dragging);
        self.traced = None;
    }

    /// The toolbar's switch.
    pub(crate) fn mpr_switch(&mut self, ui: &mut egui::Ui) {
        let on = self.in_mpr();
        if ui.selectable_label(!on, "2D").on_hover_text(TO_2D).clicked() {
            self.set_mpr(false);
        }
        if ui.selectable_label(on, "MPR").on_hover_text(TO_MPR).clicked() {
            self.set_mpr(true);
        }
        let turned = self.state.as_ref().is_some_and(|s| s.frames.is_some());
        // (The toolbar wraps: it keeps its room, so that MPR does not move the views.)
        if ui.add_enabled(turned, egui::Button::new("⟲")).on_hover_text(STRAIGHTEN).clicked() {
            self.straighten();
        }
    }

    /// The viewer controls under slice view `k` (index into `views`), in `rect`.
    pub(crate) fn viewer_bar(&mut self, ui: &mut egui::Ui, k: usize, rect: Rect) {
        // (Side by side there is one under each scan's: their menus stay their own.)
        let side = self.side_by_side().then_some(self.scans.editing_second);
        let of_both = side.map(|_| self.pair_zoom(k));
        if self.state.is_none() {
            return;
        }
        ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(52, 53, 57));
        let inner = self.picture_button(ui, k, rect);
        let (Some(vol), Some(state)) = (self.volume.clone(), &mut self.state) else { return };
        let inner = inner.shrink2(egui::vec2(4.0, 1.0));
        let mut pick = None;
        let zoom = of_both.unwrap_or(self.views[k].nav.zoom);
        let slice_mm = vol.geometry.spacing[plane_axes(&vol.geometry, PLANES[k]).slice];
        let (mpr, turned, slab) = (state.mpr, state.frames.is_some(), state.slab);
        let text = |s: String| RichText::new(s).size(12.0).color(Color32::from_gray(225));
        let place = side.map_or_else(|| egui::UiBuilder::new().id_salt(("segmentation.viewer_bar", k)), |n| egui::UiBuilder::new().scope_id(egui::Id::unique(("segmentation.viewer_bar", n, k))));
        ui.scope_builder(place.max_rect(inner).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            ui.set_clip_rect(inner.intersect(ui.clip_rect()));
            ui.spacing_mut().button_padding = egui::vec2(5.0, 1.0);
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.spacing_mut().interact_size.y = BAR - 4.0;
            let (c, w) = state.window;
            let window_text = format!("C:{c:.0} W:{w:.0} ▾");
            let mode = match (mpr, slab.mode) {
                (false, SlabMode::Off) => "2D".to_string(),
                (false, m) => format!("2D {}", m.label()),
                (true, SlabMode::Off) => "Thin MPR".to_string(),
                (true, m) => m.label().to_string(),
            };
            let mm = if slab.mode == SlabMode::Off { slice_mm } else { slab.mm };
            let [mode, mm, percent] = [format!("{mode} ▾"), format!("{mm:.1} mm ▾"), format!("{:.0}% ▾", zoom * 100.0)];
            // (What has no room in a narrow view is in a menu at the end, and not cut off.)
            let need = |ui: &egui::Ui, texts: &[&str]| texts.iter().map(|t| ui.painter().layout_no_wrap(t.to_string(), egui::FontId::proportional(12.0), Color32::WHITE).size().x + 13.0).sum::<f32>();
            let ways_back: &[&str] = if mpr { &["2D", "⟲"] } else { &[] };
            let back = need(ui, ways_back);
            let all_fit = back + need(ui, &[&window_text, &mode, &mm, &percent]) <= inner.width();
            let window_fits = all_fit || back + need(ui, &[&window_text, "… ▾"]) <= inner.width();
            // The way back first, so it is there however narrow the view.
            if mpr {
                if ui.button(text("2D".into()).strong()).on_hover_text(TO_2D).clicked() {
                    pick = Some(Pick::To2d);
                }
                if ui.add_enabled(turned, egui::Button::new(text("⟲".into()))).on_hover_text(STRAIGHTEN).clicked() {
                    pick = Some(Pick::Straighten);
                }
            }
            let mut window_button = |ui: &mut egui::Ui| {
                ui.menu_button(text(window_text.clone()), |ui| layers::window_menu(ui, state, &vol)).response.on_hover_text("Window: centre and width");
            };
            if window_fits {
                window_button(ui);
            }
            let rest = |ui: &mut egui::Ui| {
                ui.menu_button(text(mode), |ui| {
                    if ui.selectable_label(!mpr && slab.mode == SlabMode::Off, "2D").on_hover_text(TO_2D).clicked() {
                        pick = Some(Pick::To2d);
                    }
                    ui.separator();
                    for (m, label) in [(SlabMode::Off, "Thin MPR"), (SlabMode::Max, "Maximum intensity (MIP)"), (SlabMode::Min, "Minimum intensity (MinIP)"), (SlabMode::Mean, "Average intensity (AvIP)")] {
                        if ui.selectable_label(mpr && slab.mode == m, label).clicked() {
                            pick = Some(Pick::Mpr(m));
                        }
                    }
                    ui.separator();
                    if ui.add_enabled(turned, egui::Button::new("Reset slice orientations")).on_hover_text(STRAIGHTEN).clicked() {
                        pick = Some(Pick::Straighten);
                    }
                })
                .response
                .on_hover_text("What the slice views show");
                ui.menu_button(text(mm), |ui| {
                    if ui.selectable_label(slab.mode == SlabMode::Off, format!("Thin ({slice_mm:.1} mm)")).clicked() {
                        pick = Some(Pick::Thickness(0.0));
                    }
                    for t in THICKNESSES {
                        if ui.selectable_label(slab.mode != SlabMode::Off && slab.mm == t, format!("{t:.0} mm")).clicked() {
                            pick = Some(Pick::Thickness(t));
                        }
                    }
                })
                .response
                .on_hover_text("Slab thickness, for the three views");
                ui.menu_button(text(percent), |ui| {
                    if ui.button("Fit").clicked() {
                        pick = Some(Pick::Fit);
                    }
                    for z in [1.0, 1.5, 2.0, 3.0, 4.0, 8.0f32] {
                        if ui.button(format!("{:.0}%", z * 100.0)).clicked() {
                            pick = Some(Pick::Zoom(z));
                        }
                    }
                })
                .response
                .on_hover_text(if of_both.is_some() { "Zoom of this view (100%: both scans fit)" } else { "Zoom of this view (100%: the whole slice fits)" });
            };
            if all_fit {
                rest(ui);
            } else {
                ui.menu_button(text("… ▾".into()), |ui| {
                    if !window_fits {
                        window_button(ui);
                    }
                    rest(ui);
                })
                .response
                .on_hover_text("What has no room here: what the views show, the slab's thickness, the zoom");
            }
        });
        match pick {
            Some(Pick::To2d) => self.set_mpr(false),
            Some(Pick::Straighten) => self.straighten(),
            Some(Pick::Mpr(m)) => {
                self.set_mpr(true);
                self.set_slab(Some(m), None);
            }
            Some(Pick::Thickness(mm)) if mm > 0.0 => self.set_slab(Some(if slab.mode == SlabMode::Off { SlabMode::Max } else { slab.mode }), Some(mm)),
            Some(Pick::Thickness(_)) => self.set_slab(Some(SlabMode::Off), None),
            Some(Pick::Zoom(z)) if of_both.is_some() => self.set_pair_zoom(k, z),
            Some(Pick::Zoom(z)) => {
                // About the view's middle.
                let nav = &mut self.views[k].nav;
                nav.pan *= z / nav.zoom;
                nav.zoom = z;
            }
            Some(Pick::Fit) => self.fit_pair(k),
            None => {}
        }
    }

    fn set_slab(&mut self, mode: Option<SlabMode>, mm: Option<f64>) {
        let Some(s) = &mut self.state else { return };
        s.slab.mode = mode.unwrap_or(s.slab.mode);
        s.slab.mm = mm.unwrap_or(s.slab.mm);
    }
}

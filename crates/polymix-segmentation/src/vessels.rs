//! Vessel analysis of a segment, as SlicerVMTK's Extract centerline and Cross-section
//! analysis: the centerline tree (`mm_segment::centerlines`), the cross-sections along each
//! branch, its narrowest point, a plot of the diameter along the branch (a click there moves
//! the crosshair), and the centerline drawn in the views.

use crate::effects::Outcome;
use crate::vessel_follow::Following;
use crate::vessel_marks::{Marks, Measured, Reading};
use crate::vessel_path::{vessel_graph, GraphAnswer, GraphInput, PathState, LINE, NARROW};
use crate::SegmentationWorkspace;
use egui::{Pos2, Rect, RichText, Stroke};
use glam::DVec3;
use mm_segment::{CenterlineParams, Centerlines, CrossSection, PathStart};
use polymix_imaging::ViewMap;
use polymix_workspace::jobs::Job;
use std::sync::atomic::{AtomicU64, Ordering};

/// A segment's centerline and its cross-sections.
pub(crate) struct VesselResult {
    /// Another for each extraction: what was made from one is not taken for another's.
    pub id: u64,
    pub label: u8,
    /// The label map's version it was made from.
    pub version: u64,
    pub tree: Centerlines,
    /// Per branch: the sections along it, and the narrowest (index, narrowing %).
    pub sections: Vec<Vec<CrossSection>>,
    pub narrowest: Vec<Option<(usize, f64)>>,
    /// Per branch: the smallest and largest equivalent diameter of its sections (`None`
    /// when none has one).
    pub diameters: Vec<Option<(f64, f64)>>,
}

/// The settings and results of the vessel analysis.
pub(crate) struct Vessels {
    pub min_branch_mm: f64,
    /// At most this many side branches, the longest (`None`: no limit).
    pub max_branches: Option<usize>,
    /// At most this many separate pieces of the segment traced, the largest (and those with
    /// `ends` in them).
    pub pieces: usize,
    pub step_mm: f64,
    /// Points the centerline must start from (the first) and reach (voxel coordinates), placed
    /// by clicking in the slice views while `placing`.
    pub ends: Vec<DVec3>,
    pub placing: bool,
    pub result: Option<VesselResult>,
    /// What the centerline keeps was changed since the last extraction began: the one shown is
    /// extracted again as soon as nothing else runs.
    pub refresh: bool,
    /// The path shown goes to the tip of this branch ([`Vessels::pick`] changes it), from
    /// `start`.
    pub branch: usize,
    pub start: PathStart,
    /// That path, made when first asked for (`SegmentationWorkspace::sync_path`), and the place
    /// on it, mm from its start.
    pub path: Option<PathState>,
    pub s: f64,
    /// The crosshair is not in the vessel along this path, so there is no place shown: `s` is
    /// the last one. (Never while the vessel is followed.)
    pub away: bool,
    /// The crosshair (voxel) that `s` and `away` were last worked out from; `None`: it is to be
    /// done anew.
    pub seen: Option<DVec3>,
    /// Going to a place along the vessel also turns the planes, one across it and two along it,
    /// and they go on with it from there ([`crate::vessel_follow`]).
    pub align: bool,
    pub following: Option<Following>,
    /// What is measured along the vessel.
    pub marks: Marks,
}

impl Default for Vessels {
    fn default() -> Self {
        Self { min_branch_mm: 5.0, max_branches: None, pieces: 1, step_mm: 0.5, ends: Vec::new(), placing: false, result: None, refresh: false, branch: 0, start: PathStart::Junction, path: None, s: 0.0, away: false, seen: None, align: true, following: None, marks: Marks::default() }
    }
}

impl Vessels {
    /// What the settings ask of the centerline.
    pub fn params(&self) -> CenterlineParams {
        CenterlineParams { min_branch_mm: self.min_branch_mm, max_branches: self.max_branches, pieces: self.pieces.max(1), ends: self.ends.iter().map(|v| v.to_array()).collect(), ..Default::default() }
    }
}

/// The centerline of `mask` (segment `label` of a label map at `version`) and its sections
/// every `step` mm. The centerline runs through cavities as if they were filled, so the sections
/// are cut from the mask with them filled too.
pub(crate) fn extract(mask: &mm_segment::Mask, geometry: &mm_volume::geometry::Geometry, params: &CenterlineParams, step: f64, label: u8, version: u64, progress: &dyn Fn(f32) -> bool) -> anyhow::Result<VesselResult> {
    let mut mask = mask.clone();
    mm_segment::ops::fill_holes(&mut mask);
    let tree = mm_segment::centerlines(&mask, geometry, params, &|f| progress(f * 0.8))?;
    if tree.branches.is_empty() {
        anyhow::bail!("no centerline: the segment is shorter than the shortest branch kept");
    }
    let sections: Vec<Vec<CrossSection>> = tree.branches.iter().map(|b| mm_segment::cross_sections(&mask, geometry, b, step)).collect();
    let narrowest = sections.iter().map(|s| narrowest(s)).collect();
    let diameters = sections.iter().map(|s| diameter_range(s)).collect();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    Ok(VesselResult { id: NEXT.fetch_add(1, Ordering::Relaxed), label, version, tree, sections, narrowest, diameters })
}

impl SegmentationWorkspace {
    /// Extract the selected segment's centerline and cross-sections (in the background).
    pub(crate) fn extract_centerline(&mut self, ctx: &egui::Context) {
        let Some(seg) = &self.seg else { return };
        match seg.selected_segment().map(|s| s.label) {
            Some(label) => self.extract_centerline_of(label, ctx),
            None => self.say("Select the vessel's segment first", true),
        }
    }

    /// Extract segment `label`'s centerline and cross-sections (in the background).
    fn extract_centerline_of(&mut self, label: u8, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg)) = (&self.running, self.volume.clone(), &self.seg) else { return };
        let mask = seg.mask_of(label);
        if mask.count() == 0 {
            self.say("The segment is empty", true);
            return;
        }
        self.vessels.refresh = false;
        let version = seg.version;
        let params = self.vessels.params();
        let step = self.vessels.step_mm.max(0.05);
        let job = Job::spawn("Extracting the centerline", ctx.clone(), move |progress| {
            extract(&mask, &vol.geometry, &params, step, label, version, progress).map(|r| Outcome::Centerline(Box::new(r)))
        });
        self.running = Some(crate::Running { what: "Extracting the centerline".into(), job, bypass: false });
    }

    /// The Vessels section of the panel.
    pub(crate) fn vessels_section(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let idle = self.running.is_none();
        let mut extract = false;
        let (mut picked, mut go_to, mut pressed, mut follow) = (None, None, GraphAnswer::default(), false);
        self.sync_path();
        let other = self.other_lumen().and_then(Result::ok);
        let readings = self.read_marks(&None);
        let (mut open, mut along) = (false, self.vessel_shown());
        let was = along;
        let title = match &self.vessels.result {
            Some(r) => format!("Centerline ({} branch{})", r.tree.branches.len(), if r.tree.branches.len() == 1 { "" } else { "es" }),
            None => "Centerline".into(),
        };
        let stale = match (&self.vessels.result, &self.seg) {
            (Some(r), Some(s)) => r.version != s.version,
            _ => false,
        };
        let of = self.reference_name();
        crate::look::fold(ui, "segmentation.vessels", title, false, |ui| {
            open = true;
            let v = &mut self.vessels;
            crate::look::hint(ui, "The selected segment's centerline tree, and its diameter along each branch (as SlicerVMTK's Extract centerline and Cross-section analysis).");
            // With a centerline shown, a change of what it keeps shows at once (once a drag ends).
            let mut settled = false;
            let mut done = |r: egui::Response| settled |= r.drag_stopped() || (r.changed() && !r.dragged());
            ui.horizontal_wrapped(|ui| {
                let mut limited = v.max_branches.is_some();
                let r = ui.checkbox(&mut limited, "At most").on_hover_text("Limit how many times the centerline may branch: the longest side branches are kept, whatever else a rough segment suggests");
                if r.changed() {
                    v.max_branches = limited.then_some(3);
                }
                done(r);
                let mut n = v.max_branches.unwrap_or(3);
                let r = ui.add_enabled(limited, egui::DragValue::new(&mut n).speed(0.05).range(0..=200));
                if limited {
                    v.max_branches = Some(n);
                }
                done(r.on_hover_text("0: one line, no branches"));
                ui.label("side branches");
                done(ui.add(egui::DragValue::new(&mut v.pieces).speed(0.03).range(1..=50)).on_hover_text("A segment in several separate pieces (a filling gap): trace this many, those with an end placed in them first, then the largest. The limit on side branches is for all of them together"));
                ui.label(if v.pieces == 1 { "piece" } else { "pieces" });
            });
            // (The redesigns' panels are a little narrower inside.)
            let two_rows = crate::look::Look::of(ui) != crate::look::Look::Current;
            let step = |ui: &mut egui::Ui, mm: &mut f64| {
                ui.add(egui::DragValue::new(mm).speed(0.05).range(0.1..=10.0).suffix(" mm"));
                ui.label("between sections");
            };
            ui.horizontal(|ui| {
                done(ui.add(egui::DragValue::new(&mut v.min_branch_mm).speed(0.1).range(0.5..=200.0).suffix(" mm")).on_hover_text("Side branches reaching less than this out of the vessel they leave are dropped, so bumps of its wall do not count. One more than half as wide as that vessel must reach some way farther to be told from a bump"));
                ui.label("shortest branch");
                if !two_rows {
                    step(ui, &mut v.step_mm);
                }
            });
            if two_rows {
                ui.horizontal(|ui| step(ui, &mut v.step_mm));
            }
            ui.horizontal(|ui| {
                crate::look::toggle(ui, &mut v.placing, "Place ends").on_hover_text("Click points in the slice views: the centerline starts at the first and reaches the others (none: found automatically). Drag one to move it; right-click it to delete it");
                ui.label(format!("{} end{}", v.ends.len(), if v.ends.len() == 1 { "" } else { "s" }));
                if ui.add_enabled(!v.ends.is_empty(), egui::Button::new("Clear")).clicked() {
                    v.ends.clear();
                }
            });
            v.refresh |= settled;
            extract = crate::look::primary(ui, idle, "Extract centerline").clicked();
            let Some(r) = &v.result else {
                // (What was measured is there to be read, or removed, without one.)
                self.marks_ui(ui);
                return self.marks_beside(ui);
            };
            if let Some(name) = of {
                crate::look::hint(ui, format!("Of segment “{name}”"));
            }
            if stale {
                crate::look::hint(ui, "(the segments changed since: extract again)");
            }
            egui::Grid::new("segmentation.branches").num_columns(4).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                for h in ["Branch", "Length mm", "⌀ mm (min–max)"] {
                    ui.label(RichText::new(h).small().strong());
                }
                ui.label(RichText::new("Narrowest (auto)").small().strong()).on_hover_text("The smallest cross-section of the branch against the median diameter of the branch outside the narrowing (where it is wider than 90 % of that median), by equivalent diameter; the first and the last radius of the branch are left out. Measure a narrowing against places chosen by hand under the graph");
                ui.end_row();
                for (k, b) in r.tree.branches.iter().enumerate() {
                    if ui.selectable_label(v.branch == k, format!("{}{}", k + 1, b.parent.map_or(String::new(), |p| format!(" (of {})", p + 1)))).clicked() {
                        picked = Some(k);
                    }
                    ui.label(format!("{:.1}", b.length_mm));
                    ui.label(r.diameters[k].map_or("—".into(), |(lo, hi)| format!("{lo:.2} – {hi:.2}")));
                    match r.narrowest[k] {
                        Some((i, pct)) => {
                            if crate::look::link(ui, format!("{pct:.0}% at {:.1} mm", r.sections[k][i].distance_mm)).on_hover_text("Show it: the crosshair moves there").clicked() {
                                go_to = Some((DVec3::from(r.sections[k][i].ras), DVec3::from(r.sections[k][i].normal)));
                                picked = Some(k);
                            }
                        }
                        None => {
                            crate::look::hint(ui, "—");
                        }
                    }
                    ui.end_row();
                }
            });
            let label = r.label;
            v.path_row(ui);
            if let Some(p) = &v.path {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(360.0), 110.0), egui::Sense::hover());
                let (x0, wide, length) = (rect.min.x + 28.0, rect.width() - 34.0, p.path.length().max(1e-6));
                let x_of = move |mm: f64| x0 + (mm / length) as f32 * wide;
                let mm_at = move |x: f32| ((x - x0) / wide) as f64 * length;
                let g = GraphInput { place: (!v.away).then_some(v.s), moving: v.marks.moving(), marks: v.marks.in_graph(&readings, p), other: other.as_deref(), references: references(&readings), lengths: lengths(&readings), ..Default::default() };
                pressed = vessel_graph(ui, rect, egui::Id::unique("segmentation.vessels.graph"), p, &x_of, &mm_at, &g);
                v.marks.graph(&pressed, p, label);
                crate::look::hint(ui, if v.away { "The crosshair is not in the vessel along this path".into() } else { format!("At {:.1} of {:.1} mm: {}", v.s, p.path.length(), p.reading(v.s)) });
                follow = ui.checkbox(&mut v.align, "Follow the vessel").on_hover_text("Going to a place (in the graph, or on the narrowest) shows the vessel's cross-section in the view most nearly across it (axial for a vessel running up, sagittal for one running left to right), and the vessel along its length in the other two. The wheel, a left drag and the arrow keys over the cross-section then go along the vessel. Off: only the crosshair moves").changed();
                crate::look::hint(ui, match v.following.as_ref().map(|f| crate::PLANES[f.across].label()) {
                    Some(view) => format!("Following: the {} view is the cross-section, and its wheel goes along the vessel", view.to_lowercase()),
                    None if v.align => "Not following now: press in the graph to start".into(),
                    None => "Only the crosshair goes along".into(),
                });
                crate::look::toggle(ui, &mut along, "Vessel view").on_hover_text("The vessel straightened, with its diameters under it, across the bottom of the views (V)");
            }
            self.marks_ui(ui);
            let Some(r) = &self.vessels.result else { return };
            if ui.button("Copy sections").on_hover_text("Every cross-section of every branch, as CSV").clicked() {
                let mut csv = String::from("branch,distance_mm,r_mm,a_mm,s_mm,area_mm2,equivalent_diameter_mm,min_diameter_mm,max_diameter_mm,inscribed_radius_mm\n");
                for (b, sections) in r.sections.iter().enumerate() {
                    for s in sections {
                        csv += &format!("{},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4}\n", b + 1, s.distance_mm, s.ras[0], s.ras[1], s.ras[2], s.area_mm2, s.equivalent_diameter_mm, s.min_diameter_mm, s.max_diameter_mm, s.radius_mm);
                    }
                }
                ui.ctx().copy_text(csv);
            }
        });
        // (Folded away, nothing would say that a tool of it is in use.)
        if !open && self.vessels_shown().marks.tool.is_some() && !self.vessel_shown() {
            self.on_vessel(|ws| ws.vessels.marks.choose(None));
        }
        if along != was {
            self.show_vessel(along);
        }
        if extract {
            self.extract_centerline(&ctx);
        } else if idle && std::mem::take(&mut self.vessels.refresh) {
            // The centerline shown, whichever segment is selected by now.
            if let Some(label) = self.vessels.result.as_ref().map(|r| r.label) {
                self.extract_centerline_of(label, &ctx);
            }
        }
        if let Some(k) = picked {
            self.vessels.pick_or_branch(k, self.vessels.start);
            self.sync_path();
        }
        if let Some((ras, tangent)) = go_to {
            self.go_to_section(ras, tangent);
        } else if let Some(mm) = pressed.place {
            self.go_along(mm);
        } else if follow {
            self.set_following(self.vessels.align);
        }
    }

    /// The other scan's vessel is the one shown and measured on: what is measured along it.
    fn marks_beside(&mut self, ui: &mut egui::Ui) {
        if self.leads_vessel() {
            return;
        }
        let [this, that] = [self.scans.editing_second as usize, self.vessel_scan()].map(|n| n + 1);
        ui.separator();
        ui.label(RichText::new(format!("Along scan {that}'s vessel")).strong());
        crate::look::hint(ui, format!("It is the one followed and shown while scan {this} has no centerline"));
        ui.push_id("segmentation.vessels.beside", |ui| {
            self.on_vessel(|ws| {
                ws.sync_path();
                ws.marks_ui(ui);
            });
        });
    }

    /// Follow the vessel from where the crosshair is in it, or no more (the planes stay as they
    /// are). With the crosshair elsewhere, from the next place gone to.
    pub(crate) fn set_following(&mut self, on: bool) {
        self.set_align(on);
        self.sync_path();
        if on && self.vessels.away {
            self.say("The crosshair is not in the vessel along this path: press in the graph to follow it from there", false);
        } else if on {
            self.go_along(self.vessels.s);
        } else {
            self.stop_following("The planes no longer follow the vessel");
        }
    }

    /// Go to a cross-section (RAS) of the centerline: along the path shown, or if that does not
    /// pass there, the crosshair to it and the planes turned with `tangent` (when chosen).
    pub(crate) fn go_to_section(&mut self, ras: DVec3, tangent: DVec3) {
        self.sync_path();
        if let Some(p) = &self.vessels.path {
            let (s, off) = p.path.nearest(ras);
            if off <= 0.5 * p.path.at(s).radius.max(0.5) {
                return self.go_along(s);
            }
        }
        self.vessels.following = None;
        let (Some(vol), Some(st)) = (&self.volume, &mut self.state) else { return };
        st.cursor = vol.geometry.matrix().inverse().transform_point3(ras);
        if self.vessels.align {
            st.frames = Some(polymix_imaging::oblique::along_vessel(tangent).0);
            st.resliced = false;
            st.mpr = true;
        }
    }

    /// The centerline in the slice views (the stretch within a slice of each one), and the ends
    /// being placed.
    pub(crate) fn paint_vessels(&self, ui: &egui::Ui, maps: &[ViewMap]) {
        let (Some(vol), Some(r)) = (&self.volume, &self.vessels.result) else {
            self.paint_ends(ui, maps);
            return;
        };
        let path = self.vessels.path.as_ref().filter(|p| p.key == (r.id, self.vessels.start, self.vessels.branch));
        let to_voxel = vol.geometry.matrix().inverse();
        let mut on_map: Vec<(Pos2, f64)> = Vec::new();
        for (k, b) in r.tree.branches.iter().enumerate() {
            let leg = path.and_then(|p| p.legs.iter().find(|l| l.branch == k));
            // (The path's stretch of it is drawn thicker.)
            let (from, to) = leg.map_or((1, 0), |l| (l.from.min(l.to), l.from.max(l.to)));
            let width = |n: usize| if (from..to).contains(&n) { 2.5 } else { 1.5 };
            let pts: Vec<DVec3> = b.points.iter().map(|p| DVec3::from(p.voxel)).collect();
            for m in maps {
                let painter = ui.painter_at(m.rect);
                // Each point placed once, for the segments either side of it.
                on_map.clear();
                on_map.extend(pts.iter().map(|&p| m.project(p)));
                for (n, w) in on_map.windows(2).enumerate() {
                    let ((a, da), (b, db)) = (w[0], w[1]);
                    if da.abs() <= 1.0 && db.abs() <= 1.0 {
                        painter.line_segment([a, b], Stroke::new(width(n), LINE));
                    }
                }
            }
        }
        self.paint_marks(ui, maps);
        // The narrowest section of the path shown.
        if let Some((s, _)) = path.and_then(|p| p.narrowest.map(|(i, pct)| (&p.sections[i], pct))) {
            let v = to_voxel.transform_point3(DVec3::from(s.ras));
            for m in maps {
                let (at, d) = m.project(v);
                if d.abs() <= 1.0 {
                    ui.painter_at(m.rect).circle_stroke(at, 6.0, Stroke::new(2.0, NARROW));
                }
            }
        }
        self.paint_ends(ui, maps);
    }

    /// The centerline shown over the 3D view, and the place along it: the other scan's, where it
    /// is placed, while that is the one shown.
    pub(crate) fn paint_vessels_3d(&self, ui: &egui::Ui, rect: Rect) {
        let v = self.vessels_shown();
        let (Some(vol), Some(r)) = (&self.volume, &v.result) else { return };
        let to_here = if self.leads_vessel() { glam::DMat4::IDENTITY } else { self.scans.to_other_world().inverse() };
        // (The camera, worked out once for every point of every branch.)
        let (project, to_voxel) = (self.view3d.projector(vol, rect), vol.geometry.matrix().inverse() * to_here);
        let on = |p: DVec3| project(to_voxel.transform_point3(p));
        let path = v.path.as_ref().filter(|p| p.key == (r.id, v.start, v.branch));
        let painter = ui.painter_at(rect);
        for (k, b) in r.tree.branches.iter().enumerate() {
            let line: Vec<Pos2> = b.points.iter().filter_map(|p| on(p.ras.into())).collect();
            painter.add(egui::Shape::line(line, Stroke::new(1.5, LINE)));
            // (The path's stretch of it is drawn thicker.)
            let Some(l) = path.and_then(|p| p.legs.iter().find(|l| l.branch == k)) else { continue };
            let line: Vec<Pos2> = b.points.iter().take(l.from.max(l.to) + 1).skip(l.from.min(l.to)).filter_map(|p| on(p.ras.into())).collect();
            if line.len() > 1 {
                painter.add(egui::Shape::line(line, Stroke::new(2.5, LINE)));
            }
        }
        if let Some(at) = path.filter(|_| !v.away).and_then(|p| on(p.path.at(v.s).centre)) {
            painter.circle_stroke(at, 6.0, Stroke::new(1.5, egui::Color32::WHITE));
        }
    }

    fn paint_ends(&self, ui: &egui::Ui, maps: &[ViewMap]) {
        for (k, e) in self.vessels.ends.iter().enumerate() {
            let (e, out) = self.points.shown(crate::points::Set::Ends, k, *e);
            for m in maps {
                let (p, d) = m.project(e);
                if d.abs() > 1.0 {
                    continue;
                }
                let painter = ui.painter_at(m.rect);
                if d.abs() <= 0.5 {
                    crate::points::ring(&painter, p, 4.5, out);
                }
                painter.circle_filled(p, 4.5, LINE);
                painter.text(p + egui::vec2(6.0, -6.0), egui::Align2::LEFT_BOTTOM, if k == 0 { "start".to_string() } else { format!("end {k}") }, egui::FontId::proportional(11.0), LINE);
            }
        }
    }
}

/// The dashed lines of the narrowings in the graph: the reference diameter, from the narrow place
/// to the places it was taken at.
pub(crate) fn references(readings: &[Reading]) -> Vec<[(f64, f64); 2]> {
    readings
        .iter()
        .filter_map(|r| {
            let Ok(Measured::Narrowing(n)) = &r.found else { return None };
            let places: Vec<f64> = r.places.iter().flatten().copied().collect();
            let (lo, hi) = places.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            Some([(lo, n.reference_diameter_mm), (hi, n.reference_diameter_mm)])
        })
        .collect()
}

pub(crate) fn lengths(readings: &[Reading]) -> Vec<[f64; 2]> {
    readings.iter().filter(|r| matches!(r.found, Ok(Measured::Length(_)))).filter_map(|r| Some([r.places[0]?, r.places[1]?])).collect()
}

/// The narrowest section of a branch and its narrowing (`mm_segment::stenosis`), leaving out the
/// sections within a radius of either end: where a vessel leaves the image, its last sections
/// are cut short, not narrowed.
pub(crate) fn narrowest(sections: &[CrossSection]) -> Option<(usize, f64)> {
    let length = sections.last()?.distance_mm;
    let inner: Vec<usize> = (0..sections.len()).filter(|&i| {
        let (d, r) = (sections[i].distance_mm, sections[i].radius_mm.max(0.5));
        d >= r && length - d >= r
    }).collect();
    let (first, last) = (*inner.first()?, *inner.last()?);
    mm_segment::stenosis(&sections[first..=last]).map(|(i, pct)| (first + i, pct))
}

/// The smallest and largest equivalent diameter of a branch's sections, of those that have
/// one.
fn diameter_range(sections: &[CrossSection]) -> Option<(f64, f64)> {
    let d: Vec<f64> = sections.iter().map(|s| s.equivalent_diameter_mm).filter(|d| *d > 0.0).collect();
    let (lo, hi) = d.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
    (!d.is_empty()).then_some((lo, hi))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mm_segment::Mask;
    use mm_volume::geometry::Geometry;
    use mm_volume::load::LoadedVolume;
    use polymix_workspace::Workspace;

    const DIMS: [usize; 3] = [70, 50, 21];

    fn grid() -> Geometry {
        Geometry::from_axes([DIMS[0], DIMS[1], DIMS[2], 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO)
    }

    /// Whether `p` is within `r` of the segment from `a` to `b`.
    pub(crate) fn tube(p: DVec3, a: [f64; 3], b: [f64; 3], r: f64) -> bool {
        let (a, b) = (DVec3::from(a), DVec3::from(b));
        (p - a.lerp(b, ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0))).length() <= r
    }

    /// A workspace with a segment for each of `segments` (labels from 1), the last selected.
    pub(crate) fn workspace(ctx: &egui::Context, segments: &[(&str, &dyn Fn(DVec3) -> bool)]) -> SegmentationWorkspace {
        let mut ws = SegmentationWorkspace::new(ctx, None);
        ws.finish_loading(Ok(LoadedVolume::from_values("t", DIMS, vec![0.0; DIMS.iter().product()], grid())), false);
        let seg = ws.seg.as_mut().unwrap();
        for (name, inside) in segments {
            let k = seg.add_segment(Some(name.to_string())).unwrap();
            let label = seg.segments[k].label;
            for (n, l) in seg.labels.iter_mut().enumerate() {
                if inside(DVec3::new((n % DIMS[0]) as f64, ((n / DIMS[0]) % DIMS[1]) as f64, (n / (DIMS[0] * DIMS[1])) as f64)) {
                    *l = label;
                }
            }
        }
        seg.changed(true);
        ws
    }

    /// A vessel with a side branch some 12 mm long, and a bone beside it.
    pub(crate) fn vessel_and_bone(ctx: &egui::Context) -> SegmentationWorkspace {
        let vessel = |p| tube(p, [8.0, 12.0, 10.0], [60.0, 12.0, 10.0], 3.0) || tube(p, [30.0, 12.0, 10.0], [30.0, 28.0, 10.0], 2.0);
        workspace(ctx, &[("vessel", &vessel), ("bone", &|p| tube(p, [10.0, 42.0, 10.0], [50.0, 42.0, 10.0], 3.0))])
    }

    pub(crate) fn finish(ws: &mut SegmentationWorkspace, ctx: &egui::Context) {
        while ws.running.is_some() {
            ws.tick(ctx, true);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// A frame of the Vessels section; the texts drawn and where.
    pub(crate) fn frame(ws: &mut SegmentationWorkspace, ctx: &egui::Context, events: Vec<egui::Event>) -> Vec<(String, Pos2)> {
        fn texts(s: &egui::Shape, out: &mut Vec<(String, Pos2)>) {
            match s {
                egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect().center())),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let time = ctx.input(|i| i.time) + 0.1;
        let input = egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(500.0, 1000.0))), events, ..Default::default() };
        let mut out = Vec::new();
        ctx.run_ui(input, |ui| ws.vessels_section(ui)).shapes.iter().for_each(|s| texts(&s.shape, &mut out));
        out
    }

    /// Click the text that starts with `text`.
    pub(crate) fn click(ws: &mut SegmentationWorkspace, ctx: &egui::Context, text: &str) {
        let shown = frame(ws, ctx, Vec::new());
        let at = shown.iter().find(|t| t.0.starts_with(text)).unwrap_or_else(|| panic!("no “{text}” in {shown:?}")).1;
        let press = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(ws, ctx, vec![egui::Event::PointerMoved(at), press(true)]);
        frame(ws, ctx, vec![press(false)]);
        frame(ws, ctx, Vec::new());
    }

    fn shown(ws: &SegmentationWorkspace) -> (u8, usize) {
        let r = ws.vessels.result.as_ref().unwrap();
        (r.label, r.tree.branches.len())
    }

    #[test]
    fn a_setting_changed_while_the_centerline_is_extracted_counts_after_it() {
        let ctx = egui::Context::default();
        let mut ws = vessel_and_bone(&ctx);
        ws.seg.as_mut().unwrap().selected = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        assert_eq!(shown(&ws), (1, 2));
        frame(&mut ws, &ctx, Vec::new());
        click(&mut ws, &ctx, "Centerline (2 branches)");
        // 20 typed into the shortest branch: the 2 starts an extraction, the 0 comes during it.
        click(&mut ws, &ctx, "5.0");
        frame(&mut ws, &ctx, vec![egui::Event::Text("2".into())]);
        assert!(ws.running.is_some() && ws.vessels.min_branch_mm == 2.0, "{}", ws.vessels.min_branch_mm);
        frame(&mut ws, &ctx, vec![egui::Event::Text("0".into())]);
        assert_eq!(ws.vessels.min_branch_mm, 20.0);
        finish(&mut ws, &ctx);
        assert_eq!(shown(&ws), (1, 2), "the first, at 2 mm");
        frame(&mut ws, &ctx, Vec::new());
        finish(&mut ws, &ctx);
        assert_eq!(shown(&ws), (1, 1), "at 20 mm");
        // Then it is settled.
        frame(&mut ws, &ctx, Vec::new());
        assert!(ws.running.is_none());
    }

    #[test]
    fn changing_a_setting_extracts_the_segment_shown_again_not_the_one_selected() {
        let ctx = egui::Context::default();
        let mut ws = vessel_and_bone(&ctx);
        ws.seg.as_mut().unwrap().selected = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        ws.seg.as_mut().unwrap().selected = Some(1);
        frame(&mut ws, &ctx, Vec::new());
        click(&mut ws, &ctx, "Centerline (2 branches)");
        assert!(frame(&mut ws, &ctx, Vec::new()).iter().any(|t| t.0 == "Of segment “vessel”"));
        ws.vessels.max_branches = Some(0);
        click(&mut ws, &ctx, "At most");
        assert!(ws.running.is_some() && ws.vessels.max_branches.is_none());
        finish(&mut ws, &ctx);
        assert_eq!(shown(&ws), (1, 2));
        // The button is for the segment selected.
        click(&mut ws, &ctx, "Extract centerline");
        finish(&mut ws, &ctx);
        assert_eq!(shown(&ws), (2, 1));
    }

    /// The centerline over the 3D view goes and comes with everything drawn over the images.
    #[test]
    fn the_centerline_in_3d_goes_with_the_rest() {
        let ctx = egui::Context::default();
        let mut ws = vessel_and_bone(&ctx);
        ws.seg.as_mut().unwrap().selected = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        let lines = |ws: &mut SegmentationWorkspace, info: bool| {
            ws.info = info;
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 800.0))), ..Default::default() };
            let out = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
            let view = ws.rects[1];
            let is_line = |s: &egui::Shape| matches!(s, egui::Shape::Path(p) if p.stroke.color == egui::epaint::ColorMode::Solid(LINE));
            out.shapes.iter().filter(|s| view.contains_rect(s.clip_rect) && is_line(&s.shape)).count()
        };
        assert_eq!(lines(&mut ws, true), 3, "a line per branch, and the path's");
        assert_eq!(lines(&mut ws, false), 0);
        assert_eq!(lines(&mut ws, true), 3);
    }

    #[test]
    fn sections_and_stations_are_whole_where_the_centerline_crosses_a_cavity() {
        let ctx = egui::Context::default();
        let hole = |p: DVec3| (p - DVec3::new(35.0, 15.0, 10.0)).length();
        // A cavity with a stray voxel on the vessel's axis.
        let vessel = |p: DVec3| tube(p, [8.0, 15.0, 10.0], [60.0, 15.0, 10.0], 6.0) && (hole(p) > 3.5 || hole(p) == 0.0);
        let mut ws = workspace(&ctx, &[("beside", &|p| tube(p, [8.0, 40.0, 10.0], [60.0, 40.0, 10.0], 3.0)), ("vessel", &vessel)]);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        let r = ws.vessels.result.as_ref().unwrap();
        assert_eq!(r.tree.branches.len(), 1);
        for s in r.sections[0].iter().filter(|s| (s.ras[0] - 35.0).abs() < 10.0) {
            assert!((s.equivalent_diameter_mm - 12.0).abs() < 0.6 && (s.radius_mm - 6.0).abs() < 0.6, "{s:?}");
        }
        assert!(r.narrowest[0].is_none_or(|n| n.1 < 5.0), "{:?}", r.narrowest);
        // Compare along the centerline cuts the same.
        ws.compare.source = crate::compare::Source::Segment;
        ws.compare.segment = Some(1);
        ws.start_compare(&ctx, None, None);
        finish(&mut ws, &ctx);
        assert!(ws.comparison_is_current());
        let stations = &ws.compare.result.as_ref().expect("compared").stations[0];
        let near: Vec<f64> = stations.iter().filter(|s| (s.ras[0] - 35.0).abs() < 10.0).map(|s| s.reference.equivalent_diameter_mm).collect();
        assert!(near.len() > 20 && near.iter().all(|d| (d - 12.0).abs() < 0.6), "{near:?}");
        // The segment itself keeps its cavity.
        let mask: Mask = ws.seg.as_ref().unwrap().mask_of(2);
        assert!(!mask.get(35, 15, 12));
    }
}

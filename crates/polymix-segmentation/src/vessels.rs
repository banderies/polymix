//! Vessel analysis of a segment, as SlicerVMTK's Extract centerline and Cross-section
//! analysis: the centerline tree (`mm_segment::centerlines`), the cross-sections along each
//! branch, its narrowest point, a plot of the diameter along the branch (a click there moves
//! the crosshair), and the centerline drawn in the views.

use crate::effects::Outcome;
use crate::SegmentationWorkspace;
use egui::{Color32, Pos2, Rect, RichText, Stroke};
use glam::DVec3;
use mm_segment::{CenterlineParams, Centerlines, CrossSection};
use polymix_imaging::ViewMap;
use polymix_workspace::jobs::Job;

/// A segment's centerline and its cross-sections.
pub(crate) struct VesselResult {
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
    /// The branch shown in the plot.
    pub branch: usize,
    /// Going to a section also turns the planes: one across the vessel, two along it.
    pub align: bool,
}

impl Default for Vessels {
    fn default() -> Self {
        Self { min_branch_mm: 5.0, max_branches: None, pieces: 1, step_mm: 0.5, ends: Vec::new(), placing: false, result: None, refresh: false, branch: 0, align: true }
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
    Ok(VesselResult { label, version, tree, sections, narrowest, diameters })
}

const LINE: Color32 = Color32::from_rgb(255, 150, 60);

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
        let mut go_to = None;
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
            let Some(r) = &v.result else { return };
            if let Some(name) = of {
                crate::look::hint(ui, format!("Of segment “{name}”"));
            }
            if stale {
                crate::look::hint(ui, "(the segments changed since: extract again)");
            }
            egui::Grid::new("segmentation.branches").num_columns(4).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                for h in ["Branch", "Length mm", "⌀ mm (min–max)", "Narrowest"] {
                    ui.label(RichText::new(h).small().strong());
                }
                ui.end_row();
                for (k, b) in r.tree.branches.iter().enumerate() {
                    if ui.selectable_label(v.branch == k, format!("{}{}", k + 1, b.parent.map_or(String::new(), |p| format!(" (of {})", p + 1)))).clicked() {
                        v.branch = k;
                    }
                    ui.label(format!("{:.1}", b.length_mm));
                    ui.label(r.diameters[k].map_or("—".into(), |(lo, hi)| format!("{lo:.2} – {hi:.2}")));
                    match r.narrowest[k] {
                        Some((i, pct)) => {
                            if crate::look::link(ui, format!("{pct:.0}% at {:.1} mm", r.sections[k][i].distance_mm)).on_hover_text("Show it: the crosshair moves there").clicked() {
                                go_to = Some((DVec3::from(r.sections[k][i].ras), DVec3::from(r.sections[k][i].normal)));
                                v.branch = k;
                            }
                        }
                        None => {
                            crate::look::hint(ui, "—");
                        }
                    }
                    ui.end_row();
                }
            });
            let k = v.branch.min(r.sections.len().saturating_sub(1));
            if let Some(sections) = r.sections.get(k) {
                if let Some(i) = diameter_plot(ui, sections, r.narrowest[k].map(|n| n.0)) {
                    go_to = Some((DVec3::from(sections[i].ras), DVec3::from(sections[i].normal)));
                }
                ui.checkbox(&mut v.align, "Turn the planes with the vessel").on_hover_text("Going to a section (a click in the plot or on the narrowest) shows the vessel's cross-section in the view most nearly across it (axial for a vessel running up, sagittal for one running left to right), and the vessel along its length in the other two");
            }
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
        if extract {
            self.extract_centerline(&ctx);
        } else if idle && std::mem::take(&mut self.vessels.refresh) {
            // The centerline shown, whichever segment is selected by now.
            if let Some(label) = self.vessels.result.as_ref().map(|r| r.label) {
                self.extract_centerline_of(label, &ctx);
            }
        }
        if let Some((ras, tangent)) = go_to {
            self.go_to_section(ras, tangent);
        }
    }

    /// Move the crosshair to a cross-section (RAS), and turn the planes with the vessel there
    /// (when chosen).
    pub(crate) fn go_to_section(&mut self, ras: DVec3, tangent: DVec3) {
        let (Some(vol), Some(st)) = (&self.volume, &mut self.state) else { return };
        st.cursor = vol.geometry.matrix().inverse().transform_point3(ras);
        if self.vessels.align {
            st.frames = Some(polymix_imaging::oblique::along_vessel(tangent).0);
            st.resliced = false;
            st.mpr = true;
        }
    }

    /// The centerline in the slice views (the stretch within a slice of each one) and over the
    /// 3D view, and the ends being placed.
    pub(crate) fn paint_vessels(&self, ui: &egui::Ui, maps: &[ViewMap], view3d: Option<Rect>) {
        let (Some(vol), Some(r)) = (&self.volume, &self.vessels.result) else {
            self.paint_ends(ui, maps);
            return;
        };
        let to_voxel = vol.geometry.matrix().inverse();
        // The 3D view's camera, worked out once for every point of every branch.
        let project_3d = view3d.map(|rect| (rect, self.view3d.projector(vol, rect)));
        let mut on_map: Vec<(Pos2, f64)> = Vec::new();
        for (k, b) in r.tree.branches.iter().enumerate() {
            let width = if k == self.vessels.branch { 2.5 } else { 1.5 };
            let pts: Vec<DVec3> = b.points.iter().map(|p| DVec3::from(p.voxel)).collect();
            for m in maps {
                let painter = ui.painter_at(m.rect);
                // Each point placed once, for the segments either side of it.
                on_map.clear();
                on_map.extend(pts.iter().map(|&p| m.project(p)));
                for w in on_map.windows(2) {
                    let ((a, da), (b, db)) = (w[0], w[1]);
                    if da.abs() <= 1.0 && db.abs() <= 1.0 {
                        painter.line_segment([a, b], Stroke::new(width, LINE));
                    }
                }
            }
            if let Some((rect, project)) = &project_3d {
                let painter = ui.painter_at(*rect);
                let line: Vec<Pos2> = pts.iter().filter_map(|&p| project(p)).collect();
                painter.add(egui::Shape::line(line, Stroke::new(width, LINE)));
            }
        }
        // The narrowest section of the branch shown.
        if let Some((i, _)) = r.narrowest.get(self.vessels.branch).copied().flatten() {
            let s = &r.sections[self.vessels.branch][i];
            let v = to_voxel.transform_point3(DVec3::from(s.ras));
            for m in maps {
                let (at, d) = m.project(v);
                if d.abs() <= 1.0 {
                    ui.painter_at(m.rect).circle_stroke(at, 6.0, Stroke::new(2.0, Color32::from_rgb(255, 80, 80)));
                }
            }
        }
        self.paint_ends(ui, maps);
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

/// The narrowest section of a branch and its narrowing (`mm_segment::stenosis`), leaving out the
/// sections within a radius of either end: where a vessel leaves the image, its last sections
/// are cut short, not narrowed.
fn narrowest(sections: &[CrossSection]) -> Option<(usize, f64)> {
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

/// The equivalent diameter along a branch (the narrowest section marked); the section
/// clicked, if any.
fn diameter_plot(ui: &mut egui::Ui, sections: &[CrossSection], narrowest: Option<usize>) -> Option<usize> {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(360.0), 110.0), egui::Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    let valid: Vec<&CrossSection> = sections.iter().filter(|s| s.equivalent_diameter_mm > 0.0).collect();
    if valid.len() < 2 {
        return None;
    }
    let (d0, d1) = (valid[0].distance_mm, valid[valid.len() - 1].distance_mm.max(valid[0].distance_mm + 1e-6));
    let top = valid.iter().map(|s| s.max_diameter_mm.max(s.equivalent_diameter_mm)).fold(0.0, f64::max) * 1.1;
    let inner = rect.shrink2(egui::vec2(28.0, 12.0));
    let at = |d: f64, y: f64| Pos2::new(inner.min.x + ((d - d0) / (d1 - d0)) as f32 * inner.width(), inner.max.y - (y / top.max(1e-6)) as f32 * inner.height());
    let text = ui.visuals().weak_text_color();
    painter.text(Pos2::new(rect.min.x + 4.0, inner.min.y), egui::Align2::LEFT_TOP, format!("{top:.1}"), egui::FontId::proportional(10.0), text);
    painter.text(Pos2::new(rect.min.x + 4.0, inner.max.y), egui::Align2::LEFT_BOTTOM, "0", egui::FontId::proportional(10.0), text);
    painter.text(Pos2::new(inner.max.x, rect.max.y - 1.0), egui::Align2::RIGHT_BOTTOM, format!("{:.0} mm along", d1), egui::FontId::proportional(10.0), text);
    // Min and max diameter as a band, the equivalent diameter as the line.
    let band: Vec<Pos2> = valid.iter().map(|s| at(s.distance_mm, s.max_diameter_mm)).chain(valid.iter().rev().map(|s| at(s.distance_mm, s.min_diameter_mm))).collect();
    painter.add(egui::Shape::closed_line(band, Stroke::new(1.0, LINE.gamma_multiply(0.35))));
    painter.add(egui::Shape::line(valid.iter().map(|s| at(s.distance_mm, s.equivalent_diameter_mm)).collect(), Stroke::new(1.5, LINE)));
    if let Some(s) = narrowest.and_then(|i| sections.get(i)) {
        painter.circle_stroke(at(s.distance_mm, s.equivalent_diameter_mm), 4.0, Stroke::new(1.5, Color32::from_rgb(255, 80, 80)));
    }
    // The section under the pointer, and a click there.
    let pointer = response.hover_pos()?;
    let d = d0 + ((pointer.x - inner.min.x) / inner.width()).clamp(0.0, 1.0) as f64 * (d1 - d0);
    let i = (0..sections.len()).filter(|&i| sections[i].equivalent_diameter_mm > 0.0).min_by(|&a, &b| (sections[a].distance_mm - d).abs().total_cmp(&(sections[b].distance_mm - d).abs()))?;
    let s = &sections[i];
    painter.vline(at(s.distance_mm, 0.0).x, inner.y_range(), Stroke::new(1.0, text));
    painter.text(at(s.distance_mm, top * 0.95), egui::Align2::LEFT_TOP, format!(" {:.1} mm: ⌀ {:.2} ({:.2}–{:.2}), {:.1} mm²", s.distance_mm, s.equivalent_diameter_mm, s.min_diameter_mm, s.max_diameter_mm, s.area_mm2), egui::FontId::proportional(10.0), ui.visuals().text_color());
    response.clicked().then_some(i)
}

#[cfg(test)]
mod tests {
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
    fn tube(p: DVec3, a: [f64; 3], b: [f64; 3], r: f64) -> bool {
        let (a, b) = (DVec3::from(a), DVec3::from(b));
        (p - a.lerp(b, ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0))).length() <= r
    }

    /// A workspace with a segment for each of `segments` (labels from 1), the last selected.
    fn workspace(ctx: &egui::Context, segments: &[(&str, &dyn Fn(DVec3) -> bool)]) -> SegmentationWorkspace {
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
    fn vessel_and_bone(ctx: &egui::Context) -> SegmentationWorkspace {
        let vessel = |p| tube(p, [8.0, 12.0, 10.0], [60.0, 12.0, 10.0], 3.0) || tube(p, [30.0, 12.0, 10.0], [30.0, 28.0, 10.0], 2.0);
        workspace(ctx, &[("vessel", &vessel), ("bone", &|p| tube(p, [10.0, 42.0, 10.0], [50.0, 42.0, 10.0], 3.0))])
    }

    fn finish(ws: &mut SegmentationWorkspace, ctx: &egui::Context) {
        while ws.running.is_some() {
            ws.tick(ctx, true);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// A frame of the Vessels section; the texts drawn and where.
    fn frame(ws: &mut SegmentationWorkspace, ctx: &egui::Context, events: Vec<egui::Event>) -> Vec<(String, Pos2)> {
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
    fn click(ws: &mut SegmentationWorkspace, ctx: &egui::Context, text: &str) {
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
        assert_eq!(lines(&mut ws, true), 2, "a line per branch");
        assert_eq!(lines(&mut ws, false), 0);
        assert_eq!(lines(&mut ws, true), 2);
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
        let stations = &ws.compare.result.as_ref().expect("compared").stations[0];
        let near: Vec<f64> = stations.iter().filter(|s| (s.ras[0] - 35.0).abs() < 10.0).map(|s| s.reference.equivalent_diameter_mm).collect();
        assert!(near.len() > 20 && near.iter().all(|d| (d - 12.0).abs() < 0.6), "{near:?}");
        // The segment itself keeps its cavity.
        let mask: Mask = ws.seg.as_ref().unwrap().mask_of(2);
        assert!(!mask.get(35, 15, 12));
    }
}

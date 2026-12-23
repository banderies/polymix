//! Two scans registered without segmenting them (Two scans → Register by images), and by
//! points matched by hand (Match points); every method tried at once; and the list of the
//! placements found, whichever way, to compare and go back to.
//!
//! No one method suits every pair: a cone-beam CT showing the skull fits an MRI by its edges or
//! by mutual information ([`mm_image::register_images`]), a subtracted angiogram only by its
//! vessels. What tells a good placement from a wrong one best is that methods that do not know
//! of each other agree on it: [`SegmentationWorkspace::agreeing`].

use crate::effects::Outcome;
use crate::{Running, SegmentationWorkspace};
use egui::{Color32, RichText, Stroke};
use glam::{DMat4, DVec3};
use mm_edit::pairs::fit_pairs;
use mm_edit::CurveParams;
use mm_image::{ImageFit, ImagePair, ImageParams, Measure, Motion, ScanSegment, SegmentParams};
use mm_segment::Mask;
use mm_volume::load::LoadedVolume;
use polymix_imaging::ViewMap;
use polymix_workspace::jobs::{with_progress, Job};
use std::sync::Arc;

/// Placements that put the smaller scan's field within this much of each other (mm, at its far
/// corners) are the same one.
const AGREE_MM: f64 = 5.0;
/// Placements kept in the list.
const KEPT: usize = 20;
/// Another placement this good (share of the best's gain) and this far (mm) is a doubt.
const RIVAL: (f64, f64) = (0.8, 8.0);
/// Scans of the same kind correlate at least this well where they fit.
const SAME_KIND: f64 = 0.6;

/// A placement found.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tried {
    pub method: String,
    /// Scan 2's world → scan 1's.
    pub pose: DMat4,
    /// How well it fits, in the method's own terms.
    pub quality: String,
    pub doubts: Vec<String>,
    /// Found on its own, not by refining a placement: what agrees with it is a second opinion.
    pub independent: bool,
}

/// What every method tried at once found, best first.
pub(crate) struct Tries {
    pub found: Vec<Tried>,
    /// Methods that were not tried or found nothing, and why.
    pub left_out: Vec<String>,
    pub every: bool,
}

impl Tried {
    fn by_images(f: &ImageFit, p: &ImageParams, only_vessels: [bool; 2], start: DMat4) -> Self {
        let mut doubts = Vec::new();
        let angiogram = only_vessels.iter().position(|v| *v);
        match (f.measure, angiogram) {
            (Measure::Vessels, None) => doubts.push("Bright vessels is for a scan that shows little but vessels (DSA); neither does: try Edges.".into()),
            (Measure::MutualInformation | Measure::Edges | Measure::Correlation, Some(n)) => doubts.push(format!("Scan {} seems to show only vessels: Bright vessels, or centerlines, suit it better.", n + 1)),
            _ => {}
        }
        if f.measure == Measure::Correlation && f.after < SAME_KIND {
            doubts.push(format!("The two scans' values hardly follow each other (correlation {:.2}): it is for scans of the same kind.", f.after));
        }
        if let Some(r) = f.rival.filter(|r| r.share > RIVAL.0 && r.apart_mm > RIVAL.1) {
            doubts.push(format!("Another placement, {:.0} mm from this one, fits nearly as well ({:.0} %).", r.apart_mm, 100.0 * r.share));
        }
        if f.overlap < 0.6 {
            doubts.push(format!("Only {:.0} % of the smaller scan lies in the other.", 100.0 * f.overlap));
        }
        let turned = turn_deg(start.inverse() * f.pose);
        if p.search && turned > p.max_turn_deg {
            doubts.push(format!("Turned {turned:.0}°, more than was looked for: raise the turn allowed."));
        }
        let next = f.rival.filter(|r| r.apart_mm > RIVAL.1).map_or(String::new(), |r| format!(", next best placement scores {:.0} % of it", 100.0 * r.share));
        Self { method: f.measure.label().into(), pose: f.pose, quality: format!("{:.0} % overlap{next}", 100.0 * f.overlap), doubts, independent: p.search }
    }
}

fn turn_deg(m: DMat4) -> f64 {
    let (_, r, _) = m.to_scale_rotation_translation();
    r.normalize().to_axis_angle().1.to_degrees()
}

type Lines = [Vec<Vec<DVec3>>; 2];

/// What every method needs of the scans.
struct Everything {
    volumes: [Arc<LoadedVolume>; 2],
    start: DMat4,
    params: ImageParams,
    masks: Option<[Mask; 2]>,
    /// Each scan's centerlines, in its own world; or why there are none.
    lines: Result<(Lines, CurveParams), String>,
}

impl Everything {
    fn run(self, progress: &(dyn Fn(f32) -> bool + Sync)) -> anyhow::Result<Tries> {
        let [v1, v2] = &self.volumes;
        let pair = with_progress(progress, 0.0, 0.1, |p| ImagePair::new(v1, v2, p))?;
        let only = pair.shows_only_vessels();
        let measures: &[Measure] = if only.contains(&true) { &[Measure::Vessels] } else { &[Measure::Edges, Measure::MutualInformation, Measure::Correlation] };
        let (mut found, mut left_out) = (Vec::new(), Vec::new());
        if let Some(n) = only.iter().position(|v| *v) {
            left_out.push(format!("Edges, Mutual information and Correlation: scan {} seems to show only vessels", n + 1));
        }
        let params = ImageParams { search: true, ..self.params };
        for (k, &m) in measures.iter().enumerate() {
            let r = with_progress(progress, 0.1 + 0.6 * k as f32 / measures.len() as f32, 0.6 / measures.len() as f32, |p| pair.register(m, self.start, &params, p));
            match r {
                Ok(f) if m == Measure::Correlation && f.after < SAME_KIND => left_out.push(format!("Correlation: the scans are of different kinds (correlation {:.2})", f.after)),
                Ok(f) => found.push(Tried::by_images(&f, &params, only, self.start)),
                Err(e) if e.to_string() == "cancelled" => return Err(e),
                Err(e) => left_out.push(format!("{}: {e:#}", m.label())),
            }
        }
        match self.lines {
            Ok(([first, mut second], p)) => {
                second.iter_mut().flatten().for_each(|x| *x = self.start.transform_point3(*x));
                let p = CurveParams { search: true, max_turn_deg: self.params.max_turn_deg, ..p };
                let fits = with_progress(progress, 0.7, 0.15, |q| mm_edit::register_curves(&second, &first, &p, Some(&|f| q(f)))?.ok_or_else(|| anyhow::anyhow!("cancelled")));
                match fits {
                    Ok(fits) if !fits.is_empty() => {
                        let f = &fits[0];
                        found.push(Tried {
                            method: "Centerlines".into(),
                            pose: DMat4::from_scale_rotation_translation(DVec3::splat(f.scale), f.rotation, f.translation) * self.start,
                            quality: format!("{:.0} % matched, {:.2} mm apart", 100.0 * f.share(), f.median_mm),
                            doubts: mm_edit::curve_doubts(&fits, 0, &p),
                            independent: true,
                        });
                    }
                    Ok(_) => left_out.push("Centerlines: no match between them".into()),
                    Err(e) if e.to_string() == "cancelled" => return Err(e),
                    Err(e) => left_out.push(format!("Centerlines: {e:#}")),
                }
            }
            Err(why) => left_out.push(format!("Centerlines: {why}")),
        }
        rank(&mut found, &field(v1, v2));
        // The segments' surfaces refine the best of them: not a second opinion on it.
        match (&self.masks, found.first().map(|f| f.pose)) {
            (Some([m1, m2]), Some(from)) => {
                let p = SegmentParams { motion: self.params.motion, ..Default::default() };
                let r = with_progress(progress, 0.85, 0.15, |q| mm_image::register_segments(ScanSegment { mask: m1, geometry: &v1.geometry }, ScanSegment { mask: m2, geometry: &v2.geometry }, from, &p, q));
                match r {
                    Ok(r) => found.push(by_surfaces(&r, format!("Surfaces, from {}", found[0].method.to_lowercase()))),
                    Err(e) if e.to_string() == "cancelled" => return Err(e),
                    Err(e) => left_out.push(format!("Segments' surfaces: {e:#}")),
                }
            }
            (None, _) => left_out.push("Segments' surfaces: both scans need visible segments".into()),
            _ => {}
        }
        Ok(Tries { found, left_out, every: true })
    }
}

/// A registration of the segments' surfaces, for the list.
pub(crate) fn by_surfaces(r: &mm_image::SegmentRegistration, method: String) -> Tried {
    Tried { method, pose: r.pose, quality: format!("{:.2} mm apart, {:.0} % within 1 mm", r.after.median_mm, 100.0 * r.after.within_1mm), doubts: Vec::new(), independent: false }
}

/// The far corners of the smaller scan's field, and whether that is scan 2.
fn field(v1: &LoadedVolume, v2: &LoadedVolume) -> (Vec<DVec3>, bool) {
    let size = |v: &LoadedVolume| v.geometry.matrix().determinant().abs() * v.voxel_count() as f64;
    let second = size(v2) <= size(v1);
    let v = if second { v2 } else { v1 };
    let far = DVec3::from_array(v.dims.map(|n| n as f64 - 1.0));
    // (In from the grid's corners: a cone-beam CT has nothing there.)
    let at = |b: bool| if b { 0.85 } else { 0.15 };
    ((0..8).map(|c| v.geometry.world(far * DVec3::new(at(c & 1 > 0), at(c & 2 > 0), at(c & 4 > 0)))).collect(), second)
}

/// The largest distance between where two placements put the field (mm).
fn apart(field: &(Vec<DVec3>, bool), a: DMat4, b: DMat4) -> f64 {
    let (a, b) = if field.1 { (a, b) } else { (a.inverse(), b.inverse()) };
    field.0.iter().map(|p| (a.transform_point3(*p) - b.transform_point3(*p)).length()).fold(0.0, f64::max)
}

/// The methods in `found` that found, on their own, the same placement as number `k`.
fn agreeing<'a>(found: &'a [Tried], k: usize, field: &(Vec<DVec3>, bool)) -> Vec<&'a str> {
    let mut out: Vec<&str> = Vec::new();
    for t in found.iter().filter(|t| t.independent && t.method != found[k].method && apart(field, t.pose, found[k].pose) <= AGREE_MM) {
        if !out.contains(&t.method.as_str()) {
            out.push(&t.method);
        }
    }
    out
}

/// Best first: those most others agree with, then those with fewer doubts, then as they came.
fn rank(found: &mut Vec<Tried>, field: &(Vec<DVec3>, bool)) {
    let mut keys: Vec<(usize, usize, usize)> = (0..found.len()).map(|k| (usize::MAX - agreeing(found, k, field).len(), found[k].doubts.len(), k)).collect();
    keys.sort_unstable();
    *found = keys.into_iter().map(|(_, _, k)| found[k].clone()).collect();
}

impl SegmentationWorkspace {
    fn pair_field(&self) -> Option<(Vec<DVec3>, bool)> {
        self.scan_pair().map(|(a, b)| field(a, b))
    }

    /// Add a placement found to the list (in place of the same method's last, if it is the same).
    pub(crate) fn remember(&mut self, t: Tried) {
        let Some(f) = self.pair_field() else { return };
        self.scans.tries.retain(|x| x.method != t.method || apart(&f, x.pose, t.pose) > 0.05);
        self.scans.tries.push(t);
        if self.scans.tries.len() > KEPT {
            self.scans.tries.remove(0);
        }
    }

    fn image_params(&self) -> ImageParams {
        ImageParams { motion: self.scans.motion, ..self.scans.image_params }
    }

    fn two_volumes(&self) -> Result<[Arc<LoadedVolume>; 2], String> {
        self.scan_pair().map(|(a, b)| [a.clone(), b.clone()]).ok_or_else(|| "Open a second scan first".into())
    }

    /// Place scan 2 on scan 1 by the images, in the background.
    pub(crate) fn start_image_registration(&mut self, ctx: &egui::Context) -> Result<String, String> {
        self.ready_to_place()?;
        let [v1, v2] = self.two_volumes()?;
        let (start, measure, params) = (self.scans.pose, self.scans.measure, self.image_params());
        let what = format!("Registering by {}", measure.label().to_lowercase());
        let job = Job::spawn(what.clone(), ctx.clone(), move |progress| {
            let pair = with_progress(progress, 0.0, 0.2, |p| ImagePair::new(&v1, &v2, p))?;
            let fit = with_progress(progress, 0.2, 0.8, |p| pair.register(measure, start, &params, p))?;
            Ok(Outcome::Tried(Box::new(Tries { found: vec![Tried::by_images(&fit, &params, pair.shows_only_vessels(), start)], left_out: Vec::new(), every: false })))
        });
        self.running = Some(Running { what: what.clone(), job, bypass: false });
        Ok(format!("{what} (in the background)"))
    }

    /// Every method that suits the scans, in the background: the one most others agree with is
    /// placed.
    pub(crate) fn start_every_method(&mut self, ctx: &egui::Context) -> Result<String, String> {
        self.ready_to_place()?;
        let volumes = self.two_volumes()?;
        let (s1, s2) = self.seg_pair();
        let masks = match (s1.map(|s| self.scans.pick[0].mask(s)), s2.map(|s| self.scans.pick[1].mask(s))) {
            (Some(a), Some(b)) if a.count() > 0 && b.count() > 0 => Some([a, b]),
            _ => None,
        };
        let all = Everything { volumes, start: self.scans.pose, params: self.image_params(), masks, lines: self.line_pair().map(|l| (l, self.scans.line_params)) };
        let what = "Trying every registration method";
        let job = Job::spawn(what, ctx.clone(), move |progress| with_progress(progress, 0.0, 1.0, |p| Ok(Outcome::Tried(Box::new(all.run(p)?)))));
        self.running = Some(Running { what: what.into(), job, bypass: false });
        Ok(format!("{what} (in the background)"))
    }

    /// Placements found: the first is applied (one undo step), all are listed. What to say, and
    /// whether it is a warning.
    pub(crate) fn tried(&mut self, r: Tries) -> (String, bool) {
        self.scans.left_out = r.left_out;
        let Some(best) = r.found.first().cloned() else {
            return (format!("No method found a placement: {}", self.scans.left_out.join("; ")), true);
        };
        if r.every {
            self.scans.tries.clear();
        }
        for t in r.found {
            self.remember(t);
        }
        self.scans.set_pose(best.pose);
        let k = self.scans.tries.iter().position(|t| *t == best).unwrap_or(0);
        let with = self.agreeing(k);
        let said = format!("Registered by {}: {}", best.method.to_lowercase(), best.quality);
        if !with.is_empty() {
            (format!("{said}. Also found by {}", with.join(" and ").to_lowercase()), false)
        } else if let Some(d) = best.doubts.first() {
            (format!("{said}. Check it: {d}"), true)
        } else if r.every {
            let others = self.scans.tries.iter().filter(|t| t.independent).count() > 1;
            (format!("{said}. {}", if others { "No other method agrees with it: compare the placements found, with the opacity slider" } else { "Nothing else could be tried to confirm it: check it with the opacity slider" }), true)
        } else {
            (said, false)
        }
    }

    /// The other methods that found the placement number `k` of the list on their own.
    pub(crate) fn agreeing(&self, k: usize) -> Vec<String> {
        let Some(f) = self.pair_field().filter(|_| k < self.scans.tries.len()) else { return Vec::new() };
        agreeing(&self.scans.tries, k, &f).into_iter().map(String::from).collect()
    }

    /// Place scan 2 as number `k` of the list has it (one undo step).
    pub(crate) fn choose_try(&mut self, k: usize) -> Result<String, String> {
        let t = self.scans.tries.get(k).ok_or_else(|| format!("There is no placement {} in the list ({} found)", k + 1, self.scans.tries.len()))?.clone();
        self.scans.set_pose(t.pose);
        Ok(format!("Placed by {}: {}", t.method.to_lowercase(), t.quality))
    }

    // ------------------------------------------------------------------ Match points

    /// The crosshair is in the scan in the views (side by side it follows the other's, which may
    /// go on where this one ends).
    fn crosshair_inside(&self) -> Result<(), String> {
        let (Some(v), Some(s)) = (&self.volume, &self.state) else { return Ok(()) };
        let there = (0..3).all(|a| (-0.5..=v.dims[a] as f64 - 0.5).contains(&s.cursor[a]));
        there.then_some(()).ok_or_else(|| "The crosshair is outside this scan".into())
    }

    /// The crosshair, in the world of the scan in the views, added to that scan's points.
    pub(crate) fn add_match_point(&mut self) -> Result<String, String> {
        let (Some(v), Some(s)) = (&self.volume, &self.state) else { return Err("No scan is open".into()) };
        self.crosshair_inside()?;
        let (n, p) = (self.scans.editing_second as usize, v.geometry.world(s.cursor));
        self.scans.points[n].push(p);
        let count = self.scans.points[n].len();
        self.select_point(Some((crate::points::Set::Matches, count - 1)));
        Ok(format!("Point {count} on scan {}", n + 1))
    }

    /// Point number `k` of the scan in the views, put at the crosshair.
    pub(crate) fn move_match_point(&mut self, k: usize) -> Result<String, String> {
        let (Some(v), Some(s)) = (&self.volume, &self.state) else { return Err("No scan is open".into()) };
        self.crosshair_inside()?;
        let n = self.scans.editing_second as usize;
        let p = self.scans.points[n].get_mut(k).ok_or_else(|| format!("There is no point {} on scan {}", k + 1, n + 1))?;
        *p = v.geometry.world(s.cursor);
        Ok(format!("Moved point {} on scan {}", k + 1, n + 1))
    }

    /// Scan `n`'s points (0: scan 1) in voxels of the scan in the views, where the placement
    /// puts them; none without a second scan.
    pub(crate) fn match_points(&self, n: usize) -> Vec<DVec3> {
        let Some(vol) = self.volume.as_ref().filter(|_| self.scans.other.is_some()) else { return Vec::new() };
        let to_voxel = vol.geometry.matrix().inverse();
        let map = if n == self.scans.editing_second as usize { to_voxel } else { to_voxel * self.scans.to_other_world().inverse() };
        self.scans.points[n].iter().map(|p| map.transform_point3(*p)).collect()
    }

    pub(crate) fn remove_match_point(&mut self, k: usize) -> Result<String, String> {
        if self.scans.points.iter().all(|p| k >= p.len()) {
            return Err(format!("There is no point {}", k + 1));
        }
        let both = self.scans.points.iter().all(|p| k < p.len());
        for p in self.scans.points.iter_mut().filter(|p| k < p.len()) {
            p.remove(k);
        }
        // (The ones after it have moved up: none stays selected in its place.)
        self.points.forget();
        Ok(format!("Removed point {}{}", k + 1, if both { " from both scans" } else { "" }))
    }

    /// Place scan 2 so its points lie on scan 1's (one undo step).
    pub(crate) fn register_points(&mut self) -> Result<(String, bool), String> {
        self.ready_to_place()?;
        if self.scan_pair().is_none() {
            return Err("Open a second scan first".into());
        }
        let [first, second] = &self.scans.points;
        let scale = self.scans.motion != Motion::Rigid;
        let n = first.len().min(second.len());
        // (Moving only, the turn it has is kept.)
        let now = self.scans.pose;
        let placed: Vec<DVec3> = second.iter().map(|p| now.transform_point3(*p)).collect();
        let f = fit_pairs(&placed, first, scale).ok_or("Mark the same landmark in both scans first")?;
        let pose = DMat4::from_scale_rotation_translation(DVec3::splat(f.scale), f.rotation, f.translation) * now;
        let mut doubts = Vec::new();
        if !f.turned {
            doubts.push("Only moved, not turned: that takes three points or more that are not in a line.".to_string());
        } else if n == 3 {
            doubts.push("With three points a slip in one does not show: add a fourth.".into());
        }
        let worst = f.residuals.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, mm)) = worst.filter(|w| w.1 > 5.0) {
            doubts.push(format!("Point {} lies {mm:.1} mm off its match: check that it marks the same place in both.", k + 1));
        }
        let t = Tried { method: "Matched points".into(), pose, quality: format!("{n} pair{}, {:.1} mm apart (RMS)", if n == 1 { "" } else { "s" }, f.rms), doubts, independent: f.turned };
        let said = format!("Placed by matched points: {}", t.quality);
        let warn = t.doubts.first().cloned();
        self.remember(t);
        self.scans.set_pose(pose);
        Ok(match warn {
            Some(w) => (format!("{said}. {w}"), true),
            None => (said, false),
        })
    }

    /// The matched points in the slice views (see [`Self::paint_matches`]).
    pub(crate) fn paint_match_points(&self, ui: &egui::Ui, maps: &[ViewMap]) {
        self.paint_matches(|v, draw| {
            for m in maps {
                let (at, d) = m.project(v);
                if d.abs() <= 1.5 {
                    draw(&ui.painter_at(m.rect), at, d.abs() <= crate::points::ON_SLICE);
                }
            }
        });
    }

    /// Draw the matched points: this scan's filled, the other's (where it is placed) as rings.
    /// `each` is given where one is (in voxels) and what draws it at a place on the screen, in
    /// full or (from the slice beside it) faintly.
    pub(crate) fn paint_matches(&self, each: impl Fn(DVec3, &dyn Fn(&egui::Painter, egui::Pos2, bool))) {
        let here = self.scans.editing_second as usize;
        for n in [0, 1] {
            for (k, p) in self.match_points(n).into_iter().enumerate() {
                let (v, out) = if n == here { self.points.shown(crate::points::Set::Matches, k, p) } else { (p, 0.0) };
                each(v, &|painter, at, full| {
                    let colour = if full { POINT[n] } else { POINT[n].gamma_multiply(0.4) };
                    if n == here {
                        if full {
                            crate::points::ring(painter, at, 4.0, out);
                        }
                        painter.circle_filled(at, if full { 4.0 } else { 2.5 }, colour);
                    } else {
                        painter.circle_stroke(at, 6.0, Stroke::new(1.5, colour));
                    }
                    let off = if n == here { egui::vec2(6.0, -4.0) } else { egui::vec2(8.0, 12.0) };
                    painter.text(at + off, egui::Align2::LEFT_BOTTOM, format!("{}", k + 1), egui::FontId::proportional(12.0), colour);
                });
            }
        }
    }

    // ------------------------------------------------------------------ the panel

    /// Every method at once, and the placements found.
    pub(crate) fn tries_ui(&mut self, ui: &mut egui::Ui, idle: bool) -> Option<Result<String, String>> {
        let mut act = None;
        ui.label(RichText::new("Register").strong());
        let r = ui.add_enabled(idle, egui::Button::new("Try every method")).on_hover_text("Runs each method below that suits these scans (with the centerlines and segments, where both scans have them), and places scan 2 where most of them agree. The rest are listed, to look at with the opacity slider (Undo takes it back)");
        if r.clicked() {
            act = Some(self.start_every_method(&ui.ctx().clone()));
        }
        if self.scans.tries.is_empty() && self.scans.left_out.is_empty() {
            return act;
        }
        let Some(f) = self.pair_field() else { return act };
        let mut choose = None;
        let now = self.scans.pose;
        let current = self.scans.tries.iter().rposition(|t| apart(&f, t.pose, now) < 0.01);
        if !self.scans.tries.is_empty() {
            ui.weak("Placements found (click one to place scan 2 there):");
        }
        egui::Grid::new("segmentation.tries").num_columns(3).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
            for (k, t) in self.scans.tries.iter().enumerate() {
                let with = agreeing(&self.scans.tries, k, &f);
                let mark = if !with.is_empty() { "✓ " } else if !t.doubts.is_empty() { "⚠ " } else { "" };
                let hover = format!("{}{}{}", t.quality, if with.is_empty() { String::new() } else { format!("\nFound also by: {}", with.join(", ")) }, t.doubts.iter().map(|d| format!("\n⚠ {d}")).collect::<String>());
                if ui.add_enabled(idle, egui::Button::selectable(current == Some(k), format!("{mark}{}", t.method))).on_hover_text(hover).clicked() {
                    choose = Some(k);
                }
                ui.label(RichText::new(if with.is_empty() { "—".to_string() } else { format!("{} agree{}", with.len(), if with.len() == 1 { "s" } else { "" }) }).small()).on_hover_text("Other methods that found the same placement on their own (within 5 mm across the smaller scan). The best sign that it is right");
                ui.label(RichText::new(if current == Some(k) { "here".to_string() } else { format!("{:.1} mm away", apart(&f, t.pose, now)) }).small()).on_hover_text("How far it puts the smaller scan from where it is now, at most");
                ui.end_row();
            }
        });
        if let Some(k) = current {
            for d in &self.scans.tries[k].doubts {
                ui.colored_label(crate::WARN, format!("⚠ {d}"));
            }
            let with = agreeing(&self.scans.tries, k, &f);
            if !with.is_empty() {
                ui.colored_label(Color32::from_rgb(120, 210, 130), format!("✓ Also found by {}", with.join(" and ").to_lowercase()));
            }
        }
        if !self.scans.left_out.is_empty() {
            ui.weak(format!("Not tried, or found nothing: {}", self.scans.left_out.len())).on_hover_text(self.scans.left_out.join("\n"));
        }
        if let Some(k) = choose {
            act = Some(self.choose_try(k));
        }
        act
    }

    pub(crate) fn images_ui(&mut self, ui: &mut egui::Ui, idle: bool) -> Option<Result<String, String>> {
        let mut act = None;
        ui.label(RichText::new("Register by images").strong());
        ui.weak("Needs no segments. For scans that show the skull or the head, start with Edges; for a DSA that shows only vessels, Bright vessels.");
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("segmentation.images.measure").selected_text(self.scans.measure.label()).width(150.0).show_ui(ui, |ui| {
                for m in Measure::ALL {
                    ui.selectable_value(&mut self.scans.measure, m, m.label()).on_hover_text(about(m));
                }
            })
            .response
            .on_hover_text(about(self.scans.measure));
            self.motion_combo(ui, "segmentation.images.motion");
        });
        ui.horizontal(|ui| {
            let p = &mut self.scans.image_params;
            ui.checkbox(&mut p.search, "Search everywhere").on_hover_text("Look for the fit wherever scan 2 lies. Off: only refine the placement as it is (within about a centimetre), which a very small cone-beam field may need: place it roughly first");
            ui.add_enabled(p.search, egui::DragValue::new(&mut p.max_turn_deg).speed(1.0).range(5.0..=180.0).suffix("°")).on_hover_text("How far scan 2 may be turned from how it lies. 45° suits scans whose patient orientation is right; 180° for one whose is not (slower)");
            ui.label("turned at most");
        });
        if ui.add_enabled(idle, egui::Button::new("Register by images")).on_hover_text("Place scan 2 on scan 1 by the images themselves (Undo takes it back)").clicked() {
            act = Some(self.start_image_registration(&ui.ctx().clone()));
        }
        act
    }

    pub(crate) fn points_ui(&mut self, ui: &mut egui::Ui, idle: bool) -> Option<Result<String, String>> {
        let mut act = None;
        let n = [self.scans.points[0].len(), self.scans.points[1].len()];
        egui::CollapsingHeader::new(RichText::new("Match points").strong()).id_salt("segmentation.points").default_open(n != [0, 0]).show(ui, |ui| {
            let here = self.scans.editing_second as usize;
            ui.weak("Mark the same landmarks in both scans, in the same order: click one in a view, Add, then switch scans and add its match. Three or more (best four, spread out) turn scan 2 as well as move it.");
            let free = self.matches_free();
            ui.weak(if free {
                "In a view, drag a point to move it in this scan; right-click it to delete it in both."
            } else {
                "To drag or delete points in the views, put the tool in use away (Esc) and turn Info on."
            });
            ui.horizontal(|ui| {
                if ui.button(format!("Add point {} on scan {}", n[here] + 1, here + 1)).on_hover_text("At the crosshair, in the scan in the views").clicked() {
                    act = Some(self.add_match_point());
                }
                if ui.add_enabled(n != [0, 0], egui::Button::new("Clear")).clicked() {
                    self.scans.points = Default::default();
                }
            });
            let mut remove = None;
            let mut go = None;
            egui::Grid::new("segmentation.points").num_columns(4).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                for k in 0..n[0].max(n[1]) {
                    let pair = [self.scans.points[0].get(k), self.scans.points[1].get(k)];
                    if ui.add_enabled(pair[here].is_some(), egui::Button::new(format!("{}", k + 1)).small()).on_hover_text(if free { "Put the crosshair on it and select it (Backspace deletes it in both scans)" } else { "Put the crosshair on it" }).clicked() {
                        go = pair[here].copied().map(|p| (k, p));
                    }
                    ui.label(RichText::new(match pair {
                        [Some(_), Some(_)] => "both scans".to_string(),
                        [Some(_), None] => "scan 1: add it on scan 2".into(),
                        _ => "scan 2: add it on scan 1".into(),
                    }).small());
                    ui.label(RichText::new(match pair {
                        [Some(a), Some(b)] => format!("{:.1} mm apart", (self.scans.pose.transform_point3(*b) - *a).length()),
                        _ => String::new(),
                    }).small());
                    if ui.small_button("✕").on_hover_text("Remove it from both scans").clicked() {
                        remove = Some(k);
                    }
                    ui.end_row();
                }
            });
            if let (Some((k, p)), Some(v), Some(s)) = (go, &self.volume, &mut self.state) {
                s.cursor = v.geometry.matrix().inverse().transform_point3(p);
                self.select_point(Some((crate::points::Set::Matches, k)));
            }
            if let Some(k) = remove {
                act = Some(self.remove_match_point(k));
            }
            if ui.add_enabled(idle && n[0].min(n[1]) > 0, egui::Button::new("Place by points")).on_hover_text("Lay scan 2's points on scan 1's (with one scale too, when Rigid + scale or Affine is chosen)").clicked() {
                match self.register_points() {
                    Ok((said, warn)) => self.say(said, warn),
                    Err(e) => act = Some(Err(e)),
                }
            }
        });
        act
    }

    // ------------------------------------------------------------------ agents

    pub(crate) fn images_json(&self) -> serde_json::Value {
        use polymix_workspace::agent::round;
        use serde_json::json;
        let f = self.pair_field();
        let now = self.scans.pose;
        json!({
            "measure": self.scans.measure.key(),
            "search_everywhere": self.scans.image_params.search,
            "max_turn_deg": self.scans.image_params.max_turn_deg,
            "placements_found": self.scans.tries.iter().enumerate().map(|(k, t)| json!({
                "number": k + 1,
                "method": t.method,
                "quality": t.quality,
                "agreeing_methods": self.agreeing(k),
                "cautions": t.doubts,
                "from_current_placement_mm": f.as_ref().map(|f| round(apart(f, t.pose, now), 2)),
            })).collect::<Vec<_>>(),
            "left_out": self.scans.left_out,
            "matched_points_ras": self.scans.points.iter().map(|p| p.iter().map(|p| [round(p.x, 2), round(p.y, 2), round(p.z, 2)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        })
    }

    /// The image and point parts of the agent's `two_scans` action; what was done.
    pub(crate) fn images_act(&mut self, a: &polymix_workspace::agent::Args, ctx: &egui::Context) -> Result<Vec<String>, String> {
        let mut done = Vec::new();
        if let Some(m) = a.opt_str("measure") {
            self.scans.measure = Measure::ALL.into_iter().find(|x| x.key() == m).ok_or("measure must be mutual_information, edges, vessels or correlation")?;
            done.push(format!("measuring by {}", self.scans.measure.label().to_lowercase()));
        }
        // (The centerlines take these too, and say so.)
        if let Some(b) = a.opt_bool("search_everywhere") {
            self.scans.image_params.search = b;
        }
        if let Some(d) = a.opt_f64("max_turn_deg") {
            self.scans.image_params.max_turn_deg = d.clamp(5.0, 180.0);
        }
        if let Some(k) = a.opt_usize("remove_point") {
            done.push(self.remove_match_point(k.checked_sub(1).ok_or("Points are counted from 1")?)?);
        }
        if let Some(k) = a.opt_usize("move_point") {
            done.push(self.move_match_point(k.checked_sub(1).ok_or("Points are counted from 1")?)?);
        }
        if a.opt_bool("clear_points") == Some(true) {
            self.scans.points = Default::default();
            done.push("points cleared".into());
        }
        if a.opt_bool("add_point") == Some(true) {
            done.push(self.add_match_point()?);
        }
        if let Some(k) = a.opt_usize("choose_placement") {
            done.push(self.choose_try(k.checked_sub(1).ok_or("Placements are counted from 1")?)?);
        }
        if a.opt_bool("register_points") == Some(true) {
            done.push(self.register_points()?.0);
        }
        if a.opt_bool("try_every_method") == Some(true) {
            done.push(self.start_every_method(ctx)?);
        } else if a.opt_bool("register_images") == Some(true) {
            done.push(self.start_image_registration(ctx)?);
        }
        Ok(done)
    }
}

/// Points of scan 1 and of scan 2.
const POINT: [Color32; 2] = [Color32::from_rgb(90, 180, 240), Color32::from_rgb(240, 150, 60)];

fn about(m: Measure) -> &'static str {
    match m {
        Measure::MutualInformation => "How well one scan's values foretell the other's: what clinical fusion software commonly uses for CT with MR. Needs a good part of the head in both",
        Measure::Edges => "Edges on edges running the same way (skull, skin, air): CT with MR, and the steadiest for a small cone-beam field",
        Measure::Vessels => "Bright tubes on bright tubes, found by their shape: for a DSA that shows only contrast, without segmenting it",
        Measure::Correlation => "Values that rise and fall together: two scans of the same kind (MRI with MRI, CT with CT)",
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::scans::tests::{act, scan, segment_vessels};
    use crate::Source;
    use serde_json::json;

    pub(crate) fn source(name: &str) -> Source {
        Source { name: name.into(), first_file: None, files: 0, label: name.into(), volumes: 1, save_dir: None, image: None, missing: false }
    }

    /// Two scans of the same vessels, and where scan 2 truly lies (its world → scan 1's).
    pub(crate) fn two(ctx: &egui::Context) -> (SegmentationWorkspace, DMat4) {
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        let truth = DMat4::from_translation(DVec3::new(6.0, -5.0, 4.0)) * DMat4::from_axis_angle(DVec3::new(0.3, -0.5, 1.0).normalize(), 0.35);
        let mut ws = SegmentationWorkspace::new(ctx, None);
        ws.finish_loading(Ok(scan("mri", [70, 66, 56], 0.8, axes, DVec3::new(0.0, -2.0, 0.0), DMat4::IDENTITY)), false);
        ws.source = Some(source("mri"));
        ws.finish_second(Ok(scan("dsa", [64, 64, 60], 0.7, axes, truth.inverse().transform_point3(DVec3::new(0.0, -2.0, 0.0)), truth)), source("dsa"));
        (ws, truth)
    }

    fn off(ws: &SegmentationWorkspace, pose: DMat4, truth: DMat4) -> f64 {
        apart(&ws.pair_field().unwrap(), pose, truth)
    }

    #[test]
    fn every_method_is_tried_and_the_one_others_agree_with_is_placed() {
        let ctx = egui::Context::default();
        let (mut ws, truth) = two(&ctx);
        let start = ws.scans.pose;
        // Nothing segmented: the images alone, and what was left out is said.
        act(&mut ws, &ctx, "two_scans", json!({"try_every_method": true})).unwrap();
        let e = off(&ws, ws.scans.pose, truth);
        eprintln!("images alone: {e:.2} mm; {:?}; left out {:?}", ws.message, ws.scans.left_out);
        assert!(e < 1.5, "{e}");
        assert_eq!(ws.scans.tries.len(), 1);
        assert!(ws.message.as_ref().unwrap().1, "one method alone is to be checked: {:?}", ws.message);
        assert!(ws.scans.left_out.iter().any(|l| l.starts_with("Centerlines")) && ws.scans.left_out.iter().any(|l| l.starts_with("Segments")));
        assert!(ws.scans.undo_pose() && ws.scans.pose == start, "one undo step");
        // With segments and centerlines, those are tried too.
        for n in [2, 1] {
            ws.switch_scan().unwrap();
            assert_eq!(ws.scans.editing_second, n == 2);
            segment_vessels(&mut ws);
            act(&mut ws, &ctx, "centerline", json!({"segment": "lumen", "max_branches": 3})).unwrap();
        }
        act(&mut ws, &ctx, "two_scans", json!({"try_every_method": true})).unwrap();
        let e = off(&ws, ws.scans.pose, truth);
        eprintln!("all: {e:.2} mm; {:?}", ws.message);
        assert!(e < 1.5, "{e}");
        assert!(ws.message.as_ref().is_some_and(|m| !m.1 && m.0.contains("Also found by")), "{:?}", ws.message);
        let methods: Vec<&str> = ws.scans.tries.iter().map(|t| t.method.as_str()).collect();
        assert!(methods.contains(&"Bright vessels") && methods.contains(&"Centerlines") && methods.iter().any(|m| m.starts_with("Surfaces, from")), "{methods:?}");
        let state = crate::agent::tests_state(&mut ws)["two_scans"]["image_registration"].clone();
        assert!(!state["placements_found"][0]["agreeing_methods"].as_array().unwrap().is_empty(), "{state}");
        // Another of them is placed at a click; one that is not there is refused.
        let last = ws.scans.tries.len();
        act(&mut ws, &ctx, "two_scans", json!({"choose_placement": last})).unwrap();
        assert_eq!(ws.scans.pose, ws.scans.tries[last - 1].pose);
        assert!(act(&mut ws, &ctx, "two_scans", json!({"choose_placement": last + 1})).is_err());
        // Closing scan 2 leaves nothing of it behind.
        act(&mut ws, &ctx, "two_scans", json!({"close": true, "discard_edits": true})).unwrap();
        assert!(ws.scans.tries.is_empty() && ws.scans.left_out.is_empty());
    }

    #[test]
    fn one_method_is_run_with_scan_2_in_the_views_too_and_warned_of_when_it_does_not_suit() {
        let ctx = egui::Context::default();
        let (mut ws, truth) = two(&ctx);
        ws.switch_scan().unwrap();
        act(&mut ws, &ctx, "two_scans", json!({"register_images": true, "measure": "vessels"})).unwrap();
        let e = off(&ws, ws.scans.pose, truth);
        assert!(e < 1.5, "{e} {:?}", ws.message);
        act(&mut ws, &ctx, "two_scans", json!({"register_images": true, "measure": "mutual_information"})).unwrap();
        assert!(ws.scans.tries.last().unwrap().doubts.iter().any(|d| d.contains("only vessels")), "{:?}", ws.scans.tries);
        assert!(act(&mut ws, &ctx, "two_scans", json!({"measure": "nonsense"})).is_err());
    }

    #[test]
    fn placements_agree_only_when_found_independently_and_close() {
        let field = (vec![DVec3::ZERO, DVec3::X * 100.0], true);
        let t = |method: &str, mm: f64, independent: bool| Tried { method: method.into(), pose: DMat4::from_translation(DVec3::Y * mm), quality: String::new(), doubts: Vec::new(), independent };
        let mut found = vec![t("A", 40.0, true), t("B", 1.0, true), t("C", 3.0, true), t("D", 40.0, false), t("B", 2.0, true)];
        assert!(agreeing(&found, 0, &field).is_empty(), "D only refined it");
        assert_eq!(agreeing(&found, 1, &field), ["C"], "not B with itself");
        rank(&mut found, &field);
        // (D refined A, so A stands behind it; nothing stands behind A.)
        assert_eq!((found[0].method.as_str(), found.last().unwrap().method.as_str()), ("B", "A"));
    }

    #[test]
    fn matched_points_place_scan_2() {
        let ctx = egui::Context::default();
        let (mut ws, truth) = two(&ctx);
        let marks = [DVec3::new(-16.0, -6.0, -10.0), DVec3::new(14.0, 8.0, 4.0), DVec3::new(6.0, -12.0, 9.0), DVec3::new(-2.0, 0.0, -2.0)];
        assert!(act(&mut ws, &ctx, "two_scans", json!({"register_points": true})).is_err(), "no points yet");
        for second in [false, true] {
            if second {
                ws.switch_scan().unwrap();
            }
            for m in marks {
                let world = if second { truth.inverse().transform_point3(m) } else { m };
                let v = ws.volume.as_ref().unwrap().geometry.matrix().inverse().transform_point3(world);
                ws.state.as_mut().unwrap().cursor = v;
                act(&mut ws, &ctx, "two_scans", json!({"add_point": true})).unwrap();
            }
        }
        assert_eq!([ws.scans.points[0].len(), ws.scans.points[1].len()], [4, 4]);
        // One pair only moves; all of them turn too.
        let all = ws.scans.points.clone();
        ws.scans.points.iter_mut().for_each(|p| p.truncate(1));
        let (said, warn) = ws.register_points().unwrap();
        assert!(warn && said.contains("Only moved"), "{said}");
        ws.scans.points = all;
        act(&mut ws, &ctx, "two_scans", json!({"register_points": true})).unwrap();
        assert!(off(&ws, ws.scans.pose, truth) < 1e-6);
        // A slip in one is pointed out.
        ws.scans.points[1][2] += DVec3::X * 25.0;
        let (said, warn) = ws.register_points().unwrap();
        assert!(warn && said.contains("Point 3"), "{said}");
        act(&mut ws, &ctx, "two_scans", json!({"remove_point": 3})).unwrap();
        assert_eq!([ws.scans.points[0].len(), ws.scans.points[1].len()], [3, 3]);
        act(&mut ws, &ctx, "two_scans", json!({"clear_points": true})).unwrap();
        assert!(ws.scans.points.iter().all(Vec::is_empty));
    }

    #[test]
    fn matched_points_are_moved_and_deleted_in_the_views() {
        let ctx = egui::Context::default();
        let (mut ws, truth) = two(&ctx);
        ws.scans.set_pose(truth);
        ws.running = None;
        let frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0))), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                ws.keys(ui.ctx());
                ws.views_ui(ui, None)
            });
        };
        let (left, right) = (egui::PointerButton::Primary, egui::PointerButton::Secondary);
        let drag = |ws: &mut SegmentationWorkspace, button, from: egui::Pos2, to: egui::Pos2| {
            let press = |pos, pressed| egui::Event::PointerButton { pos, button, pressed, modifiers: egui::Modifiers::NONE };
            for e in [egui::Event::PointerMoved(from), press(from, true), egui::Event::PointerMoved(to), press(to, false)] {
                frame(ws, vec![e]);
            }
            frame(ws, Vec::new());
        };
        let world = |ws: &SegmentationWorkspace, v: DVec3| ws.volume.as_ref().unwrap().geometry.world(v);
        for second in [false, true] {
            if ws.scans.editing_second != second {
                ws.switch_scan().unwrap();
            }
            let (here, there) = (second as usize, !second as usize);
            frame(&mut ws, Vec::new());
            let c = ws.rects[0].center();
            let (a, b, d, e) = (c + egui::vec2(-50.0, -20.0), c + egui::vec2(40.0, -20.0), c + egui::vec2(10.0, 50.0), c + egui::vec2(-20.0, 60.0));
            let under = |ws: &mut SegmentationWorkspace, p| {
                frame(ws, vec![egui::Event::PointerMoved(p)]);
                let v = ws.hover.expect("over the image").1;
                world(ws, v)
            };
            let [wa, wb, wd, we] = [a, b, d, e].map(|p| under(&mut ws, p));
            // Two in this scan; the first one's match is a ring somewhere else in the view.
            let across = ws.scans.to_other_world();
            ws.scans.points[here] = vec![wa, wb];
            ws.scans.points[there] = vec![across.transform_point3(we), across.transform_point3(we + (wb - wa))];
            frame(&mut ws, Vec::new());
            let theirs = ws.scans.points[there].clone();
            let cursor = ws.state.as_ref().unwrap().cursor;
            // A drag moves it in this scan, and nothing else.
            drag(&mut ws, left, a, d);
            let p = ws.scans.points.clone();
            assert!(p[here][0].distance(wd) < 1e-6 && p[here][1] == wb && p[there] == theirs, "{second}: {p:?}");
            assert_eq!((ws.state.as_ref().unwrap().cursor, ws.scans.pose), (cursor, truth), "{second}");
            // A ring lets a click by, to the crosshair: its match is marked there.
            drag(&mut ws, left, e, e);
            let at = world(&ws, ws.state.as_ref().unwrap().cursor);
            assert!(at.distance(we) < 1e-6 && ws.scans.points == p, "{second}: {at} for {we}");
            // Backspace deletes the pair of the one clicked.
            drag(&mut ws, left, b, b);
            for pressed in [true, false] {
                frame(&mut ws, vec![egui::Event::Key { key: egui::Key::Backspace, physical_key: None, pressed, repeat: false, modifiers: egui::Modifiers::NONE }]);
            }
            assert_eq!((&ws.scans.points[here], &ws.scans.points[there]), (&p[here][..1].to_vec(), &p[there][..1].to_vec()), "{second}");
            // So does a right click, on the ring too.
            drag(&mut ws, right, e, e);
            assert!(ws.scans.points.iter().all(Vec::is_empty), "{second}");
            assert!(ws.message.as_ref().is_some_and(|m| m.0 == "Removed point 1 from both scans"), "{:?}", ws.message);
            // Not while nothing is shown over the images.
            ws.scans.points[here] = vec![wa];
            ws.info = false;
            frame(&mut ws, Vec::new());
            drag(&mut ws, right, a, a);
            assert_eq!(ws.scans.points[here], [wa]);
            ws.info = true;
            // On the slice beside its own it only shows: a drag there scrolls on, and a click is
            // the crosshair's.
            drag(&mut ws, left, d, d);
            let slice = ws.state.as_ref().unwrap().cursor;
            let axis = mm_volume::slice::plane_axes(&ws.volume.as_ref().unwrap().geometry, ws.views[0].plane).slice;
            ws.state.as_mut().unwrap().cursor[axis] += 1.0;
            frame(&mut ws, Vec::new());
            drag(&mut ws, left, a, a);
            let at = ws.state.as_ref().unwrap().cursor;
            assert!(ws.scans.points[here] == [wa] && (world(&ws, at) - wa).length() > 0.1, "{second}");
            let v = ws.match_points(here)[0];
            assert!((0..3).filter(|&k| k != axis).all(|k| (at[k] - v[k]).abs() < 1e-6), "{second}: the crosshair is where the click was");
            ws.state.as_mut().unwrap().cursor = slice;
            // A measurement by a ring keeps its right click.
            ws.scans.points[here].clear();
            ws.scans.points[there] = vec![across.transform_point3(we)];
            let vol = ws.volume.clone().unwrap();
            let voxel = |w: DVec3| vol.geometry.matrix().inverse().transform_point3(w);
            ws.measure.items = vec![polymix_imaging::measure::measure(&vol, polymix_imaging::MeasureTool::Ruler, ws.views[0].plane, voxel(we)[axis].round() as usize, vec![voxel(we), voxel(wd)])];
            frame(&mut ws, Vec::new());
            drag(&mut ws, right, e, e);
            assert!(ws.scans.points[there].len() == 1 && ws.measure.selected() == Some(0), "{second}");
            ws.measure.clear();
            ws.scans.points = Default::default();
            // One added is selected: Backspace takes it back, and no other.
            ws.scans.points[here] = vec![wa];
            drag(&mut ws, left, b, b);
            ws.add_match_point().unwrap();
            frame(&mut ws, Vec::new());
            assert_eq!(ws.scans.points[here].len(), 2);
            for pressed in [true, false] {
                frame(&mut ws, vec![egui::Event::Key { key: egui::Key::Backspace, physical_key: None, pressed, repeat: false, modifiers: egui::Modifiers::NONE }]);
            }
            assert_eq!(ws.scans.points[here], [wa], "{second}");
            // In MPR it lies under the planes' centre: a drag there moves the planes.
            ws.set_mpr(true);
            ws.crosshair = true;
            ws.add_match_point().unwrap();
            let (was, cursor) = (ws.scans.points[here].clone(), ws.state.as_ref().unwrap().cursor);
            frame(&mut ws, Vec::new());
            drag(&mut ws, left, b, b + egui::vec2(-30.0, 25.0));
            assert_eq!(ws.scans.points[here], was, "{second}");
            assert!(ws.state.as_ref().unwrap().cursor.distance(cursor) > 1.0, "{second}: the planes moved");
            ws.set_mpr(false);
            ws.scans.points[here] = vec![wa];
            // In the 3D view, over what is seen there.
            (ws.view3d.mode, ws.view3d.threshold) = (polymix_imaging::render3d::Mode3d::Surface, Some(-1e9));
            frame(&mut ws, Vec::new());
            let project = |ws: &SegmentationWorkspace| {
                let v = ws.match_points(here)[0];
                ws.view3d.project(ws.volume.as_ref().unwrap(), ws.rects[1], v).unwrap()
            };
            let (from, to) = (project(&ws), project(&ws) + egui::vec2(15.0, 10.0));
            drag(&mut ws, left, from, to);
            assert!(project(&ws).distance(to) < 3.0, "{second}: {:?} for {to:?}", project(&ws));
            drag(&mut ws, right, to, to);
            assert!(ws.scans.points[here].is_empty());
        }
        // Agents move one to the crosshair.
        act(&mut ws, &ctx, "two_scans", json!({"add_point": true})).unwrap();
        ws.state.as_mut().unwrap().cursor += DVec3::X;
        let to = world(&ws, ws.state.as_ref().unwrap().cursor);
        act(&mut ws, &ctx, "two_scans", json!({"move_point": 1})).unwrap();
        assert_eq!(ws.scans.points[1], [to]);
        assert!(act(&mut ws, &ctx, "two_scans", json!({"move_point": 2})).is_err());
    }
}

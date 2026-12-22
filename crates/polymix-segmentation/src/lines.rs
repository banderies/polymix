//! Two scans registered by their vessels' centerlines (Two scans → Register by centerlines):
//! scan 2 placed on scan 1 so that the centerlines extracted in each lie on each other
//! ([`mm_edit::register_curves`]). For scans too unlike to register by their surfaces, or
//! lying anywhere: widths differ between a T1 post-contrast MRI and a cone-beam CT, the
//! vessels' courses do not. As Register Centerlines in the Mesh tab, for segments clean enough
//! to have a good centerline as they are: the ways the centerlines fit are listed, best first,
//! with what speaks against the one shown.

use crate::effects::Outcome;
use crate::vessels::Vessels;
use crate::{Running, SegmentationWorkspace};
use egui::{Color32, RichText};
use glam::{DMat4, DVec3};
use mm_edit::{CurveFit, CurveParams};
use mm_image::Motion;
use polymix_workspace::jobs::Job;

/// The ways the scans' centerlines fit, as found.
pub(crate) struct LineFits {
    pub fits: Vec<CurveFit>,
    pub chosen: usize,
    /// What they were found with, and the placement they start from.
    pub params: CurveParams,
    pub before: DMat4,
    /// The share of each scan's segment in pieces its centerline leaves out.
    pub left_out: [f64; 2],
}

/// A scan with more of its segment than this in pieces not traced is said.
const LEFT_OUT: f64 = 0.1;

impl LineFits {
    /// Scan 2's placement by fit `k`.
    pub fn pose(&self, k: usize) -> Option<DMat4> {
        let f = self.fits.get(k)?;
        Some(DMat4::from_scale_rotation_translation(DVec3::splat(f.scale), f.rotation, f.translation) * self.before)
    }

    fn summary(&self) -> String {
        self.fits.get(self.chosen).map_or_else(String::new, |f| format!("{:.0} % of the shorter centerline matched, {:.2} mm apart (median), turned {:.0}°", 100.0 * f.share(), f.median_mm, f.turn_deg))
    }

    fn doubts(&self) -> Vec<String> {
        let mut out = mm_edit::curve_doubts(&self.fits, self.chosen, &self.params);
        for (n, &share) in self.left_out.iter().enumerate().filter(|(_, s)| **s > LEFT_OUT) {
            out.push(format!("{:.0} % of scan {}'s segment took no part: it is in separate pieces that were not traced (raise Pieces in Centerline, and extract it again).", 100.0 * share, n + 1));
        }
        out
    }
}

impl SegmentationWorkspace {
    /// Scan 1's and scan 2's vessel settings and results.
    fn vessels_pair(&self) -> Option<[&Vessels; 2]> {
        let other = &self.scans.other.as_ref()?.vessels;
        Some(if self.scans.editing_second { [other, &self.vessels] } else { [&self.vessels, other] })
    }

    /// The two scans' centerlines, each in its own world (RAS mm), when both are extracted
    /// from the segments as they are.
    pub(crate) fn line_pair(&self) -> Result<[Vec<Vec<DVec3>>; 2], String> {
        let vessels = self.vessels_pair().ok_or("Open a second scan first")?;
        let (s1, s2) = self.seg_pair();
        let mut out = [Vec::new(), Vec::new()];
        for (n, (v, s)) in vessels.into_iter().zip([s1, s2]).enumerate() {
            let how = format!("bring scan {} into the views, select its vessels' segment, then Centerline → Extract centerline", n + 1);
            let r = v.result.as_ref().ok_or_else(|| format!("Scan {} has no centerline yet: {how}", n + 1))?;
            if s.is_some_and(|s| s.version != r.version) {
                return Err(format!("Scan {}'s segments changed since its centerline was extracted: {how}", n + 1));
            }
            out[n] = r.tree.branches.iter().map(|b| b.points.iter().map(|p| DVec3::from(p.ras)).collect()).collect();
        }
        Ok(out)
    }

    /// Place scan 2 on scan 1 by their centerlines, in the background.
    pub(crate) fn start_line_registration(&mut self, ctx: &egui::Context) -> Result<String, String> {
        self.ready_to_place()?;
        let [first, mut second] = self.line_pair()?;
        let before = self.scans.pose;
        second.iter_mut().flatten().for_each(|p| *p = before.transform_point3(*p));
        let params = self.scans.line_params;
        let left_out = self.vessels_pair().map_or([0.0; 2], |v| v.map(|v| v.result.as_ref().map_or(0.0, |r| r.tree.left_out)));
        let what = "Registering the centerlines";
        let job = Job::spawn(what, ctx.clone(), move |progress| {
            let fits = mm_edit::register_curves(&second, &first, &params, Some(&|f| progress(f)))?.ok_or_else(|| anyhow::anyhow!("cancelled"))?;
            Ok(Outcome::LinesRegistered(Box::new(LineFits { fits, chosen: 0, params, before, left_out })))
        });
        self.running = Some(Running { what: what.into(), job, bypass: false });
        Ok(format!("{what} (in the background)"))
    }

    /// The centerlines registered: the best fit placed (one undo step). What to say, and
    /// whether it is a warning.
    pub(crate) fn lines_registered(&mut self, r: LineFits) -> (String, bool) {
        let Some(pose) = r.pose(0) else {
            self.scans.line_fits = None;
            return ("Found no match between the centerlines: scan 2 is where it was".into(), true);
        };
        self.scans.set_pose(pose);
        let (said, doubts) = (format!("Registered by centerlines: {}", r.summary()), r.doubts());
        self.remember(crate::images::Tried { method: "Centerlines".into(), pose, quality: r.summary(), doubts: doubts.clone(), independent: r.params.search });
        self.scans.line_fits = Some(r);
        match doubts.first() {
            Some(d) => (format!("{said}. Check it: {d}"), true),
            None => (said, false),
        }
    }

    /// Place scan 2 by fit `k` instead (one undo step).
    pub(crate) fn choose_line_fit(&mut self, k: usize) -> Result<String, String> {
        let Some(r) = &mut self.scans.line_fits else { return Err("Register by centerlines first".into()) };
        let pose = r.pose(k).ok_or_else(|| format!("There is no fit {} ({} found)", k + 1, r.fits.len()))?;
        r.chosen = k;
        let said = format!("Fit {}: {}", k + 1, r.summary());
        self.scans.set_pose(pose);
        Ok(said)
    }

    /// The panel's Register by centerlines, in the Two scans section.
    pub(crate) fn lines_ui(&mut self, ui: &mut egui::Ui, idle: bool) -> Option<Result<String, String>> {
        let mut act = None;
        ui.label(RichText::new("Register by centerlines").strong());
        ui.weak("For scans whose vessels look too different for their surfaces, or that lie anywhere: extract each scan's centerline (below, limiting its side branches if it has too many), then match them. If the segments are too rough for that, make meshes, clean them, and use Register Centerlines in the Mesh tab.");
        if let Some(v) = self.vessels_pair() {
            let (s1, s2) = self.seg_pair();
            for (n, (v, s)) in v.into_iter().zip([s1, s2]).enumerate() {
                let text = match &v.result {
                    Some(r) if s.is_some_and(|s| s.version != r.version) => "segments changed since: extract it again".into(),
                    Some(r) => {
                        let out = if r.tree.left_out > 0.02 { format!("; {:.0} % of the segment not traced", 100.0 * r.tree.left_out) } else { String::new() };
                        format!("{} line(s), {:.0} mm{out}", r.tree.branches.len(), r.tree.branches.iter().map(|b| b.length_mm).sum::<f64>())
                    }
                    None => "no centerline yet".into(),
                };
                ui.label(RichText::new(format!("Scan {}: {text}", n + 1)).small());
            }
        }
        let p = &mut self.scans.line_params;
        ui.horizontal(|ui| {
            ui.checkbox(&mut p.search, "Search everywhere").on_hover_text("Look for the match wherever scan 2 lies. Off: only refine the placement as it is");
            ui.checkbox(&mut p.scale, "Scale").on_hover_text("Also scale scan 2 by one factor (0.8 to 1.25), for a cone-beam CT whose magnification is off");
        });
        ui.horizontal(|ui| {
            ui.add_enabled(p.search, egui::DragValue::new(&mut p.max_turn_deg).speed(1.0).range(5.0..=180.0).suffix("°")).on_hover_text("60° suits scans whose patient orientation is right, and rules out the sinuses matched the wrong way round; 180° for a scan with none. A better match beyond it is said");
            ui.label("turned at most");
            ui.add(egui::DragValue::new(&mut p.agree_mm).speed(0.05).range(0.25..=5.0).suffix(" mm")).on_hover_text("How closely the centerlines should agree where they show the same vessel: larger for rough segments");
            ui.label("expected to agree");
        });
        let ready = self.line_pair();
        let r = ui.add_enabled(idle && ready.is_ok(), egui::Button::new("Register by centerlines"));
        let r = r.on_hover_text("Place scan 2 on scan 1 by their centerlines (Undo takes it back)");
        let r = if let Err(e) = &ready { r.on_disabled_hover_text(e) } else { r };
        if r.clicked() {
            act = Some(self.start_line_registration(&ui.ctx().clone()));
        }
        let mut choose = None;
        if let Some(l) = &self.scans.line_fits {
            egui::Grid::new("segmentation.line_fits").num_columns(4).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                for h in ["Fit", "Matched", "Apart", "Turned"] {
                    ui.weak(h);
                }
                ui.end_row();
                for (k, f) in l.fits.iter().enumerate() {
                    let beyond = if f.turn_deg > l.params.max_turn_deg { " ↻" } else { "" };
                    if ui.add_enabled(idle, egui::Button::selectable(k == l.chosen, format!("{}{beyond}", k + 1))).on_hover_text("Place scan 2 by this one").clicked() {
                        choose = Some(k);
                    }
                    ui.label(format!("{:.0} mm, {:.0} %", f.matched[0], 100.0 * f.share())).on_hover_text("Length of scan 2's centerline lying along scan 1's, and its share of the shorter of the two");
                    ui.label(format!("{:.2} mm", f.median_mm));
                    ui.label(format!("{:.0}°", f.turn_deg));
                    ui.end_row();
                }
            });
            if l.params.scale {
                ui.label(format!("Scaled × {:.4}", l.fits[l.chosen].scale));
            }
            let doubts = l.doubts();
            for d in &doubts {
                ui.colored_label(crate::WARN, format!("⚠ {d}"));
            }
            if doubts.is_empty() {
                ui.colored_label(Color32::from_rgb(120, 210, 130), format!("✓ {}", mm_edit::no_curve_doubts(&l.params)));
            }
            if l.pose(l.chosen) != Some(self.scans.pose) {
                ui.weak("(the placement has changed since)");
            }
        }
        if let Some(k) = choose {
            act = Some(self.choose_line_fit(k));
        }
        act
    }

    /// The centerline registration's state, for agents.
    pub(crate) fn lines_json(&self) -> serde_json::Value {
        use polymix_workspace::agent::round;
        use serde_json::json;
        let p = &self.scans.line_params;
        json!({
            "ready": self.line_pair().is_ok(),
            "not_ready_because": self.line_pair().err(),
            "search_everywhere": p.search,
            "max_turn_deg": p.max_turn_deg,
            "scale": p.scale,
            "agree_mm": p.agree_mm,
            "fits": self.scans.line_fits.as_ref().map(|l| l.fits.iter().enumerate().map(|(k, f)| json!({
                "fit": k + 1,
                "chosen": k == l.chosen,
                "matched_mm": round(f.matched[0], 1),
                "matched_share_of_shorter": round(f.share(), 3),
                "median_apart_mm": round(f.median_mm, 3),
                "turned_deg": round(f.turn_deg, 1),
                "beyond_max_turn": f.turn_deg > l.params.max_turn_deg,
                "could_move_mm": round(f.slack_mm, 1),
                "scale": round(f.scale, 5),
            })).collect::<Vec<_>>()),
            "cautions": self.scans.line_fits.as_ref().map(LineFits::doubts),
            "placement_changed_since": self.scans.line_fits.as_ref().map(|l| l.pose(l.chosen) != Some(self.scans.pose)),
        })
    }

    /// The centerline part of the agent's `two_scans` action; what was done.
    pub(crate) fn lines_act(&mut self, a: &polymix_workspace::agent::Args, ctx: &egui::Context) -> Result<Vec<String>, String> {
        let mut done = Vec::new();
        let p = &mut self.scans.line_params;
        if let Some(b) = a.opt_bool("search_everywhere") {
            p.search = b;
            done.push(if b { "looking everywhere" } else { "refining the placement as it is" }.to_string());
        }
        if let Some(d) = a.opt_f64("max_turn_deg") {
            p.max_turn_deg = d.clamp(5.0, 180.0);
            done.push(format!("turned at most {:.0}°", p.max_turn_deg));
        }
        if let Some(mm) = a.opt_f64("agree_mm") {
            p.agree_mm = mm.clamp(0.25, 5.0);
            done.push(format!("expected to agree within {:.2} mm", p.agree_mm));
        }
        if let Some(m) = a.opt_str("motion") {
            p.scale = m == Motion::Similarity.key();
        }
        if let Some(k) = a.opt_usize("choose_fit") {
            done.push(self.choose_line_fit(k.checked_sub(1).ok_or("Fits are counted from 1")?)?);
        }
        if a.opt_bool("register_centerlines") == Some(true) {
            if a.opt_str("motion") == Some(Motion::Affine.key()) {
                return Err("Centerlines register rigidly or with one scale (motion rigid or rigid_scale)".into());
            }
            done.push(self.start_line_registration(ctx)?);
        }
        Ok(done)
    }
}

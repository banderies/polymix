//! The path shown along a centerline: the way through its tree to the tip of the branch chosen,
//! from where that branch leaves its parent, from the start of its piece, or from another
//! branch's tip (`mm_segment::path`). Distances count from where the path starts. The place on
//! it ([`Vessels::s`]) is what the graph marks and the views are taken to.

use crate::vessels::{narrowest, VesselResult, Vessels};
use crate::SegmentationWorkspace;
use egui::{Color32, Pos2, Rect, Stroke};
use glam::DVec3;
use mm_segment::{CrossSection, Leg, PathStart, VesselPath};
use std::sync::Arc;

/// Which path it is: of which centerline, from where, and to the tip of which branch.
pub(crate) type PathKey = (u64, PathStart, usize);

/// The path chosen, ready to be shown and measured along.
pub(crate) struct PathState {
    pub key: PathKey,
    pub path: Arc<VesselPath>,
    pub legs: Vec<Leg>,
    /// The sections along it in order, their distances the path's, and the branch and index
    /// there that each was measured at.
    pub sections: Vec<CrossSection>,
    pub of: Vec<(usize, usize)>,
    /// For each, the branch whose junction it lies in (`mm_segment::at_junctions`): the wider
    /// vessel is what was measured there.
    pub met: Vec<Option<usize>>,
    /// For each, a branch off the path that its cut runs into where it leaves: its mouth is part
    /// of the width measured.
    pub mouth: Vec<Option<usize>>,
    /// The narrowest of them and its narrowing (%), found automatically.
    pub narrowest: Option<(usize, f64)>,
}

impl PathState {
    fn new(r: &VesselResult, start: PathStart, branch: usize, smallest: f64) -> Option<Self> {
        let legs = mm_segment::route(&r.tree, start, branch).ok()?;
        let path = VesselPath::new(&mm_segment::joined(&r.tree, &legs), smallest)?;
        let all = mm_segment::joined_sections(&r.tree, &r.sections, &legs);
        let met = mm_segment::at_junctions(&r.tree, &legs, &all, smallest);
        let sections: Vec<CrossSection> = all.iter().map(|x| x.0).collect();
        let mouth = sections.iter().zip(&met).map(|(s, m)| if m.is_some() { None } else { mouth_in(&r.tree, &legs, s) }).collect();
        Some(Self { key: (r.id, start, branch), mouth, path: Arc::new(path), legs, of: all.iter().map(|x| (x.1, x.2)).collect(), met, narrowest: narrowest(&sections), sections })
    }

    /// The section nearest to `mm` along the path.
    pub fn section_near(&self, mm: f64) -> Option<usize> {
        let off = |i: usize| (self.sections[i].distance_mm - mm).abs();
        (0..self.sections.len()).min_by(|&a, &b| off(a).total_cmp(&off(b)))
    }

    /// What was measured nearest to `mm`, in words.
    pub fn reading(&self, mm: f64) -> String {
        let Some(i) = self.section_near(mm) else { return "no sections".into() };
        let s = &self.sections[i];
        let inside = match (self.met[i], self.mouth[i]) {
            (Some(b), _) => format!(" · at the junction with branch {}", b + 1),
            (None, Some(b)) => format!(" · with the mouth of branch {}", b + 1),
            _ => String::new(),
        };
        if s.area_mm2 <= 0.0 {
            return format!("no lumen here{inside}");
        }
        format!("⌀ {:.2} mm ({:.2}–{:.2}), {:.1} mm²{inside}", s.equivalent_diameter_mm, s.min_diameter_mm, s.max_diameter_mm, s.area_mm2)
    }
}

/// The branch off the path that the plane of section `s` runs into, within what was cut there.
fn mouth_in(tree: &mm_segment::Centerlines, legs: &[Leg], s: &CrossSection) -> Option<usize> {
    if s.area_mm2 <= 0.0 {
        return None;
    }
    let (centre, normal) = (DVec3::from(s.ras), DVec3::from(s.normal));
    // How far the cut can reach from the axis on its far side.
    let reach = s.max_diameter_mm - s.radius_mm;
    let cut = |p: &mm_segment::CenterlinePoint| {
        let d = DVec3::from(p.ras) - centre;
        let off = d.dot(normal);
        off.abs() < p.radius_mm && (d - normal * off).length() < reach
    };
    (0..tree.branches.len()).filter(|k| legs.iter().all(|l| l.branch != *k)).find(|&k| tree.branches[k].points.iter().any(cut))
}

/// How a path's start is saved and named to agents: `junction`, `start` or `tip:n` (branches
/// from 1).
pub(crate) fn start_key(s: PathStart) -> String {
    match s {
        PathStart::Junction => "junction".into(),
        PathStart::Root => "start".into(),
        PathStart::Tip(k) => format!("tip:{}", k + 1),
    }
}

pub(crate) fn start_from_key(k: &str) -> Option<PathStart> {
    match k.trim() {
        "junction" => Some(PathStart::Junction),
        "start" => Some(PathStart::Root),
        k => k.strip_prefix("tip")?.trim_start_matches([':', ' ']).parse::<usize>().ok()?.checked_sub(1).map(PathStart::Tip),
    }
}

impl Vessels {
    /// Choose the path to the tip of `branch` from `start`: the only way the choice changes.
    pub fn pick(&mut self, branch: usize, start: PathStart) -> Result<(), String> {
        let r = self.result.as_ref().ok_or("No centerline yet: extract one first")?;
        mm_segment::route(&r.tree, start, branch).map_err(|e| e.to_string())?;
        (self.branch, self.start) = (branch, start);
        Ok(())
    }

    /// As [`Self::pick`], from where the branch leaves its parent when there is no way from
    /// `start` (another piece's tip, or its own).
    pub fn pick_or_branch(&mut self, branch: usize, start: PathStart) {
        let last = self.result.as_ref().map_or(0, |r| r.tree.branches.len().saturating_sub(1));
        let branch = branch.min(last);
        if self.pick(branch, start).is_err() && self.pick(branch, PathStart::Junction).is_err() {
            (self.branch, self.start) = (0, PathStart::Junction);
        }
    }

    /// Take up a centerline just extracted. Of the segment shown before, the path stays: to the
    /// tip nearest to its old one. Of another, it goes to the branch with the narrowest place.
    pub fn take(&mut self, r: VesselResult) {
        let tip = |r: &VesselResult, k: usize| r.tree.branches.get(k).and_then(|b| b.points.last()).map(|p| DVec3::from(p.ras));
        let again = |k: usize| {
            let old = self.result.as_ref().filter(|o| o.label == r.label).and_then(|o| tip(o, k))?;
            let off = |k: usize| tip(&r, k).map_or(f64::INFINITY, |p| p.distance(old));
            (0..r.tree.branches.len()).min_by(|&a, &b| off(a).total_cmp(&off(b)))
        };
        let narrow = r.narrowest.iter().enumerate().filter_map(|(k, x)| x.map(|(_, p)| (k, p))).max_by(|a, b| a.1.total_cmp(&b.1));
        let branch = again(self.branch).unwrap_or(narrow.map_or(0, |(k, _)| k));
        let start = match self.start {
            PathStart::Tip(k) => again(k).map_or(PathStart::Junction, PathStart::Tip),
            s => s,
        };
        self.result = Some(r);
        self.pick_or_branch(branch, start);
    }

    /// The starts a path to the tip of `branch` can have, and what they are called.
    pub fn starts(&self, branch: usize) -> Vec<(PathStart, String)> {
        let Some(tree) = self.result.as_ref().map(|r| &r.tree) else { return Vec::new() };
        let mut out = match tree.branches.get(branch).map(|b| b.parent) {
            Some(Some(_)) => vec![(PathStart::Junction, "where it branches off".to_string()), (PathStart::Root, "the start".into())],
            _ => vec![(PathStart::Junction, "its start".into())],
        };
        let tips = (0..tree.branches.len()).filter(|&k| mm_segment::route(tree, PathStart::Tip(k), branch).is_ok());
        out.extend(tips.map(|k| (PathStart::Tip(k), format!("the tip of branch {}", k + 1))));
        out
    }

    /// Which way the path shown goes: where it starts.
    pub fn path_row(&mut self, ui: &mut egui::Ui) {
        let starts = self.starts(self.branch);
        if starts.len() < 2 {
            return;
        }
        // (The start of a branch without a parent is both.)
        let now = if self.start == PathStart::Root { PathStart::Junction } else { self.start };
        let name = |s: PathStart| starts.iter().find(|x| x.0 == s).map(|x| x.1.clone());
        let text = name(self.start).or_else(|| name(now)).unwrap_or_default();
        let mut chosen = None;
        ui.horizontal(|ui| {
            ui.label(format!("To the tip of branch {} from", self.branch + 1));
            egui::ComboBox::from_id_salt("segmentation.vessels.from")
                .selected_text(text)
                .show_ui(ui, |ui| {
                    for (s, name) in &starts {
                        if ui.selectable_label(self.start == *s, name).clicked() {
                            chosen = Some(*s);
                        }
                    }
                })
                .response
                .on_hover_text("Where the path starts: distances along the vessel, in the graph and in what is measured, count from there");
        });
        if let Some(s) = chosen {
            self.pick_or_branch(self.branch, s);
        }
    }
}

/// The smallest voxel size of `g`, mm.
pub(crate) fn smallest(g: &mm_volume::geometry::Geometry) -> f64 {
    g.spacing.iter().copied().fold(f64::INFINITY, f64::min)
}

impl SegmentationWorkspace {
    /// Have the path chosen ready. Another path keeps the place: the point of it nearest to
    /// where one was on the old one (on the first, to the crosshair).
    pub(crate) fn sync_path(&mut self) {
        let v = &mut self.vessels;
        let (Some(vol), Some(r)) = (&self.volume, &v.result) else {
            v.path = None;
            return self.follow_path();
        };
        let key = (r.id, v.start, v.branch);
        if v.path.as_ref().is_some_and(|p| p.key == key) {
            self.place_at_crosshair();
            return self.carry_turn();
        }
        let old = v.path.take().map(|p| p.path.at(v.s).centre);
        let cursor = self.state.as_ref().map(|s| vol.geometry.world(s.cursor));
        v.path = PathState::new(r, v.start, v.branch, smallest(&vol.geometry));
        if let (Some(p), Some(at)) = (&v.path, old.or(cursor)) {
            v.s = p.path.nearest(at).0;
        }
        v.seen = None;
        self.follow_path();
        self.place_at_crosshair();
        self.carry_turn();
    }

    /// While the vessel is not followed, the place on the path is where the crosshair is: moved
    /// in the slices, by a click in 3D or with the scan, it takes the place along, or is away
    /// from the vessel ([`Vessels::away`]).
    fn place_at_crosshair(&mut self) {
        let v = &mut self.vessels;
        let (None, Some(vol), Some(st), Some(p), Some(r)) = (&v.following, &self.volume, &self.state, &v.path, &v.result) else {
            v.seen = None;
            return;
        };
        if v.seen.replace(st.cursor) == Some(st.cursor) {
            return;
        }
        let at = crate::vessel_marks::place_near(p, &r.tree.branches, vol.geometry.world(st.cursor));
        v.away = at.is_none();
        v.s = at.unwrap_or(v.s);
    }
}

pub(crate) const LINE: Color32 = Color32::from_rgb(255, 150, 60);
pub(crate) const NARROW: Color32 = Color32::from_rgb(255, 80, 80);

/// A point of a measurement along the vessel, on the graph's line.
pub(crate) struct GraphMark {
    /// Which it is: of which item, and which of its points (`None`: being placed).
    pub of: Option<(usize, usize)>,
    pub mm: f64,
    pub label: &'static str,
    pub selected: bool,
}

/// What the graph shows beside the diameters.
#[derive(Default)]
pub(crate) struct GraphInput<'a> {
    /// The place shown, mm along the path (`None`: none, the crosshair is elsewhere).
    pub place: Option<f64>,
    pub marks: Vec<GraphMark>,
    /// From one place and diameter to another: the reference diameters measured against.
    pub references: Vec<[(f64, f64); 2]>,
    /// The lengths measured, from and to.
    pub lengths: Vec<[f64; 2]>,
    /// A drag has moved something already.
    pub moving: bool,
    /// The sections of the lumen compared with.
    pub other: Option<&'a [CrossSection]>,
    /// Drawn for a picture: nothing is read under the pointer.
    pub pictured: bool,
    /// The diameters alone: neither the place shown nor anything measured is drawn (a press still
    /// takes what is there).
    pub bare: bool,
}

/// What the mouse did in the graph.
#[derive(Default)]
pub(crate) struct GraphAnswer {
    /// The place pressed or dragged to, mm along the path.
    pub place: Option<f64>,
    /// The point of a measurement that was pressed.
    pub grabbed: Option<(usize, usize)>,
    /// The mouse went down in the graph, is being dragged, was let go; and it was a click.
    pub pressed: bool,
    pub moved: bool,
    pub released: bool,
    pub clicked: bool,
}

/// How near the pointer has to be to a point to take it, in points.
const NEAR_MARK: f32 = 8.0;

/// The diameter along the path in `rect`: the equivalent diameter as a line, from the smallest
/// to the largest as a band, the place shown as an upright line, which a press or drag moves.
/// Junctions, where another vessel's width or a branch's mouth was measured, are shaded, and what
/// is wider there than the graph is high is cut off. `x_of` and `mm_at` give the
/// screen's x for a distance along the path, and back. A press on a point of a measurement takes
/// that ([`GraphAnswer::grabbed`]); what a drag or click then does is the caller's.
pub(crate) fn vessel_graph(ui: &egui::Ui, rect: Rect, id: egui::Id, p: &PathState, x_of: &dyn Fn(f64) -> f32, mm_at: &dyn Fn(f32) -> f64, g: &GraphInput) -> GraphAnswer {
    let response = ui.interact(rect, id, egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    let (weak, strong) = (ui.visuals().weak_text_color(), ui.visuals().text_color());
    let small = egui::FontId::proportional(10.0);
    let shaded = |i: usize| p.met[i].is_some() || p.mouth[i].is_some();
    // (The longest line across a cut that runs into another vessel would leave the rest flat.)
    let width = |(i, s): (usize, &CrossSection)| if shaded(i) { s.equivalent_diameter_mm } else { s.max_diameter_mm.max(s.equivalent_diameter_mm) };
    let widest = p.sections.iter().enumerate().chain(g.other.into_iter().flatten().enumerate()).map(width);
    let top = widest.fold(0.0, f64::max).max(1e-3) * 1.1;
    let y_range = egui::Rangef::new(rect.min.y + 12.0, rect.max.y - 12.0);
    let at = |mm: f64, d: f64| Pos2::new(x_of(mm), y_range.max - (d / top).min(1.0) as f32 * y_range.span());
    // Half the way between two sections, to shade a stretch of them.
    let half = 0.5 * p.sections.windows(2).map(|w| w[1].distance_mm - w[0].distance_mm).fold(0.0, f64::max);
    for (_, s) in p.sections.iter().enumerate().filter(|(i, _)| shaded(*i)) {
        let x = x_of((s.distance_mm - half).max(0.0))..=x_of((s.distance_mm + half).min(p.path.length()));
        painter.rect_filled(Rect::from_x_y_ranges(x, y_range), 0.0, weak.gamma_multiply(0.12));
    }
    painter.text(Pos2::new(rect.min.x + 4.0, y_range.min), egui::Align2::LEFT_TOP, format!("{top:.1}"), small.clone(), weak);
    painter.text(Pos2::new(rect.min.x + 4.0, y_range.max), egui::Align2::LEFT_BOTTOM, "0", small.clone(), weak);
    painter.text(Pos2::new(rect.max.x - 4.0, rect.max.y - 1.0), egui::Align2::RIGHT_BOTTOM, format!("{:.0} mm along", p.path.length()), small.clone(), weak);
    // Broken where there is no lumen.
    for run in p.sections.split(|s| s.area_mm2 <= 0.0).filter(|r| r.len() > 1) {
        let band: Vec<Pos2> = run.iter().map(|s| at(s.distance_mm, s.max_diameter_mm)).chain(run.iter().rev().map(|s| at(s.distance_mm, s.min_diameter_mm))).collect();
        painter.add(egui::Shape::closed_line(band, Stroke::new(1.0, LINE.gamma_multiply(0.35))));
        painter.add(egui::Shape::line(run.iter().map(|s| at(s.distance_mm, s.equivalent_diameter_mm)).collect(), Stroke::new(1.5, LINE)));
    }
    for run in g.other.into_iter().flat_map(|s| s.split(|s| s.area_mm2 <= 0.0)).filter(|r| r.len() > 1) {
        painter.add(egui::Shape::line(run.iter().map(|s| at(s.distance_mm, s.equivalent_diameter_mm)).collect(), Stroke::new(1.5, crate::vessel_marks::OTHER)));
    }
    let mark = crate::vessel_marks::MARK;
    let drawn = !g.bare;
    for [(a, from), (b, to)] in g.references.iter().filter(|_| drawn) {
        painter.extend(egui::Shape::dashed_line(&[at(*a, *from), at(*b, *to)], Stroke::new(1.0, mark), 4.0, 3.0));
    }
    for [a, b] in g.lengths.iter().filter(|_| drawn) {
        let (a, b) = (x_of(*a), x_of(*b));
        let y = y_range.max - 5.0;
        painter.hline(egui::Rangef::new(a.min(b), a.max(b)), y, Stroke::new(1.0, mark));
        [a, b].into_iter().for_each(|x| {
            painter.vline(x, egui::Rangef::new(y - 4.0, y + 4.0), Stroke::new(1.0, mark));
        });
    }
    let on_line = |mm: f64| at(mm, p.section_near(mm).map_or(0.0, |i| p.sections[i].equivalent_diameter_mm));
    if let Some((i, _)) = p.narrowest {
        let s = &p.sections[i];
        painter.circle_stroke(at(s.distance_mm, s.equivalent_diameter_mm), 4.0, Stroke::new(1.5, NARROW));
    }
    let mut answer = GraphAnswer::default();
    // A press takes the place there at once, and a drag along.
    let held = response.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down());
    if let Some(q) = response.interact_pointer_pos().filter(|_| held || response.clicked()) {
        answer.pressed = held && ui.input(|i| i.pointer.primary_pressed());
        // (A press held still is no drag: what it is on would jump to under the pointer.)
        (answer.moved, answer.clicked) = (response.dragged() && (g.moving || ui.input(|i| i.pointer.press_origin()) != Some(q)), response.clicked());
        let near = |m: &&GraphMark| m.of.is_some() && on_line(m.mm).distance(q) <= NEAR_MARK;
        // (Of two in one place, that of the measurement selected.)
        let taken = g.marks.iter().filter(near).min_by(|a, b| on_line(a.mm).distance(q).total_cmp(&on_line(b.mm).distance(q)).then(b.selected.cmp(&a.selected)));
        answer.grabbed = taken.filter(|_| answer.pressed).and_then(|m| m.of);
        // (A point pressed is gone to itself, not to where near it the pointer is.)
        let mm = taken.filter(|_| !answer.moved).map_or_else(|| mm_at(q.x), |m| m.mm);
        answer.place = Some(mm.clamp(0.0, p.path.length()));
    }
    answer.released = !held && ui.input(|i| i.pointer.primary_released());
    if let Some(mm) = answer.place.or(g.place).filter(|_| drawn) {
        painter.vline(x_of(mm), y_range, Stroke::new(1.5, strong));
    }
    for m in g.marks.iter().filter(|_| drawn) {
        let c = on_line(m.mm);
        painter.circle(c, if m.selected { 4.0 } else { 3.0 }, if m.selected { mark } else { Color32::TRANSPARENT }, Stroke::new(1.5, mark));
        let up = c.y - 18.0 > y_range.min;
        let label = painter.layout_no_wrap(m.label.into(), small.clone(), mark);
        let of = Rect::from_center_size(c + egui::vec2(0.0, if up { -12.0 } else { 12.0 }), label.size());
        painter.rect_filled(of, 0.0, ui.visuals().extreme_bg_color);
        painter.galley(of.min, label, mark);
    }
    // What was measured under the pointer.
    if let Some(i) = response.hover_pos().filter(|_| !g.pictured).and_then(|q| p.section_near(mm_at(q.x))) {
        let s = &p.sections[i];
        let x = x_of(s.distance_mm);
        painter.vline(x, y_range, Stroke::new(1.0, weak));
        // (Beside the line on its roomier side, within the graph.)
        let text = painter.layout(format!("{:.1} mm: {}", s.distance_mm, p.reading(s.distance_mm)), small, strong, rect.width() - 4.0);
        let left = if x > rect.center().x { x - 4.0 - text.size().x } else { x + 4.0 };
        let of = Rect::from_min_size(Pos2::new(left.min(rect.max.x - text.size().x - 2.0).max(rect.min.x + 2.0), rect.min.y), text.size());
        painter.rect_filled(of, 0.0, ui.visuals().extreme_bg_color);
        painter.galley(of.min, text, strong);
    }
    answer
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::scans::tests::act;
    use crate::vessels::tests::{click, finish, frame, vessel_and_bone};
    use egui::{Context, Event, Modifiers, PointerButton};
    use serde_json::json;

    /// The vessel (52 mm along the patient's left, its side branch at 22 mm) with its centerline
    /// extracted and the section open.
    pub(crate) fn traced(ctx: &Context) -> SegmentationWorkspace {
        let mut ws = vessel_and_bone(ctx);
        ws.seg.as_mut().unwrap().selected = Some(0);
        ws.extract_centerline(ctx);
        finish(&mut ws, ctx);
        frame(&mut ws, ctx, vec![]);
        click(&mut ws, ctx, "Centerline (2 branches)");
        ws
    }

    /// Where the graph's distance `mm` is on the screen.
    pub(crate) fn in_graph(ws: &mut SegmentationWorkspace, ctx: &Context, mm: f64) -> Pos2 {
        frame(ws, ctx, vec![]);
        let r = ctx.read_response(egui::Id::unique("segmentation.vessels.graph")).expect("a graph").rect;
        let length = ws.vessels.path.as_ref().unwrap().path.length();
        Pos2::new(r.min.x + 28.0 + (mm / length) as f32 * (r.width() - 34.0), r.center().y)
    }

    pub(crate) fn button(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
    }

    fn at(ws: &SegmentationWorkspace) -> DVec3 {
        ws.volume.as_ref().unwrap().geometry.world(ws.state.as_ref().unwrap().cursor)
    }

    #[test]
    fn a_press_in_the_graph_goes_there_and_a_drag_goes_along() {
        let ctx = Context::default();
        let mut ws = traced(&ctx);
        ws.vessels.pick(0, PathStart::Junction).unwrap();
        let (a, b) = (in_graph(&mut ws, &ctx, 10.0), in_graph(&mut ws, &ctx, 30.0));
        let axis = |mm: f64, ws: &SegmentationWorkspace| ws.vessels.path.as_ref().unwrap().path.at(mm).centre;
        frame(&mut ws, &ctx, vec![Event::PointerMoved(a)]);
        frame(&mut ws, &ctx, vec![button(a, true)]);
        assert!((ws.vessels.s - 10.0).abs() < 0.1 && at(&ws).distance(axis(10.0, &ws)) < 0.1, "at the press: {} {}", ws.vessels.s, at(&ws));
        for k in 1..=10 {
            frame(&mut ws, &ctx, vec![Event::PointerMoved(a.lerp(b, k as f32 / 10.0))]);
            assert!((ws.vessels.s - (10.0 + 2.0 * k as f64)).abs() < 0.1, "{k}: {}", ws.vessels.s);
        }
        // Past its end: it stops there. The pointer is still held outside the graph.
        frame(&mut ws, &ctx, vec![Event::PointerMoved(b + egui::vec2(900.0, 90.0))]);
        assert!((ws.vessels.s - ws.vessels.path.as_ref().unwrap().path.length()).abs() < 1e-5);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(b)]);
        frame(&mut ws, &ctx, vec![button(b, false)]);
        let s = ws.vessels.s;
        // Moving over it afterwards moves nothing, but says what is there.
        let said = frame(&mut ws, &ctx, vec![Event::PointerMoved(a)]);
        assert!(ws.vessels.s == s && said.iter().any(|t| t.0.starts_with("10.0 mm: ⌀") || t.0.starts_with("9.5 mm: ⌀") || t.0.starts_with("10.5 mm: ⌀")), "{said:?}");
    }

    #[test]
    fn another_branch_or_start_keeps_the_place() {
        let ctx = Context::default();
        let mut ws = traced(&ctx);
        let trunk = if ws.vessels.result.as_ref().unwrap().tree.branches[0].parent.is_none() { 0 } else { 1 };
        let side = 1 - trunk;
        ws.vessels.pick(trunk, PathStart::Junction).unwrap();
        ws.sync_path();
        // (Where the side branch leaves it.)
        let leaves = DVec3::from(ws.vessels.result.as_ref().unwrap().tree.branches[side].points[0].ras);
        ws.go_along(ws.vessels.path.as_ref().unwrap().path.nearest(leaves).0);
        let (was, trunk_s) = (at(&ws), ws.vessels.s);
        // The side branch, from the start of the vessel, in the panel's combo.
        click(&mut ws, &ctx, &format!("{} (of {})", side + 1, trunk + 1));
        assert_eq!((ws.vessels.branch, ws.vessels.start), (side, PathStart::Junction));
        assert_eq!(at(&ws), was, "choosing a path moves nothing");
        assert!(ws.vessels.s < 0.1, "at its junction: {}", ws.vessels.s);
        click(&mut ws, &ctx, "where it branches off");
        click(&mut ws, &ctx, "the start");
        assert_eq!((ws.vessels.branch, ws.vessels.start), (side, PathStart::Root));
        let p = ws.vessels.path.as_ref().unwrap();
        assert_eq!(p.legs.len(), 2);
        assert!((p.path.length() - 38.0).abs() < 6.0, "{}", p.path.length());
        assert!(ws.vessels.s > 15.0, "the same place, counted from the start: {}", ws.vessels.s);
        // And back on the trunk.
        ws.vessels.pick(trunk, PathStart::Junction).unwrap();
        ws.sync_path();
        assert!((ws.vessels.s - trunk_s).abs() < 0.1, "{} {trunk_s}", ws.vessels.s);
        // No way from a branch's own tip: from where it starts.
        assert!(ws.vessels.pick(side, PathStart::Tip(side)).is_err());
        ws.vessels.pick_or_branch(side, PathStart::Tip(side));
        assert_eq!((ws.vessels.branch, ws.vessels.start), (side, PathStart::Junction));
        // Along the trunk against the way it was traced: distances count from that tip.
        ws.vessels.pick(side, PathStart::Tip(trunk)).unwrap();
        ws.sync_path();
        let p = ws.vessels.path.as_ref().unwrap();
        assert!(p.path.at(0.0).centre.distance(DVec3::from(ws.vessels.result.as_ref().unwrap().tree.branches[trunk].points.last().unwrap().ras)) < 1e-6);
        assert!(p.sections.windows(2).all(|w| w[0].distance_mm < w[1].distance_mm));
        // Beside the junction the wider vessel was measured, and it says so.
        let k = p.met.iter().position(|m| m.is_some()).expect("a junction");
        assert!(p.reading(p.sections[k].distance_mm).contains("at the junction with branch"), "{}", p.reading(p.sections[k].distance_mm));
    }

    #[test]
    fn extracting_again_keeps_the_path_of_the_same_segment() {
        let ctx = Context::default();
        let mut ws = traced(&ctx);
        let tip = |ws: &SegmentationWorkspace| DVec3::from(ws.vessels.result.as_ref().unwrap().tree.branches[ws.vessels.branch].points.last().unwrap().ras);
        for b in 0..2 {
            ws.vessels.pick(b, PathStart::Root).unwrap();
            let (was, id) = (tip(&ws), ws.vessels.result.as_ref().unwrap().id);
            ws.vessels.step_mm = 1.0;
            ws.extract_centerline(&ctx);
            finish(&mut ws, &ctx);
            assert!(ws.vessels.result.as_ref().unwrap().id != id);
            assert!(tip(&ws).distance(was) < 0.5 && ws.vessels.start == PathStart::Root, "{b}");
        }
        // Another segment's: its own.
        ws.seg.as_mut().unwrap().selected = Some(1);
        ws.vessels.pick(1, PathStart::Tip(0)).unwrap();
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        assert_eq!((ws.vessels.branch, ws.vessels.start), (0, PathStart::Junction));
        frame(&mut ws, &ctx, vec![]);
    }

    #[test]
    fn an_agent_chooses_the_path_and_reads_it() {
        let ctx = Context::default();
        let mut ws = traced(&ctx);
        let side = ws.vessels.result.as_ref().unwrap().tree.branches.iter().position(|b| b.parent.is_some()).unwrap();
        let said = act(&mut ws, &ctx, "vessel_view", json!({"branch": side + 1, "from": "start", "at_mm": 25.0})).unwrap();
        assert!(said["done"].as_str().unwrap().contains("At 25.0 mm along the path from the start to the tip of branch"), "{said}");
        let polymix_workspace::agent::AgentReply::Now(Ok(v)) = crate::agent::call(&mut ws, "segmentation_centerline", &json!({}), &ctx) else { panic!("no answer") };
        let p = &v["path"];
        assert_eq!((p["from"].as_str(), p["to_the_tip_of_branch"].as_u64(), p["at_mm"].as_f64()), (Some("start"), Some(side as u64 + 1), Some(25.0)), "{p}");
        assert_eq!(p["legs"].as_array().unwrap().len(), 2);
        assert_eq!(p["legs"][1]["to_mm"], p["length_mm"]);
        // A branch alone is from where it leaves its parent, as its sections are listed, though
        // the user looks at the path from the start.
        let listed = &v["branches"][side]["narrowest"]["distance_mm"].as_f64().unwrap();
        ws.vessels.pick(side, PathStart::Root).unwrap();
        for (action, args) in [("go_to_section", json!({"branch": side + 1, "distance_mm": listed})), ("measure_along", json!({"kind": "length", "branch": side + 1, "from_mm": 0.0, "to_mm": listed}))] {
            ws.vessels.pick(side, PathStart::Root).unwrap();
            let said = act(&mut ws, &ctx, action, args).unwrap();
            assert!(said["done"].as_str().unwrap().contains(&format!("along branch {}", side + 1)), "{said}");
            assert_eq!(ws.vessels.start, PathStart::Junction);
        }
        let r = ws.vessels.result.as_ref().unwrap();
        let narrow = DVec3::from(r.sections[side][r.narrowest[side].unwrap().0].ras);
        act(&mut ws, &ctx, "go_to_section", json!({"branch": side + 1, "distance_mm": listed})).unwrap();
        assert!(at(&ws).distance(narrow) < 0.1);
        let said = act(&mut ws, &ctx, "measure_along", json!({"kind": "length", "branch": side + 1, "from": "start", "from_mm": 5.0, "to_mm": 25.0})).unwrap();
        assert!(said["done"].as_str().unwrap().contains("along the path from the start"), "{said}");
        // With the crosshair elsewhere there is no place on it, and none is given.
        act(&mut ws, &ctx, "vessel_view", json!({"follow": false})).unwrap();
        ws.state.as_mut().unwrap().cursor = DVec3::new(10.0, 42.0, 10.0);
        let said = act(&mut ws, &ctx, "vessel_view", json!({})).unwrap();
        assert!(said["done"].as_str().unwrap().contains("the crosshair is not in the vessel"), "{said}");
        assert!(act(&mut ws, &ctx, "vessel_view", json!({"branch": 9})).is_err());
        assert!(act(&mut ws, &ctx, "vessel_view", json!({"from": "tip"})).is_err());
    }
}

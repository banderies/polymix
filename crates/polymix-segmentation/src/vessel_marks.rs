//! What is measured along a vessel: a narrowing against one or two normal places chosen by hand,
//! and the length between two places. The points are clicked in the graph of the path shown (or
//! put at the place shown) and lie on the centerline, in millimetres of the scan, so that they
//! stay where they are when the centerline is extracted again or another path is shown. The
//! numbers are worked out from the path's cross-sections whenever they are shown.

use crate::effects::Effect;
use crate::look;
use crate::vessel_path::{GraphMark, PathState};
use crate::vessels::VesselResult;
use crate::SegmentationWorkspace;
use egui::{Color32, Stroke};
use glam::DVec3;
use mm_segment::{Branch, CrossSection, DiameterOf, Narrowing, ReferenceRule, Stretch};
use polymix_imaging::MeasureTool;
use std::hash::{Hash, Hasher};

pub(crate) const MARK: Color32 = Color32::from_rgb(230, 130, 255);
/// The other lumen of a comparison, as in Compare's own graph.
pub(crate) const OTHER: Color32 = Color32::from_rgb(90, 170, 255);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Narrowing,
    Length,
}

impl Kind {
    pub fn key(self) -> &'static str {
        match self {
            Kind::Narrowing => "narrowing",
            Kind::Length => "length",
        }
    }

    /// How many points one can have.
    pub fn takes(self, n: usize) -> bool {
        match self {
            Kind::Narrowing => (2..=3).contains(&n),
            Kind::Length => n == 2,
        }
    }

    fn label(self, point: usize) -> &'static str {
        match self {
            Kind::Narrowing => ["N", "R1", "R2"][point.min(2)],
            Kind::Length => ["A", "B"][point.min(1)],
        }
    }
}

/// One measurement along a vessel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Item {
    pub kind: Kind,
    /// The segment it was made on (its label): on another's centerline it says nothing.
    pub label: u8,
    /// On the centerline, RAS mm: the narrow place, then one or two normal ones; or the two ends
    /// of a length.
    pub points: Vec<DVec3>,
    pub rule: ReferenceRule,
    pub of: DiameterOf,
    pub average_mm: f64,
    pub note: String,
}

impl Hash for Item {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (self.kind, self.label, self.rule, self.of, self.average_mm.to_bits(), &self.note, self.points.len()).hash(h);
        self.points.iter().for_each(|p| p.to_array().map(f64::to_bits).hash(h));
    }
}

/// The measurements along a scan's vessels, and the tool that makes them.
#[derive(Default)]
pub(crate) struct Marks {
    pub items: Vec<Item>,
    pub selected: Option<usize>,
    /// The tool in use, and the points placed with it so far.
    pub tool: Option<Kind>,
    pub pending: Vec<DVec3>,
    /// The narrowing just made, which can have a second reference: the next point is that,
    /// whichever item is looked at meanwhile.
    open: Option<usize>,
    /// The point held in the graph: of which item, and which; and whether it was moved.
    drag: Option<(usize, usize)>,
    moved: bool,
    /// The tool was chosen or used: what it places has to be seen.
    used: bool,
    /// The measuring tool and the effect in use when last looked at.
    beside: (Option<MeasureTool>, Option<Effect>),
    /// How the next narrowing is worked out: as the last one was set.
    rule: ReferenceRule,
    of: DiameterOf,
    average_mm: f64,
}

/// What an item says on the path shown.
#[derive(Clone, Debug)]
pub(crate) enum Measured {
    Narrowing(Narrowing),
    Length(Stretch),
}

/// An item as read on the path shown.
#[derive(Clone, Debug)]
pub(crate) struct Reading {
    /// Where its points are, mm along the path (`None`: not on it).
    pub places: Vec<Option<f64>>,
    /// Its numbers, or why there are none.
    pub found: Result<Measured, String>,
    /// The same at the same places in the lumen compared with (`Err`: there is a comparison, but
    /// not of what is shown now, or it has no lumen there).
    pub other: Option<Result<Measured, String>>,
}

impl Reading {
    /// It is on the path shown.
    pub fn on_path(&self) -> bool {
        !self.places.is_empty() && self.places.iter().all(Option::is_some)
    }
}

impl Marks {
    pub fn of(items: Vec<Item>) -> Self {
        Self { items, ..Default::default() }
    }

    pub fn choose(&mut self, tool: Option<Kind>) {
        self.tool = tool;
        self.pending.clear();
        self.open = None;
        self.used |= tool.is_some();
    }

    /// Whether the tool was chosen or placed something since this was last asked.
    pub fn take_used(&mut self) -> bool {
        std::mem::take(&mut self.used)
    }

    /// Another tool, a measuring tool or an effect, was chosen since: this one is put away.
    pub fn give_way(&mut self, tool: Option<MeasureTool>, effect: Option<Effect>) {
        let was = std::mem::replace(&mut self.beside, (tool, effect));
        if (tool.is_some() && tool != was.0) || (effect.is_some() && effect != was.1) {
            self.choose(None);
        }
    }

    /// A point is being dragged in the graph.
    pub fn moving(&self) -> bool {
        self.drag.is_some() && self.moved
    }

    /// What a press on a point can change, to be put back.
    pub fn as_they_are(&self) -> (Vec<Item>, Option<usize>) {
        (self.items.clone(), self.selected)
    }

    /// The press on a point was not meant for it: all as it was, and the point let go.
    pub fn put_back(&mut self, (items, selected): (Vec<Item>, Option<usize>)) {
        (self.items, self.selected, self.drag, self.moved) = (items, selected, None, false);
    }

    /// Esc: drop the points placed, then the tool. False when there was neither.
    pub fn cancel(&mut self) -> bool {
        let placing = self.open.is_some() || !self.pending.is_empty();
        if placing {
            self.pending.clear();
            self.open = None;
        } else if self.tool.take().is_none() {
            return false;
        }
        true
    }

    /// Put the next point of the tool in use at `p`, on the centerline of segment `label`.
    pub fn place(&mut self, p: DVec3, label: u8) {
        let Some(kind) = self.tool else { return };
        self.used = true;
        if let Some(k) = self.open.take() {
            if let Some(i) = self.items.get_mut(k).filter(|i| i.kind == Kind::Narrowing && i.points.len() == 2) {
                i.points.push(p);
                self.selected = Some(k);
                return;
            }
        }
        self.pending.push(p);
        if self.pending.len() == 2 {
            let points = std::mem::take(&mut self.pending);
            self.items.push(Item { kind, label, points, rule: self.rule, of: self.of, average_mm: self.average_mm, note: String::new() });
            self.selected = Some(self.items.len() - 1);
            self.open = self.selected.filter(|_| kind == Kind::Narrowing);
        }
    }

    pub fn remove(&mut self, k: usize) {
        if k < self.items.len() {
            self.items.remove(k);
            (self.selected, self.drag, self.open) = (None, None, None);
        }
    }

    /// What the next click in the graph does.
    pub fn hint(&self) -> Option<&'static str> {
        Some(match (self.tool?, self.pending.len(), self.open.is_some()) {
            (Kind::Narrowing, _, true) if self.selected != self.open => "Click a second normal place for the narrowing just made (not the one selected), or Esc to keep the one",
            (Kind::Narrowing, _, true) => "Click a second normal place, on the other side of the narrowing, or Esc to keep the one",
            (Kind::Narrowing, 0, _) => "Click the narrow place in the graph, or go there and press Here",
            (Kind::Narrowing, _, _) => "Click a normal place to measure it against",
            (Kind::Length, 0, _) => "Click one end in the graph, or go there and press Here",
            (Kind::Length, _, _) => "Click the other end",
        })
    }

    /// The points to draw in the graph.
    pub fn in_graph(&self, readings: &[Reading], p: &PathState) -> Vec<GraphMark> {
        let mut out = Vec::new();
        for (item, (i, r)) in self.items.iter().zip(readings).enumerate() {
            for (point, mm) in r.places.iter().enumerate().filter_map(|(k, mm)| Some((k, (*mm)?))) {
                out.push(GraphMark { of: Some((item, point)), mm, label: i.kind.label(point), selected: self.selected == Some(item) });
            }
        }
        for (k, q) in self.pending.iter().enumerate() {
            out.push(GraphMark { of: None, mm: p.path.nearest(*q).0, label: self.tool.map_or("", |t| t.label(k)), selected: true });
        }
        out
    }

    /// What the mouse did in the graph. A press on a point takes it, to be dragged; with a tool
    /// in use a click on one puts the next point at that very place.
    pub fn graph(&mut self, answer: &crate::vessel_path::GraphAnswer, p: &PathState, label: u8) {
        if answer.pressed {
            (self.drag, self.moved) = (answer.grabbed, false);
            self.selected = answer.grabbed.map(|g| g.0).filter(|_| self.tool.is_none()).or(self.selected);
        }
        let at = answer.place.map(|mm| p.path.at(mm).centre);
        if let (Some((item, point)), Some(at), true) = (self.drag, at, answer.moved) {
            if let Some(q) = self.items.get_mut(item).and_then(|i| i.points.get_mut(point)) {
                *q = at;
                (self.selected, self.moved) = (Some(item), true);
            }
        }
        if let (Some(at), true) = (at, answer.clicked) {
            let same = self.drag.and_then(|(item, point)| self.items.get(item)?.points.get(point).copied());
            self.place(same.unwrap_or(at), label);
        }
        if answer.released {
            self.drag = None;
        }
    }
}

/// Where `c` lies along the path: on it, within the vessel, and no other branch nearer.
pub(crate) fn place_on(p: &PathState, tree: &[Branch], c: DVec3) -> Option<f64> {
    place_within(p, tree, c, |radius| radius.max(0.5))
}

/// Where the crosshair at `c` is along the path. It may be a little beside the vessel: in its
/// wall, or in what narrows it.
pub(crate) fn place_near(p: &PathState, tree: &[Branch], c: DVec3) -> Option<f64> {
    place_within(p, tree, c, |radius| (2.0 * radius).max(3.0))
}

fn place_within(p: &PathState, tree: &[Branch], c: DVec3, reach: impl Fn(f64) -> f64) -> Option<f64> {
    let (s, off) = p.path.nearest(c);
    let radius = p.path.at(s).radius;
    if off > reach(radius) {
        return None;
    }
    let to_line = |b: &Branch| {
        let segment = |a: DVec3, b: DVec3| c.distance(a.lerp(b, ((c - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0)));
        b.points.windows(2).map(|w| segment(DVec3::from(w[0].ras), DVec3::from(w[1].ras))).fold(f64::INFINITY, f64::min)
    };
    let nearest = tree.iter().map(to_line).fold(f64::INFINITY, f64::min);
    // (Where branches meet several are near. A quarter of the radius is for a centerline
    // extracted again a little beside the last.)
    (off <= nearest + 0.25 * radius).then_some(s)
}

/// Why a narrowing cannot be worked out from `sections` (this lumen's along the path, or the
/// compared one's): what is wrong with its places.
fn why_not(p: &PathState, sections: &[CrossSection], at: f64, refs: &[f64]) -> String {
    let bad = |mm: f64, reference: bool| {
        let i = p.section_near(mm)?;
        match p.met[i] {
            Some(b) if reference => Some(format!("is at the junction with branch {}, where the wider vessel was measured: move it on along the vessel", b + 1)),
            _ => (sections[i].area_mm2 <= 0.0).then(|| "has no lumen".to_string()),
        }
    };
    if let Some(w) = bad(at, false) {
        return format!("no lumen here: the narrow place {w}");
    }
    let which = |k: usize| if refs.len() < 2 { "the reference".to_string() } else { format!("reference {}", k + 1) };
    refs.iter().enumerate().find_map(|(k, &mm)| bad(mm, true).map(|w| format!("{} {w}", which(k)))).unwrap_or_else(|| "no section was measured there".into())
}

/// What to know of an item's places: where a junction or a branch's mouth made what was measured
/// wider, at a place itself, in what a reference is averaged over, or along a length.
pub(crate) fn warnings(i: &Item, r: &Reading, p: &PathState) -> Vec<String> {
    let places: Vec<f64> = r.places.iter().flatten().copied().collect();
    // Whether a section is to be warned of: the branch, and whether the path meets it there.
    let what = |n: usize| p.met[n].map(|b| (b, true)).or(p.mouth[n].map(|b| (b, false)));
    // Each branch once, of the sections from `lo` to `hi` mm.
    let along = |lo: f64, hi: f64| {
        let mut out: Vec<(usize, bool)> = Vec::new();
        for w in (0..p.sections.len()).filter(|&n| p.sections[n].distance_mm >= lo - 1e-6 && p.sections[n].distance_mm <= hi + 1e-6).filter_map(what) {
            if !out.contains(&w) {
                out.push(w);
            }
        }
        out
    };
    if let (Kind::Length, [a, b]) = (i.kind, &places[..]) {
        let words = |(b, met): (usize, bool)| match met {
            true => format!("The diameters are partly the wider vessel's, at the junction with branch {}", b + 1),
            false => format!("The mouth of branch {} is part of the diameters", b + 1),
        };
        return along(a.min(*b), a.max(*b)).into_iter().map(words).collect();
    }
    let mut out = Vec::new();
    for (k, &mm) in places.iter().enumerate() {
        let (Some(n), name) = (p.section_near(mm), i.kind.label(k)) else { continue };
        let own = what(n);
        out.extend(own.map(|(b, met)| match met {
            true => format!("{name} is at the junction with branch {}, where the wider vessel was measured", b + 1),
            false => format!("{name} is where branch {} leaves: its mouth is part of the width measured there", b + 1),
        }));
        if k == 0 || i.average_mm <= 0.0 {
            continue;
        }
        let at = p.sections[n].distance_mm;
        out.extend(along(at - i.average_mm, at + i.average_mm).into_iter().filter(|w| Some(*w) != own).map(|(b, met)| match met {
            true => format!("{name}'s average leaves out the sections at the junction with branch {}", b + 1),
            false => format!("{name}'s average takes in the mouth of branch {}", b + 1),
        }));
    }
    out
}

fn measure(i: &Item, p: &PathState, sections: &[CrossSection], places: &[f64]) -> Result<Measured, String> {
    match i.kind {
        Kind::Narrowing => mm_segment::narrowing(sections, places[0], &places[1..], i.rule, i.of, i.average_mm, &p.met).map(Measured::Narrowing).ok_or_else(|| why_not(p, sections, places[0], &places[1..])),
        Kind::Length => Ok(Measured::Length(mm_segment::stretch(&p.path, sections, places[0], places[1]))),
    }
}

/// `x` per cent narrower, in words (negative: wider).
fn percent(x: f64, by: &str) -> String {
    if x < -0.5 {
        format!("{:.0} % wider by {by}", -x)
    } else {
        format!("{:.0} % by {by}", x.max(0.0))
    }
}

impl Measured {
    /// The result itself, in words.
    pub fn text(&self) -> String {
        match self {
            Measured::Narrowing(n) => format!("{} · {}", percent(n.diameter_percent, "diameter"), percent(n.area_percent, "area")),
            Measured::Length(s) => format!("{:.1} mm along the vessel (straight {:.1} mm)", s.length_mm, s.straight_mm),
        }
    }

    /// What it was worked out from.
    pub fn details(&self, i: &Item) -> String {
        match self {
            Measured::Narrowing(n) => {
                let of = if i.of == DiameterOf::Smallest { "smallest ⌀" } else { "⌀" };
                let reference = match (n.refs.len(), i.rule) {
                    (1, _) => "1 point",
                    (_, ReferenceRule::Mean) => "2 points, mean",
                    (_, ReferenceRule::InLine) => "2 points, in line between them",
                };
                let average = if i.average_mm > 0.0 { format!(", averaged over ±{:.1} mm", i.average_mm) } else { String::new() };
                format!("{of} {:.2} of {:.2} mm · {:.1} of {:.1} mm² · reference: {reference}{average}", n.diameter_mm, n.reference_diameter_mm, n.area_mm2, n.reference_area_mm2)
            }
            Measured::Length(s) if s.mean.is_finite() => format!("⌀ {:.1}–{:.1} mm, mean {:.1}", s.min, s.max, s.mean),
            Measured::Length(_) => "no lumen between them".into(),
        }
    }
}

/// The lumen compared with as sections along the path, at the places where this one's were
/// measured (without a lumen where it has none).
fn other_sections(p: &PathState, r: &VesselResult, c: &crate::compare::CompareResult) -> Vec<CrossSection> {
    let apart = |s: &[mm_segment::Station]| s.windows(2).map(|w| w[1].distance_mm - w[0].distance_mm).fold(0.0, f64::max);
    let apart: Vec<f64> = c.stations.iter().map(|s| apart(s)).collect();
    p.sections
        .iter()
        .zip(&p.of)
        .map(|(s, &(branch, index))| {
            let mut out = CrossSection { area_mm2: 0.0, equivalent_diameter_mm: 0.0, min_diameter_mm: 0.0, max_diameter_mm: 0.0, ..*s };
            let (Some(stations), Some(at)) = (c.stations.get(branch), r.sections[branch].get(index).map(|s| s.distance_mm)) else { return out };
            let k = stations.partition_point(|x| x.distance_mm < at);
            let near = [k.checked_sub(1), Some(k)].into_iter().flatten().filter_map(|k| stations.get(k)).min_by(|a, b| (a.distance_mm - at).abs().total_cmp(&(b.distance_mm - at).abs()));
            if let Some(x) = near.filter(|x| (x.distance_mm - at).abs() <= 0.51 * apart[branch].max(1e-6)).map(|x| &x.test) {
                (out.area_mm2, out.equivalent_diameter_mm, out.min_diameter_mm, out.max_diameter_mm) = (x.area_mm2, x.equivalent_diameter_mm, x.min_diameter_mm, x.max_diameter_mm);
            }
            out
        })
        .collect()
}

impl SegmentationWorkspace {
    /// The lumen last compared with along the path shown (`Err`: compared before the centerline,
    /// a segment or the scans' placement changed).
    pub(crate) fn other_lumen(&self) -> Option<Result<Vec<CrossSection>, String>> {
        let (c, r, p) = (self.compare.result.as_ref()?, self.vessels.result.as_ref()?, self.vessels.path.as_ref()?);
        Some(if self.comparison_is_current() { Ok(other_sections(p, r, c)) } else { Err("compare again for the other lumen".into()) })
    }

    /// Every item on the path shown.
    pub(crate) fn read_marks(&self, other: &Option<Result<Vec<CrossSection>, String>>) -> Vec<Reading> {
        let v = &self.vessels;
        v.marks
            .items
            .iter()
            .map(|i| {
                let none = |why: &str| Reading { places: Vec::new(), found: Err(why.into()), other: None };
                let (Some(r), Some(p)) = (&v.result, &v.path) else { return none("no centerline shown") };
                if r.label != i.label {
                    return none("of another segment");
                }
                let places: Vec<Option<f64>> = i.points.iter().map(|c| place_on(p, &r.tree.branches, *c)).collect();
                let Some(all) = places.iter().copied().collect::<Option<Vec<f64>>>() else {
                    return Reading { places, found: Err("on another branch".into()), other: None };
                };
                let other = other.as_ref().map(|o| match o {
                    Ok(sections) => measure(i, p, sections, &all),
                    Err(why) => Err(why.clone()),
                });
                Reading { places, found: measure(i, p, &p.sections, &all), other }
            })
            .collect()
    }

    /// Put item `k`'s narrow place at the smallest cross-section between its two references, or
    /// with one, from it to the path's end on the narrow place's side (less a radius, where a
    /// vessel leaves the image).
    pub(crate) fn find_narrowest(&mut self, k: usize) -> Result<(), String> {
        let (Some(p), Some(r), Some(i)) = (&self.vessels.path, &self.vessels.result, self.vessels.marks.items.get(k)) else { return Err("No such narrowing on a centerline".into()) };
        let on = |c: &DVec3| place_on(p, &r.tree.branches, *c);
        let refs: Vec<f64> = i.points[1..].iter().map(on).collect::<Option<_>>().ok_or("A reference is not on the path shown")?;
        let (from, to) = match refs[..] {
            [a, b] => (a, b),
            _ => {
                let at = on(&i.points[0]).unwrap_or_else(|| p.path.nearest(i.points[0]).0);
                let end = |s: f64| p.path.at(s).radius.max(0.5);
                let length = p.path.length();
                (refs[0], if at < refs[0] { end(0.0).min(refs[0]) } else { (length - end(length)).max(refs[0]) })
            }
        };
        let found = mm_segment::smallest_between(&p.sections, from, to, i.of).ok_or("No lumen between them")?;
        let at = p.path.at(p.sections[found].distance_mm).centre;
        self.vessels.marks.items[k].points[0] = at;
        Ok(())
    }

    /// Measure `kind` at these places along the path shown, mm: an item more.
    pub(crate) fn add_mark(&mut self, kind: Kind, mm: &[f64]) -> Result<(), String> {
        self.sync_path();
        let v = &mut self.vessels;
        let (Some(r), Some(p)) = (&v.result, &v.path) else { return Err("No centerline yet: extract one first".into()) };
        if !kind.takes(mm.len()) {
            return Err(if kind == Kind::Length { "A length takes two places" } else { "A narrowing takes the narrow place and one or two references" }.into());
        }
        if let Some(x) = mm.iter().find(|x| !(-1e-6..=p.path.length() + 0.05).contains(*x)) {
            return Err(format!("{x:.1} mm is not on the path, which is {:.1} mm long", p.path.length()));
        }
        let points = mm.iter().map(|&x| p.path.at(x).centre).collect();
        let m = &mut v.marks;
        m.items.push(Item { kind, label: r.label, points, rule: m.rule, of: m.of, average_mm: m.average_mm, note: String::new() });
        m.selected = Some(m.items.len() - 1);
        self.info = true;
        Ok(())
    }

    /// What item `k` says now, in words.
    pub(crate) fn mark_text(&self, k: usize) -> Result<String, String> {
        let readings = self.read_marks(&self.other_lumen());
        let (r, i) = (readings.get(k).ok_or("There is no such measurement along the vessel")?, &self.vessels.marks.items[k]);
        let x = r.found.as_ref().map_err(|e| format!("Not measured: {e}"))?;
        let other = match &r.other {
            Some(Ok(o)) => format!(". The lumen compared: {} ({})", o.text(), o.details(i)),
            Some(Err(why)) => format!(". The lumen compared: {why}"),
            None => String::new(),
        };
        let warned: String = self.vessels.path.as_ref().map(|p| warnings(i, r, p)).unwrap_or_default().iter().map(|w| format!(". {w}")).collect();
        Ok(format!("{} ({}){other}{warned}", x.text(), x.details(i)))
    }

    /// What the vessel view says of measuring along the vessel, and whether that is a result: of
    /// the item selected, else what to do. `None` where nothing is or can be measured with a click.
    pub(crate) fn mark_line(&self) -> Option<(String, bool)> {
        let m = &self.vessels.marks;
        if let Some((k, i)) = m.selected.and_then(|k| Some((k, m.items.get(k)?))).filter(|_| m.pending.is_empty()) {
            let title = if i.kind == Kind::Narrowing { "Narrowing" } else { "Length" };
            return Some((format!("{title}: {}", self.mark_text(k).unwrap_or_else(|e| e)), true));
        }
        // (Always something while there are points: the pictures below would jump at a press on one.)
        let any = self.vessels.result.as_ref().is_some_and(|r| m.items.iter().any(|i| i.label == r.label));
        let what = m.hint().or(any.then_some("Click a point of a measurement to read it here"))?;
        Some((what.to_string(), false))
    }

    /// The tools that measure along the vessel.
    pub(crate) fn mark_tools(&mut self, ui: &mut egui::Ui) {
        let label = self.vessels.result.as_ref().map(|r| r.label);
        let here = self.vessels.path.as_ref().filter(|_| !self.vessels.away).map(|p| p.path.at(self.vessels.s).centre);
        let m = &mut self.vessels.marks;
        for (kind, text, hover) in [
            (Kind::Narrowing, "Narrowing", "How narrow a place is against one or two normal places you choose: click the narrow place in the graph, then a normal one, then a second normal one if you like"),
            (Kind::Length, "Length", "The length along the vessel between two places clicked in the graph, and the diameters between them"),
        ] {
            let mut on = m.tool == Some(kind);
            if look::toggle(ui, &mut on, text).on_hover_text(hover).clicked() {
                m.choose(on.then_some(kind));
            }
        }
        if m.tool.is_some() && ui.add_enabled(here.is_some(), egui::Button::new("Here")).on_hover_text("Put the next point where the crosshair is along the vessel").on_disabled_hover_text("The crosshair is not in the vessel along this path").clicked() {
            if let (Some(p), Some(label)) = (here, label) {
                m.place(p, label);
            }
        }
    }

    /// The tools and the list, under the graph. Without a centerline the list alone.
    pub(crate) fn marks_ui(&mut self, ui: &mut egui::Ui) {
        let other = self.other_lumen();
        let readings = self.read_marks(&other);
        let traced = self.vessels.path.is_some();
        let stale = self.vessels.result.as_ref().zip(self.seg.as_ref()).is_some_and(|(r, s)| r.version != s.version);
        let name = |l: u8| self.seg.as_ref().and_then(|s| s.index_of(l).map(|k| s.segments[k].name.clone())).unwrap_or_else(|| "a segment removed since".into());
        let names: Vec<String> = self.vessels.marks.items.iter().map(|i| name(i.label)).collect();
        if traced {
            ui.horizontal(|ui| self.mark_tools(ui));
            if let Some(h) = self.vessels.marks.hint() {
                look::hint(ui, h);
            }
        }
        let mask = self.pictures.mask.clone();
        let m = &mut self.vessels.marks;
        let (mut remove, mut go, mut find) = (None, None, None);
        for (k, r) in readings.iter().enumerate() {
            // (One just made is read in the next frame.)
            let i = &m.items[k];
            let chosen = m.selected == Some(k);
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("×").on_hover_text("Delete it").clicked() {
                    remove = Some(k);
                }
                let title = if i.kind == Kind::Narrowing { "Narrowing" } else { "Length" };
                let note = if i.note.is_empty() { String::new() } else { format!(" “{}”", mask(&i.note)) };
                let (text, grey) = match &r.found {
                    Ok(x) => (format!("{title}{note}: {}", x.text()), false),
                    Err(why) => (format!("{title}{note}: {why}"), true),
                };
                let mut text = egui::RichText::new(text);
                if chosen {
                    text = text.strong();
                }
                if grey {
                    text = text.weak();
                }
                if ui.add(egui::Label::new(text).wrap().sense(egui::Sense::click())).on_hover_text("Click: go to it, and change how it is worked out").clicked() {
                    go = Some(k);
                }
            });
            if let Ok(x) = &r.found {
                let mut about = format!("{} · of “{}”", x.details(i), names[k]);
                if stale {
                    about += " · measured before the segment changed";
                }
                look::hint(ui, about);
                for w in self.vessels.path.as_ref().map(|p| warnings(i, r, p)).unwrap_or_default() {
                    ui.label(egui::RichText::new(w).small().color(ui.visuals().warn_fg_color));
                }
                match &r.other {
                    Some(Ok(o)) => {
                        // (Its length is the same: what differs is how wide it is.)
                        let (text, details) = if i.kind == Kind::Length { (o.details(i), o.text()) } else { (o.text(), o.details(i)) };
                        ui.label(egui::RichText::new(format!("The lumen compared: {text}")).small().color(OTHER)).on_hover_text(details);
                    }
                    Some(Err(why)) => {
                        look::hint(ui, format!("The lumen compared: {why}"));
                    }
                    None => {}
                }
            }
            if !chosen {
                continue;
            }
            let i = &mut m.items[k];
            if i.kind == Kind::Narrowing {
                ui.horizontal_wrapped(|ui| {
                    if i.points.len() == 3 {
                        let text = |r: ReferenceRule| if r == ReferenceRule::Mean { "Mean of the two" } else { "In line between them" };
                        egui::ComboBox::from_id_salt("segmentation.marks.rule").selected_text(text(i.rule)).show_ui(ui, |ui| {
                            for r in [ReferenceRule::Mean, ReferenceRule::InLine] {
                                ui.selectable_value(&mut i.rule, r, text(r));
                            }
                        });
                    }
                    let text = |d: DiameterOf| if d == DiameterOf::Equivalent { "Equivalent ⌀" } else { "Smallest ⌀" };
                    egui::ComboBox::from_id_salt("segmentation.marks.of")
                        .selected_text(text(i.of))
                        .show_ui(ui, |ui| {
                            for d in [DiameterOf::Equivalent, DiameterOf::Smallest] {
                                ui.selectable_value(&mut i.of, d, text(d));
                            }
                        })
                        .response
                        .on_hover_text("Equivalent: of a circle of the same area, as the graph shows it. Smallest: nearer to what an angiogram shows");
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Averaged over ±");
                    ui.add(egui::DragValue::new(&mut i.average_mm).speed(0.05).range(0.0..=20.0).suffix(" mm")).on_hover_text("Each reference is the mean of the sections this near to it (0: that one section alone)");
                    if ui.button("Find narrowest").on_hover_text("Put N at the smallest cross-section between the two references; with one, from it to the vessel's end on N's side").clicked() {
                        find = Some(k);
                    }
                });
                (m.rule, m.of, m.average_mm) = (i.rule, i.of, i.average_mm);
            }
            let i = &mut m.items[k];
            // (Masked until it is typed in, as in the row above. Without the focus only a whole new
            // text is set, as assistive software and agents do it.)
            let id = ui.scope_id().with(("segmentation.marks.text", k));
            let typing = ui.memory(|m| m.has_focus(id));
            let shown = if typing { i.note.clone() } else { mask(&i.note) };
            let mut text = shown.clone();
            let r = ui.add(egui::TextEdit::singleline(&mut text).id(id).hint_text("A text for it").desired_width(180.0));
            // (Typed as it gets the focus, a letter would be added to the masked text.)
            if r.changed() && (typing || !r.has_focus() || shown == i.note) {
                i.note = text;
            }
        }
        if !readings.is_empty() && ui.button("Copy measurements").on_hover_text("What is measured along the vessel, one row each, as CSV").clicked() {
            ui.ctx().copy_text(csv(&m.items, &readings, &*mask));
        }
        if let Some(k) = remove {
            m.remove(k);
        } else if let Some(k) = go {
            m.selected = Some(k);
            if let Some(mm) = readings[k].places.iter().flatten().next() {
                self.go_along(*mm);
            }
        } else if let Some(k) = find {
            let r = self.find_narrowest(k);
            if let Err(e) = r {
                self.say(e, true);
            }
        }
    }

    /// The points in the slice views, within a voxel of the plane shown.
    pub(crate) fn paint_marks(&self, ui: &egui::Ui, maps: &[polymix_imaging::ViewMap]) {
        let (Some(vol), Some(r)) = (&self.volume, &self.vessels.result) else { return };
        let to_voxel = vol.geometry.matrix().inverse();
        let m = &self.vessels.marks;
        let placed = m.items.iter().enumerate().filter(|(_, i)| i.label == r.label).flat_map(|(k, i)| i.points.iter().enumerate().map(move |(n, p)| (p, i.kind.label(n), m.selected == Some(k))));
        let pending = m.pending.iter().enumerate().map(|(n, p)| (p, m.tool.map_or("", |t| t.label(n)), true));
        for (p, text, selected) in placed.chain(pending) {
            for map in maps {
                let (at, off) = map.project(to_voxel.transform_point3(*p));
                if off.abs() > 1.0 {
                    continue;
                }
                let painter = ui.painter_at(map.rect);
                let (width, font, dark) = (if selected { 2.0 } else { 1.0 }, egui::FontId::proportional(12.0), Color32::from_black_alpha(200));
                painter.circle_stroke(at, 5.0, Stroke::new(width + 2.0, dark));
                painter.circle_stroke(at, 5.0, Stroke::new(width, MARK));
                let label = painter.layout_no_wrap(text.into(), font, MARK);
                let of = egui::Rect::from_min_size(at + egui::vec2(7.0, -7.0 - label.size().y), label.size());
                painter.rect_filled(of.expand2(egui::vec2(2.0, 0.0)), 2.0, dark);
                painter.galley(of.min, label, MARK);
            }
        }
    }
}

pub(crate) fn rule_key(r: ReferenceRule) -> &'static str {
    if r == ReferenceRule::Mean { "mean" } else { "in_line" }
}

pub(crate) fn of_key(d: DiameterOf) -> &'static str {
    if d == DiameterOf::Equivalent { "equivalent" } else { "smallest" }
}

/// One row for each item: no scan's name, and `mask` takes patients' names out of the texts.
fn csv(items: &[Item], readings: &[Reading], mask: &dyn Fn(&str) -> String) -> String {
    let mut out = String::from("kind,text,point_1_mm,point_2_mm,point_3_mm,diameter_mm,reference_diameter_mm,area_mm2,reference_area_mm2,narrowing_diameter_percent,narrowing_area_percent,reference_rule,diameter,averaged_over_mm,length_mm,straight_mm,diameter_min_mm,diameter_max_mm,diameter_mean_mm,why_not\n");
    for (i, r) in items.iter().zip(readings) {
        let number = |x: Option<f64>| x.filter(|x| x.is_finite()).map_or(String::new(), |x| format!("{x:.4}"));
        let text = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
        let (n, s) = match &r.found {
            Ok(Measured::Narrowing(n)) => (Some(n), None),
            Ok(Measured::Length(s)) => (None, Some(s)),
            Err(_) => (None, None),
        };
        let mut row = vec![i.kind.key().to_string(), text(&mask(&i.note))];
        row.extend((0..3).map(|k| number(r.places.get(k).copied().flatten())));
        row.extend([n.map(|n| n.diameter_mm), n.map(|n| n.reference_diameter_mm), n.map(|n| n.area_mm2), n.map(|n| n.reference_area_mm2), n.map(|n| n.diameter_percent), n.map(|n| n.area_percent)].map(number));
        let narrowing = i.kind == Kind::Narrowing;
        row.push(if narrowing && i.points.len() == 3 { rule_key(i.rule).into() } else { String::new() });
        row.push(if narrowing { of_key(i.of).into() } else { String::new() });
        row.push(number(narrowing.then_some(i.average_mm)));
        row.extend([s.map(|s| s.length_mm), s.map(|s| s.straight_mm), s.map(|s| s.min), s.map(|s| s.max), s.map(|s| s.mean)].map(number));
        row.push(r.found.as_ref().err().map_or(String::new(), |e| text(e)));
        out += &(row.join(",") + "\n");
    }
    out
}

/// An item as a project keeps it, and back (`None` for one that makes no sense).
pub(crate) fn to_json(i: &Item) -> serde_json::Value {
    serde_json::json!({
        "kind": i.kind.key(),
        "segment": i.label,
        "points": i.points.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
        "reference_rule": rule_key(i.rule),
        "diameter": of_key(i.of),
        "average_mm": i.average_mm,
        "text": i.note,
    })
}

pub(crate) fn from_json(v: &serde_json::Value) -> Option<Item> {
    let kind = [Kind::Narrowing, Kind::Length].into_iter().find(|k| v["kind"] == k.key())?;
    let points: Vec<DVec3> = v["points"].as_array()?.iter().map(|p| <[f64; 3]>::try_from(p.as_array()?.iter().map(|x| x.as_f64()).collect::<Option<Vec<f64>>>()?).ok().map(DVec3::from)).collect::<Option<_>>()?;
    if !kind.takes(points.len()) || !points.iter().all(|p| p.is_finite()) {
        return None;
    }
    Some(Item {
        kind,
        label: u8::try_from(v["segment"].as_u64()?).ok().filter(|l| *l > 0)?,
        points,
        rule: if v["reference_rule"] == "in_line" { ReferenceRule::InLine } else { ReferenceRule::Mean },
        of: if v["diameter"] == "smallest" { DiameterOf::Smallest } else { DiameterOf::Equivalent },
        average_mm: v["average_mm"].as_f64().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(0.0, 20.0),
        note: v["text"].as_str().unwrap_or_default().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scans::tests::act;
    use crate::vessel_path::tests::{button, in_graph};
    use crate::vessels::tests::{click, finish, frame, tube, workspace};
    use egui::{pos2, Context, Event, Modifiers, Pos2, RawInput, Rect};
    use mm_segment::{Cut, PathStart, Station};
    use serde_json::json;

    /// A vessel of radius 4 along the patient's left-right, narrowed to 2 for 8 mm, with a side
    /// branch before that and another segment beside it; its centerline extracted, the path along
    /// the whole vessel, the section open. With where along the path a voxel's x is.
    fn narrowed(ctx: &Context) -> (SegmentationWorkspace, impl Fn(&SegmentationWorkspace, f64) -> f64) {
        let vessel = |p: DVec3| {
            let r = if (34.0..42.0).contains(&p.x) { 2.0 } else { 4.0 };
            tube(p, [6.0, 14.0, 10.0], [64.0, 14.0, 10.0], r) || tube(p, [22.0, 14.0, 10.0], [22.0, 29.0, 10.0], 1.8)
        };
        let mut ws = workspace(ctx, &[("beside", &|p| tube(p, [30.0, 42.0, 10.0], [60.0, 42.0, 10.0], 3.0)), ("lumen", &vessel)]);
        ws.vessels.min_branch_mm = 5.0;
        ws.extract_centerline(ctx);
        finish(&mut ws, ctx);
        frame(&mut ws, ctx, vec![]);
        click(&mut ws, ctx, "Centerline (");
        let trunk = trunk(&ws);
        ws.vessels.pick(trunk, PathStart::Junction).unwrap();
        frame(&mut ws, ctx, vec![]);
        (ws, |ws: &SegmentationWorkspace, x: f64| ws.vessels.path.as_ref().unwrap().path.nearest(DVec3::new(x, 14.0, 10.0)).0)
    }

    fn trunk(ws: &SegmentationWorkspace) -> usize {
        ws.vessels.result.as_ref().unwrap().tree.branches.iter().position(|b| b.parent.is_none()).unwrap()
    }

    fn read(ws: &SegmentationWorkspace, k: usize) -> Reading {
        ws.read_marks(&ws.other_lumen())[k].clone()
    }

    fn narrowing(ws: &SegmentationWorkspace, k: usize) -> Narrowing {
        match read(ws, k).found {
            Ok(Measured::Narrowing(n)) => n,
            other => panic!("{other:?}"),
        }
    }

    /// Click the graph at `mm`, below its line (where no point of a measurement is).
    fn click_graph(ws: &mut SegmentationWorkspace, ctx: &Context, mm: f64) {
        let at = in_graph(ws, ctx, mm);
        let at = pos2(at.x, at.y + 45.0);
        frame(ws, ctx, vec![Event::PointerMoved(at)]);
        frame(ws, ctx, vec![button(at, true)]);
        frame(ws, ctx, vec![button(at, false)]);
        // (No double click with the next.)
        (0..5).for_each(|_| drop(frame(ws, ctx, vec![])));
    }

    /// Click what says just `text`.
    fn click_text(ws: &mut SegmentationWorkspace, ctx: &Context, text: &str) {
        let shown = frame(ws, ctx, vec![]);
        let at = shown.iter().find(|t| t.0 == text).unwrap_or_else(|| panic!("no “{text}” in {shown:?}")).1;
        frame(ws, ctx, vec![Event::PointerMoved(at), button(at, true)]);
        frame(ws, ctx, vec![button(at, false)]);
        frame(ws, ctx, vec![]);
    }

    /// Esc, as the keys have it.
    fn escape(ws: &mut SegmentationWorkspace, ctx: &Context) {
        let key = Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE };
        let input = RawInput { time: Some(ctx.input(|i| i.time) + 0.1), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(500.0, 1000.0))), events: vec![key], ..Default::default() };
        let _ = ctx.run_ui(input, |ui| ws.keys(ui.ctx()));
    }

    fn says(ws: &mut SegmentationWorkspace, ctx: &Context, text: &str) -> bool {
        let shown = frame(ws, ctx, vec![]);
        shown.iter().any(|t| t.0.contains(text))
    }

    #[test]
    fn clicks_in_the_graph_measure_a_narrowing_and_a_second_reference() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, a, b) = (at(&ws, 38.0), at(&ws, 52.0), at(&ws, 28.0));
        click_text(&mut ws, &ctx, "Narrowing");
        assert_eq!(ws.vessels.marks.tool, Some(Kind::Narrowing));
        assert!(says(&mut ws, &ctx, "Click the narrow place"));
        click_graph(&mut ws, &ctx, n);
        assert!((ws.vessels.s - n).abs() < 0.1, "the views go to what is clicked");
        assert!(ws.vessels.marks.items.is_empty() && says(&mut ws, &ctx, "Click a normal place"));
        click_graph(&mut ws, &ctx, a);
        assert_eq!(ws.vessels.marks.items.len(), 1);
        let one = narrowing(&ws, 0);
        assert!((one.diameter_percent - 50.0).abs() < 4.0 && (one.area_percent - 75.0).abs() < 4.0, "{one:?}");
        assert!(says(&mut ws, &ctx, "reference: 1 point") && says(&mut ws, &ctx, "of “lumen”"));
        // The next click is its second reference; the one after that another's narrow place.
        click_graph(&mut ws, &ctx, b);
        assert_eq!((ws.vessels.marks.items.len(), narrowing(&ws, 0).refs.len()), (1, 2));
        assert!(says(&mut ws, &ctx, "2 points, mean"));
        click_graph(&mut ws, &ctx, a);
        assert_eq!((ws.vessels.marks.items.len(), ws.vessels.marks.pending.len()), (1, 1));
        // Esc drops that point, then the tool; then it is the other tools' again.
        escape(&mut ws, &ctx);
        assert_eq!((ws.vessels.marks.pending.len(), ws.vessels.marks.tool), (0, Some(Kind::Narrowing)));
        escape(&mut ws, &ctx);
        assert_eq!(ws.vessels.marks.tool, None);
        ws.effect = Some(crate::effects::Effect::Paint);
        escape(&mut ws, &ctx);
        assert_eq!(ws.effect, None);
        // Without the tool a click only goes there; and a drag with it places nothing.
        click_graph(&mut ws, &ctx, b);
        assert_eq!((ws.vessels.marks.items.len(), ws.vessels.marks.pending.len()), (1, 0));
        click_text(&mut ws, &ctx, "Narrowing");
        assert_eq!(ws.vessels.marks.tool, Some(Kind::Narrowing));
        let from = in_graph(&mut ws, &ctx, a) + egui::vec2(0.0, 45.0);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(from)]);
        frame(&mut ws, &ctx, vec![button(from, true)]);
        for k in 1..=6 {
            frame(&mut ws, &ctx, vec![Event::PointerMoved(from + egui::vec2(-5.0 * k as f32, 0.0))]);
        }
        frame(&mut ws, &ctx, vec![button(from - egui::vec2(30.0, 0.0), false)]);
        assert!(ws.vessels.marks.pending.is_empty() && ws.vessels.s < a);
        // The place found in the slices, put with Here.
        ws.go_along(n);
        click(&mut ws, &ctx, "Here");
        ws.go_along(a);
        click(&mut ws, &ctx, "Here");
        escape(&mut ws, &ctx);
        assert!(ws.vessels.marks.items.len() == 2 && (narrowing(&ws, 1).diameter_percent - one.diameter_percent).abs() < 1.0);
        // A reference where the side branch leaves: measured, and said that its mouth is in it.
        let mouth = at(&ws, 22.0);
        let p = ws.vessels.path.as_ref().unwrap();
        assert!(p.reading(mouth).contains("with the mouth of branch"), "{}", p.reading(mouth));
        assert!([28.0, 38.0, 52.0].iter().all(|x| p.mouth[p.section_near(at(&ws, *x)).unwrap()].is_none()));
        ws.add_mark(Kind::Narrowing, &[n, mouth]).unwrap();
        assert!(ws.mark_text(2).unwrap().contains("R1 is where branch"));
        assert!(says(&mut ws, &ctx, "R1 is where branch") && !ws.mark_text(1).unwrap().contains("where branch"));
        ws.vessels.marks.remove(2);
        // The other way round it is wider, and says so.
        ws.add_mark(Kind::Narrowing, &[a, n]).unwrap();
        assert!(ws.mark_text(2).unwrap().contains("% wider by diameter"), "{:?}", ws.mark_text(2));
    }

    #[test]
    fn a_point_is_dragged_in_the_graph_and_the_numbers_follow() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, a, b) = (at(&ws, 38.0), at(&ws, 52.0), at(&ws, 28.0));
        ws.add_mark(Kind::Narrowing, &[n, a, b]).unwrap();
        let before = narrowing(&ws, 0);
        // R1 is on the graph's line, at its section's diameter: found by its label, drawn 6 points
        // above it.
        let shown = frame(&mut ws, &ctx, vec![]);
        let from = shown.iter().find(|t| t.0 == "R1").expect("drawn").1;
        let from = pos2(in_graph(&mut ws, &ctx, a).x, from.y + 12.0);
        let to = in_graph(&mut ws, &ctx, n);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(from)]);
        frame(&mut ws, &ctx, vec![button(from, true)]);
        assert!((ws.vessels.s - a).abs() < 1e-3, "pressed, it is gone to");
        assert_eq!(narrowing(&ws, 0), before);
        for k in 1..=8 {
            frame(&mut ws, &ctx, vec![Event::PointerMoved(pos2(from.x + (to.x - from.x) * k as f32 / 8.0, from.y))]);
        }
        frame(&mut ws, &ctx, vec![button(pos2(to.x, from.y), false)]);
        let after = narrowing(&ws, 0);
        assert!((after.reference_diameter_mm - 6.0).abs() < 0.4 && (before.reference_diameter_mm - 8.0).abs() < 0.4, "{before:?} {after:?}");
        // Let go, it stays there.
        frame(&mut ws, &ctx, vec![Event::PointerMoved(from)]);
        assert_eq!(narrowing(&ws, 0), after);
        // N put at the smallest section between the references.
        ws.vessels.marks.items.clear();
        ws.add_mark(Kind::Narrowing, &[at(&ws, 30.0), a, b]).unwrap();
        assert!(narrowing(&ws, 0).diameter_percent.abs() < 5.0);
        click(&mut ws, &ctx, "Find narrowest");
        assert!((narrowing(&ws, 0).diameter_percent - 50.0).abs() < 4.0);
        // With one reference: between it and the end on N's side, not beyond.
        for (from, narrow) in [(at(&ws, 30.0), true), (at(&ws, 58.0), false)] {
            ws.vessels.marks.items.clear();
            ws.add_mark(Kind::Narrowing, &[from, a]).unwrap();
            ws.find_narrowest(0).unwrap();
            assert_eq!(narrowing(&ws, 0).diameter_percent > 40.0, narrow, "{from}");
        }
    }

    /// Click the point `label` of a measurement in the graph, on its line.
    fn click_mark(ws: &mut SegmentationWorkspace, ctx: &Context, label: &str, mm: f64) {
        let shown = frame(ws, ctx, vec![]);
        let y = shown.iter().find(|t| t.0 == label).expect("drawn").1.y + 12.0;
        let at = pos2(in_graph(ws, ctx, mm).x + 5.0, y);
        frame(ws, ctx, vec![Event::PointerMoved(at)]);
        frame(ws, ctx, vec![button(at, true)]);
        frame(ws, ctx, vec![button(at, false)]);
        (0..5).for_each(|_| drop(frame(ws, ctx, vec![])));
    }

    #[test]
    fn the_second_reference_goes_to_the_narrowing_just_made_whatever_is_selected() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, a, b) = (at(&ws, 38.0), at(&ws, 52.0), at(&ws, 28.0));
        ws.add_mark(Kind::Narrowing, &[n, a]).unwrap();
        ws.add_mark(Kind::Length, &[a, b]).unwrap();
        let (first, far) = (ws.vessels.marks.items.clone(), at(&ws, 58.0));
        for look_at in ["Narrowing: ", "Length: "] {
            ws.vessels.marks.items = first.clone();
            ws.vessels.marks.choose(None);
            click_text(&mut ws, &ctx, "Narrowing");
            click_graph(&mut ws, &ctx, n + 1.0);
            click_graph(&mut ws, &ctx, far);
            assert_eq!(ws.vessels.marks.items.len(), 3);
            // Another is looked at in the list before the second reference is clicked.
            click(&mut ws, &ctx, look_at);
            assert!(ws.vessels.marks.selected.unwrap() < 2 && says(&mut ws, &ctx, "for the narrowing just made"));
            click_graph(&mut ws, &ctx, b);
            assert!(ws.vessels.marks.items[..2] == first[..] && ws.vessels.marks.items.len() == 3 && ws.vessels.marks.pending.is_empty());
            assert_eq!((ws.vessels.marks.items[2].points.len(), ws.vessels.marks.selected), (3, Some(2)));
        }
    }

    #[test]
    fn with_the_tool_a_click_on_a_point_measures_from_that_very_place() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, a) = (at(&ws, 38.0), at(&ws, 52.0));
        ws.add_mark(Kind::Narrowing, &[n, a]).unwrap();
        let first = ws.vessels.marks.items[0].clone();
        click_text(&mut ws, &ctx, "Length");
        click_mark(&mut ws, &ctx, "R1", a);
        assert_eq!(ws.vessels.marks.pending, vec![first.points[1]]);
        click_mark(&mut ws, &ctx, "N", n);
        assert_eq!((ws.vessels.marks.items.len(), &ws.vessels.marks.items[0]), (2, &first));
        assert_eq!(ws.vessels.marks.items[1].points, vec![first.points[1], first.points[0]]);
        // Without it the click selects, and moves nothing, however long it is held.
        ws.vessels.marks.choose(None);
        ws.vessels.marks.items.truncate(1);
        ws.vessels.marks.selected = None;
        let y = frame(&mut ws, &ctx, vec![]).iter().find(|t| t.0 == "R1").unwrap().1.y + 12.0;
        let on = pos2(in_graph(&mut ws, &ctx, a).x + 5.0, y);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(on)]);
        frame(&mut ws, &ctx, vec![button(on, true)]);
        (0..20).for_each(|_| drop(frame(&mut ws, &ctx, vec![])));
        frame(&mut ws, &ctx, vec![button(on, false)]);
        assert_eq!((&ws.vessels.marks.items[..], ws.vessels.marks.selected), (&[first][..], Some(0)));
    }

    #[test]
    fn here_is_where_the_crosshair_is_and_nowhere_off_the_vessel() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        ws.vessels.align = false;
        ws.go_along(at(&ws, 20.0));
        click_text(&mut ws, &ctx, "Length");
        // Put in the slices, a little beside the axis. (A voxel is a millimetre here.)
        let put = |ws: &mut SegmentationWorkspace, x: f64, y: f64| ws.state.as_mut().unwrap().cursor = DVec3::new(x, y, 10.0);
        put(&mut ws, 52.0, 15.5);
        click(&mut ws, &ctx, "Here");
        put(&mut ws, 38.0, 14.0);
        click(&mut ws, &ctx, "Here");
        let i = &ws.vessels.marks.items[0];
        assert!((i.points[0].x - 52.0).abs() < 0.5 && (i.points[1].x - 38.0).abs() < 0.5, "{i:?}");
        // In the other segment, and at the tip of the branch this path does not take.
        let tip = ws.vessels.result.as_ref().unwrap().tree.branches[1 - trunk(&ws)].points.last().unwrap().ras;
        for (x, y) in [(45.0, 42.0), (tip[0], tip[1])] {
            put(&mut ws, x, y);
            assert!(says(&mut ws, &ctx, "The crosshair is not in the vessel along this path"), "{x} {y}");
            click(&mut ws, &ctx, "Here");
            assert_eq!((ws.vessels.marks.items.len(), ws.vessels.marks.pending.len()), (1, 0), "{x} {y}");
        }
    }

    #[test]
    fn the_tool_gives_way_to_others_and_hides_nothing_else() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let views = |ws: &mut SegmentationWorkspace| {
            let input = RawInput { time: Some(ctx.input(|i| i.time) + 0.1), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(500.0, 1000.0))), ..Default::default() };
            let _ = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
        };
        views(&mut ws);
        // Choosing it shows what it places; Space hides that again.
        ws.info = false;
        click_text(&mut ws, &ctx, "Length");
        views(&mut ws);
        assert!(ws.info);
        ws.info = false;
        views(&mut ws);
        assert!(!ws.info && ws.vessels.marks.tool.is_some());
        let to = at(&ws, 50.0);
        click_graph(&mut ws, &ctx, to);
        views(&mut ws);
        assert!(ws.info, "a point placed is seen");
        // A measuring tool or an effect chosen puts it away.
        ws.measure.choose(Some(MeasureTool::Ruler));
        views(&mut ws);
        assert_eq!((ws.vessels.marks.tool, ws.vessels.marks.pending.len()), (None, 0));
        ws.measure.choose(None);
        views(&mut ws);
        click_text(&mut ws, &ctx, "Length");
        ws.effect = Some(Effect::Draw);
        views(&mut ws);
        assert_eq!(ws.vessels.marks.tool, None);
        // Chosen after the effect both are in use; folded away, only what can be seen is.
        click_text(&mut ws, &ctx, "Length");
        views(&mut ws);
        assert!(ws.vessels.marks.tool.is_some() && ws.effect.is_some());
        click(&mut ws, &ctx, "Centerline (");
        (0..10).for_each(|_| drop(frame(&mut ws, &ctx, vec![])));
        assert_eq!(ws.vessels.marks.tool, None);
    }

    #[test]
    fn a_mouth_within_the_average_or_along_a_length_is_told() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, r) = (at(&ws, 38.0), at(&ws, 28.0));
        ws.add_mark(Kind::Narrowing, &[n, r]).unwrap();
        let alone = narrowing(&ws, 0).reference_diameter_mm;
        assert!(!ws.mark_text(0).unwrap().contains("branch"));
        ws.vessels.marks.items[0].average_mm = 6.0;
        assert!(narrowing(&ws, 0).reference_diameter_mm > alone, "the mouth is in the mean");
        let side = 2 - trunk(&ws);
        assert!(ws.mark_text(0).unwrap().contains(&format!("R1's average takes in the mouth of branch {side}")), "{:?}", ws.mark_text(0));
        assert!(says(&mut ws, &ctx, "R1's average takes in the mouth"));
        // A length: only where it runs past the branch.
        for (from, told) in [(28.0, false), (22.0, true)] {
            ws.vessels.marks.items.clear();
            ws.add_mark(Kind::Length, &[at(&ws, from), at(&ws, 60.0)]).unwrap();
            assert_eq!(ws.mark_text(0).unwrap().contains(&format!("The mouth of branch {side} is part of the diameters")), told, "{:?}", ws.mark_text(0));
        }
    }

    #[test]
    fn a_length_along_the_vessel_and_a_reference_where_a_branch_joins() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (a, b) = (at(&ws, 30.0), at(&ws, 50.0));
        click_text(&mut ws, &ctx, "Length");
        click_graph(&mut ws, &ctx, a);
        click_graph(&mut ws, &ctx, b);
        let Ok(Measured::Length(s)) = read(&ws, 0).found else { panic!() };
        assert!((s.length_mm - 20.0).abs() < 0.8 && s.straight_mm <= s.length_mm + 1e-9 && (s.min - 4.0).abs() < 0.4 && (s.max - 8.0).abs() < 0.5, "{s:?}");
        assert!(says(&mut ws, &ctx, "mm along the vessel (straight"));
        escape(&mut ws, &ctx);
        // The side branch's first sections are the trunk's: refused as a reference, and said why.
        let side = 1 - trunk(&ws);
        ws.vessels.pick(side, PathStart::Junction).unwrap();
        ws.sync_path();
        let end = ws.vessels.path.as_ref().unwrap().path.length();
        ws.add_mark(Kind::Narrowing, &[end - 6.0, 0.5]).unwrap();
        let why = read(&ws, 1).found.unwrap_err();
        assert!(why.contains("at the junction with branch") && why.contains("wider vessel"), "{why}");
        assert!(says(&mut ws, &ctx, "at the junction with branch"));
        // The length is on the other branch: listed without numbers.
        let r = read(&ws, 0);
        assert!(r.found.clone().unwrap_err() == "on another branch" && !r.on_path(), "{r:?}");
        assert!(says(&mut ws, &ctx, "Length: on another branch"));
        // Of another segment's centerline, and without one: listed, and can be removed.
        ws.seg.as_mut().unwrap().selected = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        assert!(says(&mut ws, &ctx, "Length: of another segment"));
        ws.vessels.result = None;
        assert!(says(&mut ws, &ctx, "Length: no centerline shown"));
        click(&mut ws, &ctx, "×");
        assert_eq!((ws.vessels.marks.items.len(), ws.vessels.marks.items[0].kind), (1, Kind::Narrowing));
    }

    #[test]
    fn what_was_measured_stays_when_the_centerline_is_extracted_again() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        ws.add_mark(Kind::Narrowing, &[at(&ws, 38.0), at(&ws, 52.0), at(&ws, 28.0)]).unwrap();
        ws.add_mark(Kind::Length, &[at(&ws, 25.0), at(&ws, 60.0)]).unwrap();
        let (n, items) = (narrowing(&ws, 0), ws.vessels.marks.items.clone());
        let id = ws.vessels.result.as_ref().unwrap().id;
        ws.vessels.max_branches = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        assert!(ws.vessels.result.as_ref().unwrap().id != id && ws.vessels.marks.items == items);
        let again = narrowing(&ws, 0);
        assert!((again.diameter_percent - n.diameter_percent).abs() < 1.0 && (again.area_percent - n.area_percent).abs() < 1.0, "{n:?} {again:?}");
        // The segment edited since: the numbers are the old ones', and it says so.
        ws.seg.as_mut().unwrap().changed(true);
        assert!(says(&mut ws, &ctx, "measured before the segment changed"));
    }

    #[test]
    fn the_lumen_compared_is_measured_at_the_same_places_while_the_comparison_holds() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let cut = |d: f64| Cut { area_mm2: std::f64::consts::PI * d * d / 4.0, equivalent_diameter_mm: d, min_diameter_mm: d, max_diameter_mm: d, centroid: None, radii_mm: vec![] };
        let r = ws.vessels.result.as_ref().unwrap();
        // The other lumen: 6 mm wide, 1.5 in the narrow part, nothing beyond x = 58.
        let stations = r.sections.iter().map(|s| s.iter().map(|s| {
            let d = if s.ras[0] > 58.0 { 0.0 } else if (34.0..42.0).contains(&s.ras[0]) { 1.5 } else { 6.0 };
            Station { distance_mm: s.distance_mm, ras: s.ras, normal: s.normal, up: [0.0; 3], radius_mm: s.radius_mm, reference: cut(s.equivalent_diameter_mm), test: cut(d) }
        }).collect()).collect();
        let (label, version, centerline) = (r.label, r.version, r.id);
        ws.compare.result = Some(crate::compare::CompareResult { label, version, reference: "lumen".into(), test: "t".into(), test_kind: "t".into(), settings: json!({}), stations, centerline, scan: None });
        ws.add_mark(Kind::Narrowing, &[at(&ws, 38.0), at(&ws, 50.0)]).unwrap();
        ws.add_mark(Kind::Narrowing, &[at(&ws, 38.0), at(&ws, 61.0)]).unwrap();
        // On the path between the side branch's tip and the vessel's right end too, through both
        // branches (whichever way the vessel was traced).
        let (trunk, side) = (trunk(&ws), 1 - trunk(&ws));
        let to_the_right = ws.vessels.path.as_ref().unwrap().path.at(1e9).centre.x > 30.0;
        let both = if to_the_right { (trunk, PathStart::Tip(side)) } else { (side, PathStart::Root) };
        for (branch, start) in [(trunk, PathStart::Junction), both] {
            ws.vessels.pick(branch, start).unwrap();
            ws.sync_path();
            let Some(Ok(Measured::Narrowing(n))) = read(&ws, 0).other else { panic!("{:?}", read(&ws, 0)) };
            assert!((n.diameter_percent - 75.0).abs() < 1e-6 && (n.area_percent - 93.75).abs() < 1e-6, "{n:?}");
            let r = read(&ws, 1);
            assert!(r.found.is_ok() && r.other.as_ref().unwrap().as_ref().unwrap_err().contains("the reference has no lumen"), "{r:?}");
        }
        assert!(says(&mut ws, &ctx, "The lumen compared: 75 % by diameter · 94 % by area"));
        // Another tree from the same segment: its branches are others, though all else is the same.
        ws.vessels.max_branches = Some(0);
        ws.extract_centerline(&ctx);
        finish(&mut ws, &ctx);
        assert!(!ws.comparison_is_current() && matches!(read(&ws, 0), Reading { found: Ok(_), other: Some(Err(_)), .. }));
        assert!(says(&mut ws, &ctx, "The lumen compared: compare again"));
    }

    #[test]
    fn an_agent_measures_along_the_vessel_and_reads_it_without_names() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        let (n, a, b) = (at(&ws, 38.0), at(&ws, 52.0), at(&ws, 28.0));
        let ras = |ws: &SegmentationWorkspace, mm: f64| ws.vessels.path.as_ref().unwrap().path.at(mm).centre.to_array();
        let said = act(&mut ws, &ctx, "measure_along", json!({"kind": "narrowing", "at_mm": n, "references_mm": [a, b], "reference_rule": "in_line", "diameter": "smallest", "average_mm": 1.5, "text": "worst"})).unwrap();
        assert!(said["done"].as_str().unwrap().contains("in line between them, averaged over ±1.5 mm"), "{said}");
        let (at_n, at_a) = (ras(&ws, n), ras(&ws, a));
        act(&mut ws, &ctx, "measure_along", json!({"kind": "narrowing", "at": at_n, "references": [at_a]})).unwrap();
        act(&mut ws, &ctx, "measure_along", json!({"kind": "narrowing", "references_mm": [a, b], "find_narrowest": true})).unwrap();
        act(&mut ws, &ctx, "measure_along", json!({"kind": "length", "from_mm": a, "to_mm": b})).unwrap();
        let polymix_workspace::agent::AgentReply::Now(Ok(v)) = crate::agent::call(&mut ws, "segmentation_centerline", &json!({}), &ctx) else { panic!("no answer") };
        let list = v["measured_along"].as_array().unwrap();
        assert_eq!(list.len(), 4);
        assert_eq!((&list[0]["reference_rule"], &list[0]["diameter"], &list[0]["text"], &list[0]["average_mm"]), (&json!("in_line"), &json!("smallest"), &json!("worst"), &json!(1.5)));
        for k in 0..3 {
            let p = list[k]["result"]["diameter_percent"].as_f64().unwrap();
            assert!((p - 50.0).abs() < 6.0 && list[k]["on_path"] == true, "{}", list[k]);
        }
        assert!((list[3]["result"]["length_mm"].as_f64().unwrap() - (a - b).abs()).abs() < 0.02);
        assert!(!v["measured_along"].to_string().contains("\"lumen\"") && !said.to_string().contains("“lumen”"), "no names");
        // What makes no sense is refused, and leaves nothing behind.
        for bad in [json!({"kind": "narrowing", "at_mm": n}), json!({"kind": "narrowing", "at_mm": n, "references_mm": [900]}), json!({"kind": "narrowing", "references_mm": [a], "find_narrowest": true}), json!({"kind": "length", "from_mm": 1}), json!({"kind": "narrowing", "at": [0, 0, 0], "references_mm": [a]}), json!({"remove": 9})] {
            assert!(act(&mut ws, &ctx, "measure_along", bad.clone()).is_err(), "{bad}");
        }
        assert_eq!(ws.vessels.marks.items.len(), 4);
        act(&mut ws, &ctx, "measure_along", json!({"remove": 0})).unwrap();
        assert_eq!(ws.vessels.marks.items.len(), 3);
        // As a table: a row each, the numbers those of the list.
        let table = csv(&ws.vessels.marks.items, &ws.read_marks(&None), &|s| s.to_string());
        let rows: Vec<Vec<&str>> = table.lines().map(|l| l.split(',').collect()).collect();
        assert!(rows.len() == 4 && rows.iter().all(|r| r.len() == rows[0].len()), "{table}");
        assert!((rows[1][9].parse::<f64>().unwrap() - narrowing(&ws, 0).diameter_percent).abs() < 1e-3);
        act(&mut ws, &ctx, "measure_along", json!({"clear": true})).unwrap();
        assert!(ws.vessels.marks.items.is_empty());
    }

    #[test]
    fn a_text_typed_at_a_measurement_is_masked_with_identifiers_hidden() {
        let ctx = Context::default();
        let (mut ws, at) = narrowed(&ctx);
        ws.set_name_mask(std::sync::Arc::new(|s| s.replace("DOE", "\u{2022}")), true);
        let (n, a) = (at(&ws, 38.0), at(&ws, 48.0));
        ws.add_mark(Kind::Narrowing, &[n, a]).unwrap();
        ws.vessels.marks.items[0].note = "DOE stenosis".into();
        let shown = frame(&mut ws, &ctx, vec![]);
        // (In its row and in its field.)
        assert_eq!(shown.iter().filter(|t| t.0.contains("\u{2022} stenosis")).count(), 2, "{shown:?}");
        assert!(!shown.iter().any(|t| t.0.contains("DOE")), "{shown:?}");
        let table = csv(&ws.vessels.marks.items, &ws.read_marks(&None), &*ws.pictures.mask.clone());
        assert!(table.contains("\u{2022} stenosis") && !table.contains("DOE"), "{table}");
        // Typed in, it is what was written, and what is typed is kept.
        click(&mut ws, &ctx, "\u{2022} stenosis");
        let typing = frame(&mut ws, &ctx, vec![]);
        assert!(typing.iter().any(|t| t.0 == "DOE stenosis"), "{typing:?}");
        frame(&mut ws, &ctx, vec![Event::Text("!".into())]);
        let note = &ws.vessels.marks.items[0].note;
        assert!(note.contains("DOE") && note.contains('!') && !note.contains('\u{2022}'), "{note}");
        // Typed in the very frame it is clicked, before the text itself is in the field: what is
        // written there is not lost.
        let elsewhere = pos2(480.0, 900.0);
        frame(&mut ws, &ctx, vec![Event::PointerMoved(elsewhere), button(elsewhere, true), button(elsewhere, false)]);
        let shown = frame(&mut ws, &ctx, vec![]);
        let field = shown.iter().filter(|t| t.0.contains('\u{2022}')).last().expect("masked again").1;
        frame(&mut ws, &ctx, vec![Event::PointerMoved(field), button(field, true), Event::Text("?".into())]);
        frame(&mut ws, &ctx, vec![button(field, false)]);
        assert!(ws.vessels.marks.items[0].note.contains("DOE"), "{}", ws.vessels.marks.items[0].note);
    }
}

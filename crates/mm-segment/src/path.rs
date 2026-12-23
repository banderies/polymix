//! A path through a vessel's centerline tree, and what is measured along it.
//!
//! A path ends at a branch's tip and starts where that branch leaves its parent, at the root
//! of its piece, or at another branch's tip ([`route`]). Along it everything is a function of
//! the distance from its start: the place, the plane across the vessel, and two directions in
//! that plane carried along without spinning ([`VesselPath`]; through a sharp junction, where
//! the line itself has a corner, they turn by a few degrees). So a picture carried along the
//! vessel comes back the same as it left.
//!
//! Narrowings against references chosen by the user, and lengths with the diameters between
//! two places, are read off the sections already measured: none is cut again or interpolated,
//! so the numbers are those of the section list.

use crate::centerline::{Along, Branch, CenterlinePoint, Centerlines, CrossSection};
use crate::compare::plane_axes;
use anyhow::{bail, Result};
use glam::DVec3;

/// Two distances along a path closer than this are the same place, mm: they are sums of many
/// steps, taken in different orders.
const SAME: f64 = 1e-6;

/// Where a path starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PathStart {
    /// Where its last branch leaves its parent: that branch alone.
    #[default]
    Junction,
    /// The root of its piece, through the branches before it.
    Root,
    /// The tip of this branch (index), through the junction the two have in common.
    Tip(usize),
}

/// A stretch of one branch in a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leg {
    pub branch: usize,
    /// Indices of its first and last point, both in the path: `from > to` where the path runs
    /// against the branch, equal where it only passes through a junction on it.
    pub from: usize,
    pub to: usize,
}

/// The point where branch `child` leaves `parent`: the one equal to the child's first, else
/// the nearest.
fn junction(tree: &Centerlines, child: usize, parent: usize) -> usize {
    let (p, points) = (tree.branches[child].points[0].ras, &tree.branches[parent].points);
    let off = |q: &CenterlinePoint| (DVec3::from(q.ras) - DVec3::from(p)).length_squared();
    points.iter().position(|q| q.ras == p).unwrap_or_else(|| (0..points.len()).min_by(|&a, &b| off(&points[a]).total_cmp(&off(&points[b]))).unwrap_or(0))
}

/// The branches from `k` up to the root of its piece, each with the point it is left at: its
/// tip for `k`, for the others where the one before leaves it.
fn climb(tree: &Centerlines, k: usize) -> Result<Vec<(usize, usize)>> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut next = Some(k);
    while let Some(b) = next {
        let Some(branch) = tree.branches.get(b) else { bail!("there is no branch {}", b + 1) };
        if branch.points.is_empty() {
            bail!("branch {} has no points", b + 1);
        }
        out.push((b, out.last().map_or(branch.points.len() - 1, |&(child, _)| junction(tree, child, b))));
        // Parents come before their children; anything else would go round for ever.
        next = branch.parent.filter(|&p| p < b);
    }
    Ok(out)
}

/// The way through `tree` from `start` to the tip of branch `to` (indices from 0; the errors
/// number branches from 1, as they are listed).
pub fn route(tree: &Centerlines, start: PathStart, to: usize) -> Result<Vec<Leg>> {
    let up = climb(tree, to)?;
    let down = |k: usize| up[..k].iter().rev().map(|&(branch, at)| Leg { branch, from: 0, to: at });
    match start {
        PathStart::Junction => Ok(down(1).collect()),
        PathStart::Root => Ok(down(up.len()).collect()),
        PathStart::Tip(from) => {
            if from == to {
                bail!("a path from the tip of branch {} to itself has no length", to + 1);
            }
            let other = climb(tree, from)?;
            // The first branch on the way up from one that is also on the way up from the other.
            let Some((i, k)) = other.iter().enumerate().find_map(|(i, o)| up.iter().position(|u| u.0 == o.0).map(|k| (i, k))) else {
                bail!("branches {} and {} are in separate pieces", from + 1, to + 1);
            };
            let mut legs: Vec<Leg> = other[..i].iter().map(|&(branch, at)| Leg { branch, from: at, to: 0 }).collect();
            legs.push(Leg { branch: other[i].0, from: other[i].1, to: up[k].1 });
            legs.extend(down(k));
            Ok(legs)
        }
    }
}

/// A leg with its place in the path.
struct Laid {
    leg: Leg,
    /// Distance along the path where the leg starts, mm.
    start: f64,
    /// The leg's ends as distances along its branch, mm.
    from: f64,
    to: f64,
    /// Inscribed radii at the leg's two ends, mm.
    radii: [f64; 2],
}

impl Laid {
    fn end(&self) -> f64 {
        self.start + (self.to - self.from).abs()
    }
}

/// Lay `legs` one after the other. A leg that does not fit the tree is left out.
fn lay(tree: &Centerlines, legs: &[Leg]) -> Vec<Laid> {
    let mut out: Vec<Laid> = Vec::with_capacity(legs.len());
    let mut last: Option<DVec3> = None;
    for &leg in legs {
        let Some(points) = tree.branches.get(leg.branch).map(|b| &b.points).filter(|p| leg.from.max(leg.to) < p.len()) else { continue };
        let line = Along::new(points);
        let arc = |k: usize| line.as_ref().map_or(0.0, |l| l.arc[k]);
        let (a, b) = (DVec3::from(points[leg.from].ras), DVec3::from(points[leg.to].ras));
        // Nothing between two legs that share their junction's point.
        let start = out.last().map_or(0.0, Laid::end) + last.map_or(0.0, |p| (a - p).length());
        out.push(Laid { leg, start, from: arc(leg.from), to: arc(leg.to), radii: [points[leg.from].radius_mm, points[leg.to].radius_mm] });
        last = Some(b);
    }
    out
}

/// The path of `legs` as one branch, each junction's point once. Cut across anew
/// ([`crate::cross_sections`]), its planes are those of [`VesselPath`] also at the junctions.
pub fn joined(tree: &Centerlines, legs: &[Leg]) -> Branch {
    let mut points: Vec<CenterlinePoint> = Vec::new();
    for l in lay(tree, legs) {
        let (of, leg) = (&tree.branches[l.leg.branch].points, l.leg);
        let run: Vec<CenterlinePoint> = if leg.from <= leg.to { of[leg.from..=leg.to].to_vec() } else { of[leg.to..=leg.from].iter().rev().copied().collect() };
        let again = points.last().is_some_and(|p| p.ras == run[0].ras) as usize;
        points.extend_from_slice(&run[again..]);
    }
    let length_mm = points.windows(2).map(|w| (DVec3::from(w[1].ras) - DVec3::from(w[0].ras)).length()).sum();
    // Only a path that starts where its first branch does leaves that branch's parent.
    let parent = legs.first().filter(|l| l.from == 0).and_then(|l| tree.branches.get(l.branch)).and_then(|b| b.parent);
    Branch { points, parent, length_mm }
}

/// The sections along the path of `legs`, out of those cut along each branch (`sections`, by
/// branch), with the branch and the index there that each comes from. Distances become the
/// path's, and the normals point along it. The planes stay those the sections were cut in:
/// near a junction they are not the path's ([`at_junctions`]).
pub fn joined_sections(tree: &Centerlines, sections: &[Vec<CrossSection>], legs: &[Leg]) -> Vec<(CrossSection, usize, usize)> {
    let mut out: Vec<(CrossSection, usize, usize)> = Vec::new();
    for l in lay(tree, legs) {
        let Some(all) = sections.get(l.leg.branch) else { continue };
        let back = l.leg.from > l.leg.to;
        let (lo, hi) = (l.from.min(l.to) - SAME, l.from.max(l.to) + SAME);
        let mut mine: Vec<usize> = (0..all.len()).filter(|&i| (lo..=hi).contains(&all[i].distance_mm)).collect();
        if back {
            mine.reverse();
        }
        for i in mine {
            let mut s = all[i];
            s.distance_mm = l.start + (s.distance_mm - l.from).abs();
            if back {
                s.normal = s.normal.map(|x| -x);
            }
            // Two branches cut at their junction: one place, one section.
            if out.last().is_none_or(|(p, ..)| s.distance_mm > p.distance_mm + SAME) {
                out.push((s, l.leg.branch, i));
            }
        }
    }
    out
}

/// For each of `sections` ([`joined_sections`] of `legs`), the branch met at a junction less
/// than a radius away (the wider of the two there, at least two `smallest` voxels), or farther
/// on while its middle still lies in the other branch: one that leaves at a sharp angle stays in
/// the vessel it leaves for longer. A side branch starts on its parent's axis, so this near it
/// the section is still the parent's; and the section was placed along its own branch, so it is
/// not the plane the path has there. Such a section is no reference for a narrowing.
pub fn at_junctions(tree: &Centerlines, legs: &[Leg], sections: &[(CrossSection, usize, usize)], smallest: f64) -> Vec<Option<usize>> {
    // Along the path, the branches that meet, and how far the junction reaches.
    let mut joins: Vec<(f64, [usize; 2], f64)> = Vec::new();
    let laid = lay(tree, legs);
    if let Some(l) = laid.first().filter(|l| l.leg.from == 0) {
        if let Some(parent) = tree.branches[l.leg.branch].parent {
            joins.push((0.0, [parent, l.leg.branch], l.radii[0]));
        }
    }
    for w in laid.windows(2) {
        joins.push((w[1].start, [w[0].leg.branch, w[1].leg.branch], w[0].radii[1].max(w[1].radii[0])));
    }
    sections
        .iter()
        .map(|&(s, branch, _)| {
            let off = |at: f64| (s.distance_mm - at).abs();
            let met_there = |met: [usize; 2]| if met[0] == branch { met[1] } else { met[0] };
            let inside = |other: usize| tree.branches[other].points.iter().any(|p| (DVec3::from(p.ras) - DVec3::from(s.ras)).length() < p.radius_mm);
            joins
                .iter()
                .filter(|(at, met, reach)| met.contains(&branch) && (off(*at) < reach.max(s.radius_mm).max(2.0 * smallest) || inside(met_there(*met))))
                .min_by(|a, b| off(a.0).total_cmp(&off(b.0)))
                .map(|&(_, met, _)| met_there(met))
        })
        .collect()
}

/// A place along a path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathFrame {
    /// Distance from the path's start, mm.
    pub s: f64,
    /// RAS, mm.
    pub centre: DVec3,
    /// Along the path (unit, RAS): the normal of the plane across the vessel, by the same rule
    /// as the sections' ([`crate::cross_sections`]).
    pub tangent: DVec3,
    /// Down in a picture that is not turned: at the path's start away from the head as far as
    /// the plane allows, or toward the back where the plane is nearly level. Further on,
    /// carried along without spinning about the vessel.
    pub u: DVec3,
    /// `tangent` × `u`.
    pub v: DVec3,
    /// Inscribed radius, mm.
    pub radius: f64,
}

impl PathFrame {
    /// `u` turned by `a` (radians) about the vessel, toward `v`.
    pub fn dir(&self, a: f64) -> DVec3 {
        self.u * a.cos() + self.v * a.sin()
    }
}

/// `r`, a direction across `t0` at `x0`, carried to `x1` with the tangent `t1` by two
/// reflections (Wang et al. 2008, "Computation of rotation minimizing frames").
fn carry(x0: DVec3, t0: DVec3, r: DVec3, x1: DVec3, t1: DVec3) -> DVec3 {
    let v1 = x1 - x0;
    // Where the two places are as good as one, the tangent stands in for the way between them:
    // one reflection alone would turn the picture over.
    let v1 = if v1.length_squared() < 1e-18 { t0 } else { v1 };
    let reflect = |x: DVec3, v: DVec3| {
        let c = v.length_squared();
        if c < 1e-18 { x } else { x - v * (2.0 / c * v.dot(x)) }
    };
    let v2 = t1 - reflect(t0, v1);
    let r = reflect(reflect(r, v1), v2);
    // Rounding must not add up over the samples.
    (r - t1 * t1.dot(r)).normalize_or(t1.any_orthonormal_vector())
}

/// A path's line with a frame at every place on it. What [`at`](Self::at) gives depends on the
/// distance alone, not on how one came there.
#[derive(Clone)]
pub struct VesselPath {
    line: Along,
    /// Every `step` mm from the start to the end, both included.
    frames: Vec<PathFrame>,
    step: f64,
    smallest: f64,
}

impl VesselPath {
    /// The path along `b` ([`joined`], or a branch of the tree) in an image whose smallest
    /// voxel size is `smallest` mm. `None` where there is no length to go along.
    pub fn new(b: &Branch, smallest: f64) -> Option<Self> {
        let line = Along::new(&b.points)?;
        let length = line.length();
        if !(length > 0.0 && length.is_finite() && smallest > 0.0 && smallest.is_finite()) {
            return None;
        }
        // About half a voxel, so that the last sample is the end.
        let n = (length / (0.5 * smallest)).ceil().max(1.0) as usize;
        let (centre, radius) = line.at(0.0);
        let tangent = line.tangent(0.0, smallest);
        let u = -plane_axes(tangent).0;
        let mut path = Self { line, frames: Vec::with_capacity(n + 1), step: length / n as f64, smallest };
        path.frames.push(PathFrame { s: 0.0, centre, tangent, u, v: tangent.cross(u), radius });
        for i in 1..=n {
            let next = path.onward(&path.frames[i - 1], if i == n { length } else { i as f64 * path.step });
            path.frames.push(next);
        }
        Some(path)
    }

    /// The frame at `s`, a step on from `f`.
    fn onward(&self, f: &PathFrame, s: f64) -> PathFrame {
        let (centre, radius) = self.line.at(s);
        let tangent = self.line.tangent(s, self.smallest);
        let u = carry(f.centre, f.tangent, f.u, centre, tangent);
        PathFrame { s, centre, tangent, u, v: tangent.cross(u), radius }
    }

    pub fn length(&self) -> f64 {
        self.line.length()
    }

    /// The frame `s` mm from the start (at the nearer end beyond either).
    pub fn at(&self, s: f64) -> PathFrame {
        let s = if s.is_nan() { 0.0 } else { s.clamp(0.0, self.length()) };
        let mut i = ((s / self.step) as usize).min(self.frames.len() - 1);
        // The division may round up to the sample after.
        if self.frames[i].s > s {
            i -= 1;
        }
        let f = &self.frames[i];
        if f.s == s { *f } else { self.onward(f, s) }
    }

    /// The place on the path nearest to `p` (RAS): its distance from the start, and how far
    /// off the path `p` is, mm.
    pub fn nearest(&self, p: DVec3) -> (f64, f64) {
        let (pts, arc) = (&self.line.pts, &self.line.arc);
        let mut best = (0.0, f64::INFINITY);
        for i in 1..pts.len() {
            let (a, d) = (pts[i - 1], pts[i] - pts[i - 1]);
            let t = if d.length_squared() > 0.0 { ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
            let off = (p - a - d * t).length();
            if off < best.1 {
                best = (arc[i - 1] + (arc[i] - arc[i - 1]) * t, off);
            }
        }
        best
    }

    /// The frames every [`step`](Self::step) mm, from the start to the end.
    pub fn frames(&self) -> &[PathFrame] {
        &self.frames
    }

    /// Distance between [`frames`](Self::frames), mm: at most half the smallest voxel size.
    pub fn step(&self) -> f64 {
        self.step
    }
}

/// How two references make one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReferenceRule {
    /// Their mean.
    #[default]
    Mean,
    /// On the line between them at the narrow place's distance along the path, for a vessel
    /// that tapers (the nearer one's where the narrow place is not between them).
    InLine,
}

/// Which of a section's diameters counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiameterOf {
    /// That of a circle of the same area.
    #[default]
    Equivalent,
    /// The smallest caliper width, nearer to what an angiogram shows.
    Smallest,
}

impl DiameterOf {
    fn of(self, s: &CrossSection) -> f64 {
        match self {
            DiameterOf::Equivalent => s.equivalent_diameter_mm,
            DiameterOf::Smallest => s.min_diameter_mm,
        }
    }
}

/// A narrow place measured against one or two normal ones.
#[derive(Clone, Debug, PartialEq)]
pub struct Narrowing {
    /// The section at the narrow place, and those at the references (indices).
    pub at: usize,
    pub refs: Vec<usize>,
    pub diameter_mm: f64,
    pub reference_diameter_mm: f64,
    pub area_mm2: f64,
    pub reference_area_mm2: f64,
    /// `100 · (1 − x / reference)`: negative where the place is wider than its reference.
    pub diameter_percent: f64,
    pub area_percent: f64,
}

/// The section nearest to `mm`, if that has a lumen and is no farther off than sections lie
/// apart (a place beyond the last one has none). Half-way between two, one with a lumen.
fn section_at(sections: &[CrossSection], mm: f64) -> Option<usize> {
    let apart = sections.windows(2).map(|w| w[1].distance_mm - w[0].distance_mm).fold(0.0, f64::max);
    // (One alone, of a branch shorter than they lie apart, stands for a radius around it.)
    let apart = if let [s] = sections { s.radius_mm } else { apart };
    let off = |i: usize| (sections[i].distance_mm - mm).abs();
    let empty = |i: usize| sections[i].area_mm2 <= 0.0;
    let i = (0..sections.len()).min_by(|&a, &b| off(a).total_cmp(&off(b)).then(empty(a).cmp(&empty(b))))?;
    (!empty(i) && off(i) <= apart + SAME).then_some(i)
}

/// The narrowing at `at_mm` along the path against one or two references at `refs_mm`
/// (`sections` in order along the path). Each place takes the section nearest to it, as it was
/// measured; a reference is the mean over the sections within `average_mm` of that one (0:
/// that one alone), its diameters and its areas each on their own. `rule` matters with two
/// references. `met` marks the sections that are another branch's ([`at_junctions`]; empty: none
/// are): no reference, nor part of one. `None` where a place has no lumen, for a reference at a
/// marked section, or with another number of references.
pub fn narrowing(sections: &[CrossSection], at_mm: f64, refs_mm: &[f64], rule: ReferenceRule, of: DiameterOf, average_mm: f64, met: &[Option<usize>]) -> Option<Narrowing> {
    if !(1..=2).contains(&refs_mm.len()) {
        return None;
    }
    let own = |i: usize| met.get(i).is_none_or(|m| m.is_none());
    let at = section_at(sections, at_mm)?;
    let refs: Vec<usize> = refs_mm.iter().map(|&mm| section_at(sections, mm).filter(|&i| own(i))).collect::<Option<_>>()?;
    let reach = average_mm.max(0.0) + SAME;
    // Diameter and area of the reference at section `r`.
    let normal = |r: usize| {
        let near = |(i, s): &(usize, &CrossSection)| own(*i) && s.area_mm2 > 0.0 && (s.distance_mm - sections[r].distance_mm).abs() <= reach;
        let (n, d, a) = sections.iter().enumerate().filter(near).fold((0.0, 0.0, 0.0), |(n, d, a), (_, s)| (n + 1.0, d + of.of(s), a + s.area_mm2));
        (d / n, a / n)
    };
    let (d1, a1) = normal(refs[0]);
    let (reference_diameter_mm, reference_area_mm2) = match refs.get(1) {
        None => (d1, a1),
        Some(&second) => {
            let (d2, a2) = normal(second);
            let (s1, s2) = (sections[refs[0]].distance_mm, sections[second].distance_mm);
            let t = match rule {
                ReferenceRule::InLine if s1 != s2 => ((sections[at].distance_mm - s1) / (s2 - s1)).clamp(0.0, 1.0),
                _ => 0.5,
            };
            (d1 + (d2 - d1) * t, a1 + (a2 - a1) * t)
        }
    };
    if !(reference_diameter_mm > 0.0 && reference_area_mm2 > 0.0) {
        return None;
    }
    let (diameter_mm, area_mm2) = (of.of(&sections[at]), sections[at].area_mm2);
    Some(Narrowing {
        at,
        refs,
        diameter_mm,
        reference_diameter_mm,
        area_mm2,
        reference_area_mm2,
        diameter_percent: 100.0 * (1.0 - diameter_mm / reference_diameter_mm),
        area_percent: 100.0 * (1.0 - area_mm2 / reference_area_mm2),
    })
}

/// The sections with a lumen from `a_mm` to `b_mm` along the path, either way round.
fn between(sections: &[CrossSection], a_mm: f64, b_mm: f64) -> impl Iterator<Item = (usize, &CrossSection)> {
    let (lo, hi) = (a_mm.min(b_mm) - SAME, a_mm.max(b_mm) + SAME);
    sections.iter().enumerate().filter(move |(_, s)| s.area_mm2 > 0.0 && s.distance_mm >= lo && s.distance_mm <= hi)
}

/// The section with the smallest diameter from `from_mm` to `to_mm` along the path (either way
/// round; the first of equals), those without a lumen passed over.
pub fn smallest_between(sections: &[CrossSection], from_mm: f64, to_mm: f64, of: DiameterOf) -> Option<usize> {
    between(sections, from_mm, to_mm).min_by(|a, b| of.of(a.1).total_cmp(&of.of(b.1))).map(|x| x.0)
}

/// The vessel between two places.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    /// Along the path, and straight from one place to the other, mm.
    pub length_mm: f64,
    pub straight_mm: f64,
    /// Equivalent diameters of the sections between, mm: NaN where none has a lumen.
    pub min: f64,
    pub max: f64,
    pub mean: f64,
}

/// The length between `a_mm` and `b_mm` along `path`, to the places themselves and not to the
/// nearest sections, with the diameters of the `sections` between them (those without a lumen
/// left out). Places closer together than the sections lie take the section nearest to their
/// middle.
pub fn stretch(path: &VesselPath, sections: &[CrossSection], a_mm: f64, b_mm: f64) -> Stretch {
    let (a, b) = (path.at(a_mm), path.at(b_mm));
    let (mut n, mut min, mut max, mut sum) = (0, f64::NAN, f64::NAN, 0.0);
    let mut add = |s: &CrossSection| {
        let d = s.equivalent_diameter_mm;
        (n, min, max, sum) = (n + 1, d.min(min), d.max(max), sum + d);
    };
    let inside = |s: &CrossSection| s.distance_mm >= a.s.min(b.s) - SAME && s.distance_mm <= a.s.max(b.s) + SAME;
    if sections.iter().any(inside) {
        between(sections, a.s, b.s).for_each(|(_, s)| add(s));
    } else if let Some(i) = section_at(sections, 0.5 * (a.s + b.s)) {
        add(&sections[i]);
    }
    Stretch { length_mm: (b.s - a.s).abs(), straight_mm: (b.centre - a.centre).length(), min, max, mean: sum / n as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::centerline::tests::{grid, run, shape, y_shape};
    use crate::centerline::{cross_sections, CenterlineParams};
    use crate::compare::direction;
    use std::f64::consts::PI;

    fn branch(points: impl IntoIterator<Item = DVec3>, r: f64) -> Branch {
        let points: Vec<CenterlinePoint> = points.into_iter().map(|p| CenterlinePoint { voxel: p.to_array(), ras: p.to_array(), radius_mm: r }).collect();
        let length_mm = points.windows(2).map(|w| (DVec3::from(w[1].ras) - DVec3::from(w[0].ras)).length()).sum();
        Branch { points, parent: None, length_mm }
    }

    /// From `a` to `b` in millimetre steps.
    fn straight(a: DVec3, b: DVec3, r: f64) -> Branch {
        let n = (b - a).length().round() as usize;
        branch((0..=n).map(|k| a.lerp(b, k as f64 / n as f64)), r)
    }

    /// `turn` radians of a circle of radius `r` in the plane of the unit vectors `x` and `y`.
    fn arc(x: DVec3, y: DVec3, r: f64, turn: f64) -> Branch {
        branch((0..=2000).map(|k| turn * k as f64 / 2000.0).map(|a| (x * a.cos() + y * a.sin()) * r), 2.0)
    }

    const HELIX: (f64, f64) = (12.0, 30.0 / (2.0 * PI));

    /// Two turns of radius 12 and pitch 30 up the z axis, the vessel's radius 3.5.
    fn helix(n: usize) -> Branch {
        branch((0..=n).map(|k| 4.0 * PI * k as f64 / n as f64).map(|a| DVec3::new(HELIX.0 * a.cos(), HELIX.0 * a.sin(), HELIX.1 * a)), 3.5)
    }

    /// A trunk along x (branch 0) that two branches leave along y at 10 and 30 (1 and 3), one
    /// that leaves branch 1 along z (2), and a separate piece (4).
    fn tree() -> Centerlines {
        let v = |x: i32, y: i32, z: i32| DVec3::new(x as f64, y as f64, z as f64);
        let mut branches = vec![straight(v(0, 0, 0), v(40, 0, 0), 3.0), straight(v(10, 0, 0), v(10, 20, 0), 2.0), straight(v(10, 8, 0), v(10, 8, 15), 1.0), straight(v(30, 0, 0), v(30, 12, 0), 2.0), straight(v(0, 50, 0), v(9, 50, 0), 1.0)];
        // Each starts with its parent's own point, as extracted ones do.
        for (k, parent, at) in [(1, 0, 10), (2, 1, 8), (3, 0, 30)] {
            branches[k].parent = Some(parent);
            branches[k].points[0] = branches[parent].points[at];
        }
        Centerlines { branches, left_out: 0.0 }
    }

    fn leg(branch: usize, from: usize, to: usize) -> Leg {
        Leg { branch, from, to }
    }

    /// Sections every `step` mm along each branch, their diameter the branch's number + 1.
    fn sections_of(tree: &Centerlines, step: f64) -> Vec<Vec<CrossSection>> {
        tree.branches
            .iter()
            .enumerate()
            .map(|(k, b)| {
                crate::centerline::places(b, step, 0.5).into_iter().map(|p| CrossSection { ras: p.centre.to_array(), normal: p.normal.to_array(), radius_mm: p.radius, ..section(p.s, k as f64 + 1.0) }).collect()
            })
            .collect()
    }

    /// A round section of diameter `d` (none for 0).
    fn section(mm: f64, d: f64) -> CrossSection {
        CrossSection { distance_mm: mm, ras: [mm, 0.0, 0.0], normal: [1.0, 0.0, 0.0], area_mm2: PI * d * d / 4.0, equivalent_diameter_mm: d, min_diameter_mm: d, max_diameter_mm: d, radius_mm: d / 2.0 }
    }

    /// Angle from `a.u` to `b`'s about the vessel, degrees.
    fn spin(a: &PathFrame, b: &PathFrame) -> f64 {
        b.u.dot(a.v).atan2(b.u.dot(a.u)).to_degrees()
    }

    #[test]
    fn routes_through_a_tree() {
        let t = tree();
        let way = |start, to| route(&t, start, to).unwrap();
        for (start, to, legs, mm) in [
            (PathStart::Junction, 0, vec![leg(0, 0, 40)], 40.0),
            (PathStart::Junction, 2, vec![leg(2, 0, 15)], 15.0),
            (PathStart::Root, 0, vec![leg(0, 0, 40)], 40.0),
            (PathStart::Root, 2, vec![leg(0, 0, 10), leg(1, 0, 8), leg(2, 0, 15)], 33.0),
            // Two branches of the trunk, along it either way.
            (PathStart::Tip(2), 3, vec![leg(2, 15, 0), leg(1, 8, 0), leg(0, 10, 30), leg(3, 0, 12)], 55.0),
            (PathStart::Tip(3), 2, vec![leg(3, 12, 0), leg(0, 30, 10), leg(1, 0, 8), leg(2, 0, 15)], 55.0),
            // From a branch to one that leaves it, and back.
            (PathStart::Tip(0), 2, vec![leg(0, 40, 10), leg(1, 0, 8), leg(2, 0, 15)], 53.0),
            (PathStart::Tip(2), 0, vec![leg(2, 15, 0), leg(1, 8, 0), leg(0, 10, 40)], 53.0),
        ] {
            assert_eq!(way(start, to), legs, "{start:?} to {to}");
            let b = joined(&t, &legs);
            assert!((b.length_mm - mm).abs() < 1e-9, "{start:?} to {to}: {}", b.length_mm);
            // Millimetre steps all the way: no junction twice, none left out.
            assert_eq!(b.points.len(), mm as usize + 1);
            assert!(b.points.windows(2).all(|w| ((DVec3::from(w[1].ras) - DVec3::from(w[0].ras)).length() - 1.0).abs() < 1e-9));
            assert_eq!(b.points.last(), t.branches[to].points.last());
        }
        // A branch by itself is that branch.
        assert_eq!(joined(&t, &way(PathStart::Junction, 1)), t.branches[1]);
        // The other way round is the mirror.
        let mut back = joined(&t, &way(PathStart::Tip(3), 2)).points;
        back.reverse();
        assert_eq!(back, joined(&t, &way(PathStart::Tip(2), 3)).points);
        let error = |start, to| route(&t, start, to).unwrap_err().to_string();
        assert_eq!(error(PathStart::Tip(1), 4), "branches 2 and 5 are in separate pieces");
        assert!(error(PathStart::Tip(2), 2).contains("branch 3"));
        assert_eq!(error(PathStart::Junction, 5), "there is no branch 6");
        assert_eq!(error(PathStart::Tip(7), 0), "there is no branch 8");
        // Legs of another tree do no harm.
        assert!(joined(&t, &[leg(9, 0, 3), leg(4, 0, 99)]).points.is_empty());
        // Two branches leaving at one point: the trunk is only passed through.
        let mut t = tree();
        t.branches[3] = Branch { parent: Some(0), ..straight(DVec3::new(10.0, 0.0, 0.0), DVec3::new(10.0, -12.0, 0.0), 2.0) };
        let legs = route(&t, PathStart::Tip(1), 3).unwrap();
        assert_eq!(legs, [leg(1, 20, 0), leg(0, 10, 10), leg(3, 0, 12)]);
        assert_eq!(joined(&t, &legs).points.len(), 33);
        let s = joined_sections(&t, &sections_of(&t, 1.0), &legs);
        assert_eq!(s.len(), 33);
        let met = at_junctions(&t, &legs, &s, 0.5);
        assert_eq!((met[19], met[21], met[10]), (Some(0), Some(0), None));
    }

    #[test]
    fn routes_through_an_extracted_tree() {
        let (m, g, [base, _, left, right]) = y_shape();
        let c = run(&m, &g, &CenterlineParams { ends: vec![base.to_array(), left.to_array(), right.to_array()], ..Default::default() });
        assert_eq!(c.branches.len(), 2);
        let long = |start, to| joined(&c, &route(&c, start, to).unwrap()).length_mm;
        let k = c.branches[0].points.iter().position(|p| p.ras == c.branches[1].points[0].ras).unwrap();
        let below = joined(&c, &[leg(0, 0, k)]).length_mm;
        let (trunk, side) = (c.branches[0].length_mm, c.branches[1].length_mm);
        assert_eq!((long(PathStart::Junction, 1), long(PathStart::Root, 0)), (side, trunk));
        assert!((long(PathStart::Root, 1) - below - side).abs() < 1e-9);
        assert!((long(PathStart::Tip(0), 1) - (trunk - below) - side).abs() < 1e-9);
        let b = joined(&c, &route(&c, PathStart::Tip(0), 1).unwrap());
        let ends = [b.points[0].voxel, b.points.last().unwrap().voxel];
        assert!(ends.contains(&left.to_array()) && ends.contains(&right.to_array()));
        assert_eq!(b.points.iter().filter(|p| p.ras == c.branches[1].points[0].ras).count(), 1);
    }

    #[test]
    fn sections_take_the_paths_distances() {
        let t = tree();
        let s = sections_of(&t, 0.3);
        // One branch by itself: its sections as they are.
        let own = joined_sections(&t, &s, &route(&t, PathStart::Junction, 1).unwrap());
        assert_eq!(own, s[1].iter().enumerate().map(|(i, &x)| (x, 1, i)).collect::<Vec<_>>());
        let legs = route(&t, PathStart::Tip(2), 3).unwrap();
        let path = VesselPath::new(&joined(&t, &legs), 0.5).unwrap();
        let all = joined_sections(&t, &s, &legs);
        assert!(all.windows(2).all(|w| (1e-9..=0.3 + 1e-9).contains(&(w[1].0.distance_mm - w[0].0.distance_mm))), "in order, without gaps");
        let met = at_junctions(&t, &legs, &all, 0.5);
        for (&(x, b, i), met) in all.iter().zip(&met) {
            let f = path.at(x.distance_mm);
            assert!((f.centre - DVec3::from(x.ras)).length() < 1e-9, "{} mm: {} and {:?}", x.distance_mm, f.centre, x.ras);
            assert_eq!((x.ras, x.equivalent_diameter_mm), (s[b][i].ras, b as f64 + 1.0));
            // Along the path everywhere, and the very plane of the path but near a junction.
            assert!(f.tangent.dot(DVec3::from(x.normal)) > if met.is_some() { 0.0 } else { 1.0 - 1e-12 }, "{} mm", x.distance_mm);
        }
        // The junctions lie at 15, 23 and 43 mm, where the wider of the two is 2, 3 and 3 thick.
        for (mm, want) in [(12.8, None), (13.3, Some(1)), (16.7, Some(2)), (17.2, None), (19.8, None), (20.3, Some(0)), (25.7, Some(1)), (26.2, None), (39.8, None), (40.3, Some(3)), (45.7, Some(0)), (46.2, None)] {
            let i = (0..all.len()).min_by(|&a, &b| (all[a].0.distance_mm - mm).abs().total_cmp(&(all[b].0.distance_mm - mm).abs())).unwrap();
            assert_eq!(met[i], want, "at {mm} mm");
        }
        // A branch from where it leaves its parent starts inside it; a root does not.
        let start = |b| { let legs = route(&t, PathStart::Junction, b).unwrap(); at_junctions(&t, &legs, &joined_sections(&t, &s, &legs), 0.5) };
        assert_eq!((start(1)[0], start(1)[20], start(0)[0]), (Some(0), None, None));
    }

    #[test]
    fn planes_shown_are_the_planes_measured() {
        let (m, g, _) = y_shape();
        let c = run(&m, &g, &CenterlineParams::default());
        // Along each branch, and along a path through a junction cut anew.
        let through = joined(&c, &route(&c, PathStart::Tip(0), 1).unwrap());
        for b in c.branches.iter().chain([&through]) {
            let path = VesselPath::new(b, 1.0).unwrap();
            for s in cross_sections(&m, &g, b, 0.7) {
                let f = path.at(s.distance_mm);
                assert_eq!((f.centre.to_array(), f.tangent.to_array(), f.radius), (s.ras, s.normal, s.radius_mm));
            }
        }
    }

    #[test]
    fn a_straight_path_does_not_turn() {
        let (a, b) = (DVec3::new(5.0, -3.0, 2.0), DVec3::new(35.0, 17.0, -10.0));
        let path = VesselPath::new(&straight(a, b, 2.0), 0.7).unwrap();
        assert!((path.length() - (b - a).length()).abs() < 1e-9);
        assert_eq!(path.frames().last().unwrap().s, path.length());
        assert!(path.step() <= 0.35 && path.step() > 0.3);
        for f in path.frames() {
            assert!((f.centre - a.lerp(b, f.s / path.length())).length() < 1e-9);
            assert!((f.u - path.frames()[0].u).length() < 1e-9 && (f.tangent - (b - a).normalize()).length() < 1e-9);
            assert_eq!(f.radius, 2.0);
        }
    }

    #[test]
    fn up_is_the_head_or_the_front_at_the_start() {
        // Where the path goes (the right of its picture), what is at the top, and which way one
        // looks: with the patient's left on the right and the head up, from the front to the back.
        for (to, top, v) in [(-DVec3::X, 'S', 'P'), (DVec3::X, 'S', 'A'), (DVec3::Y, 'S', 'L'), (-DVec3::Y, 'S', 'R'), (DVec3::Z, 'A', 'R'), (-DVec3::Z, 'A', 'L')] {
            let f = VesselPath::new(&straight(DVec3::ZERO, to * 20.0, 2.0), 0.5).unwrap().at(7.3);
            assert_eq!((direction(-f.dir(0.0)), direction(f.v)), (top, v), "along {to}");
            assert!((f.dir(0.5 * PI) - f.v).length() < 1e-12 && (f.dir(PI) + f.u).length() < 1e-12);
        }
    }

    #[test]
    fn frames_stay_square_and_forget_the_way() {
        let corner = [DVec3::ZERO, DVec3::new(20.0, 0.0, 0.0), DVec3::new(20.0, 10.0, 10.0), DVec3::new(0.0, 10.0, 25.0)];
        let corner = branch(corner.windows(2).flat_map(|w| (0..40).map(|k| w[0].lerp(w[1], k as f64 / 40.0)).collect::<Vec<_>>()), 3.0);
        for b in [helix(4000), helix(90), arc(DVec3::X, DVec3::Z, 15.0, 1.5 * PI), corner] {
            let path = VesselPath::new(&b, 0.5).unwrap();
            let l = path.length();
            let mut s = 0.0;
            while s < l {
                let f = path.at(s);
                let (t, u, v) = (f.tangent, f.u, f.v);
                assert!([t.length() - 1.0, u.length() - 1.0, v.length() - 1.0, t.dot(u), t.dot(v), u.dot(v)].iter().all(|x| x.abs() < 1e-9), "at {s}");
                assert!((u.cross(v) - t).length() < 1e-9);
                // There by way of another place is the same place.
                path.at(s + 10.0);
                assert_eq!(path.at(s), f);
                s += 0.173;
            }
            // Nothing jumps at a sample, nor a hair away from it.
            for f in path.frames() {
                assert_eq!(path.at(f.s), *f);
                for ds in [1e-12, 1e-10, 1e-8, 1e-5] {
                    for s in [f.s - ds, f.s + ds] {
                        let g = path.at(s);
                        assert!((g.u - f.u).length() < 1e-6 + 2.0 * ds && (g.centre - f.centre).length() < 2.0 * ds + 1e-12, "{} from {}: {} and {}", ds, f.s, g.u, f.u);
                    }
                }
            }
            assert_eq!((path.at(-5.0), path.at(l + 5.0), path.at(f64::NAN)), (path.frames()[0], *path.frames().last().unwrap(), path.frames()[0]));
        }
    }

    #[test]
    fn a_plane_arc_turns_nothing_about_the_vessel() {
        let slanted = [DVec3::new(1.0, 2.0, 0.5).normalize(), DVec3::new(-2.0, 1.0, 0.0).normalize()];
        for [x, y] in [[DVec3::X, DVec3::Y], [DVec3::Y, DVec3::Z], [DVec3::Z, DVec3::X], slanted] {
            let path = VesselPath::new(&arc(x, y, 20.0, PI), 0.5).unwrap();
            assert!((path.length() - 20.0 * PI).abs() < 1e-3);
            let n = x.cross(y);
            // What lies along the arc's own normal stays there: both directions keep their angle to it.
            let (u, v) = (path.frames()[0].u.dot(n), path.frames()[0].v.dot(n));
            for f in path.frames() {
                assert!((f.u.dot(n) - u).abs() < 1e-6 && (f.v.dot(n) - v).abs() < 1e-6, "{} mm: {} was {u}", f.s, f.u.dot(n));
                // The place and the direction are the circle's (a chord cut off at the ends is not).
                let a = f.s / 20.0;
                assert!((f.centre - (x * a.cos() + y * a.sin()) * 20.0).length() < 1e-3);
                if f.s > 2.0 && f.s < path.length() - 2.0 {
                    assert!((f.tangent - (y * a.cos() - x * a.sin())).length() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn a_helix_turns_by_its_torsion() {
        let path = VesselPath::new(&helix(4000), 0.5).unwrap();
        let (r, c) = HELIX;
        let bend = (r * r + c * c).sqrt();
        assert!((path.length() - 4.0 * PI * bend).abs() < 0.01);
        // The angle of `u` from the helix's own normal (toward its axis), followed from place to
        // place, away from the ends, where the chord is cut off.
        let angle = |s: f64| {
            let f = path.at(s);
            let axis = DVec3::new(-f.centre.x, -f.centre.y, 0.0).normalize();
            f.u.dot(f.tangent.cross(axis)).atan2(f.u.dot(axis))
        };
        let (from, to, n) = (4.0, path.length() - 4.0, 1000);
        let (mut turned, mut last) = (0.0, angle(from));
        for i in 1..=n {
            let next = angle(from + (to - from) * i as f64 / n as f64);
            turned += (next - last + PI).rem_euclid(2.0 * PI) - PI;
            last = next;
        }
        // A frame that does not spin lags behind the curve's own by the torsion's integral.
        let torsion = c / (r * r + c * c) * (to - from);
        assert!((turned + torsion).to_degrees().abs() < 0.1, "{} and {}", turned.to_degrees(), torsion.to_degrees());
        // Twice as many samples, the same picture at the end (the chords are the radius long).
        let end = |smallest: f64| *VesselPath::new(&helix(4000), smallest).unwrap().frames().last().unwrap();
        assert!(spin(&end(0.5), &end(0.25)).abs() < 0.1);
    }

    #[test]
    fn the_nearest_place() {
        let path = VesselPath::new(&helix(4000), 0.5).unwrap();
        for s in [0.0, 7.31, 60.0, 123.4, path.length()] {
            let f = path.at(s);
            for a in [0.0, 1.0, 2.5, 4.0] {
                let (at, off) = path.nearest(f.centre + f.dir(a) * 3.0);
                // Near an end the chord is one-sided, so its plane leans a little.
                assert!((at - s).abs() <= if s > 4.0 && s < path.length() - 4.0 { path.step() } else { 1.0 }, "{at} for {s}");
                assert!(off <= 3.0 + 1e-9 && off > 2.8, "{off}");
            }
        }
        let path = VesselPath::new(&straight(DVec3::ZERO, DVec3::X * 20.0, 1.0), 0.5).unwrap();
        for (p, want) in [(DVec3::new(7.25, 3.0, 4.0), (7.25, 5.0)), (DVec3::new(-3.0, 4.0, 0.0), (0.0, 5.0)), (DVec3::new(24.0, 0.0, 3.0), (20.0, 5.0))] {
            let (s, off) = path.nearest(p);
            assert!((s - want.0).abs() < 1e-9 && (off - want.1).abs() < 1e-9);
        }
    }

    #[test]
    fn no_path_without_a_length() {
        let p = DVec3::ONE;
        assert!(VesselPath::new(&branch([], 1.0), 0.5).is_none());
        assert!(VesselPath::new(&branch([p], 1.0), 0.5).is_none());
        assert!(VesselPath::new(&branch([p, p, p], 1.0), 0.5).is_none());
        let b = straight(p, p * 5.0, 1.0);
        for smallest in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(VesselPath::new(&b, smallest).is_none());
        }
        // Shorter than a voxel is still a path; a point given twice does not stop it.
        let short = VesselPath::new(&branch([p, p, p + DVec3::X * 0.1], 1.0), 0.5).unwrap();
        assert_eq!(short.frames().len(), 2);
        assert!((short.at(0.05).centre - p - DVec3::X * 0.05).length() < 1e-12 && short.at(0.05).tangent == DVec3::X);
    }

    #[test]
    fn a_narrowing_of_known_size() {
        // Radius 4 mm, 2 mm from 28 to 36 mm along x, on half-millimetre voxels.
        let (dims, v) = ([132, 25, 25], 0.5);
        let m = shape(dims, [v; 3], |p| p.x >= 3.0 && p.x <= 62.0 && (p.y - 6.0).hypot(p.z - 6.0) <= if (p.x - 32.0).abs() <= 4.0 { 2.0 } else { 4.0 });
        let g = grid(dims, [v; 3]);
        let c = run(&m, &g, &CenterlineParams::default());
        let s = cross_sections(&m, &g, &c.branches[0], 0.5);
        let path = VesselPath::new(&c.branches[0], v).unwrap();
        let at = |x: f64| path.nearest(DVec3::new(x, 6.0, 6.0)).0;
        for (refs, average) in [(vec![at(15.0)], 0.0), (vec![at(50.0)], 2.0), (vec![at(15.0), at(50.0)], 0.0)] {
            for rule in [ReferenceRule::Mean, ReferenceRule::InLine] {
                for of in [DiameterOf::Equivalent, DiameterOf::Smallest] {
                    let n = narrowing(&s, at(32.0), &refs, rule, of, average, &[]).unwrap();
                    assert!((n.diameter_percent - 50.0).abs() < 3.0 && (n.area_percent - 75.0).abs() < 3.0, "{of:?}: {n:?}");
                    assert!((n.diameter_mm - 4.0).abs() < 0.4 && (n.reference_diameter_mm - 8.0).abs() < 0.4, "{of:?}: {n:?}");
                }
            }
        }
        // Found between the references, and measured the other way round: how much wider.
        let i = smallest_between(&s, at(50.0), at(15.0), DiameterOf::Equivalent).unwrap();
        assert!((s[i].ras[0] - 32.0).abs() <= 4.5, "{:?}", s[i].ras);
        let wider = narrowing(&s, at(15.0), &[at(32.0)], ReferenceRule::Mean, DiameterOf::Equivalent, 0.0, &[]).unwrap();
        assert!((wider.diameter_percent + 100.0).abs() < 10.0, "{wider:?}");
        let x = stretch(&path, &s, at(15.0), at(50.0));
        assert!((x.length_mm - 35.0).abs() < 0.2 && (x.straight_mm - 35.0).abs() < 0.2, "{x:?}");
        assert!((x.min - 4.0).abs() < 0.4 && (x.max - 8.0).abs() < 0.4 && x.mean > x.min && x.mean < x.max, "{x:?}");
    }

    #[test]
    fn references_by_hand() {
        let s = [section(0.0, 4.0), section(10.0, 1.5), section(40.0, 6.0)];
        let of = |at, refs: &[f64], rule| narrowing(&s, at, refs, rule, DiameterOf::Equivalent, 0.0, &[]).unwrap();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let n = of(10.0, &[0.0, 40.0], ReferenceRule::Mean);
        assert_eq!((n.at, &n.refs[..]), (1, &[0, 2][..]));
        assert!(near(n.reference_diameter_mm, 5.0) && near(n.diameter_percent, 70.0));
        // Areas on their own: the mean of the areas, not the area of the mean.
        assert!(near(n.reference_area_mm2, PI * (16.0 + 36.0) / 8.0) && near(n.area_percent, 100.0 * (1.0 - 2.25 / 26.0)));
        for refs in [[0.0, 40.0], [40.0, 0.0]] {
            let n = of(10.0, &refs, ReferenceRule::InLine);
            assert!(near(n.reference_diameter_mm, 4.5) && near(n.diameter_percent, 100.0 * (1.0 - 1.5 / 4.5)));
        }
        // Outside the two, the nearer one's.
        assert!(near(of(0.0, &[10.0, 40.0], ReferenceRule::InLine).reference_diameter_mm, 1.5));
        assert!(near(of(40.0, &[0.0, 10.0], ReferenceRule::InLine).reference_diameter_mm, 1.5));
        // The same place twice is that place.
        assert!(near(of(10.0, &[40.0, 40.0], ReferenceRule::InLine).reference_diameter_mm, 6.0));
        // One reference, and one that is narrower than the place: wider, not 0.
        assert!(near(of(10.0, &[40.0], ReferenceRule::InLine).diameter_percent, 75.0));
        assert!(near(of(40.0, &[0.0], ReferenceRule::Mean).diameter_percent, -50.0));
        for refs in [&[][..], &[0.0, 10.0, 40.0]] {
            assert_eq!(narrowing(&s, 10.0, refs, ReferenceRule::Mean, DiameterOf::Equivalent, 0.0, &[]), None);
        }
    }

    #[test]
    fn sections_at_a_place() {
        // Millimetre sections, 3 to 8 mm across, one in the middle without a lumen.
        let mut s: Vec<CrossSection> = [3.0, 5.0, 4.0, 8.0, 0.0, 6.0, 7.0].iter().enumerate().map(|(i, &d)| section(i as f64, d)).collect();
        s[5].min_diameter_mm = 2.0;
        let of = |at, r, average| narrowing(&s, at, &[r], ReferenceRule::Mean, DiameterOf::Equivalent, average, &[]);
        assert_eq!((of(4.0, 1.0, 0.0), of(1.0, 4.0, 0.0), of(1.0, 4.3, 5.0)), (None, None, None));
        // The nearest one, as measured; half-way to one without a lumen, the one that has it.
        assert_eq!((of(1.4, 3.0, 0.0).unwrap().at, of(4.5, 3.5, 0.0).unwrap()), (1, of(5.0, 3.0, 0.0).unwrap()));
        // Past the end by less than a step, and by more.
        assert_eq!(of(6.9, 0.0, 0.0).unwrap().at, 6);
        assert_eq!((of(7.1, 0.0, 0.0), of(-1.1, 0.0, 0.0), of(f64::NAN, 0.0, 0.0), narrowing(&[], 0.0, &[0.0], ReferenceRule::Mean, DiameterOf::Equivalent, 0.0, &[])), (None, None, None, None));
        // The mean over 1 mm either side, those without a lumen left out.
        let n = of(0.0, 2.0, 1.0).unwrap();
        assert!((n.reference_diameter_mm - 17.0 / 3.0).abs() < 1e-9 && (n.reference_area_mm2 - PI / 4.0 * (25.0 + 16.0 + 64.0) / 3.0).abs() < 1e-9);
        assert!((of(0.0, 3.0, 1.0).unwrap().reference_diameter_mm - 6.0).abs() < 1e-9);
        // An ellipse by its short axis.
        let n = narrowing(&s, 5.0, &[3.0], ReferenceRule::Mean, DiameterOf::Smallest, 0.0, &[]).unwrap();
        assert!((n.diameter_mm - 2.0).abs() < 1e-9 && (n.diameter_percent - 75.0).abs() < 1e-9 && (n.area_percent - 100.0 * (1.0 - 36.0 / 64.0)).abs() < 1e-9);
        let smallest = |a, b, of| smallest_between(&s, a, b, of);
        assert_eq!((smallest(0.0, 6.0, DiameterOf::Equivalent), smallest(6.0, 0.0, DiameterOf::Smallest)), (Some(0), Some(5)));
        assert_eq!((smallest(1.0, 3.0, DiameterOf::Equivalent), smallest(3.5, 4.5, DiameterOf::Equivalent)), (Some(2), None));
    }

    #[test]
    fn lengths_along_a_half_circle() {
        let b = arc(DVec3::X, DVec3::Y, 20.0, PI);
        let path = VesselPath::new(&b, 0.5).unwrap();
        // From 3 to 4 mm across, evenly.
        let l = path.length();
        let s: Vec<CrossSection> = (0..=125).map(|k| k as f64 * 0.5).map(|mm| section(mm, 3.0 + mm / l)).collect();
        for (from, to) in [(0.0, l), (l, 0.0), (-3.0, l + 3.0)] {
            let x = stretch(&path, &s, from, to);
            assert!((x.length_mm - 20.0 * PI).abs() < 0.01 && (x.straight_mm - 40.0).abs() < 0.01, "{x:?}");
            assert!(x.min == 3.0 && (x.max - 4.0).abs() < 0.01 && (x.mean - 3.5).abs() < 0.01, "{x:?}");
        }
        // To the places themselves, not to the sections.
        assert!((stretch(&path, &s, 10.13, 20.38).length_mm - 10.25).abs() < 1e-9);
        // Between two sections: the nearest. Where there is no lumen: no diameter.
        let x = stretch(&path, &s, 10.1, 10.2);
        assert!((x.length_mm - 0.1).abs() < 1e-9 && x.min == s[20].equivalent_diameter_mm && x.min == x.max && x.mean == x.max);
        let none: Vec<CrossSection> = s.iter().map(|x| section(x.distance_mm, 0.0)).collect();
        for s in [&none[..], &[]] {
            let x = stretch(&path, s, 5.0, 15.0);
            assert!((x.length_mm - 10.0).abs() < 1e-9 && x.min.is_nan() && x.max.is_nan() && x.mean.is_nan());
        }
    }

    #[test]
    fn sections_still_in_the_vessel_left_are_no_reference() {
        // A side branch 1.5 mm thick leaving a vessel 4 mm thick at 30 degrees: its middle is in
        // the vessel for 8 mm.
        let line = |a: DVec3, b: DVec3, r: f64, parent| {
            let n = ((b - a).length() / 0.5).round() as usize;
            let points: Vec<_> = (0..=n).map(|i| a.lerp(b, i as f64 / n as f64)).map(|p| CenterlinePoint { voxel: p.to_array(), ras: p.to_array(), radius_mm: r }).collect();
            Branch { points, parent, length_mm: (b - a).length() }
        };
        let way = DVec3::new(30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0);
        let t = Centerlines { branches: vec![line(DVec3::ZERO, DVec3::X * 60.0, 4.0, None), line(DVec3::X * 20.0, DVec3::X * 20.0 + way * 30.0, 1.5, Some(0))], left_out: 0.0 };
        let legs = route(&t, PathStart::Junction, 1).unwrap();
        let mut all = joined_sections(&t, &sections_of(&t, 1.0), &legs);
        let met = at_junctions(&t, &legs, &all, 0.5);
        let free = met.iter().position(|m| m.is_none()).unwrap();
        assert!((all[free].0.distance_mm - 8.0).abs() <= 1.0 && met[..free].iter().all(|m| *m == Some(0)) && met[free..].iter().all(|m| m.is_none()), "{met:?}");
        // What is measured there is the vessel's: 8 mm, not 3.
        for (k, (s, ..)) in all.iter_mut().enumerate() {
            let d: f64 = if k < free { 8.0 } else { 3.0 };
            (s.equivalent_diameter_mm, s.area_mm2) = (d, d * d);
        }
        let s: Vec<_> = all.iter().map(|x| x.0).collect();
        let of = |at, met: &[Option<usize>]| narrowing(&s, 20.0, &[at], ReferenceRule::Mean, DiameterOf::Equivalent, 3.0, met);
        let r = s[free + 1].distance_mm;
        assert_eq!(of(r, &met).unwrap().reference_diameter_mm, 3.0);
        assert!(of(r, &[]).unwrap().reference_diameter_mm > 4.0, "what it would be with them");
        assert_eq!(of(2.0, &met), None);
    }
}

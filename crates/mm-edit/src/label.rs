//! Text label: text raised on (or cut into) a flat face on an object's surface, to label a
//! printed model (a patient or case number, a side, a date).
//!
//! The label's *face* is a rectangle (the text's box plus a margin) in a plane through the
//! clicked point of the surface, square to the surface's mean normal there, moved along its
//! normal by an *offset* and tilted by two angles ([`LabelPose`]). The face is extruded into
//! the wall: inside its outline the surface becomes the face. Where the surface lies below
//! the face a plate fills the gap, its sides straight down, its underside following the
//! surface and sinking into it by at most [`PLUG_SHARE`] of the way to the next surface down;
//! where the surface rises above the face (a face sunk into the wall or tilted into it) it is
//! cut down to the face, at most [`PLUG_SHARE`] of the way through the wall. Either way the
//! inside of a hollow model is left as it was. Where the face overhangs the surface (wider
//! than a narrow vessel) the plate goes straight down to the lowest point it meets.
//!
//! The text is Polymix's label font ([`crate::stencil::text_loops`]: capitals, digits and
//! `- . + / :`), in lines centred on one another. It runs along the face's line
//! ([`LabelPlan::along`]) and reads the right way round seen from outside: x along, y across
//! (`axis × along`), so its up is across. The letters are prisms standing `depth` off the face
//! (raised) or cut `depth` into it (engraved).
//!
//! [`label_mesh`] builds the label on its own (the plate with its letters); [`apply_label`]
//! makes the object with the label: its face cut and filled, the letters on it. Face groups:
//! the plate and the face, and the letters (their tops and sides, or the cuts' floors and
//! walls).

use crate::boolean::{mesh_boolean, BooleanOp};
use crate::pad::{boundary, cast, lines, surface_run, world_run, Hit};
use crate::stand::{root_axis, PLUG_SHARE};
use crate::stencil::{glyph_loops, orient_loops, point_in_polygon, signed_area, text_loops};
use crate::triangulate::triangulate;
use crate::{EditError, EditResult};
use glam::DVec2;
use mm_core::{measure, Bvh, DQuat, DVec3, Mesh};
use rayon::prelude::*;

/// How the letters stand on the face.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabelRelief {
    /// Standing up off the face.
    #[default]
    Raised,
    /// Cut into the face.
    Engraved,
}

/// The label's text sizes (mm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelParams {
    /// The capital letters' height.
    pub letter_height: f64,
    /// How far the letters stand off the face (raised) or are cut into it (engraved).
    pub depth: f64,
    pub relief: LabelRelief,
    /// The face's border round the text (0: the face is the text's box).
    pub margin: f64,
}

impl Default for LabelParams {
    fn default() -> Self {
        Self { letter_height: 5.0, depth: 0.8, relief: LabelRelief::Raised, margin: 2.0 }
    }
}

impl LabelParams {
    /// From one line's baseline to the next, in letter heights.
    pub const LINE_PITCH: f64 = 1.5;

    fn check(&self) -> EditResult<()> {
        for (v, what) in [(self.letter_height, "letter height"), (self.depth, "text depth")] {
            if !(v > 0.0 && v.is_finite()) {
                return Err(EditError::InvalidParameter(format!("the label's {what} must be positive (it is {v})")));
            }
        }
        if !(self.margin >= 0.0 && self.margin.is_finite()) {
            return Err(EditError::InvalidParameter(format!("the label's margin must be 0 or more (it is {})", self.margin)));
        }
        Ok(())
    }
}

/// Where the label's face lies, from the clicked point and the surface's mean normal there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LabelPose {
    /// The text's direction about the face's normal from the way the surface runs (a vessel's
    /// length; a world axis where it runs no way in particular), degrees counter-clockwise seen
    /// from outside.
    pub angle_deg: f64,
    /// The face tilted from square to the surface: about the text's line (positive: its top
    /// edge out from the surface), then about the line across it (positive: its end out).
    pub tilt_deg: [f64; 2],
    /// The face moved along its normal from the clicked point (positive: out of the wall).
    pub offset: f64,
}

impl LabelPose {
    /// The steepest tilt either way (degrees).
    pub const MAX_TILT: f64 = 60.0;

    fn check(&self) -> EditResult<()> {
        if !self.angle_deg.is_finite() || !self.offset.is_finite() {
            return Err(EditError::InvalidParameter("the label's angle and offset must be numbers".into()));
        }
        if self.tilt_deg.iter().any(|t| !(t.abs() <= Self::MAX_TILT)) {
            return Err(EditError::InvalidParameter(format!("the label's tilts must be between −{0}° and {0}°", Self::MAX_TILT)));
        }
        Ok(())
    }
}

/// `text`'s outline in mm, filled by the even-odd rule (outer loops counter-clockwise, holes
/// clockwise): its lines (split at line breaks) of capitals `letter_height` tall, each centred
/// on the others, [`LabelParams::LINE_PITCH`] letter heights apart, the whole centred on its
/// box at the origin; and the box's size. Lower case is drawn as capitals; blank lines keep
/// their room.
pub fn label_loops(text: &str, letter_height: f64) -> Result<(Vec<Vec<DVec2>>, DVec2), String> {
    if !(letter_height > 0.0 && letter_height.is_finite()) {
        return Err(format!("the letter height must be positive (it is {letter_height})"));
    }
    let lines: Vec<&str> = text.trim().lines().map(str::trim).collect();
    if lines.iter().all(|l| l.is_empty()) {
        return Err("type the label's text".into());
    }
    // The font's capital height (an H's, strokes included) and its baseline's offset.
    let h = glyph_loops('H').ok_or("the font has no H")?;
    let (lo, hi) = h.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p.y), b.max(p.y)));
    let scale = letter_height / (hi - lo);
    let mut out: Vec<Vec<DVec2>> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        let loops = text_loops(line).map_err(|e| e.replace("the stamp font", "the label font"))?;
        let (x0, x1) = loops.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p.x), b.max(p.x)));
        let shift = DVec2::new(-0.5 * (x0 + x1), -lo - i as f64 * LabelParams::LINE_PITCH * (hi - lo));
        out.extend(loops.into_iter().map(|l| l.into_iter().map(|p| (p + shift) * scale).collect::<Vec<_>>()));
    }
    let (min, max) = out.iter().flatten().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    let centre = 0.5 * (min + max);
    for l in &mut out {
        for p in l.iter_mut() {
            *p -= centre;
        }
    }
    orient_loops(&mut out);
    Ok((out, max - min))
}

/// What a label will be ([`plan_label`]). Heights are along the face's normal from its plane.
#[derive(Clone, Debug)]
pub struct LabelPlan {
    pub params: LabelParams,
    pub pose: LabelPose,
    /// The clicked point, on the surface.
    pub anchor: DVec3,
    /// The face's centre (over the anchor, `offset` along the normal).
    pub origin: DVec3,
    /// The face's outward normal.
    pub axis: DVec3,
    /// The text's line (x) and up (y, `axis × along`), in the face.
    pub along: DVec3,
    pub across: DVec3,
    /// The direction the angle is measured from: the way the surface runs at the anchor (a
    /// vessel's length), or a world axis where it runs no way in particular.
    pub reference: DVec3,
    /// Whether `reference` was found from the surface.
    pub follows_surface: bool,
    /// The surface's mean normal at the anchor (the face's normal untilted).
    pub normal: DVec3,
    /// The face's size (along, across).
    pub size: (f64, f64),
    /// The text's outline in the face (x along, y across), centred on it, and its size.
    pub loops: Vec<Vec<DVec2>>,
    pub text_size: DVec2,
    /// The most the surface lies below the face inside its outline (the plate's thickest; 0
    /// where none does).
    pub fill: f64,
    /// The most the surface rises above the face inside its outline (cut away; 0 where none
    /// does, or by too little to matter).
    pub cut: f64,
    /// The least wall left under the face where it is cut (`None`: no cut, or a solid part).
    pub wall_left: Option<f64>,
    /// Share of the face with no surface under it (0..1).
    pub overhang: f64,
    /// Another part of the object lies over the face or rises through it.
    pub buried: bool,
    /// The face cuts more than [`PLUG_SHARE`] of the way through the wall somewhere.
    pub cuts_through: bool,
    /// Engraved letters would reach more than [`PLUG_SHARE`] of the way to the inside.
    pub too_deep: bool,
    /// The face's grid (along, across), and at each point (row by row across) the plate's
    /// underside below the face.
    xs: Vec<f64>,
    ys: Vec<f64>,
    under: Vec<f64>,
    /// Where each grid point's ray met the surface, height above the face (`None`: no surface).
    heights: Vec<Option<f64>>,
}

/// Work out a label for `text` on the surface point nearest `at`, its face placed by `pose`.
pub fn plan_label(mesh: &Mesh, bvh: &Bvh, at: DVec3, pose: &LabelPose, text: &str, p: &LabelParams) -> EditResult<LabelPlan> {
    p.check()?;
    pose.check()?;
    let (loops, text_size) = label_loops(text, p.letter_height).map_err(EditError::InvalidParameter)?;
    let size = (text_size.x + 2.0 * p.margin, text_size.y + 2.0 * p.margin);
    let (short, long) = (size.0.min(size.1), size.0.max(size.1));
    let near = bvh.nearest(mesh, at, f64::INFINITY).ok_or_else(|| EditError::Failed("the object has no surface".into()))?;
    let anchor = near.point;
    let normal = root_axis(mesh, bvh, anchor, mesh.tri_normal(near.tid), 0.5 * short);
    let found = surface_run(mesh, bvh, anchor, normal, (0.5 * size.0).max(size.1));
    let follows_surface = found.is_some();
    let mut reference = found.unwrap_or_else(|| world_run(normal));
    // A fixed sign, so the plan does not flip about.
    let big = reference.abs().max_element();
    if reference.to_array().iter().find(|c| c.abs() == big).is_some_and(|c| *c < 0.0) {
        reference = -reference;
    }
    // The text's line turned about the normal, then the face tilted about the line (its top
    // edge out) and about the line across it (its end out).
    let along0 = DQuat::from_axis_angle(normal, pose.angle_deg.to_radians()) * reference;
    let along0 = (along0 - normal * along0.dot(normal)).normalize();
    let q1 = DQuat::from_axis_angle(along0, pose.tilt_deg[0].to_radians());
    let across1 = q1 * normal.cross(along0);
    let q2 = DQuat::from_axis_angle(across1, -pose.tilt_deg[1].to_radians());
    let axis = (q2 * q1 * normal).normalize();
    let along = (q2 * along0).normalize();
    let across = axis.cross(along);
    let origin = anchor + axis * pose.offset;

    // Rays down the normal from well above the face over a grid on it.
    let start = size.0 + size.1 + pose.offset.abs();
    let reach = start + 2.0 * long;
    let wall_reach = 2.0 * long;
    let step = short / 10.0;
    let (xs, ic) = lines(-0.5 * size.0, 0.5 * size.0, step, 160);
    let (ys, jc) = lines(-0.5 * size.1, 0.5 * size.1, step, 160);
    let w = xs.len();
    let hits: Vec<Hit> = (0..w * ys.len())
        .into_par_iter()
        .map(|k| match cast(mesh, bvh, origin + along * xs[k % w] + across * ys[k / w] + axis * start, axis, reach, wall_reach) {
            Hit::Surface { height, through } => Hit::Surface { height: height + start, through },
            h => h,
        })
        .collect();
    let heights: Vec<Option<f64>> = hits.iter().map(|h| if let Hit::Surface { height, .. } = h { Some(*height) } else { None }).collect();
    if heights.iter().all(Option::is_none) {
        return Err(EditError::Failed("there is no surface under the label".into()));
    }
    let mut buried = hits.iter().any(|h| matches!(h, Hit::Buried));
    // The surface the anchor is on: the grid points reached from the centre's without a
    // sudden rise (more than 3 in 1 between neighbours). A part of the object met past one
    // and rising through the face is another branch: it would be cut.
    let centre = jc * w + ic;
    let mut joined = vec![false; hits.len()];
    match heights[centre] {
        Some(h) if h > -pose.offset + 0.05 * short => buried = true,
        Some(_) => {
            joined[centre] = true;
            let mut todo = vec![centre];
            while let Some(k) = todo.pop() {
                let (i, j, h) = (k % w, k / w, heights[k].unwrap_or(0.0));
                let mut near = Vec::with_capacity(4);
                if i > 0 {
                    near.push((k - 1, xs[i] - xs[i - 1]));
                }
                if i + 1 < w {
                    near.push((k + 1, xs[i + 1] - xs[i]));
                }
                if j > 0 {
                    near.push((k - w, ys[j] - ys[j - 1]));
                }
                if j + 1 < ys.len() {
                    near.push((k + w, ys[j + 1] - ys[j]));
                }
                for (n, d) in near {
                    if !joined[n] && heights[n].is_some_and(|hn| hn - h <= 3.0 * d) {
                        joined[n] = true;
                        todo.push(n);
                    }
                }
            }
        }
        None => buried = true,
    }
    buried |= heights.iter().zip(&joined).any(|(h, j)| !*j && h.is_some_and(|h| h > 0.0));
    // Each point: the plate from the face down into the wall, at most `PLUG_SHARE` of the way
    // from where the wall starts (the surface, or the face where it is cut) to the inside.
    let cap = 0.15 * short;
    let (mut fill, mut cut, mut wall_left, mut cuts_through, mut too_deep) = (0.0_f64, 0.0_f64, None::<f64>, false, false);
    let in_text = |x: f64, y: f64| x.abs() <= 0.5 * text_size.x + step && y.abs() <= 0.5 * text_size.y + step;
    let mut under: Vec<f64> = vec![0.0; hits.len()];
    let mut lowest = 0.0_f64;
    for (k, h) in hits.iter().enumerate() {
        if let Hit::Surface { height, through } = *h {
            let top = (-height).max(0.0);
            fill = fill.max(top);
            cut = cut.max(height);
            let inside = through.map(|t| t - height);
            if height > 0.0 {
                if let Some(t) = through {
                    let left = t - height;
                    wall_left = Some(wall_left.map_or(left, |l: f64| l.min(left)));
                    cuts_through |= height > PLUG_SHARE * t;
                }
            }
            if p.relief == LabelRelief::Engraved && in_text(xs[k % w], ys[k / w]) {
                too_deep |= inside.is_some_and(|i| p.depth > PLUG_SHARE * i);
            }
            under[k] = top + inside.map_or(cap, |i| (PLUG_SHARE * (i - top)).clamp(0.0, cap));
            lowest = lowest.max(top);
        }
    }
    let mut missed = 0usize;
    for (k, h) in hits.iter().enumerate() {
        match h {
            Hit::Surface { .. } => {}
            Hit::Buried => under[k] = cap,
            Hit::Miss => {
                missed += 1;
                under[k] = lowest + cap;
            }
        }
    }
    // Faceting and the mean normal leave the surface a hair above a face through the anchor:
    // not worth cutting.
    if cut < 0.005 * short {
        cut = 0.0;
    }
    Ok(LabelPlan {
        params: *p,
        pose: *pose,
        anchor,
        origin,
        axis,
        along,
        across,
        reference,
        follows_surface,
        normal,
        size,
        loops,
        text_size,
        fill,
        cut,
        wall_left,
        overhang: missed as f64 / hits.len() as f64,
        buried,
        cuts_through,
        too_deep,
        xs,
        ys,
        under,
        heights,
    })
}

impl LabelPlan {
    /// The point at (along, across, height above the face).
    pub fn world(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin + self.along * x + self.across * y + self.axis * z
    }

    /// The face's corners, counter-clockwise seen from outside.
    pub fn corners(&self) -> [DVec3; 4] {
        let (l, w) = (0.5 * self.size.0, 0.5 * self.size.1);
        [(-l, -w), (l, -w), (l, w), (-l, w)].map(|(x, y)| self.world(x, y, 0.0))
    }

    /// Where the face's outline meets the surface (straight down from it), as a closed loop.
    pub fn footprint(&self) -> Vec<DVec3> {
        let w = self.xs.len();
        boundary(w - 1, self.ys.len() - 1)
            .into_iter()
            .map(|(i, j)| self.world(self.xs[i], self.ys[j], self.heights[j * w + i].unwrap_or(0.0)))
            .collect()
    }

    /// The text line's ends, on the face.
    pub fn ends(&self) -> (DVec3, DVec3) {
        let l = 0.5 * self.size.0;
        (self.world(-l, 0.0, 0.0), self.world(l, 0.0, 0.0))
    }

    /// The letters' outlines where they show: on their tops (raised) or round the cuts in the
    /// face (engraved).
    pub fn text_outlines(&self) -> Vec<Vec<DVec3>> {
        let z = if self.params.relief == LabelRelief::Raised { self.params.depth } else { 0.0 };
        self.loops.iter().map(|l| l.iter().map(|q| self.world(q.x, q.y, z)).collect()).collect()
    }

    /// The label's highest point over the face's centre (raised: the letters' tops; engraved:
    /// the face).
    pub fn top_center(&self) -> DVec3 {
        self.world(0.0, 0.0, if self.params.relief == LabelRelief::Raised { self.params.depth } else { 0.0 })
    }

    /// Whether the label can be made as it is.
    pub fn ok(&self) -> bool {
        !self.buried && !self.cuts_through && !self.too_deep
    }

    /// Clear of coincident faces: how far the plate's top stands over the face where the face
    /// is cut (cut away again with the object), and how far the letters reach past the face
    /// into the solid under it or out of it.
    fn margins(&self) -> (f64, f64) {
        let short = self.size.0.min(self.size.1);
        let thinnest = self.under.iter().copied().fold(f64::INFINITY, f64::min);
        (0.01 * short, (0.3 * self.params.depth).min(0.5 * thinnest).max(1e-4 * short))
    }
}

/// A closed mesh from a grid over the face: its top at height `top`, its underside `under`
/// below the face at each grid point, its sides straight.
fn slab(plan: &LabelPlan, top: f64) -> EditResult<Mesh> {
    let (xs, ys) = (&plan.xs, &plan.ys);
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let g = (nx + 1) * (ny + 1);
    let step = plan.size.0.min(plan.size.1) / 10.0;
    let deepest = plan.under.iter().copied().fold(0.0, f64::max) + top;
    let rows = ((deepest / step).ceil() as usize).clamp(1, 64);
    let mut pos: Vec<DVec3> = Vec::with_capacity(2 * g);
    for j in 0..=ny {
        for i in 0..=nx {
            pos.push(plan.world(xs[i], ys[j], -plan.under[j * (nx + 1) + i]));
        }
    }
    for j in 0..=ny {
        for i in 0..=nx {
            pos.push(plan.world(xs[i], ys[j], top));
        }
    }
    let ring = boundary(nx, ny);
    let wall0 = pos.len();
    for &(i, j) in &ring {
        let b = plan.under[j * (nx + 1) + i];
        for r in 1..rows {
            pos.push(plan.world(xs[i], ys[j], -b + (b + top) * r as f64 / rows as f64));
        }
    }
    let under = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let up = |i: usize, j: usize| (g + j * (nx + 1) + i) as u32;
    let at = |k: usize, r: usize| {
        let (i, j) = ring[k % ring.len()];
        match r {
            0 => under(i, j),
            r if r == rows => up(i, j),
            r => (wall0 + (k % ring.len()) * (rows - 1) + r - 1) as u32,
        }
    };
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(4 * nx * ny + 2 * ring.len() * rows);
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        if pos[a as usize].distance_squared(pos[c as usize]) <= pos[b as usize].distance_squared(pos[d as usize]) {
            tris.extend([[a, b, c], [a, c, d]]);
        } else {
            tris.extend([[a, b, d], [b, c, d]]);
        }
    };
    for j in 0..ny {
        for i in 0..nx {
            quad(up(i, j), up(i + 1, j), up(i + 1, j + 1), up(i, j + 1));
            quad(under(i, j), under(i, j + 1), under(i + 1, j + 1), under(i + 1, j));
        }
    }
    for k in 0..ring.len() {
        for r in 0..rows {
            quad(at(k, r), at(k + 1, r), at(k + 1, r + 1), at(k, r + 1));
        }
    }
    let (mut mesh, _) = Mesh::from_triangles(&pos, &tris, None);
    if mesh.triangle_count() != tris.len() {
        return Err(EditError::Failed("the label's plate came out broken".into()));
    }
    if measure::volume(&mesh) < 0.0 {
        mesh.reverse_orientation();
    }
    Ok(mesh)
}

/// A closed prism over the even-odd filled `loops` (outer loops counter-clockwise, holes
/// clockwise), from height `z0` to `z1` over the face.
fn prism(plan: &LabelPlan, loops: &[Vec<DVec2>], z0: f64, z1: f64) -> EditResult<Mesh> {
    let mut pos: Vec<DVec3> = Vec::new();
    let mut flat: Vec<DVec2> = Vec::new();
    // Each loop's first point's index: its bottom ring there, its top ring after it.
    let mut start = Vec::with_capacity(loops.len());
    for l in loops {
        start.push(pos.len());
        pos.extend(l.iter().map(|q| plan.world(q.x, q.y, z0)));
        pos.extend(l.iter().map(|q| plan.world(q.x, q.y, z1)));
        flat.extend(l.iter().copied());
        flat.extend(l.iter().copied());
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    // The ends: each outer loop with the holes straight inside it.
    let outers: Vec<usize> = (0..loops.len()).filter(|&i| signed_area(&loops[i]) > 0.0).collect();
    let parent = |h: usize| outers.iter().copied().filter(|&o| point_in_polygon(loops[h][0], &loops[o])).min_by(|&a, &b| signed_area(&loops[a]).total_cmp(&signed_area(&loops[b])));
    let ring = |i: usize| -> Vec<usize> { (0..loops[i].len()).map(|k| start[i] + loops[i].len() + k).collect() };
    let down = |i: usize| {
        let l = start.iter().rposition(|&s| s <= i).unwrap_or(0);
        (i - loops[l].len()) as u32
    };
    for &o in &outers {
        let holes: Vec<Vec<usize>> = (0..loops.len()).filter(|&h| signed_area(&loops[h]) < 0.0 && parent(h) == Some(o)).map(ring).collect();
        let t = triangulate(&flat, &ring(o), &holes, &mut |_, _| true);
        if !t.unbridged_holes.is_empty() || t.forced > 0 {
            return Err(EditError::Failed("a letter's outline could not be filled".into()));
        }
        for [a, b, c] in t.triangles {
            tris.push([a as u32, b as u32, c as u32]);
            tris.push([down(a), down(c), down(b)]);
        }
    }
    // The sides, outward (the filled side is on each loop's left).
    for (i, l) in loops.iter().enumerate() {
        let n = l.len();
        for k in 0..n {
            let (b0, b1) = ((start[i] + k) as u32, (start[i] + (k + 1) % n) as u32);
            let (t0, t1) = (b0 + n as u32, b1 + n as u32);
            tris.push([b0, b1, t1]);
            tris.push([b0, t1, t0]);
        }
    }
    let (mut mesh, _) = Mesh::from_triangles(&pos, &tris, None);
    if mesh.triangle_count() != tris.len() || !mesh.is_closed() {
        return Err(EditError::Failed("the letters came out broken".into()));
    }
    if measure::volume(&mesh) < 0.0 {
        mesh.reverse_orientation();
    }
    Ok(mesh)
}

/// A closed box over the face, a little wider all round, from the face up past the highest
/// point it cuts.
fn cutter(plan: &LabelPlan, widen: f64) -> Mesh {
    let (l, w) = (0.5 * plan.size.0 + widen, 0.5 * plan.size.1 + widen);
    let h = plan.cut + 0.1 * plan.size.0.min(plan.size.1);
    let c = [(-l, -w), (l, -w), (l, w), (-l, w)];
    let pos: Vec<DVec3> = c.iter().map(|&(x, y)| plan.world(x, y, 0.0)).chain(c.iter().map(|&(x, y)| plan.world(x, y, h))).collect();
    let tris = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
    Mesh::from_triangles(&pos, &tris, None).0
}

/// `a` op `b`, `b`'s face groups numbered after `a`'s from `b_groups[i]`: group `i` of `b`
/// becomes `b_groups[i]` (by index) in the result.
fn combine(a: &Mesh, b: &Mesh, op: BooleanOp, b_groups: &[i32]) -> EditResult<Mesh> {
    let r = mesh_boolean(a, b, op)?;
    let mut mesh = r.mesh;
    let ids: Vec<u32> = mesh.triangle_ids().collect();
    for t in ids {
        let g = mesh.tri_group(t);
        if g >= r.group_offset {
            let i = (g - r.group_offset) as usize;
            mesh.set_tri_group(t, b_groups[i.min(b_groups.len() - 1)]);
        }
    }
    Ok(mesh)
}

/// The label on its own: the plate under the face with its letters, one closed solid, the
/// plate in face group 0 and the letters in 1. (Where the surface rises above the face the
/// plate is under it: the object is cut down to the face only by [`apply_label`].)
pub fn label_mesh(plan: &LabelPlan) -> EditResult<Mesh> {
    let (_, over) = plan.margins();
    let plate = slab(plan, 0.0)?;
    let p = &plan.params;
    match p.relief {
        LabelRelief::Raised => combine(&plate, &prism(plan, &plan.loops, -over, p.depth)?, BooleanOp::Union, &[1]),
        LabelRelief::Engraved => combine(&plate, &prism(plan, &plan.loops, -p.depth, over)?, BooleanOp::Difference, &[1]),
    }
}

/// `mesh` (closed) with the label: inside the face's outline the surface becomes the face
/// (filled up to it, cut down to it), the letters raised on it or cut into it. Returns the
/// new mesh and the label's face groups in it (the plate and the face, the letters).
pub fn apply_label(mesh: &Mesh, plan: &LabelPlan) -> EditResult<(Mesh, [i32; 2])> {
    if !plan.ok() {
        return Err(EditError::Failed("the label cannot be made where it is (see its plan)".into()));
    }
    let groups = [mesh.max_group_id() + 1, mesh.max_group_id() + 2];
    let (rise, over) = plan.margins();
    let p = &plan.params;
    let cuts = plan.cut > 0.0;
    // The plate stands a hair over the face where the face is cut, so the cut leaves the face
    // and not the plate's top lying on it.
    let plate = slab(plan, if cuts { rise } else { 0.0 })?;
    let box_ = cuts.then(|| cutter(plan, rise));
    let out = match p.relief {
        LabelRelief::Raised => {
            let letters = prism(plan, &plan.loops, -over, p.depth)?;
            match box_ {
                // Filled, cut down to the face, then the letters on it.
                Some(b) => {
                    let flat = combine(&combine(mesh, &plate, BooleanOp::Union, &groups)?, &b, BooleanOp::Difference, &groups)?;
                    combine(&flat, &letters, BooleanOp::Union, &groups[1..])?
                }
                None => combine(mesh, &combine(&plate, &letters, BooleanOp::Union, &[1])?, BooleanOp::Union, &groups)?,
            }
        }
        LabelRelief::Engraved => {
            let letters = prism(plan, &plan.loops, -p.depth, over.max(if cuts { 2.0 * rise } else { 0.0 }))?;
            let with = combine(mesh, &plate, BooleanOp::Union, &groups)?;
            let away = match box_ {
                Some(b) => combine(&b, &letters, BooleanOp::Union, &[1])?,
                None => {
                    let mut l = letters;
                    let ids: Vec<u32> = l.triangle_ids().collect();
                    for t in ids {
                        l.set_tri_group(t, 1);
                    }
                    l
                }
            };
            combine(&with, &away, BooleanOp::Difference, &groups)?
        }
    };
    Ok((out, groups))
}

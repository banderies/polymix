//! Registration of centerlines: one vessel tree's placed onto another's of the same anatomy,
//! from the lines alone. For lumens too unlike to register by their surfaces, or scans with
//! nothing else in them (a T1 post-contrast MRI's venous sinuses against those of a cone-beam
//! CT made from a DSA run): widths differ between such scans, the vessels' courses do not.
//!
//! - Each set of lines is cut into short straight pieces of even length, each a point with a
//!   direction (which way along the line does not count).
//! - A placement scores the length of line matched, both ways: each piece counts
//!   cos²θ · σ² / (d² + σ²), d being its distance from the nearest piece of the other set and θ
//!   the angle between the two. A stretch only one scan shows (past a field of view, a sinus
//!   the injection did not fill) matches nothing wherever it goes, so it does not pull.
//! - The search needs no start and no branch points: for each of a few thousand turns spread
//!   evenly over all of them, every pair of pieces lying alike votes for the shift taking one
//!   onto the other, and the shifts with most votes are kept.
//! - The best are refined (Gauss–Newton with damping, each piece held to the other line but
//!   free to slide along it) while σ narrows, first on coarse pieces, then the leaders on fine
//!   ones. Those that end up in different places are all returned, best first: a tree nearly
//!   the same on both sides, or a single short vessel, fits in more ways than one, and that
//!   should be seen.
//! - Each says how firmly it is held: pushed the way it is held least, the rest settling again,
//!   how far it goes before it matches clearly less. A nearly straight match turns about itself
//!   and an even arc (a sagittal sinus alone) slides along itself, and a little wander of the
//!   lines is then enough to put the best match millimetres off.

use anyhow::{bail, Result};
use mm_core::{DQuat, DVec3};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveParams {
    /// Also scale the moving lines by one factor (within [`SCALES`]).
    pub scale: bool,
    /// Look for the match anywhere, any way round; else only refine from where the lines lie.
    pub search: bool,
    /// Matches turned further than this from where the lines lie (degrees) come after those
    /// within it (180: any turn is as good).
    pub max_turn_deg: f64,
    /// How closely the two sets of lines are expected to agree, mm (the finest σ).
    pub agree_mm: f64,
}

impl Default for CurveParams {
    fn default() -> Self {
        Self { scale: false, search: true, max_turn_deg: 60.0, agree_mm: 1.5 }
    }
}

/// The range a scale is kept to.
pub const SCALES: (f64, f64) = (0.8, 1.25);

/// One way the moving lines fit the fixed ones: `x ↦ scale · rotation · x + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveFit {
    pub rotation: DQuat,
    pub scale: f64,
    pub translation: DVec3,
    /// Length of line matched (mm, the mean of both ways, each piece by how well it matches).
    pub score: f64,
    /// Length of the moving lines lying along the fixed ones (within [`CurveFit::near_mm`]),
    /// of the fixed along the moving, and of each in all, mm.
    pub matched: [f64; 2],
    pub total: [f64; 2],
    pub near_mm: f64,
    /// Median distance between the lines over what matches, mm.
    pub median_mm: f64,
    /// How far turned from where the lines lay, degrees.
    pub turn_deg: f64,
    /// How far the lines can move (mm, RMS; turns about themselves counted as far off as they
    /// reach) the way they are held least and still match nearly as well: large when what
    /// matches is nearly straight, an even arc or short.
    pub slack_mm: f64,
}

impl CurveFit {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        self.rotation * x * self.scale + self.translation
    }

    pub fn invert(&self, y: DVec3) -> DVec3 {
        self.rotation.inverse() * ((y - self.translation) / self.scale)
    }

    /// The share (0–1) of the shorter set of lines that is matched.
    pub fn share(&self) -> f64 {
        let k = usize::from(self.total[1] < self.total[0]);
        self.matched[k] / self.total[k].max(1e-12)
    }
}

/// A fit scoring at least this share of the one chosen could be the right one instead.
const RIVAL: f64 = 0.85;
/// A fit that can move this far (mm) and match nearly as well is loosely held.
const LOOSE_MM: f64 = 3.0;
/// The agreement (mm) that is measured at, whatever is asked for. Closer, rough lines hold a
/// wrong place by their very roughness: where the chance bumps of both happen to fit, any
/// step away looks much worse. With looser, any set of vessels moves that far.
const HOLD_MM: f64 = 2.5;
/// Less of the shorter centerline matched than this is little.
const LITTLE: f64 = 0.5;
/// A scale further from 1 than this is more than a scanner's magnification error.
const FAR_SCALE: f64 = 0.06;

/// What speaks against fit `chosen` of `fits`, found with `p`, in plain words (none: nothing
/// does).
pub fn doubts(fits: &[CurveFit], chosen: usize, p: &CurveParams) -> Vec<String> {
    let Some(f) = fits.get(chosen) else { return Vec::new() };
    let mut out = Vec::new();
    let limit = p.max_turn_deg;
    let beyond = |g: &CurveFit| g.turn_deg > limit + 1e-6;
    if beyond(f) {
        let none = if fits.iter().all(beyond) { " Nothing within it matches." } else { "" };
        out.push(format!("This one is turned {:.0}°, beyond the {limit:.0}° allowed: right only if a scan's orientation is wrong.{none}", f.turn_deg));
    }
    if f.share() < LITTLE {
        out.push(format!("Only {:.0} % of the shorter centerline matches ({:.0} mm): this may be the wrong place.", 100.0 * f.share(), f.matched[0]));
    }
    for (k, g) in fits.iter().enumerate().filter(|(k, _)| *k != chosen) {
        if beyond(g) && !beyond(f) && g.score > f.score {
            out.push(format!("Fit {} matches more, but is turned {:.0}°, beyond the {limit:.0}° allowed: right if a scan's orientation is wrong.", k + 1, g.turn_deg));
        } else if g.score >= RIVAL * f.score {
            let turned = if beyond(g) && !beyond(f) { format!(", though turned {:.0}°, beyond the {limit:.0}° allowed", g.turn_deg) } else { String::new() };
            out.push(format!("Fit {} matches about as well ({:.0} mm against {:.0}{turned}): look at both.", k + 1, g.score, f.score));
        }
    }
    if p.scale {
        if f.scale <= SCALES.0 + 0.005 || f.scale >= SCALES.1 - 0.005 {
            out.push(format!("The scale stopped at its limit (× {:.2}): the true one may lie beyond it (wrong units or spacing), or this is the wrong place.", f.scale));
        } else if (f.scale - 1.0).abs() > FAR_SCALE {
            out.push(format!("Scaled × {:.3}: more than a scanner's magnification error, so check the match.", f.scale));
        }
    }
    if f.slack_mm > LOOSE_MM {
        out.push(format!("Loosely held: what matches is short, nearly straight or an even arc, and would match nearly as well some {:.0} mm further along or turned about itself. More of the vessels in either scan (a bend, a junction) would settle it.", f.slack_mm));
    }
    out
}

/// What to say of a fit nothing speaks against.
pub fn no_doubts(p: &CurveParams) -> &'static str {
    if p.search {
        "Clearly the best match, and firmly held"
    } else {
        "Firmly held; only refined from where it lay, other places were not looked for"
    }
}

/// Turns tried in the search, over all orientations (about 11° apart).
const TURNS: usize = 6000;
/// Most pieces of each set in the search and its first refinement, and in the last.
const COARSE: [usize; 2] = [120, 260];
const FINE: usize = 1400;
/// Most cells of the search's grid of shifts (each thread has one).
const CELLS: f64 = 4e6;
/// Lines reaching further than this (mm) are no one's vessels in millimetres.
const TOO_FAR: f64 = 4000.0;
/// Placements refined on coarse pieces (within the turn allowed, and beyond it), and of those
/// on fine ones.
const TRIED: usize = 160;
const LEADERS: usize = 16;
/// How far beside the best ones others are looked for, mm (a sinus or vein may be double).
const BESIDE: [f64; 2] = [5.0, 9.0];
/// Placements no farther apart than this are one place, mm.
const SAME_MM: f64 = 3.0;
/// Placements returned at most within the turn allowed, and beyond it.
const RETURNED: [usize; 2] = [4, 4];

/// A placement matching at least this share of the best one's length may as well be right.
const HELD: f64 = 0.85;
/// How far a placement is pushed to see how firmly it is held, mm, step by step.
const PUSHES: [f64; 9] = [1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0, 20.0];

/// Straight pieces of lines: middles, unit directions and lengths.
struct Pieces {
    at: Vec<DVec3>,
    along: Vec<DVec3>,
    long: Vec<f64>,
}

fn length(line: &[DVec3]) -> f64 {
    line.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// How far lines reach (the diagonal of the box round them), mm.
fn spread(lines: &[Vec<DVec3>]) -> f64 {
    let (lo, hi) = lines.iter().flatten().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
    lo.distance(hi)
}

impl Pieces {
    /// `lines` cut into pieces of `step` mm or a little less or more (each line a whole number
    /// of them), their directions taken over at least `smooth` mm. A line shorter than a step is
    /// one piece: a sinus many veins join comes as many short lines, one from junction to
    /// junction.
    fn new(lines: &[Vec<DVec3>], step: f64, smooth: f64) -> Self {
        let (mut at, mut along, mut long) = (Vec::new(), Vec::new(), Vec::new());
        for line in lines {
            let mut arc = vec![0.0];
            for w in line.windows(2) {
                arc.push(arc[arc.len() - 1] + w[0].distance(w[1]));
            }
            let total = arc[arc.len() - 1];
            if line.len() < 2 || total <= 0.0 {
                continue;
            }
            let n = ((total / step).round() as usize).max(1);
            let point = |s: f64| {
                let s = s.clamp(0.0, total);
                let k = arc.partition_point(|&a| a < s).clamp(1, arc.len() - 1);
                let d = arc[k] - arc[k - 1];
                line[k - 1].lerp(line[k], if d > 0.0 { (s - arc[k - 1]) / d } else { 0.0 })
            };
            let half = 0.5 * smooth.max(total / n as f64);
            for i in 0..n {
                let s = (i as f64 + 0.5) * total / n as f64;
                let t = (point(s + half) - point(s - half)).normalize_or_zero();
                if t != DVec3::ZERO {
                    at.push(point(s));
                    along.push(t);
                    long.push(total / n as f64);
                }
            }
        }
        Self { at, along, long }
    }

    fn len(&self) -> usize {
        self.at.len()
    }

    /// The nearest piece to `p` and the vector from `p` to the nearest point of it; whether
    /// that point is beside the piece (so `p` may slide along it) rather than past its end.
    /// Along a line one piece's end is the next one's start, so only a line's own ends hold.
    fn nearest(&self, p: DVec3) -> (usize, DVec3, bool) {
        let mut best = (0, DVec3::ZERO, false, f64::INFINITY);
        for (k, ((&c, &t), long)) in self.at.iter().zip(&self.along).zip(&self.long).enumerate() {
            let half = 0.5 * long;
            let d = c - p;
            let s = -d.dot(t);
            let r = d + t * s.clamp(-half, half);
            let q = r.length_squared();
            if q < best.3 {
                best = (k, r, s.abs() <= half * 1.05, q);
            }
        }
        (best.0, best.1, best.2)
    }
}

/// A placement being refined.
#[derive(Clone, Copy, Debug)]
struct Pose {
    r: DQuat,
    s: f64,
    t: DVec3,
}

impl Pose {
    fn apply(&self, x: DVec3) -> DVec3 {
        self.r * x * self.s + self.t
    }
}

/// A matched pair of pieces under a pose: the moving point where the pose puts it, the vector
/// it should move by, the direction it may slide in (if any), and its weights.
struct Pair {
    q: DVec3,
    r: DVec3,
    free: Option<DVec3>,
    /// cos² of the angle between the pieces.
    alike: f64,
    dist: f64,
    /// The length of the piece it is of, mm.
    long: f64,
}

/// Each moving piece with its nearest fixed one, then each fixed with its nearest moving.
fn pairs(moving: &Pieces, fixed: &Pieces, pose: &Pose) -> [Vec<Pair>; 2] {
    let placed = Pieces { at: moving.at.iter().map(|&x| pose.apply(x)).collect(), along: moving.along.iter().map(|&t| pose.r * t).collect(), long: moving.long.iter().map(|l| l * pose.s).collect() };
    let out = placed
        .at
        .iter()
        .zip(&placed.along)
        .zip(&moving.long)
        .map(|((&q, &t), &long)| {
            let (k, r, beside) = fixed.nearest(q);
            Pair { q, r, free: beside.then_some(fixed.along[k]), alike: t.dot(fixed.along[k]).powi(2), dist: r.length(), long }
        })
        .collect();
    let back = fixed
        .at
        .iter()
        .zip(&fixed.along)
        .zip(&fixed.long)
        .map(|((&p, &t), &long)| {
            let (k, r, beside) = placed.nearest(p);
            // The moving line's point nearest `p` goes to `p`.
            Pair { q: p + r, r: -r, free: beside.then_some(placed.along[k]), alike: t.dot(placed.along[k]).powi(2), dist: r.length(), long }
        })
        .collect();
    [out, back]
}

/// Length matched, mm (the mean of both ways).
fn score_of(p: &[Vec<Pair>; 2], sigma: f64) -> f64 {
    let s2 = sigma * sigma;
    let side = |k: usize| p[k].iter().map(|x| x.long * x.alike * s2 / (x.dist * x.dist + s2)).sum::<f64>();
    0.5 * (side(0) + side(1))
}

/// Normal equations of a small motion (turn about `c` scaled by `reach`, shift, growth): the
/// matrix and the right-hand side, with the sum of weights.
fn normal_equations(p: &[Vec<Pair>; 2], sigma: f64, c: DVec3, reach: f64) -> ([[f64; 7]; 7], [f64; 7], f64) {
    let s2 = sigma * sigma;
    let (mut h, mut g, mut total) = ([[0.0; 7]; 7], [0.0; 7], 0.0);
    for side in p {
        for x in side {
            let k = s2 / (x.dist * x.dist + s2);
            let w = x.long * x.alike * k * k;
            total += w;
            let a = (x.q - c) / reach;
            // Each parameter's motion of the point, less what slides along the other line.
            let across = |v: DVec3| x.free.map_or(v, |t| v - t * v.dot(t));
            let j = [DVec3::X.cross(a), DVec3::Y.cross(a), DVec3::Z.cross(a), DVec3::X, DVec3::Y, DVec3::Z, a].map(across);
            let r = across(x.r);
            for u in 0..7 {
                g[u] += w * j[u].dot(r);
                for v in u..7 {
                    h[u][v] += w * j[u].dot(j[v]);
                }
            }
        }
    }
    let upper = h;
    for (u, row) in h.iter_mut().enumerate() {
        for (v, x) in row.iter_mut().enumerate().take(u) {
            *x = upper[v][u];
        }
    }
    (h, g, total)
}

/// Solve the first `n` equations of the symmetric positive system `h x = g` (Cholesky).
fn solve(h: &[[f64; 7]; 7], g: &[f64; 7], n: usize) -> Option<[f64; 7]> {
    let mut l = [[0.0f64; 7]; 7];
    for i in 0..n {
        for j in 0..=i {
            let s = h[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut x = [0.0; 7];
    for i in 0..n {
        x[i] = (g[i] - (0..i).map(|k| l[i][k] * x[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..n).rev() {
        x[i] = (x[i] - (i + 1..n).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    Some(x)
}

/// The unit eigenvector of the smallest eigenvalue of the first `n` rows of a symmetric matrix
/// (cyclic Jacobi).
fn least_held(h: &[[f64; 7]; 7], n: usize) -> [f64; 7] {
    let mut a = *h;
    let mut v: [[f64; 7]; 7] = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    for _ in 0..40 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i][j] * a[i][j]).sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = if theta >= 0.0 { 1.0 } else { -1.0 } / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    (row[p], row[q]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    (a[p][k], a[q][k]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    let k = (0..n).min_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap_or(0);
    std::array::from_fn(|i| v[i][k])
}

/// The middle of the moving pieces under `pose` that match, and their RMS distance from it.
fn matched_middle(p: &[Vec<Pair>; 2], sigma: f64) -> (DVec3, f64) {
    let s2 = sigma * sigma;
    let w = |x: &Pair| x.long * x.alike * s2 / (x.dist * x.dist + s2);
    let (mut sum, mut c) = (0.0, DVec3::ZERO);
    for x in &p[0] {
        sum += w(x);
        c += x.q * w(x);
    }
    let c = c / f64::max(sum, 1e-12);
    let reach = (p[0].iter().map(|x| w(x) * x.q.distance_squared(c)).sum::<f64>() / f64::max(sum, 1e-12)).sqrt();
    (c, reach.max(1.0))
}

/// `pose` moved by the small motion `x` (see [`normal_equations`]) about `c`.
fn step_by(pose: &Pose, x: &[f64; 7], c: DVec3, reach: f64) -> Pose {
    let s = (pose.s * (1.0 + x[6] / reach)).clamp(SCALES.0, SCALES.1);
    let dr = DQuat::from_scaled_axis(DVec3::new(x[0], x[1], x[2]) / reach);
    Pose { r: (dr * pose.r).normalize(), s, t: dr * (pose.t - c) * (s / pose.s) + c + DVec3::new(x[3], x[4], x[5]) }
}

/// A motion (unit, about a middle, turns by a reach) a refinement leaves alone.
struct Hold {
    along: [f64; 7],
    c: DVec3,
    reach: f64,
}

/// Refine `pose` at `sigma`: damped Gauss–Newton steps, each kept only if it scores better.
fn refine(moving: &Pieces, fixed: &Pieces, mut pose: Pose, sigma: f64, scale: bool, iterations: usize, hold: Option<&Hold>) -> (Pose, f64) {
    let mut now = pairs(moving, fixed, &pose);
    let mut score = score_of(&now, sigma);
    let mut damping = 1e-3;
    let n = if scale { 7 } else { 6 };
    for _ in 0..iterations {
        let (c, reach) = hold.map_or_else(|| matched_middle(&now, sigma), |k| (k.c, k.reach));
        let (mut h, g, total) = normal_equations(&now, sigma, c, reach);
        if total <= 0.0 {
            break;
        }
        for (k, row) in h.iter_mut().enumerate() {
            row[k] += damping * total;
            if let Some(o) = hold {
                row.iter_mut().zip(o.along).for_each(|(y, a)| *y += 1e4 * total * o.along[k] * a);
            }
        }
        let Some(x) = solve(&h, &g, n) else { break };
        let next = step_by(&pose, &x, c, reach);
        let then = pairs(moving, fixed, &next);
        let better = score_of(&then, sigma);
        if better > score {
            let step = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            (pose, now, score) = (next, then, better);
            damping = (damping * 0.3).max(1e-5);
            if step < 1e-3 {
                break;
            }
        } else {
            damping *= 10.0;
            if damping > 1e3 {
                break;
            }
        }
    }
    (pose, score)
}

/// `n` turns spread evenly over all orientations (a super-Fibonacci spiral, Alexa 2022).
fn turns(n: usize) -> impl IndexedParallelIterator<Item = DQuat> {
    const PSI: f64 = 1.533_751_168_755_204_3;
    (0..n).into_par_iter().map(move |i| {
        let s = i as f64 + 0.5;
        let t = s / n as f64;
        let d = TAU * s;
        let (r, q) = (t.sqrt(), (1.0 - t).sqrt());
        let (a, b) = (d / std::f64::consts::SQRT_2, d / PSI);
        DQuat::from_xyzw(r * a.sin(), r * a.cos(), q * b.sin(), q * b.cos())
    })
}

/// The angle of a turn, degrees (0–180).
fn angle_deg(q: DQuat) -> f64 {
    (2.0 * DVec3::new(q.x, q.y, q.z).length().atan2(q.w.abs())).to_degrees()
}

/// For each turn, the shifts most pairs of pieces lying alike vote for: (votes, pose). The grid
/// of shifts has cells of `cell` mm, or wider ones where that would be more than [`CELLS`].
/// `going` gets the fraction done; `None` once it returns false.
fn vote(moving: &Pieces, fixed: &Pieces, middle: DVec3, mut cell: f64, going: &dyn Fn(f32) -> bool) -> Option<Vec<(f32, Pose)>> {
    /// Directions this near (cos) are alike.
    const ALIKE: f64 = 0.85;
    let (lo, hi) = fixed.at.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
    let radius = moving.at.iter().map(|p| p.distance(middle)).fold(0.0, f64::max);
    // Shifts of the moving middle, on a grid with a border of one cell.
    let across = |cell: f64| ((hi - lo + DVec3::splat(2.0 * (radius + cell))) / cell).ceil() + DVec3::ONE;
    while across(cell).element_product() > CELLS {
        cell *= 1.25;
    }
    let lo = lo - DVec3::splat(radius + cell);
    let dims = across(cell).as_usizevec3();
    let (nx, nxy) = (dims.x, dims.x * dims.y);
    const AT_ONCE: usize = 500;
    let mut out = Vec::with_capacity(3 * TURNS);
    for from in (0..TURNS).step_by(AT_ONCE) {
        if !going(from as f32 / TURNS as f32) {
            return None;
        }
        out.par_extend(turns(TURNS).skip(from).take(AT_ONCE).map_init(
            || vec![0.0f32; nxy * dims.z],
            |grid, r| {
                grid.fill(0.0);
                for ((&m, &t), &a) in moving.at.iter().zip(&moving.along).zip(&moving.long) {
                    let (m, t) = (r * (m - middle), r * t);
                    for ((&f, &u), &b) in fixed.at.iter().zip(&fixed.along).zip(&fixed.long) {
                        let c = t.dot(u).abs();
                        if c > ALIKE {
                            let v = ((f - m - lo) / cell).as_usizevec3();
                            grid[v.z * nxy + v.y * nx + v.x] += (c * c * a * b) as f32;
                        }
                    }
                }
                // The three best cells, no two side by side.
                let mut best: Vec<(f32, usize)> = Vec::with_capacity(4);
                let apart = |a: usize, b: usize| {
                    let v = |i: usize| [i % nx, (i % nxy) / nx, i / nxy];
                    v(a).into_iter().zip(v(b)).any(|(x, y)| x.abs_diff(y) > 1)
                };
                for (i, &n) in grid.iter().enumerate() {
                    if n <= best.get(2).map_or(0.0, |b| b.0) {
                        continue;
                    }
                    if best.iter().any(|b| !apart(b.1, i) && b.0 >= n) {
                        continue;
                    }
                    best.retain(|b| apart(b.1, i));
                    best.push((n, i));
                    best.sort_by(|a, b| b.0.total_cmp(&a.0));
                    best.truncate(3);
                }
                best.into_iter()
                    .map(|(n, i)| {
                        let at = lo + (DVec3::new((i % nx) as f64, ((i % nxy) / nx) as f64, (i / nxy) as f64) + DVec3::splat(0.5)) * cell;
                        (n, Pose { r, s: 1.0, t: at - r * middle })
                    })
                    .collect::<Vec<_>>()
            },
        )
        .flatten_iter());
    }
    Some(out)
}

/// RMS distance between where two poses put `points`.
fn apart(points: &[DVec3], a: &Pose, b: &Pose) -> f64 {
    (points.iter().map(|&p| a.apply(p).distance_squared(b.apply(p))).sum::<f64>() / points.len().max(1) as f64).sqrt()
}

/// Best first; of poses putting `points` within `mm` of each other only the best.
fn distinct(mut found: Vec<(Pose, f64)>, points: &[DVec3], mm: f64) -> Vec<(Pose, f64)> {
    found.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<(Pose, f64)> = Vec::new();
    for f in found {
        if kept.iter().all(|k| apart(points, &k.0, &f.0) > mm) {
            kept.push(f);
        }
    }
    kept
}

/// Place the `moving` lines onto the `fixed` ones: the ways they fit, best first. Those that
/// match less than half as much as the best are left out; those turned further than allowed
/// come after the rest, and only when they match about as well as the best within it, or more. `progress` gets the
/// fraction done; returning `false` cancels (`Ok(None)`).
pub fn register_curves(moving: &[Vec<DVec3>], fixed: &[Vec<DVec3>], p: &CurveParams, progress: Option<&dyn Fn(f32) -> bool>) -> Result<Option<Vec<CurveFit>>> {
    let going = |x: f32| progress.is_none_or(|f| f(x));
    let totals = [moving, fixed].map(|s| s.iter().map(|l| length(l)).sum::<f64>());
    if totals.iter().any(|&t| !t.is_finite()) || moving.iter().chain(fixed).flatten().any(|p| !p.is_finite()) {
        bail!("a centerline has points that are not numbers");
    }
    let sigma = p.agree_mm.max(1e-6);
    if totals.iter().any(|&t| t < 4.0 * sigma) {
        bail!("a centerline is too short to register ({:.1} and {:.1} mm)", totals[0], totals[1]);
    }
    if let Some(far) = [moving, fixed].iter().map(|s| spread(s)).find(|&d| p.search && d > TOO_FAR) {
        bail!("a centerline reaches {:.0} m, far more than anyone's vessels: check the model's units (millimetres)", far / 1000.0);
    }
    let smooth = 4.0 * sigma;
    let cut = |lines: &[Vec<DVec3>], total: f64, most: usize, least: f64| Pieces::new(lines, (total / most as f64).max(least), smooth);
    let coarse = [cut(moving, totals[0], COARSE[0], 1.5 * sigma), cut(fixed, totals[1], COARSE[1], 1.5 * sigma)];
    let fine = [cut(moving, totals[0], FINE, 0.5 * sigma), cut(fixed, totals[1], FINE, 0.5 * sigma)];
    if coarse.iter().chain(&fine).any(|c| c.len() < 3) {
        bail!("a centerline is in pieces too short to register");
    }
    let middle = coarse[0].at.iter().sum::<DVec3>() / coarse[0].len() as f64;
    let start = Pose { r: DQuat::IDENTITY, s: 1.0, t: DVec3::ZERO };
    // Wide enough to pull in what the search's turns and cells leave (a turn about 6° off
    // moves the moving lines' far ends a tenth of their reach).
    let reach = (coarse[0].at.iter().map(|q| q.distance_squared(middle)).sum::<f64>() / coarse[0].len() as f64).sqrt();
    let widest = (0.12 * reach).clamp(4.0 * sigma, 8.0 * sigma);
    let mut starts = vec![start];
    if p.search {
        let Some(mut votes) = vote(&coarse[0], &coarse[1], middle, widest, &|x| going(0.02 + 0.43 * x)) else { return Ok(None) };
        votes.sort_by(|a, b| b.0.total_cmp(&a.0));
        let within = |q: &Pose| angle_deg(q.r) <= p.max_turn_deg;
        // Within the turn allowed, and beyond it, so a better match out there is known of.
        for inside in [true, false] {
            starts.extend(votes.iter().filter(|v| within(&v.1) == inside).take(TRIED).map(|v| v.1));
        }
    }
    if !going(0.45) {
        return Ok(None);
    }
    let rough: Vec<(Pose, f64)> = starts
        .par_iter()
        .map(|&s| {
            let mut at = (s, 0.0);
            for (k, n) in [(1.0, 12), (0.5, 10)] {
                at = refine(&coarse[0], &coarse[1], at.0, widest * k, false, n, None);
            }
            at
        })
        .collect();
    if !going(0.75) {
        return Ok(None);
    }
    let too_far = |f: &Pose| angle_deg(f.r) > p.max_turn_deg + 1e-6;
    let (mut leaders, outside): (Vec<_>, Vec<_>) = distinct(rough, &coarse[0].at, 0.5 * widest).into_iter().partition(|f| !too_far(&f.0));
    leaders.truncate(LEADERS);
    leaders.extend(outside.into_iter().take(LEADERS / 2));
    // Closer still on the coarse pieces; only what may yet come out among the best goes on.
    let closer: Vec<(Pose, f64)> = leaders
        .par_iter()
        .map(|l| {
            let (mut at, mut s) = (*l, 0.5 * widest);
            while s > 2.0 * sigma {
                s = (0.5 * s).max(2.0 * sigma);
                at = refine(&coarse[0], &coarse[1], at.0, s, false, 20, None);
            }
            at
        })
        .collect();
    let most = |far: bool| closer.iter().filter(|f| too_far(&f.0) == far).map(|f| f.1).fold(0.0, f64::max);
    let inside = most(false);
    let closer: Vec<(Pose, f64)> = closer.into_iter().filter(|f| f.1 >= if too_far(&f.0) { 0.8 * inside } else { 0.4 * inside }).collect();
    if !going(0.85) {
        return Ok(None);
    }
    // The scale last, once the lines lie on each other.
    let finish = |at: &(Pose, f64)| {
        let at = refine(&fine[0], &fine[1], at.0, 2.0 * sigma, p.scale, 30, None);
        refine(&fine[0], &fine[1], at.0, sigma, p.scale, 60, None)
    };
    // Different places, however near: only what came to the same one is one. (Asked to agree
    // closer than they do, lines settle in several spots of it.)
    let same = (2.0 * sigma).max(SAME_MM);
    let mut refined = distinct(closer.par_iter().map(finish).collect(), &coarse[0].at, same);
    if p.search {
        // The search takes places a few mm apart for one: a double sinus's other half is
        // looked for from beside the best within the turn allowed.
        if let Some(&(best, score)) = refined.iter().find(|f| !too_far(&f.0)) {
            let ways: Vec<DVec3> = (0..27).map(|i| DVec3::new((i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64) - DVec3::ONE).filter(|w| *w != DVec3::ZERO).map(DVec3::normalize).collect();
            let beside: Vec<(Pose, f64)> = ways
                .par_iter()
                .flat_map_iter(|&w| BESIDE.map(|mm| Pose { t: best.t + w * mm, ..best }))
                .map(|q| refine(&coarse[0], &coarse[1], q, 2.0 * sigma, false, 20, None))
                .collect();
            let near = distinct(beside, &coarse[0].at, same).into_iter().filter(|f| f.1 >= 0.7 * score && apart(&coarse[0].at, &f.0, &best) > same).take(LEADERS).collect::<Vec<_>>();
            refined.extend(near.par_iter().map(finish).collect::<Vec<_>>());
        }
    }
    if !going(0.98) {
        return Ok(None);
    }
    let (mut found, mut beyond): (Vec<_>, Vec<_>) = distinct(refined, &coarse[0].at, same).into_iter().partition(|f| !too_far(&f.0));
    let best = found.first().map_or(0.0, |f| f.1);
    found.retain(|f| f.1 >= 0.5 * best);
    found.truncate(RETURNED[0]);
    beyond.retain(|f| f.1 >= RIVAL * best);
    beyond.truncate(RETURNED[1]);
    found.append(&mut beyond);
    Ok(Some(found.into_par_iter().map(|(pose, score)| describe(&coarse, &fine, &pose, score, sigma, p.scale, totals)).collect()))
}

/// How far `pose` can be pushed the way it is held least, the rest settling again, before it
/// matches less than [`HELD`] of what it does (mm, RMS; the last push that still did).
fn slack(moving: &Pieces, fixed: &Pieces, pose: &Pose, sigma: f64, scale: bool) -> f64 {
    let (pose, best) = refine(moving, fixed, *pose, sigma, scale, 20, None);
    let pr = pairs(moving, fixed, &pose);
    let (c, reach) = matched_middle(&pr, sigma);
    let (h, _, _) = normal_equations(&pr, sigma, c, reach);
    let hold = Hold { along: least_held(&h, if scale { 7 } else { 6 }), c, reach };
    let on: Vec<DVec3> = moving.at.iter().zip(&pr[0]).filter(|(_, x)| x.dist <= 2.0 * sigma).map(|(&p, _)| p).collect();
    // A turn about the line itself moves nothing on it, but all that lies off it: points as far
    // out as the match reaches tell.
    let off = [DVec3::X, DVec3::Y, DVec3::Z].map(|a| [c + a * reach, c - a * reach]).concat().into_iter().map(|p| pose.r.inverse() * (p - pose.t) / pose.s).collect::<Vec<_>>();
    let mut far = 0.0f64;
    for way in [1.0, -1.0] {
        let (mut at, mut gone) = (pose, 0.0);
        for mm in PUSHES {
            let x = hold.along.map(|a| a * way * (mm - gone));
            gone = mm;
            let (next, score) = refine(moving, fixed, step_by(&at, &x, c, reach), sigma, scale, 12, Some(&hold));
            if score < HELD * best {
                break;
            }
            at = next;
            far = far.max(apart(&on, &pose, &at)).max(apart(&off, &pose, &at));
        }
    }
    far
}

/// A placement with how it fits.
fn describe(coarse: &[Pieces; 2], fine: &[Pieces; 2], pose: &Pose, score: f64, sigma: f64, scale: bool, total: [f64; 2]) -> CurveFit {
    let pr = pairs(&fine[0], &fine[1], pose);
    let near = 2.0 * sigma;
    // Along the other line: near it, and within 45° of its direction.
    let hit = |x: &&Pair| x.dist <= near && x.alike >= 0.5;
    let long = |x: &Pair| x.long;
    let matched = [0, 1].map(|k| total[k] * pr[k].iter().filter(hit).map(long).sum::<f64>() / pr[k].iter().map(long).sum::<f64>().max(1e-12));
    let mut d: Vec<f64> = pr.iter().flatten().filter(hit).map(|x| x.dist).collect();
    d.sort_by(f64::total_cmp);
    let median = d.get(d.len() / 2).copied().unwrap_or(f64::INFINITY);
    CurveFit { rotation: pose.r, scale: pose.s, translation: pose.t, score, matched, total, near_mm: near, median_mm: median, turn_deg: angle_deg(pose.r).min(PI.to_degrees()), slack_mm: slack(&coarse[0], &coarse[1], pose, HOLD_MM, scale) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A smooth line through `pts` (Catmull–Rom), a point about every mm.
    fn spline(pts: &[[f64; 3]]) -> Vec<DVec3> {
        let p: Vec<DVec3> = pts.iter().map(|&q| q.into()).collect();
        let at = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
        let mut out = vec![p[0]];
        for i in 0..p.len() as isize - 1 {
            let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            let n = b.distance(c).ceil().max(1.0) as usize;
            for k in 1..=n {
                let t = k as f64 / n as f64;
                out.push(0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t));
            }
        }
        out
    }

    /// Dural venous sinuses (mm; x to the left, y back, z up): superior sagittal, straight,
    /// each side's transverse and sigmoid down to the jugular bulb (the right the larger and
    /// lower, as is common), and the vein of Galen's tributaries.
    pub(crate) fn sinuses() -> Vec<Vec<DVec3>> {
        vec![
            spline(&[[1.0, -78.0, 30.0], [0.0, -60.0, 62.0], [-1.0, -20.0, 88.0], [0.0, 25.0, 86.0], [1.0, 62.0, 58.0], [0.0, 80.0, 20.0], [-2.0, 78.0, 0.0]]),
            spline(&[[0.0, 28.0, 26.0], [0.0, 48.0, 18.0], [-1.0, 66.0, 6.0], [-2.0, 78.0, 0.0]]),
            spline(&[[-2.0, 78.0, 0.0], [-25.0, 72.0, -3.0], [-48.0, 50.0, -4.0], [-58.0, 26.0, -8.0], [-50.0, 12.0, -24.0], [-38.0, 8.0, -36.0], [-30.0, -2.0, -42.0]]),
            spline(&[[-2.0, 78.0, 0.0], [22.0, 74.0, 3.0], [46.0, 54.0, 4.0], [57.0, 32.0, 0.0], [52.0, 16.0, -16.0], [40.0, 9.0, -30.0], [31.0, 2.0, -36.0]]),
            spline(&[[0.0, 28.0, 26.0], [4.0, 10.0, 30.0], [6.0, -12.0, 24.0]]),
        ]
    }

    /// Small wander of a line (a low-quality segmentation's), about `mm` RMS a side.
    pub(crate) fn wander(lines: &[Vec<DVec3>], mm: f64, seed: f64) -> Vec<Vec<DVec3>> {
        lines
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let mut s = 0.0;
                (0..l.len())
                    .map(|i| {
                        if i > 0 {
                            s += l[i].distance(l[i - 1]);
                        }
                        let w = |a: f64, b: f64| ((s / 9.0 + a + seed + k as f64).sin() + (s / 4.3 + b + 2.0 * seed).sin()) * mm;
                        l[i] + DVec3::new(w(0.3, 1.0), w(1.7, 2.2), w(3.1, 0.4))
                    })
                    .collect()
            })
            .collect()
    }

    /// The parts of `lines` inside a box, as separate lines.
    pub(crate) fn crop(lines: &[Vec<DVec3>], lo: DVec3, hi: DVec3) -> Vec<Vec<DVec3>> {
        let mut out = Vec::new();
        for l in lines {
            let mut run = Vec::new();
            for &p in l {
                if p.cmpge(lo).all() && p.cmple(hi).all() {
                    run.push(p);
                } else if run.len() > 1 {
                    out.push(std::mem::take(&mut run));
                } else {
                    run.clear();
                }
            }
            if run.len() > 1 {
                out.push(run);
            }
        }
        out
    }

    fn placed(lines: &[Vec<DVec3>], f: impl Fn(DVec3) -> DVec3) -> Vec<Vec<DVec3>> {
        lines.iter().map(|l| l.iter().map(|&p| f(p)).collect()).collect()
    }

    /// The largest error of `f` over `lines` (true places) whose moving copies `back` gives.
    fn worst(f: &CurveFit, lines: &[Vec<DVec3>], back: impl Fn(DVec3) -> DVec3) -> f64 {
        lines.iter().flatten().map(|&p| f.apply(back(p)).distance(p)).fold(0.0, f64::max)
    }

    fn run(moving: &[Vec<DVec3>], fixed: &[Vec<DVec3>], p: CurveParams) -> Vec<CurveFit> {
        register_curves(moving, fixed, &p, None).unwrap().unwrap()
    }

    #[test]
    fn a_partly_filled_tree_is_found_wherever_it_lies() {
        let mri = sinuses();
        // The CT shows the right side alone, the torcula and the back of the sagittal sinus
        // (nothing of the left), in a 130 mm field, its centerline wandering.
        let seen = crop(&[mri[0].clone(), mri[1].clone(), mri[2].clone()], DVec3::new(-65.0, -10.0, -50.0), DVec3::new(65.0, 100.0, 78.0));
        let noisy = wander(&seen, 0.4, 0.0);
        for (axis, deg, shift) in [(DVec3::new(0.2, 1.0, 0.4), 25.0, DVec3::new(40.0, -90.0, 15.0)), (DVec3::X, 50.0, DVec3::new(-300.0, 20.0, 80.0)), (DVec3::Z, 0.0, DVec3::ZERO)] {
            let r = DQuat::from_axis_angle(axis.normalize(), f64::to_radians(deg));
            let back = |p: DVec3| r.inverse() * (p - shift);
            let fits = run(&placed(&noisy, back), &wander(&mri, 0.3, 5.0), CurveParams::default());
            let e = worst(&fits[0], &seen, back);
            eprintln!("turned {deg}°: {e:.2} mm at worst; {} fits, best {:.1} mm then {:?}, slack {:.2}, median {:.2}, share {:.2}", fits.len(), fits[0].score, fits.get(1).map(|f| f.score), fits[0].slack_mm, fits[0].median_mm, fits[0].share());
            assert!(e < 1.5, "turned {deg}°: {e:.2} mm");
            assert!(fits[0].share() > 0.9 && fits[0].slack_mm < LOOSE_MM, "{:?}", fits[0]);
            assert!((fits[0].turn_deg - deg).abs() < 2.0);
            assert!(fits.get(1).is_none_or(|f| f.score < 0.85 * fits[0].score), "clearly the best: {fits:?}");
        }
    }

    #[test]
    fn any_way_round_is_found_and_told_apart_from_within_the_turn_allowed() {
        let mri = sinuses();
        let seen = crop(&mri[..4], DVec3::new(-65.0, -10.0, -50.0), DVec3::new(65.0, 100.0, 78.0));
        let r = DQuat::from_axis_angle(DVec3::new(1.0, 0.3, -0.5).normalize(), 2.6);
        let back = |p: DVec3| r.inverse() * (p - DVec3::splat(33.0));
        let moving = placed(&seen, back);
        let any = run(&moving, &mri, CurveParams { max_turn_deg: 180.0, ..Default::default() });
        assert!(worst(&any[0], &seen, back) < 0.5, "{:?}", any[0]);
        // Within 60° something else comes first, and the right one is still given, scoring
        // better.
        let near = run(&moving, &mri, CurveParams::default());
        assert!(near[0].turn_deg <= 60.0 + 1e-3);
        let best = near.iter().max_by(|a, b| a.score.total_cmp(&b.score)).unwrap();
        assert!(best.turn_deg > 60.0 && worst(best, &seen, back) < 0.5 && best.score > 1.2 * near[0].score, "{near:?}");
    }

    #[test]
    fn a_scale_is_recovered_when_asked() {
        let mri = sinuses();
        let seen = crop(&mri[..4], DVec3::new(-65.0, -10.0, -50.0), DVec3::new(65.0, 100.0, 78.0));
        let r = DQuat::from_axis_angle(DVec3::Y, 0.3);
        let back = |p: DVec3| r.inverse() * (p - DVec3::splat(12.0)) / 1.05;
        let moving = placed(&wander(&seen, 0.2, 1.0), back);
        let e = [false, true].map(|scale| {
            let f = run(&moving, &mri, CurveParams { scale, ..Default::default() })[0];
            assert!(if scale { (f.scale - 1.05).abs() < 0.01 } else { f.scale == 1.0 }, "{f:?}");
            assert!((f.invert(f.apply(DVec3::new(3.0, 4.0, 5.0))) - DVec3::new(3.0, 4.0, 5.0)).length() < 1e-9);
            worst(&f, &seen, back)
        });
        assert!(e[1] < 1.2 && e[1] < 0.5 * e[0], "{e:?}");
    }

    #[test]
    fn from_where_it_lies_only_refines() {
        let mri = sinuses();
        let back = |p: DVec3| DQuat::from_rotation_x(-0.06) * (p - DVec3::new(3.0, -4.0, 2.0));
        let near = run(&placed(&mri, back), &mri, CurveParams { search: false, ..Default::default() });
        assert_eq!(near.len(), 1);
        assert!(worst(&near[0], &mri, back) < 0.3, "{:?}", near[0]);
    }

    #[test]
    fn a_straight_vessel_is_said_to_be_loosely_held() {
        let line = |a: f64, b: f64| vec![(0..=60).map(|i| DVec3::new(0.0, 0.0, a + (b - a) * i as f64 / 60.0)).collect::<Vec<_>>()];
        let f = run(&line(0.0, 40.0), &line(-60.0, 60.0), CurveParams::default());
        assert!(f[0].slack_mm > 5.0, "{:?}", f[0]);
        // Too short, or not numbers: refused.
        assert!(register_curves(&line(0.0, 2.0), &line(0.0, 90.0), &CurveParams::default(), None).unwrap_err().to_string().contains("too short"));
        assert!(register_curves(&line(0.0, f64::NAN), &line(0.0, 90.0), &CurveParams::default(), None).is_err());
        assert!(register_curves(&[], &line(0.0, 90.0), &CurveParams::default(), None).is_err());
        // Stopped.
        assert!(register_curves(&line(0.0, 40.0), &line(-60.0, 60.0), &CurveParams::default(), Some(&|x| x < 0.5)).unwrap().is_none());
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads() {
        let mri = sinuses();
        let moving = placed(&wander(&mri[..3], 0.4, 2.0), |p| DQuat::from_rotation_z(0.5) * p + DVec3::X * 30.0);
        let many = run(&moving, &mri, CurveParams::default());
        let one = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| run(&moving, &mri, CurveParams::default()));
        assert_eq!(many, one);
    }

    /// Many made-up pairs, as scans of one patient differ: what the CT shows (one side, a
    /// stretch, one sinus), veins only the MRI shows, spurs on the CT's, both wandering, the
    /// CT's bent and 1.5 % larger, laid anywhere up to 45° turned. Prints each. All must be right
    /// but those of the sagittal sinus alone, an arc even enough that, with this wander, it
    /// matches better slid some 9 mm along itself. Of rougher lines more may be wrong; but none
    /// that is may be called clear and firmly held.
    #[test]
    fn made_up_pairs_are_mostly_right_and_wrong_ones_are_doubted() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let tree = sinuses();
        let shows: [(&str, &[usize], [f64; 3], [f64; 3]); 7] = [
            ("all", &[0, 1, 2, 3, 4], [-70.0, -90.0, -60.0], [70.0, 100.0, 95.0]),
            ("right side", &[0, 2], [-70.0, 0.0, -60.0], [70.0, 100.0, 80.0]),
            ("left side", &[0, 3], [-70.0, 0.0, -60.0], [70.0, 100.0, 80.0]),
            ("both transverse", &[2, 3], [-70.0, -20.0, -60.0], [70.0, 100.0, 80.0]),
            ("right transverse and sigmoid", &[2], [-70.0, -20.0, -60.0], [70.0, 100.0, 80.0]),
            ("sagittal and straight", &[0, 1], [-70.0, -30.0, -60.0], [70.0, 100.0, 95.0]),
            ("sagittal alone", &[0], [-70.0, -40.0, 10.0], [70.0, 100.0, 95.0]),
        ];
        let mut cases = Vec::new();
        for (rough, name, lines, lo, hi) in [false, true].into_iter().flat_map(|rough| shows.map(|(n, l, a, b)| (rough, n, l, a, b))) {
            for _ in 0..if rough { 6 } else { 4 } {
                let wide = if rough { [0.6, 1.0] } else { [0.4, 0.6] };
                let starts = if rough { [50.0 * rnd(), 50.0 * rnd()] } else { [1.0, 7.0] };
                let seen = crop(&lines.iter().map(|&k| tree[k].clone()).collect::<Vec<_>>(), lo.into(), hi.into());
                let mut spur = |on: &[Vec<DVec3>], n: usize, long: f64| -> Vec<Vec<DVec3>> {
                    (0..n)
                        .map(|_| {
                            let l = &on[((rnd() * 0.5 + 0.5) * on.len() as f64) as usize % on.len()];
                            let at = l[((rnd() * 0.5 + 0.5) * l.len() as f64) as usize % l.len()];
                            let (d, e) = (DVec3::new(rnd(), rnd(), rnd()).normalize(), DVec3::new(rnd(), rnd(), rnd()));
                            (0..=20).map(|i| at + d * (long * i as f64 / 20.0) + e * (long * 0.3 * (i as f64 / 20.0).powi(2))).collect()
                        })
                        .collect()
                };
                let mut mri = wander(&tree, wide[0], starts[0]);
                mri.extend(spur(&tree, 8, 35.0));
                let mut ct = wander(&seen, wide[1], starts[1]);
                ct.extend(spur(&seen, 3, 9.0));
                let r = DQuat::from_axis_angle(DVec3::new(rnd(), rnd(), rnd()).normalize(), rnd() * 0.785);
                let shift = DVec3::new(rnd(), rnd(), rnd()) * 120.0;
                let bend = DVec3::new(rnd(), rnd(), rnd()) * 1.5;
                cases.push((rough, name, seen, mri, ct, r, shift, bend));
            }
        }
        let results: Vec<_> = cases
            .par_iter()
            .map(|(rough, name, seen, mri, ct, r, shift, bend)| {
                let bent = |p: DVec3| p + *bend * (p.x / 25.0).sin();
                let back = |p: DVec3| r.inverse() * (p * 1.015 - *shift);
                let f = run(&placed(&placed(ct, bent), back), mri, CurveParams::default());
                let e = (seen.iter().flatten().map(|&p| f[0].apply(back(p)).distance_squared(p)).sum::<f64>() / seen.iter().flatten().count() as f64).sqrt();
                let second = f.get(1).map_or(0.0, |g| g.score / f[0].score);
                let sure = doubts(&f, 0, &CurveParams::default()).is_empty();
                eprintln!("{name}{}: {e:.2} mm RMS, share {:.2}, next {second:.2}, slack {:.2}{}", if *rough { ", rough" } else { "" }, f[0].share(), f[0].slack_mm, if sure { "" } else { " (doubted)" });
                (*rough, *name, e, sure)
            })
            .collect();
        let count = |f: &dyn Fn(bool, &str, f64, bool) -> bool| results.iter().filter(|r| f(r.0, r.1, r.2, r.3)).count();
        let (wrong, fooled) = (count(&|rough, name, e, _| !rough && e >= 4.0 && name != "sagittal alone"), count(&|_, _, e, sure| sure && e >= 4.5));
        let sure = count(&|rough, _, _, sure| !rough && sure);
        eprintln!("{} of {} right; {wrong} wrong, {fooled} wrong and sure; {sure} of the smoother ones sure", count(&|_, _, e, _| e < 4.0), results.len());
        assert!(wrong == 0 && fooled == 0 && sure >= 8, "{wrong} wrong, {fooled} wrong and sure, {sure} sure");
    }

    /// `tree` with a vein joining every `every` mm, as a whole mesh's centerline comes: each
    /// line cut where they join. The veins, `long` mm, are the same from the same `seed`.
    fn with_veins(tree: &[Vec<DVec3>], every: f64, long: f64, seed: f64) -> Vec<Vec<DVec3>> {
        let mut out = Vec::new();
        for (k, l) in tree.iter().enumerate() {
            let (mut run, mut gone, mut n) = (vec![l[0]], 0.0, 0);
            for w in l.windows(2) {
                run.push(w[1]);
                gone += w[0].distance(w[1]);
                if gone < every {
                    continue;
                }
                let a = seed + 3.7 * n as f64 + 1.9 * k as f64;
                let (d, e) = (DVec3::new(a.sin(), (1.7 * a).cos(), (2.3 * a + 1.0).sin()).normalize(), DVec3::new((3.1 * a).cos(), (0.7 * a).sin(), (1.3 * a).cos()));
                out.push((0..=20).map(|i| w[1] + d * (long * i as f64 / 20.0) + e * (0.3 * long * (i as f64 / 20.0).powi(2))).collect());
                out.push(std::mem::replace(&mut run, vec![w[1]]));
                (gone, n) = (0.0, n + 1);
            }
            out.push(run);
        }
        out.retain(|l| l.len() > 1);
        out
    }

    /// A sinus many veins join comes as many short lines; none may be lost for being short,
    /// whichever of the two scans moves.
    #[test]
    fn a_tree_with_many_veins_is_still_found() {
        let tree = sinuses();
        let seen = crop(&[tree[0].clone(), tree[2].clone()], DVec3::new(-70.0, 0.0, -60.0), DVec3::new(70.0, 100.0, 80.0));
        for (every, seed) in [(8.0, 0.0), (6.0, 1.0), (6.0, 2.0)] {
            let mri = with_veins(&wander(&tree, 0.4, 1.0), every, 32.0, seed);
            let ct = wander(&seen, 0.5, 7.0);
            let r = DQuat::from_axis_angle(DVec3::new(0.4, 1.0, -0.3 + seed).normalize(), 0.5);
            let shift = DVec3::new(50.0, -30.0, 20.0);
            let back = |p: DVec3| r.inverse() * (p - shift);
            let on = run(&placed(&ct, back), &mri, CurveParams::default());
            let onto = run(&placed(&mri, back), &ct, CurveParams::default());
            let e = [worst(&on[0], &seen, back), worst(&onto[0], &seen, back)];
            eprintln!("a vein every {every} mm, {:.0} mm of line: {e:.2?} mm at worst", mri.iter().map(|l| length(l)).sum::<f64>());
            assert!(e.iter().all(|&e| e < 2.5), "{e:?}");
        }
    }

    /// Two courses side by side and a scan showing one of them: either could be it, and both
    /// are given.
    #[test]
    fn of_a_double_sinus_both_halves_are_given() {
        let tree = sinuses();
        let one = vec![tree[2].clone()];
        for apart in [6.0, 8.0, 11.0, 13.0] {
            let other = placed(&one, |p| p + DVec3::new(0.0, 0.3, 1.0).normalize() * apart);
            let mri = [wander(&one, 0.3, 1.0), wander(&other, 0.3, 4.0), vec![tree[0].clone()]].concat();
            let r = DQuat::from_axis_angle(DVec3::new(0.2, 1.0, 0.4).normalize(), 0.4);
            let back = |p: DVec3| r.inverse() * (p - DVec3::splat(30.0));
            for truth in [&one, &other] {
                let p = CurveParams::default();
                let fits = run(&placed(&wander(truth, 0.4, 7.0), back), &mri, p);
                let e: Vec<f64> = fits.iter().map(|f| worst(f, truth, back)).collect();
                eprintln!("{apart} mm apart: {e:.1?}, scores {:.0?}", fits.iter().map(|f| f.score).collect::<Vec<_>>());
                assert!(e.iter().any(|&e| e < 3.5), "{apart} mm apart: {e:?}");
                assert!(e[0] < 3.5 || !doubts(&fits, 0, &p).is_empty(), "{apart} mm apart: wrong and sure");
            }
        }
    }

    #[test]
    fn a_model_in_the_wrong_units_is_refused_and_a_large_one_is_not() {
        let mri = sinuses();
        let micro = placed(&mri, |p| p * 1000.0);
        assert!(register_curves(&micro, &mri, &CurveParams::default(), None).unwrap_err().to_string().contains("units"));
        let far = [mri.clone(), placed(&mri, |p| p + DVec3::X * 1500.0)].concat();
        let back = |p: DVec3| p - DVec3::splat(10.0);
        assert!(worst(&run(&placed(&mri[..3], back), &far, CurveParams::default())[0], &mri[..3], back) < 1.0);
        // Stopped while voting.
        assert!(register_curves(&mri, &mri, &CurveParams::default(), Some(&|x| x < 0.2)).unwrap().is_none());
    }

    #[test]
    fn what_speaks_against_a_fit_is_said() {
        let fit = |score: f64, turn_deg: f64| CurveFit { rotation: DQuat::IDENTITY, scale: 1.0, translation: DVec3::ZERO, score, matched: [score; 2], total: [100.0; 2], near_mm: 3.0, median_mm: 0.5, turn_deg, slack_mm: 1.0 };
        let p = CurveParams::default();
        let said = |fits: &[CurveFit], k: usize, p: &CurveParams| doubts(fits, k, p).join(" | ");
        assert_eq!(said(&[fit(90.0, 10.0), fit(50.0, 30.0)], 0, &p), "");
        // Turned beyond what is allowed: said of the one shown, and when nothing is within it.
        let wrong = said(&[fit(90.0, 170.0)], 0, &p);
        assert!(wrong.contains("beyond the 60°") && wrong.contains("Nothing within it"), "{wrong}");
        let both = [fit(70.0, 10.0), fit(95.0, 170.0)];
        assert!(said(&both, 0, &p).contains("Fit 2 matches more"));
        assert!(said(&both, 1, &p).contains("This one is turned 170°"));
        assert!(said(&[fit(90.0, 5.0), fit(85.0, 20.0)], 0, &p).contains("about as well"));
        assert!(said(&[fit(30.0, 5.0)], 0, &p).contains("Only 30 %"));
        assert!(said(&[CurveFit { slack_mm: 9.0, ..fit(90.0, 5.0) }], 0, &p).contains("Loosely held"));
        // A scale at its limit, or more than a scanner's error, only when one was looked for.
        let scaled = CurveParams { scale: true, ..p };
        assert!(said(&[CurveFit { scale: SCALES.1, ..fit(90.0, 5.0) }], 0, &scaled).contains("stopped at its limit"));
        assert!(said(&[CurveFit { scale: 0.9, ..fit(90.0, 5.0) }], 0, &scaled).contains("magnification"));
        assert_eq!(said(&[CurveFit { scale: 1.03, ..fit(90.0, 5.0) }], 0, &scaled), "");
        assert!(no_doubts(&CurveParams { search: false, ..p }).contains("not looked for"));
        assert!(doubts(&[], 0, &p).is_empty());
    }

    /// However closely or loosely the lines are asked to agree, a whole tree on itself is held
    /// firmly, in one place; an even arc alone is not.
    #[test]
    fn how_closely_lines_should_agree_does_not_make_a_firm_match_doubtful() {
        let tree = sinuses();
        let back = |p: DVec3| DQuat::from_rotation_y(0.3) * (p - DVec3::splat(20.0));
        for agree_mm in [1.5, 4.0, 5.0] {
            let p = CurveParams { agree_mm, ..Default::default() };
            let f = run(&placed(&tree, back), &tree, p);
            assert!(doubts(&f, 0, &p).is_empty(), "{agree_mm}: {:?}", doubts(&f, 0, &p));
            let arc = run(&placed(&tree[..1], back), &tree, p);
            assert!(!doubts(&arc, 0, &p).is_empty(), "{agree_mm}");
        }
        // Lines wandering by more than they are asked to agree settle in spots side by side.
        for (seed, lines) in [(7.0, &tree[..]), (3.0, &tree[2..3]), (7.0, &tree[2..3])] {
            let f = run(&placed(&wander(lines, 0.4, seed), back), &wander(&tree, 0.4, 20.0 + seed), CurveParams { agree_mm: 0.25, ..Default::default() });
            let p: Vec<DVec3> = lines.iter().flatten().map(|&p| back(p)).collect();
            for g in &f[1..] {
                let d = (p.iter().map(|&x| g.apply(x).distance_squared(f[0].apply(x))).sum::<f64>() / p.len() as f64).sqrt();
                assert!(d > 2.9, "the same place twice, {d:.2} mm apart");
            }
        }
    }
}

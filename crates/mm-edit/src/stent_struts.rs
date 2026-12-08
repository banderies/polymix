//! Stent struts as a texture on the lumen: the strut pattern of a laser-cut or braided stent,
//! unrolled onto the stent's surface, and how high the struts stand at any point of it.
//!
//! The pattern lives on the unrolled stent: `s` along its axis (0 at its start, its length at its
//! end) and `φ` around it (radians, in the stent's rotation-minimising frame). Distances are
//! measured on the deployed surface: along the axis in millimetres, around it as `ρ Δφ` at the
//! local radius `ρ`. So a stent held narrower than its nominal diameter keeps its number of
//! cells around, each narrower, as a real stent's cells close up when it is crimped.
//!
//! * **Laser-cut rings** (nitinol venous and peripheral stents): rings of zigzag struts with
//!   `crowns` peaks around, joined by short bridges from a crown of one ring to the facing
//!   crown of the next, at every `bridges_every`th crown (1: closed cells; more: open cells).
//!   Neighbouring rings are turned half a cell, so each crown faces one across the gap.
//! * **Braided** (Wallstent-type): `wires` wires winding each way as helices at the braid angle
//!   to the axis, crossing over one another: where two cross, the one on top stands twice a
//!   wire's thickness off the wall.
//!
//! [`StrutField`] answers how far a point lies from the nearest strut of each family and how
//! high the struts stand there; `stent::apply_stent` uses it to refine the wall along the
//! struts and raise them off it (see [`StentTexture`]).

use std::f64::consts::{PI, TAU};

/// How the stent's struts are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StrutPattern {
    /// Laser-cut: rings of zigzag struts joined by bridges.
    #[default]
    Rings,
    /// Braided wires winding both ways as helices.
    Braided,
}

/// The stent's struts as a texture on the lumen: the wall is refined along them and they stand
/// off it into the lumen.
///
/// * Bare stent: each strut stands `(1 − embedding) × thickness` off the wall it is pressed
///   into (its cross-section a rectangle with rounded edges). Struts held off the wall (where the
///   lumen is wider than the stent) float in the lumen, which a surface of the lumen cannot show:
///   they are left out, and [`StrutReport::apposed`] tells how much of the struts' length touches
///   the wall.
/// * Covered stent: struts inside the fabric stand their whole thickness off it; struts outside
///   it lift the fabric into low, smooth ridges (the fabric drapes over each strut and lies back
///   on the wall within a few thicknesses of it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StentTexture {
    pub pattern: StrutPattern,
    /// A strut's width across the surface (a wire's diameter for braided), mm.
    pub strut_width: f64,
    /// A strut's thickness off the surface (a wire's diameter for braided), mm.
    pub strut_thickness: f64,
    /// Rings: crowns (peaks) around each ring.
    pub crowns: u32,
    /// Rings: each ring's length along the stent, valley to peak, mm (adjusted so whole rings
    /// fill the stent).
    pub ring_length: f64,
    /// Rings: the gap between neighbouring rings, crown to crown (each bridge's length), mm.
    pub ring_gap: f64,
    /// Rings: a bridge at every this many crowns (1: closed cells).
    pub bridges_every: u32,
    /// Braided: wires winding each way.
    pub wires: u32,
    /// Braided: the wires' angle to the stent's axis, degrees (at its nominal diameter).
    pub braid_angle: f64,
    /// Bare: the share (0..1) of a strut's thickness pressed into the wall.
    pub embedding: f64,
    /// Covered: struts outside the fabric (it drapes over them) rather than inside it.
    pub outside_fabric: bool,
    /// Edge length along the struts (default: a third of a strut's width).
    pub edge_length: Option<f64>,
}

impl Default for StentTexture {
    fn default() -> Self {
        Self {
            pattern: StrutPattern::Rings,
            strut_width: 0.15,
            strut_thickness: 0.2,
            crowns: 10,
            ring_length: 2.0,
            ring_gap: 0.6,
            bridges_every: 2,
            wires: 12,
            braid_angle: 60.0,
            embedding: 0.5,
            outside_fabric: true,
            edge_length: None,
        }
    }
}

impl StentTexture {
    /// A reason the settings cannot be used, if any.
    pub fn problem(&self) -> Option<&'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.strut_width) || !positive(self.strut_thickness) || self.edge_length.is_some_and(|h| !positive(h)) {
            return Some("the struts need a positive width and thickness");
        }
        if !(0.0..=1.0).contains(&self.embedding) {
            return Some("the struts' embedding must lie in 0..1");
        }
        match self.pattern {
            StrutPattern::Rings if self.crowns < 2 || self.bridges_every < 1 || !positive(self.ring_length) || !(self.ring_gap.is_finite() && self.ring_gap >= 0.0) => Some("a ring stent needs 2 crowns or more, a positive ring length, a gap of 0 or more and bridges at every 1 crown or more"),
            StrutPattern::Braided if self.wires < 2 || !(self.braid_angle > 0.0 && self.braid_angle < 85.0) => Some("a braided stent needs 2 wires or more each way and a braid angle in 0..85°"),
            _ => None,
        }
    }

    /// The edge length along the struts.
    pub fn fine_edge(&self) -> f64 {
        self.edge_length.unwrap_or(self.strut_width / 3.0)
    }

    /// How far the struts' rounded edges run (their height falls from full to none over twice
    /// this, centred half a width from the strut's centreline).
    fn soft(&self) -> f64 {
        (0.25 * self.strut_width).max(0.6 * self.fine_edge()).min(0.5 * self.strut_width)
    }

    /// Covered, struts outside the fabric: how far from a strut's edge the fabric lies back on
    /// the wall.
    fn drape(&self) -> f64 {
        (3.0 * self.strut_thickness).max(self.strut_width)
    }
}

/// A piece of a strut's centreline on the unrolled stent, from `a` to `b`, each `[s, φ]` (φ in
/// radians, not wrapped: it may leave 0..2π), and which family it belongs to (braided: the
/// way the wire winds; rings: 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrutSegment {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub family: u8,
}

/// The struts' centrelines on a stent of `length` and nominal `radius`, unrolled (see the module
/// documentation), in pieces short enough to draw on the stent as lines.
pub fn strut_segments(tex: &StentTexture, length: f64, radius: f64) -> Vec<StrutSegment> {
    let mut out = Vec::new();
    if !(length > 0.0 && radius > 0.0) || tex.problem().is_some() {
        return out;
    }
    match tex.pattern {
        StrutPattern::Rings => {
            let n = tex.crowns as usize;
            let g = tex.ring_gap.min(0.5 * length);
            let rings = (((length + g) / (tex.ring_length + g)).round() as usize).max(1);
            let a = (length - (rings - 1) as f64 * g) / rings as f64;
            let cell = TAU / n as f64;
            for k in 0..rings {
                let s0 = k as f64 * (a + g);
                let phase = k as f64 * 0.5 * cell;
                for j in 0..n {
                    let valley = phase + cell * j as f64;
                    let peak = valley + 0.5 * cell;
                    out.push(StrutSegment { a: [s0, valley], b: [s0 + a, peak], family: 0 });
                    out.push(StrutSegment { a: [s0 + a, peak], b: [s0, valley + cell], family: 0 });
                    // A bridge from this crown to the facing crown of the next ring (staggered
                    // from ring to ring).
                    if k + 1 < rings && g > 0.0 && (j + k) % tex.bridges_every as usize == 0 {
                        out.push(StrutSegment { a: [s0 + a, peak], b: [s0 + a + g, peak], family: 0 });
                    }
                }
            }
        }
        StrutPattern::Braided => {
            let n = tex.wires as usize;
            let turn = tex.braid_angle.to_radians().tan() / radius;
            // Pieces turning at most a quarter radian and running at most 0.5 mm along.
            let steps = ((length * turn / 0.25).ceil().max(length / 0.5).ceil() as usize).max(1);
            for family in 0..2u8 {
                let sign = if family == 0 { 1.0 } else { -1.0 };
                for j in 0..n {
                    let phi0 = TAU * j as f64 / n as f64;
                    let at = |i: usize| {
                        let s = length * i as f64 / steps as f64;
                        [s, phi0 + sign * s * turn]
                    };
                    for i in 0..steps {
                        out.push(StrutSegment { a: at(i), b: at(i + 1), family });
                    }
                }
            }
        }
    }
    out
}

/// `x` wrapped into −π..π.
fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The struts of a stent for answering, at points of its deployed surface, how far the nearest
/// strut is and how high the struts stand (see the module documentation).
pub struct StrutField {
    tex: StentTexture,
    segments: Vec<StrutSegment>,
    length: f64,
    /// Cells over `s` (from `s0`, `cs` long) and `φ` (`cphi` wide, wrapping), each listing the
    /// segments within `reach` of it.
    s0: f64,
    cs: f64,
    cphi: f64,
    ns: usize,
    nphi: usize,
    cells: Vec<Vec<u32>>,
    /// Distances up to this are exact; beyond it a point may be told there is no strut.
    reach: f64,
    /// The smallest local radius the cells were laid out for (distances at a smaller one may
    /// miss struts near the edge of the reach).
    rho_min: f64,
}

impl StrutField {
    /// The struts of a stent of `length` and nominal `radius` with texture `tex`.
    pub fn new(tex: &StentTexture, length: f64, radius: f64) -> Self {
        let segments = strut_segments(tex, length, radius);
        // Far enough for the struts' edges, the fabric's drape and the grading of the mesh
        // towards them.
        let reach = 0.5 * tex.strut_width + (2.0 * tex.soft()).max(tex.drape()) + 4.0 * tex.fine_edge();
        let rho_min = 0.2 * radius;
        let cs = reach.max(0.25);
        let nphi = ((TAU * rho_min / cs).floor() as usize).clamp(1, 4096);
        let cphi = TAU / nphi as f64;
        let s0 = -reach;
        let ns = (((length + 2.0 * reach) / cs).ceil() as usize).max(1);
        let mut cells = vec![Vec::new(); ns * nphi];
        for (i, sg) in segments.iter().enumerate() {
            let (slo, shi) = (sg.a[0].min(sg.b[0]) - reach, sg.a[0].max(sg.b[0]) + reach);
            let (plo, phi) = (sg.a[1].min(sg.b[1]) - reach / rho_min, sg.a[1].max(sg.b[1]) + reach / rho_min);
            let (i0, i1) = (((slo - s0) / cs).floor().max(0.0) as usize, (((shi - s0) / cs).floor().max(0.0) as usize).min(ns - 1));
            let (j0, j1) = ((plo / cphi).floor() as i64, (phi / cphi).floor() as i64);
            let wraps = (j1 - j0 + 1) as usize >= nphi;
            for si in i0..=i1 {
                if wraps {
                    for j in 0..nphi {
                        cells[si * nphi + j].push(i as u32);
                    }
                } else {
                    for j in j0..=j1 {
                        cells[si * nphi + j.rem_euclid(nphi as i64) as usize].push(i as u32);
                    }
                }
            }
        }
        for c in &mut cells {
            c.dedup();
        }
        Self { tex: *tex, segments, length, s0, cs, cphi, ns, nphi, cells, reach, rho_min }
    }

    /// The struts' centrelines (see [`strut_segments`]).
    pub fn segments(&self) -> &[StrutSegment] {
        &self.segments
    }

    pub fn texture(&self) -> &StentTexture {
        &self.tex
    }

    /// How far the field answers exactly: farther, a point may be told there is no strut.
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// The distance on the surface (local radius `rho`) from `[s, φ]` to the nearest strut of
    /// each family, infinite where none lies within [`StrutField::reach`].
    pub fn nearest(&self, s: f64, phi: f64, rho: f64) -> [f64; 2] {
        let mut best = [f64::INFINITY; 2];
        let si = ((s - self.s0) / self.cs).floor();
        if si < 0.0 || si >= self.ns as f64 {
            return best;
        }
        let j = ((phi.rem_euclid(TAU) / self.cphi).floor() as usize).min(self.nphi - 1);
        let rho = rho.max(self.rho_min);
        for &i in &self.cells[si as usize * self.nphi + j] {
            let sg = &self.segments[i as usize];
            // Local coordinates from the segment's start, around the stent at this radius.
            let q = [s - sg.a[0], rho * wrap(phi - sg.a[1])];
            let v = [sg.b[0] - sg.a[0], rho * (sg.b[1] - sg.a[1])];
            let vv = v[0] * v[0] + v[1] * v[1];
            let t = if vv > 0.0 { ((q[0] * v[0] + q[1] * v[1]) / vv).clamp(0.0, 1.0) } else { 0.0 };
            let d = (q[0] - t * v[0]).hypot(q[1] - t * v[1]);
            let f = sg.family as usize;
            if d < best[f] {
                best[f] = d;
            }
        }
        best
    }

    /// Distance to the nearest strut of either family.
    pub fn distance(&self, s: f64, phi: f64, rho: f64) -> f64 {
        let [a, b] = self.nearest(s, phi, rho);
        a.min(b)
    }

    /// A strut's height off the wall at distance `d` from its centreline, 0..1 of its thickness:
    /// a rectangle with rounded edges, or (`drape`) the fabric lifted over it.
    fn profile(&self, d: f64, drape: bool) -> f64 {
        let half = 0.5 * self.tex.strut_width;
        if drape {
            1.0 - smoothstep((d - half) / self.tex.drape())
        } else {
            let soft = self.tex.soft();
            1.0 - smoothstep((d - half + soft) / (2.0 * soft))
        }
    }

    /// How high the struts stand at `[s, φ]` (local radius `rho`), in units of a strut's
    /// thickness: up to 1 on a strut, up to 2 where braided wires cross. `drape`: the fabric
    /// lifted over struts outside it.
    pub fn height(&self, s: f64, phi: f64, rho: f64, drape: bool) -> f64 {
        if s < -self.reach || s > self.length + self.reach {
            return 0.0;
        }
        let [a, b] = self.nearest(s, phi, rho);
        let (ha, hb) = (self.profile(a, drape), self.profile(b, drape));
        match self.tex.pattern {
            // The wire on top stands on the one under it.
            StrutPattern::Braided if !drape => (ha + hb).min(2.0),
            _ => ha.max(hb),
        }
    }

    /// The edge length the wall wants at distance `d` from the nearest strut: the strut's fine
    /// edge on and beside it, growing by half the distance beyond, up to `coarse`.
    pub fn edge_at(&self, d: f64, coarse: f64) -> f64 {
        let h = self.tex.fine_edge();
        let near = 0.5 * self.tex.strut_width + 2.0 * self.tex.soft();
        (h + 0.5 * (d - near).max(0.0)).min(coarse.max(h))
    }

    /// The total length of the struts' centrelines on a surface of radius `rho` (for sampling
    /// along them).
    pub fn total_length(&self, rho: f64) -> f64 {
        self.segments.iter().map(|sg| (sg.b[0] - sg.a[0]).hypot(rho * (sg.b[1] - sg.a[1]))).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings_fill_the_stent_and_crowns_face_across_each_gap() {
        let tex = StentTexture { crowns: 8, ring_length: 2.0, ring_gap: 0.5, bridges_every: 1, ..Default::default() };
        let segs = strut_segments(&tex, 20.0, 4.0);
        // 8 rings (2 + 0.5 per ring fills 20 mm with 7 gaps), 16 struts each and 8 bridges per
        // gap (closed cells).
        let rings = segs.iter().filter(|s| s.a[1] != s.b[1]).count() / 16;
        assert_eq!(rings, 8);
        assert_eq!(segs.len(), 8 * 16 + 7 * 8);
        let (lo, hi) = segs.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| (lo.min(s.a[0]).min(s.b[0]), hi.max(s.a[0]).max(s.b[0])));
        assert!(lo.abs() < 1e-9 && (hi - 20.0).abs() < 1e-9, "{lo} {hi}");
        // Each bridge ends on a crown of the next ring.
        let field = StrutField::new(&tex, 20.0, 4.0);
        for b in segs.iter().filter(|s| s.a[1] == s.b[1]) {
            assert!(field.distance(b.b[0], b.b[1], 4.0) < 1e-9);
        }
    }

    #[test]
    fn distances_and_heights_on_rings() {
        let tex = StentTexture { crowns: 6, ring_length: 2.0, ring_gap: 0.5, bridges_every: 1, strut_width: 0.2, strut_thickness: 0.2, ..Default::default() };
        let (len, r) = (9.5, 3.0);
        let field = StrutField::new(&tex, len, r);
        // On a valley crown: on the strut, full height; half a cell around at the same place
        // along: a peak's ring is 2 mm off, so no strut there.
        assert!(field.distance(0.0, 0.0, r) < 1e-9);
        assert!((field.height(0.0, 0.0, r, false) - 1.0).abs() < 1e-9);
        let cell = TAU / 6.0;
        assert!(field.height(0.0, 0.5 * cell, r, false) < 1e-9);
        // Midway up a strut: on it; half its width off it across: half its height.
        let (s, phi) = (1.0, 0.25 * cell);
        assert!(field.distance(s, phi, r) < 1e-9);
        let v = [2.0, r * 0.5 * cell];
        let n = [-v[1] / v[0].hypot(v[1]), v[0] / v[0].hypot(v[1])];
        let off = 0.5 * tex.strut_width;
        let h = field.height(s + off * n[0], phi + off * n[1] / r, r, false);
        assert!((h - 0.5).abs() < 1e-6, "{h}");
        // Distances wrap around the stent.
        assert!((field.distance(0.0, TAU, r) - field.distance(0.0, 0.0, r)).abs() < 1e-12);
        assert!((field.distance(0.0, -0.01, r) - field.distance(0.0, TAU - 0.01, r)).abs() < 1e-12);
        // Past the stent's ends nothing stands.
        assert_eq!(field.height(-1.0, 0.0, r, false), 0.0);
    }

    #[test]
    fn braided_wires_cross_twice_as_high() {
        let tex = StentTexture { pattern: StrutPattern::Braided, wires: 8, braid_angle: 45.0, strut_width: 0.15, strut_thickness: 0.15, ..Default::default() };
        let (len, r) = (12.0, 3.0);
        let field = StrutField::new(&tex, len, r);
        // Wire 0 of each family starts at φ = 0: they cross there, and again where they meet
        // after each has turned half a cell (s tan α / r = π / 8 each way).
        let s = (PI / 8.0) * r / 45f64.to_radians().tan();
        assert!((field.height(s, PI / 8.0, r, false) - 2.0).abs() < 1e-9);
        // Along one wire away from crossings: one thickness.
        let s1 = 0.5 * s;
        let h = field.height(s1, s1 * 45f64.to_radians().tan() / r, r, false);
        assert!((h - 1.0).abs() < 1e-9, "{h}");
        // Covered with the wires outside the fabric: low ridges, never above one thickness.
        assert!(field.height(s, PI / 8.0, r, true) <= 1.0 + 1e-12);
    }

    #[test]
    fn a_narrower_stent_keeps_its_cells_around() {
        // Held at half its radius, the same angle around is half the distance.
        let tex = StentTexture { crowns: 6, ..Default::default() };
        let field = StrutField::new(&tex, 10.0, 4.0);
        let (s, phi) = (0.0, 0.1);
        let (full, half) = (field.distance(s, phi, 4.0), field.distance(s, phi, 2.0));
        assert!(half < full && half > 0.4 * full, "{full} {half}");
    }
}

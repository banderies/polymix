//! Every centerline of a mesh, with nothing to pick: each separate piece of it (a scan's
//! segment is often in several) traced from its widest end, or, where it has no ends, from the
//! point of it farthest out, blind branches included. What lies past a neck too narrow to
//! follow is traced from a start of its own; what is still left out is said.

use super::{compute_lumen, Anchor, CappedCache, CenterlineNode, LumenEnd, LumenInput, LumenParams};
use crate::tools::vessel::{find_vessel_ends, EndKind, VesselEnd};
use glam::DVec3;
use mm_core::{measure, topology, Bvh, Mesh, Ray};
use rayon::prelude::*;

/// The centerlines of a whole mesh.
#[derive(Clone, Debug, Default)]
pub struct WholeCenterlines {
    /// Each branch's points, mm.
    pub lines: Vec<Vec<DVec3>>,
    /// Pieces traced.
    pub pieces: usize,
    /// Pieces left out: specks, surfaces inside others (cavities), and any no centerline was
    /// found in.
    pub left_out: usize,
    /// The share (0–1) of the mesh's triangles (but those of cavities) no centerline was found
    /// near, specks included, and why (the largest piece's reason).
    pub untraced: f64,
    pub why: Option<String>,
}

impl WholeCenterlines {
    pub fn length(&self) -> f64 {
        self.lines.iter().map(|l| length(l)).sum()
    }
}

fn length(line: &[DVec3]) -> f64 {
    line.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// Pieces smaller across than this share of the whole mesh are specks.
const SPECK: f64 = 0.05;
/// Most pieces traced (the largest).
const PIECES: usize = 40;
/// Most starts in one piece (it is traced anew from what was not reached before).
const STARTS: usize = 12;
/// Most voxels a lumen is traced with, as far as its volume tells.
const VOXELS: f64 = 1e6;

/// Every centerline of `mesh`; `Ok(None)` once `going` (0..1 done) returns false.
pub fn trace_whole(mesh: &Mesh, going: &dyn Fn(f32) -> bool) -> anyhow::Result<Option<WholeCenterlines>> {
    let whole = mesh.bounds().diagonal();
    let comps = topology::connected_components(mesh);
    let mut pieces: Vec<(f64, Mesh)> = comps
        .par_iter()
        .map(|c| {
            let (lo, hi) = c.iter().flat_map(|&t| mesh.tri_positions(t)).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), p| (l.min(p), h.max(p)));
            let size = lo.distance(hi);
            (size, mesh.submesh(c).0)
        })
        .collect();
    pieces.sort_by(|a, b| b.0.total_cmp(&a.0));
    // A closed piece facing the other way from the largest is a cavity's wall.
    let inward = |m: &Mesh| measure::volume(m) < 0.0;
    let mut turned = false;
    if let Some((_, m)) = pieces.first() {
        // An open one's ends are capped to tell.
        let capped = if m.is_closed() { None } else { CappedCache::default().get(m, going) };
        turned = capped.as_ref().map_or_else(|| inward(m), |c| inward(&c.mesh));
        pieces.retain(|p| !p.1.is_closed() || inward(&p.1) == turned);
    }
    let specks = pieces.iter().filter(|p| p.0 < SPECK * whole).map(|p| p.1.triangle_count()).sum::<usize>();
    pieces.retain(|p| p.0 >= SPECK * whole);
    let over = pieces.iter().skip(PIECES).map(|p| p.1.triangle_count()).sum::<usize>();
    pieces.truncate(PIECES);
    let all = pieces.iter().map(|p| p.1.triangle_count()).sum::<usize>().max(1) as f32;
    let (mut done, mut traced) = (0.0, Vec::with_capacity(pieces.len()));
    for (_, m) in &pieces {
        let share = m.triangle_count() as f32 / all;
        traced.push(trace_piece(m, turned, SPECK * whole, &|x| going(done + share * x)));
        done += share;
    }
    if !going(1.0) {
        return Ok(None);
    }
    let mut out = WholeCenterlines::default();
    let mut why = None;
    let mut untraced = over + specks;
    for (r, (_, m)) in traced.into_iter().zip(&pieces) {
        match r {
            Ok(Some((lines, missed))) => {
                out.pieces += 1;
                out.lines.extend(lines);
                if missed > 0 {
                    untraced += missed;
                    why = why.or_else(|| Some(anyhow::anyhow!("it lies past a neck too narrow to follow")));
                }
            }
            Ok(None) => return Ok(None),
            Err(e) => {
                untraced += m.triangle_count();
                why = why.or(Some(e));
            }
        }
    }
    out.left_out = comps.len() - out.pieces;
    if out.lines.is_empty() {
        return Err(why.unwrap_or_else(|| anyhow::anyhow!("the model is empty")));
    }
    out.untraced = untraced as f64 / mesh.triangle_count().max(1) as f64;
    out.why = why.map(|e| format!("{e:#}")).or_else(|| {
        let small = "it is in pieces too small to trace".to_string();
        (over + specks > 0).then(|| if over > specks { format!("only the {PIECES} largest pieces are traced") } else { small })
    });
    Ok(Some(out))
}

/// Whether the opening or flat patch `e` (of face group `cap`) is a vessel's end, and not a hole
/// in its wall or a flat spot on it: at the rim the wall turns in, along the vessel, however
/// slantwise the cut or tapered the vessel there; round a hole it runs on in the hole's plane.
/// Or, where the rim is rounded off, going in, the wall stays as near as the end is wide: behind
/// a hole it falls away. `turned`: the mesh faces inwards.
fn is_end(m: &Mesh, bvh: &Bvh, e: &VesselEnd, turned: bool) -> bool {
    let a = 0.5 * e.diameter;
    let (cap, inwards) = match e.kind {
        EndKind::Cap(g) => (Some(g), if turned { e.normal } else { -e.normal }),
        EndKind::Open => (None, -e.normal),
    };
    // A hole of a few triangles in a rough wall may lie any way: it is small beside the lumen
    // just behind it.
    let (u, w) = inwards.any_orthonormal_pair();
    // (Not past the wall across, which behind a slanting cut is near.)
    let deep = bvh.raycast_filtered(m, &Ray::new(e.center, inwards), f64::INFINITY, |t| cap != Some(m.tri_group(t))).map_or(f64::INFINITY, |h| h.t);
    let behind = e.center + inwards * (2.0 * a).min(0.5 * deep);
    let across = |k: usize| {
        let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
        bvh.raycast_filtered(m, &Ray::new(behind, u * c + w * s), f64::INFINITY, |_| true).map_or(f64::INFINITY, |h| h.t)
    };
    let mut wide: Vec<f64> = (0..8).map(across).collect();
    wide.sort_by(f64::total_cmp);
    if a < wide[3] / 3.0 {
        return false;
    }
    // How nearly the wall at the rim faces the way the opening does (1: just so), on average.
    let (mut facing, mut rim) = (0.0, 0.0);
    bvh.query_sphere(m, e.center, e.diameter, |t| {
        if cap == Some(m.tri_group(t)) {
            return;
        }
        let at_rim = |e: u32| cap.map_or_else(|| m.is_boundary_edge(e), |g| m.edge_triangles(e).iter().any(|&o| m.is_triangle(o) && m.tri_group(o) == g));
        let long: f64 = m.tri_edges(t).iter().filter(|&&e| at_rim(e)).map(|&e| m.edge_length(e)).sum();
        rim += long;
        facing += long * m.tri_normal(t).dot(-inwards) * if turned { -1.0 } else { 1.0 };
    });
    let turns_in = rim > 0.0 && facing < 0.75 * rim;
    turns_in
        || [1.0, 1.5, 2.0, 3.0].iter().all(|s| {
            let mut near = false;
            bvh.query_sphere(m, e.center + inwards * (a * s), 1.5 * a, |t| near |= cap != Some(m.tri_group(t)));
            near
        })
}

/// Half the thickness of the thin parts of a piece, which faces inwards if `turned`: a tenth of
/// its wall has the wall opposite nearer than twice this.
fn thin(m: &Mesh, bvh: &Bvh, turned: bool) -> Option<f64> {
    let some: Vec<u32> = m.triangle_ids().step_by(m.triangle_count().div_ceil(4000).max(1)).collect();
    let mut walls: Vec<(f64, f64)> = some
        .par_iter()
        .filter_map(|&t| {
            let ray = Ray::new(m.tri_centroid(t), if turned { m.tri_normal(t) } else { -m.tri_normal(t) });
            bvh.raycast_filtered(m, &ray, f64::INFINITY, |o| o != t).map(|h| (0.5 * h.t, m.tri_area(t)))
        })
        .collect();
    walls.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut left = 0.1 * walls.iter().map(|w| w.1).sum::<f64>();
    let at = walls.iter().position(|w| {
        left -= w.1;
        left <= 0.0
    })?;
    Some(walls[at].0)
}

/// The nodes of a trace, each with the way its branch runs there; those at the branches' ends
/// as wide as the vessel is just before, and with no way.
fn along(cl: &super::Centerline) -> Vec<(CenterlineNode, DVec3)> {
    let mut out: Vec<_> = cl.nodes.iter().map(|&n| (n, DVec3::ZERO)).collect();
    for b in &cl.branches {
        for (k, &i) in b.nodes.iter().enumerate() {
            let at = |k: usize| cl.nodes[b.nodes[k]].position;
            out[i].1 = (at((k + 2).min(b.nodes.len() - 1)) - at(k.saturating_sub(2))).normalize_or_zero();
        }
    }
    for b in &cl.branches {
        let wide = |of: &mut dyn Iterator<Item = &usize>| of.take(8).map(|&i| cl.nodes[i].radius).fold(0.0, f64::max);
        for (end, r) in [(b.nodes.first(), wide(&mut b.nodes.iter())), (b.nodes.last(), wide(&mut b.nodes.iter().rev()))] {
            if let Some(&i) = end {
                out.push((CenterlineNode { radius: r, ..cl.nodes[i] }, DVec3::ZERO));
            }
        }
    }
    out
}

/// Whether triangle `t` is wall of the vessels traced (`nodes`), and not of a thin one leaving
/// them that was not: it is about as near as the wall is; or it is the vessel's tip, seen from the
/// line's end; or, as the sides of a flattened lumen, farther off, abreast of a node and seen from it, the lumen running on alongside that
/// vessel. (From a side branch the way alongside is blocked.) `radius`: the usual one.
fn reached(m: &Mesh, bvh: &Bvh, nodes: &[(CenterlineNode, DVec3)], radius: f64, turned: bool, t: u32) -> bool {
    let c = m.tri_centroid(t);
    let inwards = if turned { m.tri_normal(t) } else { -m.tri_normal(t) };
    let free = |a: DVec3, d: DVec3| {
        let long = d.length();
        long < 1e-9 || bvh.raycast_filtered(m, &Ray::new(a, d), long, |o| o != t).is_none()
    };
    let mut aside: Vec<(f64, usize)> = Vec::new();
    for (k, (n, way)) in nodes.iter().enumerate() {
        let d = n.position.distance(c);
        if d <= 1.25 * n.radius || (*way == DVec3::ZERO && d <= 3.0 * n.radius && free(c + inwards * (0.1 * n.radius), n.position - c)) {
            return true;
        }
        if d <= 4.0 * n.radius + 2.0 * radius && (c - n.position).dot(*way).abs() < 0.3 * d {
            aside.push((d, k));
        }
    }
    aside.sort_by(|a, b| a.0.total_cmp(&b.0));
    aside.iter().take(6).any(|&(d, k)| {
        let (n, way) = nodes[k];
        let p = c + inwards * (0.4 * n.radius).min(0.2 * d);
        free(p, n.position - p) && [d, -d].iter().any(|&s| free(p, way * s))
    })
}

/// The branches of one connected piece, and how many of its triangles lie in parts, at least
/// `speck` mm across, that were not reached.
#[allow(clippy::type_complexity)]
fn trace_piece(m: &Mesh, turned: bool, speck: f64, going: &dyn Fn(f32) -> bool) -> anyhow::Result<Option<(Vec<Vec<DVec3>>, usize)>> {
    let bvh = Bvh::build(m);
    let ends: Vec<VesselEnd> = find_vessel_ends(m).into_iter().filter(|e| e.planar && is_end(m, &bvh, e, turned)).collect();
    let cap_groups: Vec<i32> = ends.iter().filter_map(|e| if let EndKind::Cap(g) = e.kind { Some(g) } else { None }).collect();
    let mut openings: Vec<LumenEnd> = ends.iter().map(|e| LumenEnd { at: e.center, radius: 0.5 * e.diameter, anchor: Anchor::Opening }).collect();
    openings.sort_by(|a, b| b.radius.total_cmp(&a.radius));
    // The usual radius. A tube's is twice its volume over its wall's area; about its own
    // middle, a few open ends do not matter.
    let c = m.bounds().center();
    let volume = m.triangle_ids().map(|t| m.tri_positions(t).map(|p| p - c)).map(|[a, b, d]| a.dot(b.cross(d)) / 6.0).sum::<f64>().abs();
    let mut radius = 2.0 * volume / measure::surface_area(m).max(1e-12);
    if radius.is_nan() || radius <= 0.0 {
        radius = openings.first().map_or(0.02 * m.bounds().diagonal(), |e| e.radius);
    }
    // A large sac makes that more than the vessels' on it, which would be lost in the voxels.
    // (A rough wall is thin here and there as well: no finer than the lumen can be traced.)
    if let Some(thin) = thin(m, &bvh, turned).filter(|&h| h > 0.0) {
        radius = radius.min((2.0 * thin).max(5.0 * (volume / VOXELS).cbrt()));
    }
    // On the wall, farthest from the points of `from`.
    let farthest = |of: &mut dyn Iterator<Item = DVec3>, from: &[DVec3]| {
        let far = |p: &DVec3| from.iter().map(|q| q.distance_squared(*p)).fold(f64::INFINITY, f64::min);
        of.max_by(|a, b| far(a).total_cmp(&far(b))).map(|at| LumenEnd { at, radius, anchor: Anchor::Wall })
    };
    let mut inlet = if openings.is_empty() { farthest(&mut m.vertex_ids().map(|v| m.vertex(v)), &[c]) } else { Some(openings.remove(0)) }.ok_or_else(|| anyhow::anyhow!("the model is empty"))?;
    // Fine enough for branches half as wide; the points close enough to follow the bends.
    let params = LumenParams { blind_branches: true, voxel: radius / 5.0, spacing: 0.4 * radius, followed: true, ..Default::default() };
    let cache = CappedCache::default();
    let (mut lines, mut nodes): (Vec<Vec<DVec3>>, Vec<CenterlineNode>) = Default::default();
    // The triangles whose lumen was followed, and those not reached yet.
    let mut followed = vec![false; m.max_tid()];
    let mut left: Vec<u32> = m.triangle_ids().collect();
    // Where a trace started, whether or not it came to anything; the part started from, and
    // what no start came to anything in.
    let mut tried: Vec<DVec3> = Vec::new();
    let mut part_now: Vec<u32> = Vec::new();
    let mut given_up = vec![false; m.max_tid()];
    let mut failed = None;
    loop {
        // Nine tenths of what is left of the bar for each start: most pieces need one.
        let from = 1.0 - 0.1f32.powi(tried.len() as i32);
        let input = LumenInput { inlet, outlets: openings.clone(), cap_groups: cap_groups.clone() };
        tried.push(input.inlet.at);
        let before = lines.len();
        match compute_lumen(m, &cache, &input, &params, Some(&|x| going(from + (1.0 - from) * 0.9 * x))) {
            Ok(None) => return Ok(None),
            Ok(Some(l)) => {
                let cl = l.centerline;
                openings = l.unreached.iter().map(|&k| openings[k]).collect();
                // In a lumen already followed (a branch of it was left out), only what is not
                // near the lines there.
                let again = l.followed.iter().zip(&followed).any(|(a, b)| *a && *b);
                let new: Vec<bool> = cl.nodes.par_iter().map(|n| !again || !nodes.iter().any(|o| o.position.distance(n.position) <= o.radius)).collect();
                let runs = cl.branches.iter().flat_map(|b| b.nodes.chunk_by(|&i, &j| new[i] == new[j])).filter(|r| r.len() > 1 && new[r[0]]);
                let runs: Vec<Vec<DVec3>> = runs.map(|r| r.iter().map(|&i| cl.nodes[i].position).collect()).collect();
                if !again || runs.iter().map(|r| length(r)).sum::<f64>() >= speck {
                    lines.extend(runs);
                }
                let here = along(&cl);
                left = left.into_par_iter().filter(|&t| !(l.followed[t as usize] && reached(m, &bvh, &here, radius, turned, t))).collect();
                followed.iter_mut().zip(l.followed).for_each(|(a, b)| *a |= b);
                nodes.extend(cl.nodes);
            }
            Err(e) => failed = failed.or(Some(e)),
        }
        // The parts not reached, the largest first.
        let (rest, _) = m.submesh(&left);
        let mut parts: Vec<(f64, Vec<u32>)> = topology::connected_components(&rest)
            .into_iter()
            .map(|c| {
                let (lo, hi) = c.iter().flat_map(|&t| rest.tri_positions(t)).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), p| (l.min(p), h.max(p)));
                (lo.distance(hi), c)
            })
            .filter(|p| p.0 >= speck)
            .collect();
        parts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let missed = parts.iter().map(|p| p.1.len()).sum();
        if lines.len() == before {
            part_now.iter().for_each(|&t| given_up[t as usize] = true);
        }
        // (The triangles of `rest` are those `left`, in order.)
        let next = parts.iter().filter(|(_, part)| part.iter().filter(|&&t| given_up[left[t as usize] as usize]).count() * 2 < part.len()).find_map(|(_, part)| {
            // From an end that was not reached, if one lies there.
            let at = |p: DVec3| part.iter().any(|&t| rest.tri_centroid(t).distance(p) < 2.0 * radius);
            let start = openings.iter().position(|o| at(o.at)).map(|k| openings[k]).or_else(|| farthest(&mut part.iter().flat_map(|&t| rest.tri_positions(t)), &tried))?;
            (!tried.iter().any(|t| t.distance(start.at) < radius)).then(|| (start, part.iter().map(|&t| left[t as usize]).collect()))
        });
        match next.filter(|_| tried.len() < STARTS) {
            Some((start, part)) => {
                part_now = part;
                openings.retain(|o| o.at != start.at);
                inlet = start;
            }
            None if lines.is_empty() => return Err(failed.unwrap_or_else(|| anyhow::anyhow!("no centerline was found"))),
            None => return Ok(Some((lines, missed))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mm_core::{primitives, DQuat};
    use std::f64::consts::PI;

    const LONG: f64 = 180.0;

    /// A gently curved closed vessel, 4 mm in radius but `narrow` round `neck` (0–1 along it).
    fn vessel(neck: f64, narrow: f64) -> Mesh {
        let n = 361;
        let path: Vec<DVec3> = (0..n).map(|i| i as f64 / (n - 1) as f64).map(|t| DVec3::new(LONG * t, 12.0 * (3.0 * t).sin(), 0.0)).collect();
        let radii: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                let d = ((t - neck) * LONG).abs();
                let r = if d < 1.0 { narrow } else { (narrow + (d - 1.0)).min(4.0) };
                // Round tips.
                r.min((16.0 - (4.0 - (t.min(1.0 - t) * LONG)).max(0.0).powi(2)).max(0.04).sqrt())
            })
            .collect();
        primitives::tube_along(&path, &radii, 24)
    }

    fn closed(m: &Mesh) -> Mesh {
        CappedCache::default().get(m, &|_| true).unwrap().mesh.clone()
    }

    fn traced(m: &Mesh) -> WholeCenterlines {
        trace_whole(m, &|_| true).unwrap().unwrap()
    }

    /// The trace of a piece does not stop at a neck too narrow for it, wherever that lies.
    #[test]
    fn what_lies_past_a_narrow_neck_is_traced_too() {
        let clean = traced(&closed(&vessel(-1.0, 4.0))).length();
        assert!((clean / 173.0 - 1.0).abs() < 0.05, "{clean:.0} mm");
        for neck in [0.06, 0.5, 0.7] {
            for narrow in [0.3, 0.15] {
                let t = traced(&closed(&vessel(neck, narrow)));
                assert!(t.length() > 0.85 * clean && t.length() < 1.1 * clean, "neck {narrow} mm at {neck}: {:.0} of {clean:.0} mm", t.length());
                assert!(t.untraced < 0.1, "{:.2}", t.untraced);
            }
        }
    }

    /// Triangles missing from the wall are not vessel ends.
    #[test]
    fn pinholes_are_not_vessel_ends() {
        let whole = closed(&vessel(-1.0, 4.0));
        let clean = traced(&whole);
        let n = whole.triangle_count() as u32;
        for holes in [1u32, 20, 100] {
            let gone: Vec<u32> = (0..holes).map(|i| (i * 7919 + 13) % n).collect();
            let m = whole.submesh(&whole.triangle_ids().filter(|t| !gone.contains(t)).collect::<Vec<_>>()).0;
            let t = traced(&m);
            assert!((t.length() / clean.length() - 1.0).abs() < 0.05, "{holes} holes: {:.0} of {:.0} mm", t.length(), clean.length());
        }
        // Flat spots of their own face group on the wall are none either; real cut ends are.
        let mut m = vessel(-1.0, 4.0);
        assert!(traced(&m).lines.len() == 1);
        for (g, t) in [300u32, 5000, 9000].into_iter().enumerate() {
            m.set_tri_group(t, g as i32 + 1);
        }
        assert_eq!(traced(&m).lines.len(), 1);
    }

    /// A model turned inside out, its largest piece open: its closed pieces are not cavities.
    #[test]
    fn a_model_inside_out_keeps_its_closed_pieces() {
        let mut m = primitives::tube_along(&(0..=90).map(|i| DVec3::new(2.0 * i as f64, 0.0, 0.0)).collect::<Vec<_>>(), &[4.0; 91], 24);
        let mut other = closed(&primitives::tube_along(&(0..=40).map(|i| DVec3::new(2.0 * i as f64, 40.0, 0.0)).collect::<Vec<_>>(), &[4.0; 41], 24));
        assert!(measure::volume(&other) > 0.0);
        m.append_mesh(&other, 0);
        assert_eq!(traced(&m).pieces, 2);
        m.reverse_orientation();
        assert_eq!(traced(&m).pieces, 2);
        // A cavity in it still is one.
        other = primitives::icosphere(2.0, 2);
        other.transform(|p| p * DVec3::new(8.0, 1.0, 1.0) + DVec3::X * 90.0);
        m.append_mesh(&other, 0);
        assert_eq!(traced(&m).pieces, 2);
    }

    /// A closed hairpin of radius 4 mm, its legs 100 mm long and `apart` between their axes,
    /// with a neck of 0.15 mm at the bend; and its length.
    fn hairpin(apart: f64) -> (Mesh, f64) {
        let bend = 0.5 * apart;
        let mut path: Vec<DVec3> = (0..200).map(|i| DVec3::new(0.5 * i as f64, -bend, 0.0)).collect();
        let n = (PI * bend / 0.5) as usize;
        path.extend((0..=n).map(|i| PI * i as f64 / n as f64).map(|a| DVec3::new(100.0 + bend * a.sin(), -bend * a.cos(), 0.0)));
        path.extend((0..200).rev().map(|i| DVec3::new(0.5 * i as f64, bend, 0.0)));
        let middle = 0.5 * (path.len() - 1) as f64;
        let radii: Vec<f64> = (0..path.len()).map(|i| (0.15 + (0.5 * (i as f64 - middle).abs() - 0.5).max(0.0)).min(4.0)).collect();
        (closed(&primitives::tube_along(&path, &radii, 24)), length(&path))
    }

    /// What lies past a neck is traced, or said to be missing, however near it lies to what was
    /// traced.
    #[test]
    fn a_vessel_beside_the_traced_one_is_not_taken_for_traced() {
        for apart in [8.3, 14.0, 24.0] {
            let (m, long) = hairpin(apart);
            let t = traced(&m);
            assert!(t.length() > 0.9 * long && t.length() < 1.05 * long && t.untraced < 0.05, "legs {apart} mm apart: {:.0} of {long:.0} mm, untraced {:.2}", t.length(), t.untraced);
        }
        // Many short stretches in a row: more than are traced are said.
        let path: Vec<DVec3> = (0..=1200).map(|i| DVec3::X * (0.5 * i as f64)).collect();
        let radii: Vec<f64> = path.iter().map(|p| (0.15 + ((p.x / 30.0 - (p.x / 30.0).round()).abs() * 30.0 - 0.5).max(0.0)).min(4.0)).collect();
        let t = traced(&closed(&primitives::tube_along(&path, &radii, 24)));
        assert!(t.untraced > 0.1 && t.why.is_some(), "{:.0} mm, untraced {:.2}", t.length(), t.untraced);
    }

    /// An open tube along x, `wide` across and `high`, its section turned by `turn`.
    fn flat(path: &[DVec3], wide: f64, high: f64, turn: f64) -> Mesh {
        let mut m = primitives::tube_along(path, &vec![0.5 * wide; path.len()], 64);
        let squash = |p: DVec3| DVec3::new(p.x, p.y, p.z * high / wide);
        m.transform(|p| DQuat::from_rotation_x(turn) * squash(p));
        m
    }

    /// The corners of a flattened vessel's section are no side branches of it.
    #[test]
    fn a_flattened_vessel_has_one_line() {
        let path: Vec<DVec3> = (0..=200).map(|i| DVec3::X * (0.5 * i as f64)).collect();
        for (wide, high) in [(8.0, 2.6), (8.0, 2.0), (10.0, 2.0), (8.0, 1.6)] {
            for turn in [0.0, 0.4, 0.8] {
                let open = flat(&path, wide, high, turn);
                for m in [closed(&open), open] {
                    let t = traced(&m);
                    assert!(t.lines.len() == 1 && (t.length() - 100.0).abs() < 2.0, "{high} mm high, turned {turn}: {:.0} mm in {} lines", t.length(), t.lines.len());
                }
            }
        }
    }

    /// Ends narrower than the vessel behind them, or cut slantwise, are ends.
    #[test]
    fn tapered_and_slanting_cuts_are_vessel_ends() {
        let path: Vec<DVec3> = (0..=200).map(|i| DVec3::X * (0.5 * i as f64)).collect();
        for slope in [0.0, 0.15, 0.3, 0.6, 1.0] {
            let radii: Vec<f64> = path.iter().map(|p| (2.0 + slope * p.x.min(100.0 - p.x)).min(5.0)).collect();
            let t = traced(&primitives::tube_along(&path, &radii, 32));
            assert!(t.lines.len() == 1 && (t.length() - 100.0).abs() < 1.0, "slope {slope}: {:.1} mm in {} lines", t.length(), t.lines.len());
        }
        for slant in [1.0, 1.5, 2.0] {
            let mut m = primitives::tube_along(&path, &[5.0; 201], 32);
            m.transform(|p| p + DVec3::X * (slant * p.y));
            let t = traced(&m);
            assert!(t.lines.len() == 1 && (t.length() - 100.0).abs() < 1.0, "slant {slant}: {:.1} mm in {} lines", t.length(), t.lines.len());
        }
    }

    /// A thin wavy vessel (`thin` mm in radius) through a sac of radius `sac`, and its length.
    fn with_sac(thin: f64, sac: f64, wave: f64) -> (Mesh, f64) {
        let path: Vec<DVec3> = (0..=640).map(|i| 0.25 * i as f64 - 80.0).map(|x| DVec3::new(x, 6.0 * (x / wave).sin() * ((x.abs() - sac) / 10.0).clamp(0.0, 1.0), 0.0)).collect();
        let radii: Vec<f64> = path.iter().map(|p| (sac * sac - p.x * p.x).max(thin * thin).sqrt()).collect();
        (primitives::tube_along(&path, &radii, 32), length(&path))
    }

    /// A large sac on a thin vessel does not make the grid too coarse for the vessel.
    #[test]
    fn a_thin_vessel_with_a_large_sac_is_traced_whole() {
        for (thin, sac, wave) in [(1.0, 10.0, 9.0), (1.0, 17.5, 7.0), (0.8, 15.0, 12.0)] {
            let (open, long) = with_sac(thin, sac, wave);
            let t = traced(&closed(&open));
            assert!(t.lines.len() == 1 && (t.length() / long - 1.0).abs() < 0.03 && t.untraced < 0.05, "{thin} mm with a sac of {sac}: {:.0} of {long:.0} mm in {} lines", t.length(), t.lines.len());
        }
    }

    /// The surface Make mesh gives a segment of voxels `v` mm wide: of all within `r` of the
    /// `lines` (a radius each), the wall `rough` mm in and out in patches three voxels wide.
    fn segmented(lines: &[(&[DVec3], f64)], v: f64, rough: f64) -> Mesh {
        let all = || lines.iter().flat_map(|(l, r)| l.iter().map(move |&p| (p, *r)));
        let (lo, hi) = all().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), (p, r)| (a.min(p - r), b.max(p + r)));
        let lo = lo - 3.0 * v - 2.0 * rough;
        let dims = ((hi + 2.0 * rough + 3.0 * v - lo) / v).ceil().to_array().map(|n| n as usize);
        let mut far = vec![f32::INFINITY; dims.iter().product()];
        let index = |x: usize, y: usize, z: usize| (z * dims[1] + y) * dims[0] + x;
        let noise = |p: [usize; 3]| {
            let mut h = (p[0] / 3) as u64 * 0x9e37_79b9 + (p[1] / 3) as u64 * 0x85eb_ca6b + (p[2] / 3) as u64 * 0xc2b2_ae35 + 1;
            for _ in 0..3 {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
            }
            (h >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0
        };
        for (p, r) in all() {
            let c = (p - lo) / v;
            let n = (r + rough) / v + 1.0;
            let span = |a: usize| (c[a] - n).max(0.0) as usize..((c[a] + n) as usize + 1).min(dims[a]);
            for z in span(2) {
                for y in span(1) {
                    for x in span(0) {
                        let d = (c.distance(DVec3::new(x as f64, y as f64, z as f64)) * v - r) as f32;
                        let f = &mut far[index(x, y, z)];
                        *f = f.min(d);
                    }
                }
            }
        }
        let data: Vec<u8> = (0..far.len()).map(|i| [i % dims[0], i / dims[0] % dims[1], i / dims[0] / dims[1]]).map(|p| ((far[index(p[0], p[1], p[2])] as f64) < rough * noise(p)) as u8).collect();
        let g = mm_volume::geometry::Geometry::from_axes([dims[0], dims[1], dims[2], 1], [v; 3], [DVec3::X, DVec3::Y, DVec3::Z], lo);
        let mut m = mm_segment::mask_to_mesh(&mm_segment::Mask { dims, data }, &g, &mm_segment::MeshParams::default(), None).unwrap();
        // (It is given in LPS.)
        m.transform(|p| DVec3::new(-p.x, -p.y, p.z));
        m
    }

    fn line(a: DVec3, b: DVec3) -> Vec<DVec3> {
        let n = (a.distance(b) * 4.0) as usize;
        (0..=n).map(|i| a.lerp(b, i as f64 / n as f64)).collect()
    }

    /// How much of `drawn`, mm, no line of the trace runs within `r` of.
    fn missing(t: &WholeCenterlines, drawn: &[DVec3], r: f64) -> f64 {
        let near = |p: DVec3| t.lines.iter().flat_map(|l| l.windows(2)).any(|w| {
            let d = w[1] - w[0];
            let k = ((p - w[0]).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
            p.distance(w[0] + d * k) < r
        });
        drawn.windows(2).filter(|w| !near(w[0])).map(|w| w[0].distance(w[1])).sum()
    }

    /// A vessel much thinner than the one it joins is traced up to it.
    #[test]
    fn thin_vessels_are_traced_up_to_the_wide_one_they_join() {
        let trunk = line(DVec3::ZERO, DVec3::X * 150.0);
        let side = |x: f64, way: DVec3, long: f64| line(DVec3::X * x, DVec3::X * x + way.normalize() * (4.0 + long));
        for r in [1.0, 1.3] {
            let sides = [side(30.0, DVec3::Y, 15.0), side(60.0, DVec3::new(0.7, -1.0, 0.0), 30.0), side(90.0, DVec3::Z, 45.0), side(120.0, DVec3::new(0.0, 1.0, -1.0), 20.0)];
            let all: Vec<(&[DVec3], f64)> = std::iter::once((&trunk[..], 4.0)).chain(sides.iter().map(|s| (&s[..], r))).collect();
            let t = traced(&segmented(&all, 0.5, 0.0));
            for s in &sides {
                let gone = missing(&t, s, 1.5);
                eprintln!("radius {r}: {gone:.1} mm of {:.0} missing", length(s));
                assert!(gone < 8.0, "radius {r}: {gone:.1} mm of {:.0} missing, {} lines", length(s), t.lines.len());
            }
            assert!(missing(&t, &trunk, 1.5) < 6.0 && t.untraced < 0.05, "{:.2}", t.untraced);
        }
    }

    /// Triangles gone from a rough wall, whose facets lie every way, are not vessel ends.
    #[test]
    fn holes_in_a_rough_wall_are_not_vessel_ends() {
        let path: Vec<DVec3> = (0..=600).map(|i| i as f64 / 600.0).map(|t| DVec3::new(LONG * t, 12.0 * (3.0 * t).sin(), 0.0)).collect();
        let whole = segmented(&[(&path, 4.0)], 0.5, 0.5);
        let clean = traced(&whole);
        let n = whole.triangle_count() as u32;
        for holes in [20u32, 100] {
            let gone: Vec<u32> = (0..holes).map(|i| (i * 7919 + 13) % n).collect();
            let t = traced(&whole.submesh(&whole.triangle_ids().filter(|t| !gone.contains(t)).collect::<Vec<_>>()).0);
            eprintln!("{holes} holes: {:.0} mm in {} lines; whole {:.0} in {}", t.length(), t.lines.len(), clean.length(), clean.lines.len());
            assert!((t.length() / clean.length() - 1.0).abs() < 0.06, "{holes} holes: {:.0} of {:.0} mm in {} lines", t.length(), clean.length(), t.lines.len());
        }
    }

    /// A very rough wall is thin in many places; that makes the trace neither slow nor bushy.
    #[test]
    fn a_very_rough_wall_gives_few_false_branches() {
        let path: Vec<DVec3> = (0..=600).map(|i| i as f64 / 600.0).map(|t| DVec3::new(LONG * t, 12.0 * (3.0 * t).sin(), 0.0)).collect();
        let m = segmented(&[(&path, 3.5)], 0.5, 1.2);
        let start = std::time::Instant::now();
        let t = traced(&m);
        eprintln!("rough: {} triangles, {:.0} of {:.0} mm in {} lines, untraced {:.2}, {:.1?}", m.triangle_count(), t.length(), length(&path), t.lines.len(), t.untraced, start.elapsed());
        assert!(missing(&t, &path, 2.5) < 8.0 && t.length() < 1.25 * length(&path), "{:.0} mm in {} lines", t.length(), t.lines.len());
    }

    /// A vessel in bits too small to trace is said to be missing.
    #[test]
    fn a_vessel_in_small_bits_is_said_to_be_missing() {
        let whole = line(DVec3::ZERO, DVec3::X * 180.0);
        let bits: Vec<Vec<DVec3>> = (0..8).map(|k| 20.0 * k as f64).map(|x| line(DVec3::new(x, 30.0, 0.0), DVec3::new(x + 3.0, 30.0, 0.0))).collect();
        let all: Vec<(&[DVec3], f64)> = std::iter::once((&whole[..], 3.0)).chain(bits.iter().map(|b| (&b[..], 2.0))).collect();
        let t = traced(&segmented(&all, 0.6, 0.0));
        assert!(t.pieces == 1 && t.untraced > 0.1 && t.why.as_ref().is_some_and(|w| w.contains("too small")), "{:.2} {:?}", t.untraced, t.why);
    }
}

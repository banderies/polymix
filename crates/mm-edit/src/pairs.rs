//! Landmark registration: the move and turn (and one scale) that lay points of one object on
//! their matches on another, least squares (Kabsch / Umeyama). For Point Pairs in the Mesh tab
//! and Match points in Segmentation.

use glam::{DMat3, DQuat, DVec3};

/// The least-squares fit of point pairs: `x ↦ scale · rotation · x + translation`.
#[derive(Clone, Debug, PartialEq)]
pub struct PairFit {
    pub rotation: DQuat,
    pub scale: f64,
    pub translation: DVec3,
    /// Turned as well as moved (three pairs or more, not in a line).
    pub turned: bool,
    /// How far each pair's points are apart after the fit, mm.
    pub residuals: Vec<f64>,
    pub rms: f64,
}

impl PairFit {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        self.rotation * x * self.scale + self.translation
    }

    pub fn invert(&self, y: DVec3) -> DVec3 {
        self.rotation.inverse() * ((y - self.translation) / self.scale)
    }
}

/// The fit taking `moving[k]` onto `fixed[k]` (the pairs both lists have), `None` with no
/// pair. With fewer than three pairs, or pairs in a line, only a move (no turn, no scale).
pub fn fit_pairs(moving: &[DVec3], fixed: &[DVec3], scale: bool) -> Option<PairFit> {
    let n = moving.len().min(fixed.len());
    if n == 0 {
        return None;
    }
    let (a, b) = (&moving[..n], &fixed[..n]);
    let ca = a.iter().sum::<DVec3>() / n as f64;
    let cb = b.iter().sum::<DVec3>() / n as f64;
    // The spread of the moving points: in a line when its second axis is next to nothing.
    let mut cov = [[0.0; 3]; 3];
    for p in a {
        let d = *p - ca;
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, c) in row.iter_mut().enumerate() {
                *c += d[i] * d[j];
            }
        }
    }
    let (vals, _) = mm_core::linalg::sym_eigen3(cov);
    let mut sorted = vals;
    sorted.sort_by(f64::total_cmp);
    let turned = n >= 3 && sorted[1] > 1e-9 * sorted[2].max(1e-300) && sorted[2] > 0.0;
    let (rotation, s) = if turned {
        let m = a.iter().zip(b).fold(DMat3::ZERO, |acc, (p, q)| {
            let (p, q) = (*p - ca, *q - cb);
            acc + DMat3::from_cols(q * p.x, q * p.y, q * p.z)
        });
        let r = DQuat::from_mat3(&mm_core::linalg::closest_rotation(m)).normalize();
        let s = if scale {
            let num: f64 = a.iter().zip(b).map(|(p, q)| (*q - cb).dot(r * (*p - ca))).sum();
            let den: f64 = a.iter().map(|p| (*p - ca).length_squared()).sum();
            if den > 0.0 && num > 0.0 { num / den } else { 1.0 }
        } else {
            1.0
        };
        (r, s)
    } else {
        (DQuat::IDENTITY, 1.0)
    };
    let mut f = PairFit { rotation, scale: s, translation: cb - rotation * ca * s, turned, residuals: Vec::new(), rms: 0.0 };
    f.residuals = a.iter().zip(b).map(|(p, q)| (f.apply(*p) - *q).length()).collect();
    f.rms = (f.residuals.iter().map(|r| r * r).sum::<f64>() / n as f64).sqrt();
    Some(f)
}

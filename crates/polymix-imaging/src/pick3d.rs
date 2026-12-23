//! What is seen under the pointer in the 3D view, and where: the point a click there goes to.
//! It follows the ray the picture was made with (`shaders/volume3d.wgsl`), sampled as the
//! picture is.

use crate::oblique::placed_value;
use crate::render3d::{Mode3d, Over, VolumeView3d, OPACITY, RATE};
use crate::slice_view::{LabelOverlay, ViewState};
use egui::{Pos2, Rect};
use glam::{DMat4, DVec3, DVec4};
use mm_volume::load::LoadedVolume;

/// A sample more see-through than this is not drawn (as in the shader).
const FAINTEST: f64 = 0.002;
/// The least a structure must add to a pixel to be seen there.
const SEEN: f64 = 0.05;
/// The share of a pixel that a structure in front of brighter or thicker ones must give for a
/// click to go to it: a bright vessel two voxels thick gives about twice that.
const SHARE: f64 = 0.1;
/// The part of the light of a body in front that something brighter behind it must give for a
/// click to go through to that.
const PART: f64 = 1.0 / 3.0;

/// What a click hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A shown segment (its label).
    Segment(u8),
    /// The surface at the threshold, or a face cut through it.
    Surface,
    /// The structure that gives the pixel most of what is seen (Volume).
    Opacity,
    /// The brightest value behind the pixel (MIP).
    Brightest,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picked {
    /// Voxel coordinates of the volume in the view.
    pub voxel: DVec3,
    pub hit: Hit,
    /// In the other scan, faded over this one.
    pub other: bool,
    /// How far from the camera it lies.
    pub depth_mm: f64,
}

/// A line of sight through a volume.
pub(crate) struct Ray {
    /// Voxel coordinates `a + d · t`, from `t0` to `t1`.
    pub a: DVec3,
    pub d: DVec3,
    pub t0: f64,
    pub t1: f64,
    /// It starts on a face cut through the volume.
    pub cap: bool,
}

impl Ray {
    fn at(&self, t: f64) -> DVec3 {
        self.a + self.d * t
    }
}

/// What is looked at: a volume with how it is shown, and where it lies (the view's world → its
/// own).
struct Scene<'a> {
    vol: &'a LoadedVolume,
    window: (f64, f64),
    /// Where its surface is, in its own units: an MRI's level says nothing about a CT.
    threshold: f64,
    labels: Option<&'a LabelOverlay<'a>>,
    placed: Option<DMat4>,
}

impl VolumeView3d {
    /// The line of sight through `p` in the view drawn in `rect`, where it passes through `vol`
    /// (placed as [`Self::uniforms_from`] has it) on the inner side of every one of `planes`
    /// (in the view's world: kept where `n · x + w` is not negative).
    pub(crate) fn ray(&self, vol: &LoadedVolume, viewed: &LoadedVolume, placed: Option<DMat4>, planes: &[DVec4], rect: Rect, p: Pos2) -> Option<Ray> {
        let camera = self.camera(viewed);
        let (eye, target, up, fov) = camera;
        let (near, far) = self.depths(&camera, placed, vol);
        let (eye, target) = (eye.as_dvec3(), target.as_dvec3());
        let forward = (target - eye).normalize();
        let right = forward.cross(up.as_dvec3()).normalize();
        let high = (fov as f64 * 0.5).tan();
        let wide = high * (rect.width() / rect.height().max(1.0)).max(1e-3) as f64;
        let x = ((p.x - rect.min.x) / rect.width().max(1.0) * 2.0 - 1.0) as f64;
        let y = (1.0 - (p.y - rect.min.y) / rect.height().max(1.0) * 2.0) as f64;
        // (A millimetre along it is one towards the target.)
        let towards = forward + right * (x * wide) + right.cross(forward) * (y * high);
        let (from, to) = (eye + towards * near as f64, eye + towards * far as f64);
        let to_voxel = vol.geometry.matrix().inverse() * placed.unwrap_or(DMat4::IDENTITY);
        let a = to_voxel.transform_point3(from);
        let d = to_voxel.transform_point3(to) - a;
        let (mut t0, mut t1) = (0f64, 1f64);
        for k in 0..3 {
            let (lo, hi) = (-0.5, vol.dims[k] as f64 - 0.5);
            if d[k].abs() < 1e-12 {
                if a[k] < lo || a[k] > hi {
                    return None;
                }
                continue;
            }
            let (u, v) = ((lo - a[k]) / d[k], (hi - a[k]) / d[k]);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
        }
        let (t0, t1, cap) = crate::crop3d::clip_span(&crate::crop3d::cutting(planes, vol, placed), from, to, t0, t1)?;
        Some(Ray { a, d, t0, t1, cap })
    }

    /// What is seen at `p` in the view drawn in `rect`: a shown segment before the image; the
    /// image as the mode shows it. With another scan faded over this one, the one that shows
    /// more is looked at first; what is found there is given in this one's voxel coordinates.
    pub fn pick_at(&self, vol: &LoadedVolume, state: &ViewState, labels: Option<&LabelOverlay>, over: Option<&Over>, rect: Rect, p: Pos2) -> Option<Picked> {
        let planes = self.crop.planes(vol, state);
        let own = Scene { vol, window: state.window, threshold: self.threshold.unwrap_or(state.window.0), labels, placed: None };
        let other = over.filter(|o| o.opacity > 0.0).map(|o| (Scene { vol: o.volume, window: o.window, threshold: o.view.threshold.unwrap_or(o.window.0), labels: o.labels.as_ref(), placed: Some(o.to_world) }, o.opacity));
        let look = |s: &Scene| {
            let ray = self.ray(s.vol, vol, s.placed, &planes, rect, p)?;
            let (t, hit) = self.along(s, &ray)?;
            let world = s.vol.geometry.world(ray.at(t));
            let world = s.placed.map_or(world, |m| m.inverse().transform_point3(world));
            let voxel = vol.geometry.matrix().inverse().transform_point3(world);
            Some(Picked { voxel, hit, other: s.placed.is_some(), depth_mm: world.distance(self.camera(vol).0.as_dvec3()) })
        };
        match other {
            Some((o, share)) if share >= 1.0 => look(&o),
            Some((o, share)) if share >= 0.5 => look(&o).or_else(|| look(&own)),
            Some((o, _)) => look(&own).or_else(|| look(&o)),
            None => look(&own),
        }
    }

    /// The first place along `ray` where what the pixel shows of `s` lies.
    fn along(&self, s: &Scene, ray: &Ray) -> Option<(f64, Hit)> {
        let vol = s.vol;
        let n = ((ray.t1 - ray.t0) * ray.d.length() * RATE as f64).ceil().max(1.0) as usize;
        let dt = (ray.t1 - ray.t0) / n as f64;
        let labels = s.labels.filter(|l| self.show_labels && l.labels.len() == vol.voxel_count());
        let segment = |x: DVec3| {
            let l = labels?;
            let [i, j, k] = [0, 1, 2].map(|a| x[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
            let id = l.labels[vol.index(i, j, k)];
            (id != 0 && l.colours.get(id as usize).is_some_and(|c| c.a() > 0)).then_some(id)
        };
        let value = |t: f64| placed_value(vol, ray.at(t), true) as f64;
        let (lo, hi) = (s.window.0 - s.window.1 * 0.5, s.window.0 + s.window.1 * 0.5);
        let grey = |v: f64| {
            let g = ((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0);
            if vol.invert { 1.0 - g } else { g }
        };
        let mut brightest: Option<(f64, f64)> = None;
        let mut volume = Through::default();
        for k in 0..n {
            let t = ray.t0 + (k as f64 + 0.5) * dt;
            if let Some(id) = segment(ray.at(t)) {
                // (Not one the image in front leaves nothing of.)
                if 1.0 - volume.seen >= SEEN {
                    return Some((if k == 0 && ray.cap { ray.t0 } else { t }, Hit::Segment(id)));
                }
            }
            let v = value(t);
            if v.is_nan() {
                volume.add(t, 0.0, 0.0);
                continue;
            }
            match self.mode {
                Mode3d::Mip => {
                    if brightest.is_none_or(|(m, _)| v > m) {
                        brightest = Some((v, t));
                    }
                }
                Mode3d::Volume => {
                    let g = grey(v);
                    volume.add(t, g, (g * g * (OPACITY * self.opacity / RATE) as f64).clamp(0.0, 1.0));
                    if volume.seen > 0.98 {
                        break;
                    }
                }
                Mode3d::Surface if v >= s.threshold => {
                    if k == 0 {
                        return Some((ray.t0, Hit::Surface));
                    }
                    // Between the last sample before it and this one.
                    let (mut out, mut inside) = (t - dt, t);
                    for _ in 0..12 {
                        let m = 0.5 * (out + inside);
                        if value(m) >= s.threshold { inside = m } else { out = m }
                    }
                    return Some((inside, Hit::Surface));
                }
                Mode3d::Surface => {}
            }
        }
        match self.mode {
            Mode3d::Mip => brightest.map(|(_, t)| (t, Hit::Brightest)),
            Mode3d::Volume => volume.best().map(|t| (t, Hit::Opacity)),
            Mode3d::Surface => None,
        }
    }
}

/// What a Volume ray goes through: of each sample its place, its grey level (0: not drawn) and
/// how much of the pixel it gives.
#[derive(Default)]
struct Through {
    /// How much of the pixel is covered so far.
    seen: f64,
    samples: Vec<(f64, f64, f64)>,
}

impl Through {
    fn add(&mut self, t: f64, grey: f64, opacity: f64) {
        let (grey, opacity) = if opacity <= FAINTEST { (0.0, 0.0) } else { (grey, opacity) };
        let gives = (1.0 - self.seen) * opacity;
        self.seen += gives;
        self.samples.push((t, grey, gives));
    }

    /// Where the structure starts that a click means. Structures are what stands out from the
    /// haze along the ray (an image's noise too: there is a lot of it before a vessel, bright in
    /// places): brighter than halfway between it and the brightest. Of them it is the first that
    /// gives a fair share of the pixel, or else the one that gives most; when they give next to
    /// nothing, what is less bright is looked at. But a body in front of it, with nothing drawn
    /// between them, that gives far more light than it is what is seen there.
    fn best(&self) -> Option<f64> {
        if self.seen < SEEN { None } else { best_of(&self.samples) }
    }
}

/// Samples of a ray, as [`Through::samples`].
type Samples = [(f64, f64, f64)];

/// [`Through::best`] of a part of the ray.
fn best_of(samples: &Samples) -> Option<f64> {
    let gives = |s: &Samples| s.iter().map(|s| s.2).sum::<f64>();
    let light = |s: &Samples| s.iter().map(|s| s.1 * s.2).sum::<f64>();
    let mut below = f64::INFINITY;
    loop {
        let peak = samples.iter().map(|s| s.1).filter(|g| *g < below).fold(0.0, f64::max);
        if peak <= 0.0 {
            // No structure: the place that gives most.
            return samples.iter().max_by(|a, b| a.2.total_cmp(&b.2)).map(|s| s.0);
        }
        let haze: Vec<f64> = samples.iter().map(|s| s.1).filter(|g| *g > 0.0 && *g < 0.5 * peak).collect();
        let level = 0.5 * (peak + haze.iter().sum::<f64>() / haze.len().max(1) as f64);
        let structures: Vec<&Samples> = samples.split(|s| s.1 < level).filter(|s| !s.is_empty()).collect();
        let most = *structures.iter().max_by(|a, b| gives(a).total_cmp(&gives(b)))?;
        if gives(most) < SEEN {
            below = level;
            continue;
        }
        let found = *structures.iter().find(|s| gives(s) >= SHARE).unwrap_or(&most);
        let start = samples.iter().position(|s| s.0 == found[0].0)?;
        // What lies apart in front of the body it is in.
        let body = samples[..start].iter().rposition(|s| s.1 <= 0.0).unwrap_or(0);
        let front = samples[..body].split(|s| s.1 <= 0.0).max_by(|a, b| light(a).total_cmp(&light(b))).filter(|f| light(found) < PART * light(f));
        let Some(end) = front.and_then(|f| samples.iter().position(|s| s.0 == f[f.len() - 1].0)) else { return Some(found[0].0) };
        return best_of(&samples[..=end]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{vec2, Color32};
    use mm_volume::geometry::Geometry;
    use std::sync::Arc;

    const RECT: Rect = Rect { min: Pos2 { x: 30.0, y: 20.0 }, max: Pos2 { x: 430.0, y: 320.0 } };

    /// A volume of 1 mm voxels whose values are `f` of their place, looked at from in front (the
    /// camera towards −A), window 0 to 100.
    fn scene(dims: [usize; 3], f: impl Fn(DVec3) -> f64) -> (LoadedVolume, ViewState, VolumeView3d) {
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let at = |k: usize| DVec3::new((k % dims[0]) as f64, (k / dims[0] % dims[1]) as f64, (k / (dims[0] * dims[1])) as f64);
        let values = (0..dims.iter().product()).map(|k| f(at(k)) as f32).collect();
        let vol = LoadedVolume::from_values("t", dims, values, g);
        let mut state = ViewState::new(&vol);
        state.window = (50.0, 100.0);
        let mut view = VolumeView3d::new();
        view.set_aim(0.0, 0.0, 1.0);
        (vol, state, view)
    }

    fn pick(s: &(LoadedVolume, ViewState, VolumeView3d), labels: Option<&LabelOverlay>, p: Pos2) -> Option<Picked> {
        s.2.pick_at(&s.0, &s.1, labels, None, RECT, p)
    }

    /// Between `lo` and `hi` along A.
    fn slab(y: f64, lo: f64, hi: f64) -> bool {
        y >= lo - 0.01 && y <= hi + 0.01
    }

    #[test]
    fn volume_goes_to_a_small_vessel_in_front_of_a_thick_bright_one() {
        // (From in front: the tube at A 28 to 30, then nothing, then bone behind.)
        for (tube, bone) in [(100.0, 100.0), (70.0, 100.0), (100.0, 60.0)] {
            let s = scene([32, 40, 32], |p| if slab(p.y, 28.0, 30.0) && (p.x - 15.0).abs() < 2.5 { tube } else if p.y <= 16.0 { bone } else { 0.0 });
            let hit = pick(&s, None, RECT.center()).expect("the tube");
            assert!(hit.voxel.y > 27.0 && hit.voxel.y < 31.5, "{tube} before {bone}: {hit:?}");
            assert_eq!(hit.hit, Hit::Opacity);
            // Beside it: the bone.
            let beside = s.2.project(&s.0, RECT, DVec3::new(26.0, 16.0, 16.0)).unwrap();
            let hit = pick(&s, None, beside).expect("the bone");
            assert!((hit.voxel.y - 16.5).abs() < 1.2, "{hit:?}");
        }
    }

    #[test]
    fn volume_passes_through_what_is_not_drawn_and_through_haze() {
        // Tissue too see-through to be drawn (grey 0.15), and one just visible (0.2), up to the
        // vessel itself.
        for haze in [15.0, 20.0] {
            let s = scene([32, 220, 32], |p| if slab(p.y, 40.0, 46.0) { 100.0 } else if p.y > 46.0 { haze } else { 0.0 });
            let hit = pick(&s, None, RECT.center()).expect("the vessel");
            assert!((hit.voxel.y - 46.5).abs() < 1.5, "through {haze}: {hit:?}");
        }
        // Nothing but what is not drawn: nothing.
        let s = scene([32, 60, 32], |_| 15.0);
        assert_eq!(pick(&s, None, RECT.center()), None);
        // The opacity setting decides that, as in the picture.
        let mut s = scene([32, 60, 32], |p| if slab(p.y, 20.0, 22.0) { 40.0 } else { 0.0 });
        s.2.opacity = 5.0;
        assert!(pick(&s, None, RECT.center()).is_some());
        s.2.opacity = 0.2;
        assert_eq!(pick(&s, None, RECT.center()), None);
    }

    /// As in a real image at its automatic window: noise that is drawn all the way to the vessel,
    /// in places as bright as half of it, and gives the pixel more than the vessel does.
    #[test]
    fn volume_goes_to_the_vessel_through_the_noise_before_it() {
        for seed in 0..12 {
            let noise = |p: DVec3| {
                let h = (p.x * 12.9898 + p.y * 78.233 + p.z * 37.719 + seed as f64).sin() * 43758.5453;
                75.0 * h.rem_euclid(1.0)
            };
            let s = scene([32, 100, 32], |p| if (p.y - 40.0).hypot(p.x - 15.0) < 5.0 { 300.0 } else { noise(p) });
            let hit = pick(&s, None, RECT.center()).expect("the vessel");
            assert!((hit.voxel.y - 45.0).abs() < 1.5, "{seed}: {hit:?}");
            // Beside it there is only noise: somewhere in that.
            let beside = s.2.project(&s.0, RECT, DVec3::new(27.0, 40.0, 16.0)).unwrap();
            assert_eq!(pick(&s, None, beside).expect("noise").hit, Hit::Opacity);
        }
    }

    /// Something very bright behind, of which next to nothing is seen, is not what is clicked.
    #[test]
    fn volume_stays_at_what_hides_something_brighter() {
        let s = scene([32, 160, 32], |p| if slab(p.y, 20.0, 150.0) { 45.0 } else if slab(p.y, 4.0, 6.0) { 100.0 } else { 0.0 });
        let hit = pick(&s, None, RECT.center()).unwrap();
        assert!((hit.voxel.y - 150.5).abs() < 1.5, "{hit:?}");
    }

    /// Two bodies one behind the other with nothing between them, a bright vessel in the rear one:
    /// a stripe in the picture, and most of what is seen is the front one. Where the vessel is
    /// most of what is seen, through a thin one in front, it is what is clicked.
    #[test]
    fn volume_stays_at_a_body_apart_from_the_brighter_vessel_behind_it() {
        let behind = |front: f64, grain: f64| {
            let s = scene([32, 160, 32], |p| {
                let h = (p.x * 12.9898 + p.y * 78.233 + p.z * 37.719).sin() * 43758.5453;
                let grain = grain * (h.rem_euclid(1.0) - 0.5);
                if slab(p.y, 24.0, 30.0) { 100.0 } else if slab(p.y, 10.0, 60.0) || slab(p.y, 140.0 - front, 140.0) { 45.0 + grain } else { 0.0 }
            });
            pick(&s, None, RECT.center()).unwrap().voxel.y
        };
        for grain in [0.0, 12.0] {
            for thick in [60.0, 50.0] {
                let y = behind(thick, grain);
                assert!((y - 140.5).abs() < 1.5, "{thick} thick, grain {grain}: {y}");
            }
            let y = behind(2.0, grain);
            assert!((y - 30.5).abs() < 1.5, "a thin one, grain {grain}: {y}");
        }
    }

    #[test]
    fn surface_is_found_between_the_voxels_and_mip_at_the_brightest() {
        // Rising by 4 a voxel towards the back, from A 39 to 0.
        let mut s = scene([32, 40, 32], |p| (39.0 - p.y) * 4.0);
        s.2.mode = Mode3d::Surface;
        for threshold in [30.0, 61.0, 99.5] {
            s.2.threshold = Some(threshold);
            let hit = pick(&s, None, RECT.center()).unwrap();
            assert!((hit.voxel.y - (39.0 - threshold / 4.0)).abs() < 0.05 && hit.hit == Hit::Surface, "{hit:?}");
            // (As far away as the camera is.)
            let from = s.2.camera(&s.0).0.as_dvec3().distance(hit.voxel);
            assert!((hit.depth_mm - from).abs() < 1e-3);
        }
        // Without one of its own: the window's centre.
        s.2.threshold = None;
        assert!((pick(&s, None, RECT.center()).unwrap().voxel.y - 26.5).abs() < 0.05);
        s.2.mode = Mode3d::Mip;
        let s = (s.0, s.1, s.2);
        assert!(pick(&s, None, RECT.center()).unwrap().voxel.y < 0.8);
        assert_eq!(pick(&s, None, RECT.min + vec2(1.0, 1.0)), None);
    }

    #[test]
    fn an_inverted_image_is_picked_as_it_looks() {
        // Dark on bright, shown bright on dark.
        let mut s = scene([32, 40, 32], |p| if slab(p.y, 20.0, 25.0) { 0.0 } else { 100.0 });
        s.0.invert = true;
        let hit = pick(&s, None, RECT.center()).unwrap();
        assert!((hit.voxel.y - 25.3).abs() < 1.2, "{hit:?}");
    }

    #[test]
    fn what_is_picked_lies_under_the_pointer_in_every_mode() {
        let mut s = scene([40, 40, 40], |p| if p.distance(DVec3::splat(19.5)) < 14.0 { 100.0 } else { 0.0 });
        s.2.set_aim(0.7, 0.4, 1.8);
        for mode in Mode3d::ALL {
            s.2.mode = mode;
            for by in [vec2(0.0, 0.0), vec2(60.0, -35.0), vec2(-80.0, 20.0)] {
                let p = RECT.center() + by;
                let hit = pick(&s, None, p).unwrap();
                assert!(s.2.project(&s.0, RECT, hit.voxel).unwrap().distance(p) < 0.5, "{mode:?}");
            }
        }
    }

    #[test]
    fn segments_first_unless_hidden_from_sight() {
        let mut s = scene([32, 40, 32], |p| if slab(p.y, 30.0, 34.0) { 60.0 } else { 0.0 });
        let labels: Vec<u8> = (0..32 * 40 * 32).map(|k| if k / 32 % 40 < 16 { 3 } else { 0 }).collect();
        let mut colours = vec![Color32::RED; 4];
        let shown = LabelOverlay { labels: &labels, colours: &colours, opacity: 1.0, version: 1 };
        for mode in Mode3d::ALL {
            s.2.mode = mode;
            let hit = pick(&s, Some(&shown), RECT.center()).unwrap();
            // (A surface in front hides it.)
            let want = if mode == Mode3d::Surface { Hit::Surface } else { Hit::Segment(3) };
            assert_eq!(hit.hit, want, "{mode:?}");
        }
        s.2.mode = Mode3d::Volume;
        s.2.opacity = 5.0;
        s.1.window = (30.0, 60.0);
        assert_eq!(pick(&s, Some(&shown), RECT.center()).unwrap().hit, Hit::Opacity, "nothing is left of it behind that");
        s.2.opacity = 1.0;
        s.2.show_labels = false;
        assert_eq!(pick(&s, Some(&shown), RECT.center()).unwrap().hit, Hit::Opacity);
        s.2.show_labels = true;
        colours[3] = Color32::TRANSPARENT;
        let hidden = LabelOverlay { labels: &labels, colours: &colours, opacity: 1.0, version: 1 };
        assert_eq!(pick(&s, Some(&hidden), RECT.center()).unwrap().hit, Hit::Opacity);
    }

    /// With the other scan over this one, the one that shows more is picked, where it is placed.
    #[test]
    fn the_scan_that_shows_more_is_picked() {
        let s = scene([32, 40, 32], |p| if slab(p.y, 28.0, 32.0) { 100.0 } else { 0.0 });
        let (other, _, mut view) = scene([32, 40, 32], |p| if slab(p.y, 10.0, 14.0) { 1000.0 } else { 0.0 });
        let other = Arc::new(other);
        // This one's world → the other's: 3 mm further forward here than there, and turned.
        let to_world = DMat4::from_rotation_z(0.1) * DMat4::from_translation(DVec3::new(0.0, -3.0, 0.0));
        let mut look = |opacity: f32| {
            let over = Over { view: &mut view, volume: &other, window: (500.0, 1000.0), labels: None, to_world, opacity };
            s.2.pick_at(&s.0, &s.1, None, Some(&over), RECT, RECT.center()).map(|h| h.voxel)
        };
        for opacity in [0.0, 0.2] {
            assert!((look(opacity).unwrap().y - 32.5).abs() < 1.0);
        }
        for opacity in [0.5, 0.8, 1.0] {
            let there = to_world.transform_point3(look(opacity).unwrap());
            assert!((there.y - 14.5).abs() < 1.0, "{there}");
        }
        // Where the one has nothing, the other is taken while it shows at all.
        let mut dim = |opacity: f32| {
            let over = Over { view: &mut view, volume: &other, window: (5000.0, 10.0), labels: None, to_world, opacity };
            s.2.pick_at(&s.0, &s.1, None, Some(&over), RECT, RECT.center()).is_some()
        };
        assert!(dim(0.8) && !dim(1.0));
    }

    /// Each scan's surface is at its own level, as it is drawn: a threshold in MRI units means
    /// nothing in a CT.
    #[test]
    fn the_other_scans_surface_is_at_its_own_threshold() {
        // Both rise towards the back, the other one ten times as steeply.
        let mut s = scene([32, 40, 32], |p| (39.0 - p.y) * 4.0);
        let (other, _, mut view) = scene([32, 40, 32], |p| (39.0 - p.y) * 40.0);
        let other = Arc::new(other);
        s.2.mode = Mode3d::Surface;
        let mut surface = |own: Option<f64>, theirs: Option<f64>, opacity: f32| {
            s.2.threshold = own;
            view.threshold = theirs;
            let over = Over { view: &mut view, volume: &other, window: (1000.0, 2000.0), labels: None, to_world: DMat4::IDENTITY, opacity };
            s.2.pick_at(&s.0, &s.1, None, Some(&over), RECT, RECT.center()).unwrap().voxel.y
        };
        for own in [None, Some(20.0), Some(100.0)] {
            assert!((surface(own, Some(600.0), 0.8) - 24.0).abs() < 0.05);
            assert!((surface(own, None, 0.8) - 14.0).abs() < 0.05, "its window's centre");
        }
        assert!((surface(Some(20.0), Some(600.0), 0.2) - 34.0).abs() < 0.05);
    }

    #[test]
    fn planes_cut_the_line_of_sight() {
        let s = scene([32, 40, 32], |_| 100.0);
        let ray = |planes: &[DVec4]| s.2.ray(&s.0, &s.0, None, planes, RECT, RECT.center());
        let whole = ray(&[]).unwrap();
        assert!(!whole.cap && (whole.at(whole.t0).y - 39.5).abs() < 1e-6 && (whole.at(whole.t1).y + 0.5).abs() < 1e-6);
        // Only what lies behind A 20.
        let behind = DVec3::NEG_Y.extend(20.0);
        let cut = ray(&[behind]).unwrap();
        assert!(cut.cap && (cut.at(cut.t0).y - 20.0).abs() < 1e-6 && cut.t1 == whole.t1);
        // And in front of A 10.
        let cut = ray(&[behind, DVec3::Y.extend(-10.0)]).unwrap();
        assert!((cut.at(cut.t1).y - 10.0).abs() < 1e-6);
        // Nothing left.
        assert!(ray(&[DVec3::Y.extend(-50.0)]).is_none());
        assert!(ray(&[behind, DVec3::Y.extend(-30.0)]).is_none());
        // A plane in front of the volume cuts nothing, and makes no face.
        assert!(!ray(&[DVec3::NEG_Y.extend(45.0)]).unwrap().cap);
    }
}

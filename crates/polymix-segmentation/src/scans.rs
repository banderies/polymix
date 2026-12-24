//! Two scans in Volumes: a second scan (e.g. a cone-beam CT beside a T1 post-contrast MRI)
//! opened beside the first, each with its own segmentation, views and centerline. One is in the
//! views and edited at a time; the other is shown over it where the placement puts it, and a
//! slider in the views' bottom left corner fades from one scan to the other. Or both have views
//! of their own, side by side ([`crate::pair`]).
//!
//! The placement is scan 2's world → scan 1's (RAS mm). It is set by hand (turns and shifts in
//! the panel, or the Move tool's drags in the slice views) and by registering: the scans'
//! segments to each other ([`mm_image::register_segments`]: the lumen segmented in each is the
//! same shape), their centerlines ([`crate::lines`]), the images themselves or matched points
//! ([`crate::images`]). Save writes it as an ITK transform (fixed: scan 1), as Browser → Register does.

use polymix_imaging::image_ref::{ImageKey, ImageRef};
use crate::effects::{Effect, Histogram, Outcome, Settings};
use crate::segmentation::{Masking, Segmentation};
use crate::{compare, vessels, Loading, OverlayKey, OverlayLoad, Running, Seeded, SegmentationWorkspace, Source, PLANES};
use egui::RichText;
use glam::{DMat3, DMat4, DVec3};
use mm_image::{ImageParams, Measure, Motion, ScanSegment, SegmentParams, SegmentRegistration, SurfaceFit};
use mm_segment::Mask;
use mm_volume::load::LoadedVolume;
use mm_volume::model::Volume;
use polymix_imaging::{ColourMap, Compare, Fusion, SliceView, ViewState, VolumeView3d};
use polymix_workspace::file_dialog;
use polymix_workspace::jobs::{with_progress, Job};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;

const SAVE_TFM: &str = "segmentation.scans.save";
const LOAD_TFM: &str = "segmentation.scans.load";
/// Placements kept for Undo.
const HISTORY: usize = 100;

/// What a scan has of its own: swapped with the workspace's fields when the other scan is
/// brought into the views ([`SegmentationWorkspace::switch_scan`]).
pub(crate) struct Scan {
    pub source: Option<Source>,
    pub volume: Option<Arc<LoadedVolume>>,
    pub error: Option<String>,
    pub state: Option<ViewState>,
    pub views: [SliceView; 3],
    pub view3d: VolumeView3d,
    pub seg: Option<Segmentation>,
    pub hist: Option<Histogram>,
    pub settings: Option<Settings>,
    pub masking: Masking,
    pub overlay: (Option<OverlayKey>, u64),
    pub stats: Option<(u64, Vec<(u8, mm_segment::SegmentStats)>)>,
    pub vessels: vessels::Vessels,
    pub compare: compare::Compare,
    pub measure: polymix_imaging::Measurements,
    pub overlay_choices: Vec<(Volume, String)>,
    /// The Overlay menu's image being read for it: it lands here, whichever scan is in the views.
    pub fusion_job: Option<OverlayLoad>,
    /// Work in progress on it: points placed, a shape half drawn, regions grown, and the effect
    /// they were made for (with another in use when the scan comes back, they are dropped).
    pub markers: Vec<DVec3>,
    pub sketch: Option<crate::sketch::Sketch>,
    pub seeded: Option<Seeded>,
    pub local: Option<crate::sketch::LocalRegion>,
    pub grow: Option<crate::drag::Reach>,
    pub part: Option<crate::drag::Reach>,
    pub made_for: Option<Effect>,
}

impl Scan {
    fn empty() -> Self {
        Self {
            source: None,
            volume: None,
            error: None,
            state: None,
            views: PLANES.map(SliceView::new),
            view3d: VolumeView3d::new(),
            seg: None,
            hist: None,
            settings: None,
            masking: Masking::default(),
            overlay: (None, 0),
            stats: None,
            vessels: vessels::Vessels::default(),
            compare: compare::Compare::default(),
            measure: polymix_imaging::Measurements::default(),
            overlay_choices: Vec::new(),
            fusion_job: None,
            markers: Vec::new(),
            sketch: None,
            seeded: None,
            local: None,
            grow: None,
            part: None,
            made_for: None,
        }
    }

    /// A scan just read, with an empty segmentation.
    pub(crate) fn loaded(vol: LoadedVolume, source: Source) -> Self {
        let hist = Histogram::of(&vol, 256);
        Self {
            source: Some(source),
            seg: Some(Segmentation::new(vol.dims)),
            settings: Some(Settings::for_volume(&vol, &hist)),
            hist: Some(hist),
            state: Some(ViewState::new(&vol)),
            volume: Some(Arc::new(vol)),
            ..Self::empty()
        }
    }

    pub(crate) fn label(&self) -> String {
        self.source.as_ref().map_or_else(|| "the other scan".into(), |s| s.label.clone())
    }
}

/// Which of a scan's segments its registration uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Pick {
    /// Every visible segment together.
    #[default]
    Visible,
    Label(u8),
}

impl Pick {
    pub fn key(self) -> String {
        match self {
            Pick::Visible => "visible".into(),
            Pick::Label(l) => l.to_string(),
        }
    }

    /// The voxels it takes from `seg`.
    pub(crate) fn mask(self, seg: &Segmentation) -> Mask {
        let mut take = [false; 256];
        match self {
            Pick::Visible => seg.segments.iter().filter(|s| s.visible).for_each(|s| take[s.label as usize] = true),
            Pick::Label(l) => take[l as usize] = true,
        }
        Mask { dims: seg.dims, data: seg.labels.par_iter().map(|&l| take[l as usize] as u8).collect() }
    }

    fn label(self, seg: Option<&Segmentation>) -> String {
        match self {
            Pick::Visible => "Visible segments".into(),
            Pick::Label(l) => seg.and_then(|s| s.index_of(l).map(|k| s.segments[k].name.clone())).unwrap_or_else(|| format!("label {l} (gone)")),
        }
    }
}

/// How the other scan is shown over the one in the views (kept while the overlay is rebuilt
/// each frame), in terms of the scans: `fade` 0 is scan 1 alone, 1 scan 2 alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Look {
    pub fade: f32,
    pub compare: Compare,
    pub wipe: f32,
    /// Toggle: scan 2 is the one shown.
    pub showing_second: bool,
    pub colour_map: ColourMap,
}

impl Look {
    /// As `f`, the other scan over the one in the views, has it (`second`: scan 2 is in them).
    pub(crate) fn set(&mut self, f: &Fusion, second: bool) {
        self.fade = if second { 1.0 - f.opacity } else { f.opacity };
        self.compare = f.compare;
        self.wipe = f.wipe;
        self.showing_second = f.showing != second;
        self.colour_map = f.colour_map;
    }
}

/// How much of the second image shows (0–1).
pub(crate) fn shows(f: &Fusion) -> f32 {
    match f.compare {
        Compare::Blend => f.opacity,
        Compare::Wipe => 0.5,
        Compare::Toggle => f.showing as u8 as f32,
    }
}

/// The second scan, where it lies on the first, and how the two are shown.
pub(crate) struct Scans {
    /// The scan not in the views (scan 2 while scan 1 is edited, and the other way round).
    pub other: Option<Box<Scan>>,
    /// Scan 2 is the one in the views.
    pub editing_second: bool,
    /// That is so only for now: the scan not in use is lent to the workspace
    /// ([`SegmentationWorkspace::on_side`]).
    pub lent: bool,
    /// Scan 2 being read.
    pub loading: Option<(Loading, Source)>,
    /// Scan 2's world → scan 1's (RAS mm).
    pub pose: DMat4,
    pub undo: Vec<DMat4>,
    pub redo: Vec<DMat4>,
    /// A drag or a field of the panel is changing the placement (one undo step for it).
    pub adjusting: bool,
    /// The other scan is shown over this one.
    pub show: bool,
    pub look: Look,
    /// The slice views' left button moves the other scan (⇧: turns it about the crosshair).
    pub move_tool: bool,
    /// The Move tool's drag: the view and where the pointer was (world mm of the scan in the
    /// views).
    pub drag: Option<(usize, DVec3)>,
    pub motion: Motion,
    /// Translations tried first: ± this many mm (0: refine from the placement as it is).
    pub search_mm: f64,
    /// The segments each scan registers with (scan 1, scan 2).
    pub pick: [Pick; 2],
    /// The last registration's surface fits (before, after) and the placement measured at.
    pub fit: Option<(Option<SurfaceFit>, SurfaceFit, DMat4)>,
    /// Register by centerlines: its settings, and the last one's fits.
    pub line_params: mm_edit::CurveParams,
    pub line_fits: Option<crate::lines::LineFits>,
    /// Register by images: the measure, and its settings (the motion is `motion`).
    pub measure: Measure,
    pub image_params: ImageParams,
    /// The placements found, whichever way, oldest first (or ranked, by every method), and the
    /// methods the last try of every one left out.
    pub tries: Vec<crate::images::Tried>,
    pub left_out: Vec<String>,
    /// Matched landmarks (scan 1's, scan 2's), each in its scan's world (RAS mm).
    pub points: [Vec<DVec3>; 2],
    /// Images that can be opened as scan 2 (asked of the Browser workspace as the menu opens):
    /// the volume, its label, where images made from it are saved, and whether it is scan 1's
    /// patient's.
    pub choices: Vec<(Volume, String, Option<PathBuf>, bool)>,
    pub wants_choices: bool,
    pub menu_open: bool,
    /// Close was clicked once with scan 2's segments edited (a second click closes).
    pub close_armed: bool,
    /// Scan 2's meshes (and the image slices shown with them in the Mesh tab, and meshes sent
    /// back from it) are placed on scan 1 as the scans are placed: the Mesh tab's space is
    /// scan 1's.
    pub meshes_on_first: bool,
    /// The scans shown side by side.
    pub pair: crate::pair::Pair,
    /// Two scans the Viewer tab asked for, until they are open.
    pub asked: Option<AskedPair>,
}

/// Two scans to be opened, the second placed on the first.
pub(crate) struct AskedPair {
    first: Arc<Volume>,
    second: ImageRef,
    /// The second's world → the first's.
    pose: DMat4,
}

impl Default for Scans {
    fn default() -> Self {
        Self {
            other: None,
            editing_second: false,
            lent: false,
            loading: None,
            pose: DMat4::IDENTITY,
            undo: Vec::new(),
            redo: Vec::new(),
            adjusting: false,
            show: true,
            look: Look { fade: 0.5, compare: Compare::Blend, wipe: 0.5, showing_second: true, colour_map: ColourMap::Grey },
            move_tool: false,
            drag: None,
            motion: Motion::Rigid,
            search_mm: 0.0,
            pick: [Pick::Visible; 2],
            fit: None,
            line_params: mm_edit::CurveParams::default(),
            line_fits: None,
            measure: Measure::Edges,
            image_params: ImageParams::default(),
            tries: Vec::new(),
            left_out: Vec::new(),
            points: Default::default(),
            choices: Vec::new(),
            wants_choices: false,
            menu_open: false,
            close_armed: false,
            meshes_on_first: true,
            pair: Default::default(),
            asked: None,
        }
    }
}

impl Scans {
    /// Change the placement (one undo step).
    pub fn set_pose(&mut self, pose: DMat4) {
        if pose == self.pose || !pose.is_finite() || DMat3::from_mat4(pose).determinant().abs() < 1e-9 {
            return;
        }
        self.undo.push(self.pose);
        if self.undo.len() > HISTORY {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.pose = pose;
    }

    /// Change the placement as part of a gesture: the first change of it makes the undo step.
    pub(crate) fn adjust(&mut self, pose: DMat4) {
        if !pose.is_finite() || DMat3::from_mat4(pose).determinant().abs() < 1e-9 {
            return;
        }
        if !self.adjusting {
            self.undo.push(self.pose);
            if self.undo.len() > HISTORY {
                self.undo.remove(0);
            }
            self.redo.clear();
            self.adjusting = true;
        }
        self.pose = pose;
    }

    pub fn undo_pose(&mut self) -> bool {
        let Some(p) = self.undo.pop() else { return false };
        self.redo.push(std::mem::replace(&mut self.pose, p));
        true
    }

    pub fn redo_pose(&mut self) -> bool {
        let Some(p) = self.redo.pop() else { return false };
        self.undo.push(std::mem::replace(&mut self.pose, p));
        true
    }

    /// The scan in the views' world → the other's.
    pub fn to_other_world(&self) -> DMat4 {
        if self.editing_second {
            self.pose
        } else {
            self.pose.inverse()
        }
    }

    /// The other scan's volume, when it is loaded.
    pub fn other_volume(&self) -> Option<&Arc<LoadedVolume>> {
        self.other.as_ref()?.volume.as_ref()
    }

    /// Whether `f` is the other scan shown over this one.
    pub fn is_ours(&self, f: &Fusion) -> bool {
        match (self.other_volume(), &f.placed) {
            (Some(v), Some(p)) => Arc::ptr_eq(v, &p.volume),
            _ => false,
        }
    }
}

/// How far the 3D view is faded to the other scan, shown as `f`: as the slices are (0: this
/// scan alone; 1: the other). A wipe divides slices only.
pub(crate) fn fade_3d(f: &Fusion) -> f32 {
    match f.compare {
        Compare::Blend => f.opacity,
        Compare::Toggle => f.showing as u8 as f32,
        Compare::Wipe => 0.0,
    }
}

/// The voxel at the centre of `vol`'s grid, in its world (mm).
fn centre_of(vol: &LoadedVolume) -> DVec3 {
    vol.geometry.world(DVec3::from_array(vol.dims.map(|n| (n as f64 - 1.0) * 0.5)))
}

/// Whether world point `p` lies in `vol`'s grid.
fn inside(vol: &LoadedVolume, p: DVec3) -> bool {
    let v = vol.geometry.matrix().inverse().transform_point3(p);
    (0..3).all(|a| v[a] >= -0.5 && v[a] <= vol.dims[a] as f64 - 0.5)
}

/// The placement as the panel shows it: turns about R, A, S (degrees), shifts (mm) of scan 2's
/// centre, scales (%) and shears, about scan 2's centre `c`.
pub(crate) fn pose_params(pose: DMat4, c: DVec3) -> [f64; 12] {
    let mut x = mm_image::params_of_affine(pose, c);
    for a in &mut x[..3] {
        *a = a.to_degrees();
    }
    for s in &mut x[6..9] {
        *s = (s.exp() - 1.0) * 100.0;
    }
    x
}

pub(crate) fn pose_of_params(p: &[f64; 12], c: DVec3) -> DMat4 {
    let mut x = *p;
    for a in &mut x[..3] {
        *a = a.to_radians();
    }
    for s in &mut x[6..9] {
        *s = (1.0 + *s / 100.0).max(0.01).ln();
    }
    mm_image::affine_from_params(&x, c)
}

/// A plane's frame as `m` places it: turned as `m` turns, without its scale or shear (an affine
/// registration's), so that planes stay at right angles.
pub(crate) fn carried(f: polymix_imaging::oblique::Frame, m: &DMat4) -> polymix_imaging::oblique::Frame {
    let x = m.transform_vector3(DVec3::X).normalize_or(DVec3::X);
    let y = m.transform_vector3(DVec3::Y);
    let y = (y - x * y.dot(x)).normalize_or(x.any_orthonormal_vector());
    let z = x.cross(y);
    f.map(|v| (x * v.x + y * v.y + z * v.z).normalize())
}

impl SegmentationWorkspace {
    /// The scan in the views' world → the Mesh tab's: scan 1's when two scans are open and
    /// scan 2's meshes are placed on it ([`Scans::meshes_on_first`]); its own otherwise.
    pub(crate) fn to_mesh_world(&self) -> DMat4 {
        let sc = &self.scans;
        if sc.editing_second && sc.other.is_some() && sc.meshes_on_first {
            sc.pose
        } else {
            DMat4::IDENTITY
        }
    }

    /// `g` placed in the Mesh tab's world ([`Self::to_mesh_world`]).
    pub(crate) fn mesh_geometry(&self, g: &mm_volume::geometry::Geometry) -> mm_volume::geometry::Geometry {
        let m = self.to_mesh_world();
        if m == DMat4::IDENTITY {
            g.clone()
        } else {
            mm_volume::geometry::Geometry::from_affine(g.dims, m * g.matrix())
        }
    }

    /// Which scan's meshes these are, when two are open (" · scan 2"; mesh names would
    /// otherwise repeat between the scans).
    pub(crate) fn mesh_suffix(&self) -> String {
        match &self.scans.other {
            Some(_) => format!(" · scan {}", if self.scans.editing_second { 2 } else { 1 }),
            None => String::new(),
        }
    }

    /// Where meshes made now come from, when two scans are open (for the Mesh tab to send
    /// back how they were moved there).
    pub(crate) fn mesh_origin(&self) -> Option<MeshOrigin> {
        self.scans.other.as_ref()?;
        let (first, second) = self.scan_labels();
        let lps = DMat4::from_scale(DVec3::new(-1.0, -1.0, 1.0));
        Some(MeshOrigin {
            scan: if self.scans.editing_second { 2 } else { 1 },
            scans: ScanPair { names: [first, second], ids: self.scan_ids() },
            made: lps * self.to_mesh_world(),
            save_dir: self.source.as_ref().and_then(|s| s.save_dir.clone()),
        })
    }

    /// Place scan 2 as the Mesh tab's meshes of the two scans `scans` (scan 1's name, scan
    /// 2's) are placed: `pose` is scan 2's world → scan 1's (see [`MeshOrigin::placement`]).
    /// An undoable change of the placement.
    pub fn apply_mesh_placement(&mut self, scans: &ScanPair, pose: DMat4) -> Result<String, String> {
        if self.scans.other.is_none() {
            return Err(format!("Open {} with {} as scan 2 in Volumes (Two scans), then send the placement again", scans[0], scans[1]));
        }
        let (first, second) = self.scan_labels();
        if *scans != (ScanPair { names: [first.clone(), second.clone()], ids: self.scan_ids() }) {
            return Err(format!("Those meshes were made from {} (scan 1) and {} (scan 2); the scans open are {first} and {second}", scans[0], scans[1]));
        }
        if !pose.is_finite() || DMat3::from_mat4(pose).determinant() <= 0.0 {
            return Err("That placement mirrors or flattens scan 2: not sent".into());
        }
        let before = self.scans.pose;
        self.scans.set_pose(pose);
        let change = before.inverse() * pose;
        let (turn, shift) = (DMat3::from_mat4(change), change.w_axis.truncate());
        let angle = ((turn.x_axis.x + turn.y_axis.y + turn.z_axis.z - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
        Ok(format!("Placed scan 2 as the Mesh tab's meshes are: moved {} and turned {angle:.2}° from before (Undo in Two scans brings it back)", mm(shift.length())))
    }

    /// [`Self::apply_mesh_placement`], said in the status line (the Mesh tab's Send placement
    /// to Volumes).
    pub fn take_mesh_placement(&mut self, scans: &ScanPair, pose: DMat4) {
        let r = self.apply_mesh_placement(scans, pose);
        self.say_result(r);
    }

    /// Scan 1 and scan 2 (whichever is in the views), when both are loaded.
    pub(crate) fn scan_pair(&self) -> Option<(&Arc<LoadedVolume>, &Arc<LoadedVolume>)> {
        let (this, other) = (self.volume.as_ref()?, self.scans.other_volume()?);
        Some(if self.scans.editing_second { (other, this) } else { (this, other) })
    }

    /// Scan 1's and scan 2's segmentations.
    pub(crate) fn seg_pair(&self) -> (Option<&Segmentation>, Option<&Segmentation>) {
        let (this, other) = (self.seg.as_ref(), self.scans.other.as_ref().and_then(|o| o.seg.as_ref()));
        if self.scans.editing_second {
            (other, this)
        } else {
            (this, other)
        }
    }

    /// The two scans' labels (scan 1, scan 2).
    pub(crate) fn scan_labels(&self) -> (String, String) {
        let this = self.source.as_ref().map_or_else(String::new, |s| s.label.clone());
        let other = self.scans.other.as_ref().map(|o| o.label()).or_else(|| self.scans.loading.as_ref().map(|(_, s)| s.label.clone())).unwrap_or_default();
        if self.scans.editing_second {
            (other, this)
        } else {
            (this, other)
        }
    }

    /// What tells the two scans apart from others whatever *Hide identifiers* calls them (see
    /// [`ScanPair`]).
    fn scan_ids(&self) -> [u64; 2] {
        let id = |s: Option<&Source>| s.and_then(|s| s.image.as_ref()).map_or(0, |v| ScanPair::id(&v.name));
        let (this, other) = (id(self.source.as_ref()), id(self.scans.other.as_ref().and_then(|o| o.source.as_ref())));
        if self.scans.editing_second { [other, this] } else { [this, other] }
    }

    /// Open `v` as scan 2 (read in the background), replacing the one open. Scan 1 is brought
    /// into the views first.
    pub(crate) fn open_second(&mut self, v: &Volume, label: &str, save_dir: Option<PathBuf>, ctx: &egui::Context) -> Result<String, String> {
        if self.volume.is_none() {
            return Err("Open the first scan first (select it in the Browser tab)".into());
        }
        // (It may be working on the scan 2 this replaces.)
        if let Some(r) = &self.running {
            return Err(format!("{} is running: wait for it, or cancel it", r.what));
        }
        if self.scans.editing_second {
            self.switch_scan()?;
        }
        if self.source.as_ref().is_some_and(|s| s.is(v)) {
            return Err("That is the scan in the views already: choose another".into());
        }
        let source = Source::new(v, label, save_dir);
        self.scans.loading = Some((Loading::start(v, false, ctx), source));
        self.scans.close_armed = false;
        Ok(format!("Opening {label} as scan 2"))
    }

    /// Scan 2 read: kept beside scan 1, placed as it was (the same grid again) or where its
    /// scanner put it, or centre on centre when the two do not overlap there.
    pub(crate) fn finish_second(&mut self, result: anyhow::Result<LoadedVolume>, source: Source) {
        let vol = match result {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("{e:#}");
                self.scans.asked = None;
                if msg != "cancelled" {
                    self.say(format!("Scan 2: {msg}"), true);
                }
                return;
            }
        };
        let Some(first) = self.volume.clone() else { return };
        let same_grid = self.scans.other_volume().is_some_and(|o| crate::same_grid(&o.geometry, Some(&vol.geometry)));
        self.drop_ours();
        self.pane.let_go();
        // Segments a project brought without their image go over it now.
        let waiting = self.scans.other.take().filter(|o| same_grid && o.source.as_ref().is_some_and(|s| s.missing));
        let mut scan = Scan::loaded(vol, source);
        if let Some(o) = waiting {
            (scan.seg, scan.vessels, scan.measure, scan.masking) = (o.seg, o.vessels, o.measure, o.masking);
        }
        let second = scan.volume.clone().expect("loaded");
        let name = scan.label();
        self.scans.other = Some(Box::new(scan));
        self.scans.fit = None;
        self.scans.line_fits = None;
        self.scans.tries.clear();
        self.scans.left_out.clear();
        if !same_grid {
            self.scans.points = Default::default();
        }
        self.scans.pick[1] = Pick::Visible;
        // (An image shown from the Overlay menu stays.)
        self.scans.show = self.state.as_ref().is_none_or(|s| s.fusion.is_none());
        let note = if same_grid {
            " (on the same grid as before: placed as before)".to_string()
        } else {
            self.scans.undo.clear();
            self.scans.redo.clear();
            self.scans.pose = DMat4::IDENTITY;
            if inside(&first, centre_of(&second)) || inside(&second, centre_of(&first)) {
                " where its scanner put it".into()
            } else {
                // Scanners place a patient each in their own way: start centre on centre.
                self.scans.pose = DMat4::from_translation(centre_of(&first) - centre_of(&second));
                " centre on centre (the scanners' spaces do not overlap): register them, or drag with Move".into()
            }
        };
        self.say(format!("Opened {name} as scan 2,{note}"), false);
    }

    /// Whether the two scans can be switched or registered now: nothing is running, and neither
    /// is being read. The scan read replaces scan 2, so what is found of the one there now would
    /// be taken for the new one's.
    pub(crate) fn ready_to_place(&self) -> Result<(), String> {
        if let Some(r) = &self.running {
            return Err(format!("{} is running: wait for it, or cancel it", r.what));
        }
        if self.loading.is_some() || self.scans.loading.is_some() {
            return Err("Wait for the scan to load".into());
        }
        Ok(())
    }

    /// Swap the two scans, and nothing else: no crosshair is carried over and nothing is dropped,
    /// so that twice leaves everything as it was.
    fn flip(&mut self) {
        let mut other = self.scans.other.take().expect("two scans");
        self.exchange(&mut other);
        self.scans.other = Some(other);
        self.scans.editing_second = !self.scans.editing_second;
    }

    /// Do `f` with scan `n` (0: scan 1, 1: scan 2) as the one in the views, then have the scans as
    /// they were. What is not a scan's own (the effect, the message, the job running, what is
    /// under the pointer) is still that of the scan in use: `f` starts no job and says nothing.
    pub(crate) fn on_side<R>(&mut self, n: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        if n == self.scans.editing_second as usize {
            return f(self);
        }
        self.flip();
        self.scans.lent ^= true;
        let r = f(self);
        self.scans.lent ^= true;
        self.flip();
        r
    }

    /// Make the other scan the one worked on, its crosshair and planes as it was left. Points,
    /// shapes and regions in progress stay with their scan.
    pub(crate) fn swap_in(&mut self) -> Result<(), String> {
        self.ready_to_place()?;
        if self.scans.other.is_none() {
            return Err("There is no second scan: open one under Two scans".into());
        }
        self.drop_ours();
        self.follow_effect();
        self.made_for = self.effect;
        self.flip();
        if self.made_for != self.effect {
            self.markers.clear();
            self.sketch = None;
            self.local = None;
            self.grow = None;
            self.part = None;
        }
        self.scans.drag = None;
        // What belonged to the scan in the views before. (The previews are made again when it
        // comes back: one is as large as the labels.)
        self.hover = None;
        self.stroke = None;
        self.last_dab = None;
        self.preview = None;
        self.traced = None;
        self.points = Default::default();
        self.renaming = None;
        self.stroke_3d = false;
        self.scissors_3d = None;
        self.wants_choices = true;
        Ok(())
    }

    /// Bring the other scan into the views (its segmentation, centerline and views come with
    /// it); the crosshair stays on the same anatomy, as the placement has it.
    pub(crate) fn switch_scan(&mut self) -> Result<String, String> {
        // (Side by side it is in views of its own already, and nothing moves.)
        if self.side_by_side() {
            return self.activate_other();
        }
        let to_other = self.scans.to_other_world();
        let at = match (&self.volume, &self.state) {
            (Some(v), Some(s)) => Some(to_other.transform_point3(v.geometry.world(s.cursor))),
            _ => None,
        };
        let (followed, no_path, align) = (self.vessels.following.is_some(), self.vessels.result.is_none(), self.vessels.align);
        // MPR stays on, its planes through the same anatomy.
        let planes = self.state.as_ref().map(|s| (s.mpr, s.slab, s.frames.map(|f| f.map(|f| carried(f, &to_other)))));
        let in_3d = self.shown_in_3d(&to_other);
        self.swap_in()?;
        self.show_in_3d(in_3d);
        if let (Some(v), Some(s), Some(p)) = (&self.volume, &mut self.state, at) {
            let ijk = v.geometry.matrix().inverse().transform_point3(p);
            if (0..3).all(|a| ijk[a] >= -0.5 && ijk[a] <= v.dims[a] as f64 - 0.5) {
                s.cursor = DVec3::from_array([0, 1, 2].map(|a| ijk[a].clamp(0.0, v.dims[a] as f64 - 1.0)));
            }
        }
        if let (Some(s), Some((mpr, slab, frames))) = (&mut self.state, planes) {
            if s.mpr && !mpr {
                // (Left in MPR when it was last in the views.)
                s.to_2d();
            }
            (s.mpr, s.frames, s.resliced) = (mpr, frames.filter(|_| mpr), false);
            if mpr {
                s.slab = slab;
            }
        }
        // A vessel followed is followed on in this scan, along its own centerline. (Whether to is
        // one setting for both.)
        self.vessels.align = align;
        let note = self.follow_into(followed, no_path, false).map_or(String::new(), |n| format!("; {n}"));
        let n = if self.scans.editing_second { 2 } else { 1 };
        Ok(format!("Scan {n} ({}) is in the views{note}", self.source.as_ref().map_or("", |s| s.label.as_str())))
    }

    /// Swap the scan in the views with `s`.
    pub(crate) fn exchange(&mut self, s: &mut Scan) {
        use std::mem::swap;
        swap(&mut self.source, &mut s.source);
        swap(&mut self.volume, &mut s.volume);
        swap(&mut self.error, &mut s.error);
        swap(&mut self.state, &mut s.state);
        swap(&mut self.views, &mut s.views);
        swap(&mut self.view3d, &mut s.view3d);
        swap(&mut self.seg, &mut s.seg);
        swap(&mut self.hist, &mut s.hist);
        swap(&mut self.settings, &mut s.settings);
        swap(&mut self.masking, &mut s.masking);
        swap(&mut self.overlay, &mut s.overlay);
        swap(&mut self.stats, &mut s.stats);
        swap(&mut self.vessels, &mut s.vessels);
        swap(&mut self.compare, &mut s.compare);
        swap(&mut self.measure, &mut s.measure);
        swap(&mut self.overlay_choices, &mut s.overlay_choices);
        swap(&mut self.fusion_job, &mut s.fusion_job);
        swap(&mut self.markers, &mut s.markers);
        swap(&mut self.sketch, &mut s.sketch);
        swap(&mut self.seeded, &mut s.seeded);
        swap(&mut self.local, &mut s.local);
        swap(&mut self.grow, &mut s.grow);
        swap(&mut self.part, &mut s.part);
        swap(&mut self.made_for, &mut s.made_for);
    }

    /// Close scan 2 (scan 1 comes back into the views).
    pub(crate) fn close_second(&mut self) -> Result<String, String> {
        if self.scans.other.is_none() && self.scans.loading.is_none() {
            return Err("There is no second scan".into());
        }
        if self.scans.editing_second {
            self.switch_scan()?;
        }
        self.drop_ours();
        self.pane.let_go();
        self.scans.loading = None;
        self.scans.other = None;
        self.scans.fit = None;
        self.scans.line_fits = None;
        self.scans.tries.clear();
        self.scans.left_out.clear();
        self.scans.points = Default::default();
        self.scans.move_tool = false;
        self.scans.close_armed = false;
        self.scans.pair.on = false;
        Ok("Closed scan 2".into())
    }

    /// The other scan is to be shown over this one, and nothing else is in its place.
    pub(crate) fn other_shown(&self) -> bool {
        self.scans.show && self.state.as_ref().and_then(|s| s.fusion.as_ref()).is_none_or(|f| self.scans.is_ours(f))
    }

    /// The other scan is to be shown: in place of the Overlay menu's image, if one is shown.
    fn show_over_overlay(&mut self) {
        let theirs = self.state.as_ref().and_then(|s| s.fusion.as_ref()).is_some_and(|f| !self.scans.is_ours(f));
        if theirs {
            self.state.as_mut().expect("checked").fusion = None;
            self.fusion_job = None;
        }
    }

    /// Stop showing the other scan over this one (it is shown again by the next frame's
    /// [`Self::place_other`] while `show` holds).
    pub(crate) fn drop_ours(&mut self) {
        let ours = self.state.as_ref().and_then(|s| s.fusion.as_ref()).is_some_and(|f| self.scans.is_ours(f));
        if ours {
            self.state.as_mut().expect("checked").fusion = None;
        }
    }

    /// Stop showing the second image. If it was the Overlay menu's, the other scan is seen again
    /// where it was to be shown.
    pub(crate) fn close_overlay(&mut self) {
        let Some(f) = self.state.as_mut().and_then(|s| s.fusion.take()) else { return };
        if !self.scans.is_ours(&f) {
            self.place_other();
        }
    }

    /// The Overlay menu's image read for a scan is shown over it, whichever is in the views.
    pub(crate) fn poll_overlays(&mut self) {
        for n in 0..2 {
            let here = n == self.scans.editing_second as usize;
            if !here && self.scans.other.as_ref().is_none_or(|o| o.fusion_job.is_none()) {
                continue;
            }
            let landed = self.on_side(n, |ws| {
                let r = ws.fusion_job.as_ref()?.job.poll()?;
                ws.fusion_job = None;
                Some(r.map(|f| {
                    if let Some(s) = &mut ws.state {
                        s.fusion = Some(f);
                    }
                }))
            });
            match landed {
                None => {}
                Some(Ok(())) => {
                    // (*Hide identifiers* may have changed while it was read.)
                    self.names_due = true;
                    if here {
                        // Chosen over the other scan, which it hides. Over the scan not in the
                        // views, and side by side, it hides nothing.
                        self.scans.show &= self.scans.other_volume().is_none() || self.side_by_side();
                        self.say("Showing the overlay over the image", false);
                    } else {
                        self.say(format!("The overlay chosen for scan {} is over it now", n + 1), false);
                    }
                }
                Some(Err(e)) => self.say(format!("Overlay: {e:#}"), true),
            }
        }
    }

    /// The Overlay menu's image is being read, for either scan.
    pub(crate) fn overlay_loading(&self) -> bool {
        self.fusion_job.is_some() || self.scans.other.as_ref().is_some_and(|o| o.fusion_job.is_some())
    }

    /// The scan in the views' world → the other's, as they are looked at: by the placement, and
    /// side by side with their places linked as far apart as they are kept.
    pub(crate) fn to_other_as_kept(&self) -> DMat4 {
        let pair = &self.scans.pair;
        if self.side_by_side() && pair.linked && pair.links.place {
            pair.to_other(self.scans.editing_second as usize, self.scans.pose)
        } else {
            self.scans.to_other_world()
        }
    }

    /// Voxel coordinates of the scan in the views → the other scan's (shown or not), as
    /// [`Self::to_other_as_kept`].
    pub(crate) fn other_to_voxel(&self) -> Option<DMat4> {
        let (vol, other) = (self.volume.as_ref()?, self.scans.other_volume()?);
        Some(other.geometry.matrix().inverse() * self.to_other_as_kept() * vol.geometry.matrix())
    }

    /// The other scan as it is shown over the one in the views, where the placement puts it.
    pub(crate) fn other_over(&self) -> Option<Fusion> {
        let (sc, to_voxel) = (&self.scans, self.other_to_voxel()?);
        let (other, l) = (sc.other.as_ref()?, sc.look);
        Some(Fusion {
            opacity: if sc.editing_second { 1.0 - l.fade } else { l.fade },
            compare: l.compare,
            wipe: l.wipe,
            showing: l.showing_second != sc.editing_second,
            window: other.state.as_ref()?.window,
            ..Fusion::placed(other.label(), other.volume.clone()?, to_voxel, l.colour_map)
        })
    }

    /// Show the other scan over the one in the views, where the placement puts it (each frame,
    /// before the toolbar and the views); not while the Overlay menu's image is shown.
    pub(crate) fn place_other(&mut self) {
        self.leave_pair();
        // Side by side, each scan is in views of its own.
        if self.side_by_side() {
            self.drop_ours();
            return;
        }
        let f = self.other_over();
        let sc = &self.scans;
        let (Some(f), Some(state)) = (f, self.state.as_mut()) else { return };
        let ours = state.fusion.as_ref().map(|f| sc.is_ours(f));
        if !sc.show {
            if ours == Some(true) {
                state.fusion = None;
            }
            return;
        }
        if ours == Some(false) {
            return;
        }
        if state.fusion.as_ref() != Some(&f) {
            state.fusion = Some(f);
        }
    }

    /// Keep what the overlay's controls (and T) changed (after the toolbar and the keys): the
    /// fade, how the scans are compared, and the other scan's window. Closing it hides the other
    /// scan; the Overlay menu's image only stands in for it (choosing one hides it:
    /// [`Self::poll_overlays`]).
    pub(crate) fn read_back(&mut self) {
        if self.side_by_side() {
            return;
        }
        let Some(other) = self.scans.other.as_mut() else { return };
        if other.volume.is_none() || !self.scans.show {
            return;
        }
        let Some(state) = &self.state else { return };
        let Some(f) = &state.fusion else {
            self.scans.show = false;
            return;
        };
        if !matches!((&other.volume, &f.placed), (Some(v), Some(p)) if Arc::ptr_eq(v, &p.volume)) {
            return;
        }
        self.scans.look.set(f, self.scans.editing_second);
        if let Some(s) = &mut other.state {
            s.window = f.window;
        }
    }

    /// T: the second image over the first, or back.
    pub(crate) fn swap_compared(&mut self) {
        let swap = |f: &mut Fusion| match f.compare {
            Compare::Toggle => f.showing = !f.showing,
            _ => f.opacity = if f.opacity > 0.0 { 0.0 } else { 1.0 },
        };
        if let Some(f) = self.state.as_mut().and_then(|s| s.fusion.as_mut()) {
            swap(f);
        } else if let Some(mut f) = self.other_over().filter(|_| self.blended_here_alone()) {
            swap(&mut f);
            self.scans.look.set(&f, self.scans.editing_second);
        }
    }

    /// The images shown, by name, and how much each shows (0–1); and what the slider between them
    /// stands at, when they are blended. With two scans it goes from scan 1 to scan 2, whichever
    /// is in the views.
    pub(crate) fn corner_names(&self) -> (Vec<(String, f32)>, Option<f32>) {
        let fusion = self.state.as_ref().and_then(|s| s.fusion.as_ref());
        let blended = fusion.is_some_and(|f| f.compare == Compare::Blend);
        let ours = fusion.is_some_and(|f| self.scans.is_ours(f));
        let shows = fusion.map_or(0.0, shows);
        let fade = if ours && self.scans.editing_second { 1.0 - shows } else { shows };
        let mut names = Vec::new();
        if self.scans.other.is_some() {
            let (first, second) = self.scan_labels();
            names.push((format!("1 · {first}"), 1.0 - fade));
            names.push((format!("2 · {second}"), fade));
            if !ours {
                // (Without the other scan over it, only the one in the views shows.)
                for (k, n) in names.iter_mut().enumerate() {
                    n.1 = if (k == 1) == self.scans.editing_second { 1.0 - shows } else { 0.0 };
                }
            }
        } else if let Some(s) = &self.source {
            names.push((s.label.clone(), 1.0 - shows));
        }
        if let Some(f) = fusion.filter(|_| !ours) {
            names.push((format!("+ {}", f.name), shows));
        }
        (names, blended.then_some(fade))
    }

    /// The corners of the slice views: the images shown, by name (top), and the slider (bottom) that
    /// fades between them.
    pub(crate) fn view_corners(&mut self, ui: &mut egui::Ui, maps: &[polymix_imaging::ViewMap]) {
        let (mut names, mut fade) = self.corner_names();
        // (A picture of the images alone.)
        if !self.info_shown() {
            names.clear();
        }
        let (mut changed, pictured) = (false, self.pictured());
        for m in maps {
            changed |= polymix_imaging::layers::view_corner(ui, m.plane.label(), m.rect, polymix_imaging::layers::Corner { names: &names, fade: fade.as_mut(), foot: self.foot(m.plane), pictured });
        }
        if let Some(fade) = fade.filter(|_| changed) {
            self.set_fade(fade);
            ui.ctx().request_repaint();
        }
    }

    /// The slider between the images was moved to `fade`.
    pub(crate) fn set_fade(&mut self, fade: f32) {
        let fusion = self.state.as_ref().and_then(|s| s.fusion.as_ref());
        // (Side by side there is none: the slider is that of the other scan over this one.)
        let ours = fusion.map_or(self.side_by_side(), |f| self.scans.is_ours(f));
        if ours {
            self.scans.look.fade = fade;
        }
        let opacity = if ours && self.scans.editing_second { 1.0 - fade } else { fade };
        if let Some(f) = self.state.as_mut().and_then(|s| s.fusion.as_mut()) {
            f.opacity = opacity;
        }
    }

    /// The Move tool's drags in the slice views: a left drag moves the other scan over this
    /// one; ⇧ + drag turns it about the crosshair, around the view's normal.
    pub(crate) fn move_input(&mut self, vol: &LoadedVolume, responses: &[(mm_volume::slice::Plane, polymix_imaging::SliceResponse)], shift: bool) {
        let dragging = responses.iter().enumerate().find_map(|(k, (_, r))| r.left_drag_voxel.map(|v| (k, v, r.map)));
        let Some((k, v, map)) = dragging else {
            self.scans.drag = None;
            self.scans.adjusting = false;
            return;
        };
        let g = &vol.geometry;
        let at = g.world(v);
        let Some((view, from)) = self.scans.drag.filter(|d| d.0 == k) else {
            self.scans.drag = Some((k, at));
            return;
        };
        let _ = view;
        // The motion in this scan's world.
        let step = if shift {
            let centre = self.state.as_ref().map_or(at, |s| g.world(s.cursor));
            let normal = match &map.oblique {
                Some(o) => o.frame[2],
                None => {
                    let mut e = DVec3::ZERO;
                    e[map.axes.slice] = 1.0;
                    g.matrix().transform_vector3(e).normalize_or_zero()
                }
            };
            let Some(turn) = turn_step(centre, normal, from, at) else {
                self.scans.drag = Some((k, at));
                return;
            };
            turn
        } else {
            DMat4::from_translation(at - from)
        };
        self.scans.drag = Some((k, at));
        let pose = moved(self.scans.pose, step, self.scans.editing_second);
        self.scans.adjust(pose);
    }

    /// Register the scans' segments (scan 2 onto scan 1, from the placement as it is), or only
    /// measure how far apart their surfaces lie (`measure`), in the background.
    pub(crate) fn start_registration(&mut self, measure: bool, ctx: &egui::Context) -> Result<String, String> {
        self.ready_to_place()?;
        let Some((v1, v2)) = self.scan_pair().map(|(a, b)| (a.clone(), b.clone())) else { return Err("Open a second scan first".into()) };
        let (s1, s2) = self.seg_pair();
        let masks = [(s1, self.scans.pick[0]), (s2, self.scans.pick[1])].map(|(s, p)| s.map(|s| p.mask(s)));
        let [Some(m1), Some(m2)] = masks else { return Err("Both scans need a segmentation".into()) };
        for (n, m) in [(1, &m1), (2, &m2)] {
            if m.count() == 0 {
                let which = self.scans.pick[n - 1].label(if n == 1 { s1 } else { s2 });
                return Err(format!("Scan {n}'s {} has no voxels: segment the same structure (e.g. the lumen) in both scans first", which.to_lowercase()));
            }
        }
        let (pose, params) = (self.scans.pose, SegmentParams { motion: self.scans.motion, search_mm: self.scans.search_mm.max(0.0), ..Default::default() });
        let what = if measure { "Measuring the fit" } else { "Registering the scans" };
        let job = Job::spawn(what, ctx.clone(), move |progress| {
            with_progress(progress, 0.0, 1.0, |p| {
                let (a, b) = (ScanSegment { mask: &m1, geometry: &v1.geometry }, ScanSegment { mask: &m2, geometry: &v2.geometry });
                if measure {
                    mm_image::surface_fit(a, b, pose, p).map(|fit| Outcome::Fitted { fit, pose })
                } else {
                    mm_image::register_segments(a, b, pose, &params, p).map(|r| Outcome::Registered(Box::new(r)))
                }
            })
        });
        self.running = Some(Running { what: what.into(), job, bypass: false });
        Ok(format!("{what}…"))
    }

    /// A registration's result: the new placement (one undo step).
    pub(crate) fn registered(&mut self, r: SegmentRegistration) -> String {
        self.scans.set_pose(r.pose);
        self.remember(crate::images::by_surfaces(&r, "Segments' surfaces".into()));
        let msg = format!("Registered: the surfaces lie {} → {} apart (median), {:.0} % within 1 mm", mm(r.before.median_mm), mm(r.after.median_mm), r.after.within_1mm * 100.0);
        self.scans.fit = Some((Some(r.before), r.after, r.pose));
        msg
    }

    pub(crate) fn fitted(&mut self, fit: SurfaceFit, pose: DMat4) -> String {
        let msg = format!("The surfaces lie {} apart (median; mean {}), {:.0} % within 1 mm", mm(fit.median_mm), mm(fit.mean_mm), fit.within_1mm * 100.0);
        self.scans.fit = Some((None, fit, pose));
        msg
    }

    /// Write the placement as an ITK transform: scan 1 is the fixed image (the file maps scan
    /// 1's world to scan 2's, as Browser → Register writes it).
    pub(crate) fn save_transform(&mut self, path: &std::path::Path) -> Result<String, String> {
        if self.scans.other.is_none() {
            return Err("There is no second scan".into());
        }
        mm_image::write_itk_transform(path, &mm_image::Transform { matrix: self.scans.pose.inverse() }).map_err(|e| format!("Saving the transform: {e:#}"))?;
        Ok(format!("Saved the placement as {}", path.file_name().map_or_else(String::new, |n| n.to_string_lossy().to_string())))
    }

    /// Read an ITK transform made with scan 1 fixed (scan 2 registered to it) as the placement.
    pub(crate) fn load_transform(&mut self, path: &std::path::Path) -> Result<String, String> {
        if self.scans.other.is_none() {
            return Err("Open the second scan first".into());
        }
        let t = mm_image::read_itk_transform(path).map_err(|e| format!("{e:#}"))?;
        self.scans.set_pose(t.matrix.inverse());
        Ok(format!("Placed scan 2 by {} (if it was made the other way round, scan 1 registered to scan 2, click Invert)", path.file_name().map_or_else(String::new, |n| n.to_string_lossy().to_string())))
    }

    /// The answers of the transform file panels (every frame).
    pub(crate) fn scans_dialog_answers(&mut self, ctx: &egui::Context) {
        if let Some(p) = file_dialog::take(ctx, SAVE_TFM) {
            let r = self.save_transform(&p);
            self.say_result(r);
        }
        if let Some(p) = file_dialog::take(ctx, LOAD_TFM) {
            let r = self.load_transform(&p);
            self.say_result(r);
        }
    }

    pub(crate) fn say_result(&mut self, r: Result<String, String>) {
        match r {
            Ok(m) => self.say(m, false),
            Err(e) => self.say(e, true),
        }
    }

    /// The panel's Two scans section.
    pub(crate) fn scans_section(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        // Another scan 2 can be chosen while one is read; nothing can be done with either.
        let free = self.running.is_none() && self.loading.is_none();
        let idle = self.ready_to_place().is_ok();
        let (first, second) = self.scan_labels();
        let open = self.scans.other.is_some();
        let title = if open { "Two scans".to_string() } else { "Two scans (open a second)".to_string() };
        let mut act: Option<Result<String, String>> = None;
        crate::look::fold(ui, "segmentation.scans", title, open, |ui| {
            if !open && self.scans.loading.is_none() {
                ui.weak("Open a second scan of the patient beside this one (e.g. a cone-beam CT beside an MRI): register one to the other (by the images, their segments, centerlines or matched points), then slide between them under the views.");
            }
            // Which scan is in the views.
            ui.horizontal(|ui| {
                let second_in = self.scans.editing_second;
                for (n, label, here) in [(1, &first, !second_in), (2, &second, second_in)] {
                    let text = RichText::new(format!("{n} · {}", if label.is_empty() { "—" } else { label.as_str() }));
                    let r = ui.add_enabled(idle && open, egui::Button::selectable(here, text)).on_hover_text("Edit this scan: its segmentation, centerline and views; the other is shown over it");
                    if r.clicked() && !here {
                        act = Some(self.switch_scan());
                    }
                }
            });
            ui.horizontal(|ui| {
                let was_open = std::mem::take(&mut self.scans.menu_open);
                let mut pick = None;
                let menu = ui.add_enabled_ui(free, |ui| {
                    ui.menu_button(if open { "Replace scan 2 ▾" } else { "Open scan 2 ▾" }, |ui| {
                        if self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).is_some_and(|s| s.modified) {
                            ui.colored_label(crate::WARN, "Scan 2's segments are not saved: replacing it discards them");
                        }
                        if self.scans.choices.is_empty() {
                            ui.weak("No other image (add folders in the Browser tab)");
                        }
                        let mut header = None;
                        egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                            for (k, (_, label, _, same)) in self.scans.choices.iter().enumerate() {
                                if header != Some(*same) {
                                    ui.weak(if *same { "This patient" } else { "Other images" });
                                    header = Some(*same);
                                }
                                if ui.button(label).clicked() {
                                    pick = Some(k);
                                    ui.close();
                                }
                            }
                        });
                    })
                });
                if menu.inner.inner.is_some() {
                    self.scans.menu_open = true;
                    if !was_open {
                        self.scans.wants_choices = true;
                    }
                }
                if let Some((v, label, dir, _)) = pick.and_then(|k| self.scans.choices.get(k).cloned()) {
                    act = Some(self.open_second(&v, &label, dir, &ctx));
                }
                if let Some((l, _)) = &self.scans.loading {
                    ui.add(egui::ProgressBar::new(l.progress()).desired_width(110.0).text("Loading…"));
                    if ui.small_button("Cancel").clicked() {
                        self.scans.loading = None;
                    }
                }
                if open {
                    let edited = self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).is_some_and(|s| s.modified) || (self.scans.editing_second && self.seg.as_ref().is_some_and(|s| s.modified));
                    let text = if self.scans.close_armed { "Discard scan 2's edits and close" } else { "Close scan 2" };
                    if ui.add_enabled(free, egui::Button::new(text)).clicked() {
                        if edited && !self.scans.close_armed {
                            self.scans.close_armed = true;
                        } else {
                            act = Some(self.close_second());
                        }
                    }
                }
            });
            if !open {
                return;
            }
            let other_n = if self.scans.editing_second { 1 } else { 2 };
            ui.horizontal(|ui| {
                // (Not while the Overlay menu's image covers it.)
                let mut on = self.other_shown();
                let r = ui.add_enabled(!self.side_by_side(), egui::Checkbox::new(&mut on, format!("Show scan {other_n} over this one"))).on_disabled_hover_text("Side by side, each scan is in views of its own").on_hover_text("Blend (with the slider in the views' bottom left corner), wipe or toggle: choose how in the overlay bar above the views. T: one scan, then the other");
                if r.changed() {
                    self.scans.show = on;
                    if on {
                        self.show_over_overlay();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.toggle_value(&mut self.scans.move_tool, "Move").on_hover_text(if self.scans.pair.on { "Drag either scan's image under its crosshair, and the other stays: the same anatomy at both crosshairs is the placement. ⇧ + drag turns it about its crosshair. Esc: put the tool away".to_string() } else { format!("Drag in a slice view to move scan {other_n} over this one; ⇧ + drag turns it about the crosshair. Esc: put the tool away") });
                if ui.add_enabled(!self.scans.undo.is_empty(), egui::Button::new("Undo")).on_hover_text("The placement before").clicked() {
                    self.scans.undo_pose();
                }
                if ui.add_enabled(!self.scans.redo.is_empty(), egui::Button::new("Redo")).clicked() {
                    self.scans.redo_pose();
                }
                if ui.button("Reset").on_hover_text("Where the scanners put the scans (no transform)").clicked() {
                    self.scans.set_pose(DMat4::IDENTITY);
                }
                if ui.button("Centre").on_hover_text("Scan 2's centre on scan 1's, unturned").clicked() {
                    if let Some((a, b)) = self.scan_pair() {
                        let p = DMat4::from_translation(centre_of(a) - centre_of(b));
                        self.scans.set_pose(p);
                    }
                }
            });
            self.placement_fields(ui);
            ui.add_space(4.0);
            for section in [Self::tries_ui, Self::images_ui] {
                if let Some(r) = section(self, ui, idle) {
                    act = Some(r);
                }
                ui.add_space(4.0);
            }
            ui.label(RichText::new("Register the segments").strong());
            ui.weak("Segment the same vessels in both scans (they need not show the same length of them), then place scan 2 on scan 1 by their surfaces. Start from a rough placement (drag with Move), or search around it.");
            let (s1, s2) = self.seg_pair();
            let lists = [s1, s2].map(|s| s.map(|s| (s.segments.iter().map(|x| (x.label, x.name.clone())).collect::<Vec<_>>(), s.segments.iter().any(|x| x.visible))));
            let labels = [0, 1].map(|n| self.scans.pick[n].label([s1, s2][n]));
            egui::Grid::new("segmentation.scans.picks").num_columns(2).show(ui, |ui| {
                for n in 0..2 {
                    ui.label(format!("Scan {}", n + 1));
                    egui::ComboBox::from_id_salt(("segmentation.scans.pick", n)).selected_text(&labels[n]).width(170.0).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.scans.pick[n], Pick::Visible, "Visible segments");
                        for (l, name) in lists[n].as_ref().map(|x| x.0.as_slice()).unwrap_or(&[]) {
                            ui.selectable_value(&mut self.scans.pick[n], Pick::Label(*l), name);
                        }
                    });
                    ui.end_row();
                }
            });
            ui.horizontal(|ui| {
                self.motion_combo(ui, "segmentation.scans.motion");
                ui.label("search ±");
                ui.add(egui::DragValue::new(&mut self.scans.search_mm).speed(0.5).range(0.0..=60.0).suffix(" mm")).on_hover_text("Shifts tried around the placement before refining it: for a rough start. 0: refine the placement as it is");
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Register")).on_hover_text("Place scan 2 on scan 1 by the segments' surfaces (Undo takes it back)").clicked() {
                    act = Some(self.start_registration(false, &ctx));
                }
                if ui.add_enabled(idle, egui::Button::new("Measure fit")).on_hover_text("How far apart the segments' surfaces lie as placed now").clicked() {
                    act = Some(self.start_registration(true, &ctx));
                }
            });
            if let Some((before, after, at)) = &self.scans.fit {
                let text = match before {
                    Some(b) => format!("Surfaces {} → {} apart (median), {:.0} % within 1 mm", mm(b.median_mm), mm(after.median_mm), after.within_1mm * 100.0),
                    None => format!("Surfaces {} apart (median; mean {}), {:.0} % within 1 mm", mm(after.median_mm), mm(after.mean_mm), after.within_1mm * 100.0),
                };
                ui.label(RichText::new(text).small());
                if *at != self.scans.pose {
                    ui.weak("(the placement has changed since)");
                }
            }
            ui.add_space(4.0);
            if let Some(r) = self.lines_ui(ui, idle) {
                act = Some(r);
            }
            ui.add_space(4.0);
            if let Some(r) = self.points_ui(ui, idle) {
                act = Some(r);
            }
            ui.add_space(4.0);
            ui.checkbox(&mut self.scans.meshes_on_first, "Scan 2's meshes placed on scan 1").on_hover_text("Make mesh from scan 2 puts its surfaces where the placement puts scan 2 on scan 1, so both scans' meshes line up in the Mesh tab (with scan 2's image slices there); off: in scan 2's own scanner space");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Save transform…").on_hover_text("An ITK .tfm with scan 1 fixed, as Browser → Register writes it (also for 3D Slicer, and Compare's Transform)").clicked() {
                    let name = format!("{} to {}.tfm", safe(&second), safe(&first));
                    let mut dialog = file_dialog::FileDialog::new().set_title("Save the placement").set_file_name(name).add_filter("ITK transform (.tfm)", &["tfm"]);
                    let dir = if self.scans.editing_second { self.scans.other.as_ref().and_then(|o| o.source.as_ref()) } else { self.source.as_ref() }.and_then(|s| s.save_dir.clone());
                    if let Some(d) = dir {
                        dialog = dialog.set_directory(d);
                    }
                    file_dialog::save_file(&ctx, SAVE_TFM, dialog);
                }
                if ui.button("Load…").on_hover_text("A .tfm that registered scan 2 to scan 1 (fixed: scan 1)").clicked() {
                    file_dialog::pick_file(&ctx, LOAD_TFM, file_dialog::FileDialog::new().set_title("Placement of scan 2").add_filter("ITK transform (.tfm)", &["tfm", "txt"]));
                }
                if ui.button("Invert").on_hover_text("For a transform made the other way round (scan 1 registered to scan 2)").clicked() {
                    let p = self.scans.pose.inverse();
                    self.scans.set_pose(p);
                }
            });
        });
        if let Some(r) = act {
            self.say_result(r);
        }
    }

    /// How scan 2 may move (every way of registering takes it).
    pub(crate) fn motion_combo(&mut self, ui: &mut egui::Ui, id: &str) {
        egui::ComboBox::from_id_salt(id).selected_text(self.scans.motion.label()).width(110.0).show_ui(ui, |ui| {
            for m in Motion::ALL {
                ui.selectable_value(&mut self.scans.motion, m, m.label());
            }
        })
        .response
        .on_hover_text("Rigid: turns and shifts (the same patient, so the default). Rigid + scale: also one scale, for a cone-beam CT whose magnification is off. Affine: scales and shears too; vessels alone rarely pin those down");
    }

    /// Turns, shifts (and scales, shears) of scan 2 about its centre, to type or drag.
    fn placement_fields(&mut self, ui: &mut egui::Ui) {
        let Some(c) = self.scan_pair().map(|(_, b)| centre_of(b)) else { return };
        let mut p = pose_params(self.scans.pose, c);
        if p.iter().any(|x| !x.is_finite()) {
            ui.colored_label(crate::WARN, "This placement mirrors scan 2 (a transform with a flip): it cannot be adjusted here. Reset, Invert or Load another");
            return;
        }
        let scaled = self.scans.motion != Motion::Rigid || p[6..9].iter().any(|s| s.abs() > 0.005);
        let sheared = self.scans.motion == Motion::Affine || p[9..12].iter().any(|s| s.abs() > 1e-5);
        let (mut changed, mut active) = (false, false);
        let mut field = |ui: &mut egui::Ui, x: &mut f64, speed: f64, suffix: &str, decimals: usize| {
            let r = ui.add(egui::DragValue::new(x).speed(speed).suffix(suffix).fixed_decimals(decimals));
            changed |= r.changed();
            active |= r.dragged() || r.has_focus();
        };
        egui::Grid::new("segmentation.scans.placement").num_columns(4).spacing([6.0, 3.0]).show(ui, |ui| {
            ui.weak("Scan 2");
            for a in ["R", "A", "S"] {
                ui.weak(a);
            }
            ui.end_row();
            ui.label("Turn").on_hover_text("About scan 2's centre, around the R, A and S axes (degrees)");
            for x in &mut p[0..3] {
                field(ui, x, 0.1, "°", 2);
            }
            ui.end_row();
            ui.label("Shift").on_hover_text("Of scan 2's centre (mm)");
            for x in &mut p[3..6] {
                field(ui, x, 0.1, " mm", 2);
            }
            ui.end_row();
            if scaled {
                ui.label("Scale").on_hover_text("Along scan 2's axes, about its centre (%)");
                for x in &mut p[6..9] {
                    field(ui, x, 0.05, " %", 2);
                }
                ui.end_row();
            }
            if sheared {
                ui.label("Shear");
                for x in &mut p[9..12] {
                    field(ui, x, 0.001, "", 4);
                }
                ui.end_row();
            }
        });
        if changed {
            // Rigid + scale keeps one scale for the three axes.
            if self.scans.motion == Motion::Similarity && !sheared {
                let old = pose_params(self.scans.pose, c);
                if let Some(k) = (6..9).find(|&k| (p[k] - old[k]).abs() > 1e-9) {
                    let s = p[k];
                    p[6..9].fill(s);
                }
            }
            let pose = pose_of_params(&p, c);
            self.scans.adjust(pose);
        }
        if !active && self.scans.drag.is_none() {
            self.scans.adjusting = false;
        }
    }

    /// For the Browser workspace's list of images: whether the panel's menu asked for it.
    pub fn wants_scan_choices(&mut self) -> bool {
        std::mem::take(&mut self.scans.wants_choices)
    }

    /// The images that can be opened as scan 2: the volume, its label, where images made from
    /// it are saved, and whether it is scan 1's patient's.
    pub fn set_scan_choices(&mut self, choices: Vec<(Volume, String, Option<PathBuf>, bool)>) {
        self.scans.choices = choices;
    }

    /// Open `first` and, placed on it, `second`: the Viewer tab's *Open both in Volumes*. The
    /// first is the image selected in Browser, which [`Self::show_volume`] opens; the second
    /// follows once that is read. Two scans open already are only placed so.
    pub fn open_pair(&mut self, first: &ImageRef, second: &ImageRef, pose: DMat4) {
        if let Some((a, b, _)) = self.placed_pair() {
            let pose = if (&a, &b) == (&first.key(), &second.key()) { Some(pose) } else { ((&a, &b) == (&second.key(), &first.key())).then(|| pose.inverse()) };
            if let Some(pose) = pose {
                self.scans.set_pose(pose);
                return self.say("Placed the two scans as the Viewer has them", false);
            }
        }
        // (What is segmented in a second scan would be lost with it.)
        let work = self.seg_pair().1.is_some_and(|s| !s.segments.is_empty());
        if self.scans.other.is_some() && work {
            return self.say("Scan 2 has segments: close it first (Two scans), then open both from the Viewer again", true);
        }
        if self.scans.other.is_some() || self.scans.loading.is_some() {
            if let Err(e) = self.close_second() {
                return self.say(e, true);
            }
        }
        self.scans.asked = Some(AskedPair { first: first.volume.clone(), second: second.clone(), pose });
    }

    /// Go on with the two scans asked for, once the first is read.
    pub(crate) fn tick_asked(&mut self, ctx: &egui::Context) {
        let Some(asked) = &self.scans.asked else { return };
        // The user keeps what is open, or it could not be read.
        if self.declined.as_ref().is_some_and(|d| d.is(&asked.first)) || (self.error.is_some() && self.loading.is_none()) {
            self.scans.asked = None;
            return;
        }
        if self.loading.is_some() || self.scans.loading.is_some() || self.running.is_some() || self.volume.is_none() || !self.source.as_ref().is_some_and(|s| s.is(&asked.first)) {
            return;
        }
        if self.scans.other.as_ref().and_then(|o| o.source.as_ref()).is_some_and(|s| s.is(&asked.second.volume)) {
            let pose = asked.pose;
            self.scans.asked = None;
            self.scans.set_pose(pose);
            self.say("Opened both scans, placed as in the Viewer", false);
            return;
        }
        let i = asked.second.clone();
        if let Err(e) = self.open_second(&i.volume, &i.label, i.save_dir, ctx) {
            self.scans.asked = None;
            self.say(e, true);
        }
    }

    /// Scan 1 and scan 2, and how the second is placed (its world → the first's).
    pub fn placed_pair(&self) -> Option<(ImageKey, ImageKey, DMat4)> {
        let of = |s: Option<&Source>| s.and_then(|s| s.image.as_ref()).map(|v| ImageKey::of(v));
        let (this, other) = (of(self.source.as_ref())?, of(self.scans.other.as_ref()?.source.as_ref())?);
        let (first, second) = if self.scans.editing_second { (other, this) } else { (this, other) };
        Some((first, second, self.scans.pose))
    }

    /// Whether `v` is the scan not in the views (the shell's selection is then left alone).
    pub(crate) fn is_other_scan(&self, v: &Volume) -> bool {
        self.scans.other.as_ref().and_then(|o| o.source.as_ref()).is_some_and(|s| s.is(v)) || self.scans.loading.as_ref().is_some_and(|(_, s)| s.is(v))
    }

    /// Scan 1 in the views: the Browser tab's selection is scan 1's.
    pub(crate) fn editing_first(&self) -> bool {
        !self.scans.editing_second
    }

    /// The registration's state, for agents and scripts.
    pub(crate) fn scans_json(&self) -> serde_json::Value {
        use serde_json::json;
        let (first, second) = self.scan_labels();
        let scrub = |s: &str| polymix_workspace::guard::scrub_paths(s);
        let c = self.scan_pair().map(|(_, b)| centre_of(b)).unwrap_or_default();
        let p = pose_params(self.scans.pose, c);
        let round = |x: f64, d: i32| (x * 10f64.powi(d)).round() / 10f64.powi(d);
        let (s1, s2) = self.seg_pair();
        json!({
            "scan_1": scrub(&first),
            "scan_2": (self.scans.other.is_some() || self.scans.loading.is_some()).then(|| scrub(&second)),
            "scan_2_loading": self.scans.loading.is_some(),
            "in_views": if self.scans.editing_second { 2 } else { 1 },
            "placement": {
                "turn_deg": [round(p[0], 3), round(p[1], 3), round(p[2], 3)],
                "shift_mm": [round(p[3], 3), round(p[4], 3), round(p[5], 3)],
                "scale_percent": [round(p[6], 3), round(p[7], 3), round(p[8], 3)],
                "shear": [round(p[9], 5), round(p[10], 5), round(p[11], 5)],
                "about": "scan 2's centre; scan 2's world → scan 1's",
                "matrix_rows": (0..3).map(|r| (0..4).map(|k| round(self.scans.pose.col(k)[r], 5)).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "can_undo": !self.scans.undo.is_empty(),
            },
            "show_other": self.scans.show,
            "fade": round(self.scans.look.fade as f64, 3),
            "compare": self.scans.look.compare.key(),
            "move_tool": self.scans.move_tool,
            "scan_2_meshes_on_scan_1": self.scans.meshes_on_first,
            "registration": {
                "motion": self.scans.motion.key(),
                "search_mm": self.scans.search_mm,
                "scan_1_segments": self.scans.pick[0].key(),
                "scan_1_segment_name": self.scans.pick[0].label(s1),
                "scan_2_segments": self.scans.pick[1].key(),
                "scan_2_segment_name": self.scans.pick[1].label(s2),
                "fit": self.scans.fit.as_ref().map(|(b, a, at)| json!({
                    "before_median_mm": b.as_ref().map(|b| round(b.median_mm, 3)),
                    "median_mm": round(a.median_mm, 3),
                    "mean_mm": round(a.mean_mm, 3),
                    "within_1mm_percent": round(a.within_1mm * 100.0, 1),
                    "placement_changed_since": *at != self.scans.pose,
                })),
            },
            "centerline_registration": self.scans.other.is_some().then(|| self.lines_json()),
            "image_registration": self.scans.other.is_some().then(|| self.images_json()),
            "scan_2_choices": self.scans.choices.iter().map(|(_, l, _, same)| json!({"name": scrub(l), "same_patient": same})).collect::<Vec<_>>(),
        })
    }
}

impl SegmentationWorkspace {
    /// The agent's `two_scans` action: open or close (alone), or side by side, then the scan to
    /// switch to, then the settings given, then Register, Measure fit, Save or Load.
    pub(crate) fn scans_act(&mut self, a: &polymix_workspace::agent::Args, ctx: &egui::Context) -> Result<String, String> {
        use serde_json::Value;
        if a.0.get("open").is_some_and(|v| !v.is_null()) || a.opt_bool("close") == Some(true) {
            crate::pair::sent_alone(a)?;
        }
        if let Some(c) = a.0.get("open").filter(|v| !v.is_null()) {
            if self.scans.choices.is_empty() {
                self.scans.wants_choices = true;
                return Err("The list of images is being made: app_wait, then try again (segmentation_state two_scans.scan_2_choices)".into());
            }
            let names: Vec<String> = self.scans.choices.iter().map(|(_, l, _, _)| polymix_workspace::guard::scrub_paths(l)).collect();
            let k = match c {
                Value::Number(n) => n.as_u64().map(|k| k as usize).filter(|&k| k < names.len()),
                Value::String(t) => names.iter().position(|n| n == t).or_else(|| names.iter().position(|n| n.to_lowercase().contains(&t.to_lowercase()))),
                _ => None,
            }
            .ok_or_else(|| format!("No such image: choose from {}", names.join(" | ")))?;
            let (v, label, dir, _) = self.scans.choices[k].clone();
            if a.opt_bool("discard_edits") != Some(true) && self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).is_some_and(|s| s.modified) {
                return Err("Scan 2's segments are edited and not saved: save them (switch_to 2, then save) or pass discard_edits".into());
            }
            return self.open_second(&v, &label, dir, ctx);
        }
        if a.opt_bool("close") == Some(true) {
            let edited = self.seg_pair().1.is_some_and(|s| s.modified);
            if edited && a.opt_bool("discard_edits") != Some(true) {
                return Err("Scan 2's segments are edited and not saved: save them first or pass discard_edits".into());
            }
            return self.close_second();
        }
        if self.scans.other.is_none() {
            return Err(if self.scans.loading.is_some() { "Scan 2 is loading: app_wait".into() } else { "There is no second scan: open one first (open)".into() });
        }
        let to = a.opt_usize("switch_to");
        if let Some(n) = to {
            if n != 1 && n != 2 {
                return Err("switch_to must be 1 or 2".into());
            }
            if (n == 2) != self.scans.editing_second {
                self.ready_to_place()?;
            }
        }
        // (Side by side first: a switch moves nothing then.)
        let mut done = self.pair_act(a)?;
        if let Some(n) = to {
            let there = (n == 2) == self.scans.editing_second;
            done.push(if there { format!("Scan {n} is in the views already") } else { self.switch_scan()? });
        }
        if let Some(b) = a.opt_bool("show") {
            self.scans.show = b;
            if b {
                self.show_over_overlay();
            }
            done.push(if b { "showing the other scan over this one" } else { "not showing the other scan" }.to_string());
        }
        if let Some(f) = a.opt_f64("fade") {
            self.scans.look.fade = f.clamp(0.0, 1.0) as f32;
            done.push(format!("fade {:.2}", self.scans.look.fade));
        }
        if let Some(c) = a.opt_str("compare") {
            self.scans.look.compare = Compare::ALL.into_iter().find(|x| x.key() == c).ok_or("compare must be blend, wipe or toggle")?;
            done.push(format!("compare by {c}"));
        }
        if let Some(b) = a.opt_bool("meshes_on_scan_1") {
            self.scans.meshes_on_first = b;
            done.push(format!("scan 2's meshes {}", if b { "placed on scan 1" } else { "in scan 2's own space" }));
        }
        if let Some(m) = a.opt_str("motion") {
            self.scans.motion = Motion::ALL.into_iter().find(|x| x.key() == m).ok_or("motion must be rigid, rigid_scale or affine")?;
            done.push(format!("motion {m}"));
        }
        if let Some(mm) = a.opt_f64("search_mm") {
            self.scans.search_mm = mm.clamp(0.0, 60.0);
            done.push(format!("search ± {:.1} mm", self.scans.search_mm));
        }
        for (n, key) in [(0, "scan_1_segments"), (1, "scan_2_segments")] {
            let Some(v) = a.0.get(key).filter(|v| !v.is_null()) else { continue };
            let seg = [self.seg_pair().0, self.seg_pair().1][n].ok_or("No segmentation")?;
            let pick = match v {
                Value::String(t) if t == "visible" => Pick::Visible,
                v => {
                    let k = crate::agent::find(seg, v)?;
                    Pick::Label(seg.segments[k].label)
                }
            };
            let what = pick.label(Some(seg)).to_lowercase();
            self.scans.pick[n] = pick;
            done.push(format!("scan {} registers with {what}", n + 1));
        }
        let pose_before = self.scans.pose;
        if a.opt_bool("undo") == Some(true) && !self.scans.undo_pose() {
            return Err("No placement to go back to".into());
        }
        if a.opt_bool("reset") == Some(true) {
            self.scans.set_pose(DMat4::IDENTITY);
        }
        if a.opt_bool("centre") == Some(true) {
            if let Some((x, y)) = self.scan_pair() {
                let p = DMat4::from_translation(centre_of(x) - centre_of(y));
                self.scans.set_pose(p);
            }
        }
        if a.opt_bool("invert") == Some(true) {
            let p = self.scans.pose.inverse();
            self.scans.set_pose(p);
        }
        let triple = |k: &str| a.opt_point(k);
        let (turn, shift, scale) = (triple("turn_deg"), triple("shift_mm"), triple("scale_percent"));
        if turn.is_some() || shift.is_some() || scale.is_some() {
            let c = self.scan_pair().map(|(_, y)| centre_of(y)).ok_or("Scan 2 is not loaded")?;
            let mut p = pose_params(self.scans.pose, c);
            for (range, v) in [(0..3, turn), (3..6, shift), (6..9, scale)] {
                if let Some(v) = v {
                    p[range].copy_from_slice(&v);
                }
            }
            self.scans.set_pose(pose_of_params(&p, c));
        }
        if self.scans.pose != pose_before {
            done.push("placement changed".into());
        }
        if let Some(path) = a.opt_str("save_transform") {
            let path = PathBuf::from(path);
            if !path.is_absolute() || path.extension().is_none_or(|e| e != "tfm") {
                return Err("save_transform must be an absolute path ending in .tfm".into());
            }
            if path.exists() && a.opt_bool("overwrite") != Some(true) {
                return Err("That file exists: pass overwrite to replace it".into());
            }
            done.push(self.save_transform(&path)?);
        }
        if let Some(path) = a.opt_str("load_transform") {
            done.push(self.load_transform(std::path::Path::new(path))?);
        }
        done.extend(self.lines_act(a, ctx)?);
        done.extend(self.images_act(a, ctx)?);
        if a.opt_bool("register") == Some(true) {
            done.push(self.start_registration(false, ctx)?);
        } else if a.opt_bool("measure_fit") == Some(true) {
            done.push(self.start_registration(true, ctx)?);
        }
        if done.is_empty() {
            return Err("Nothing to do: see the action's arguments".into());
        }
        Ok(done.join("; "))
    }
}

/// The turn about `centre`, around `normal`, that takes the pointer from `from` to `at` (world
/// mm); none within a millimetre of the centre, where the angle means little.
pub(crate) fn turn_step(centre: DVec3, normal: DVec3, from: DVec3, at: DVec3) -> Option<DMat4> {
    let (a, b) = (from - centre, at - centre);
    let (a, b) = (a - normal * a.dot(normal), b - normal * b.dot(normal));
    if a.length() < 1.0 || b.length() < 1.0 {
        return None;
    }
    let angle = normal.dot(a.cross(b)).atan2(a.dot(b));
    Some(DMat4::from_translation(centre) * DMat4::from_axis_angle(normal, angle) * DMat4::from_translation(-centre))
}

/// The placement (scan 2's world → scan 1's) once the other scan has moved by `step` in the
/// world of the scan in the views (scan 2's when `editing_second`).
fn moved(pose: DMat4, step: DMat4, editing_second: bool) -> DMat4 {
    if editing_second {
        // Scan 1 moves in scan 2's world: its world → scan 2's becomes step ∘ pose⁻¹.
        pose * step.inverse()
    } else {
        step * pose
    }
}

/// Millimetres for the panel.
fn mm(x: f64) -> String {
    if x < 10.0 {
        format!("{x:.2} mm")
    } else {
        format!("{x:.0} mm")
    }
}

/// The two scans a mesh was made with (scan 1, scan 2): as they were named then, and an id made
/// from their own names, by which they are known again when *Hide identifiers* names them
/// otherwise (0: not known, as in older projects; the names count then).
#[derive(Clone, Debug)]
pub struct ScanPair {
    pub names: [String; 2],
    pub ids: [u64; 2],
}

impl ScanPair {
    /// The id of an image by its own name (FNV-1a: the same in every session).
    pub fn id(name: &str) -> u64 {
        name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)).max(1)
    }
}

impl PartialEq for ScanPair {
    fn eq(&self, o: &Self) -> bool {
        (0..2).all(|k| if self.ids[k] != 0 && o.ids[k] != 0 { self.ids[k] == o.ids[k] } else { self.names[k] == o.names[k] })
    }
}

impl From<[String; 2]> for ScanPair {
    fn from(names: [String; 2]) -> Self {
        Self { names, ids: [0; 2] }
    }
}

impl std::ops::Index<usize> for ScanPair {
    type Output = String;
    fn index(&self, k: usize) -> &String {
        &self.names[k]
    }
}

/// Where a mesh made from one of two open scans comes from (Make mesh): with it the Mesh tab
/// can send back how the mesh was moved there, as scan 2's placement.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshOrigin {
    /// 1 or 2.
    pub scan: u8,
    /// The two scans when it was made.
    pub scans: ScanPair,
    /// That scan's world (RAS mm) → the mesh's coordinates as made (LPS mm, on scan 1 for scan
    /// 2's meshes placed on it).
    pub made: DMat4,
    /// Where that scan's outputs are saved (its data's folder).
    pub save_dir: Option<PathBuf>,
}

impl MeshOrigin {
    /// Scan 2's placement on scan 1 (scan 2's world → scan 1's, RAS) that puts the scans as a
    /// mesh of each lies: `first` made from scan 1 and `second` from scan 2, each with the map
    /// from its coordinates as made to where it is now (in any one space).
    pub fn placement(first: (&MeshOrigin, DMat4), second: (&MeshOrigin, DMat4)) -> DMat4 {
        (first.1 * first.0.made).inverse() * (second.1 * second.0.made)
    }

    /// A file name for the placement: "<scan 2> to <scan 1>.tfm".
    pub fn file_name(&self) -> String {
        format!("{} to {}.tfm", safe(&self.scans[1]), safe(&self.scans[0]))
    }
}

/// Write scan 2's placement `pose` (scan 2's world → scan 1's) as an ITK transform with scan 1
/// fixed, as Save transform… does (Load… reads it back).
pub fn save_placement(path: &std::path::Path, pose: DMat4) -> Result<(), String> {
    mm_image::write_itk_transform(path, &mm_image::Transform { matrix: pose.inverse() }).map_err(|e| format!("Saving the transform: {e:#}"))
}

fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { '_' }).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mm_volume::geometry::Geometry;
    use polymix_workspace::agent::AgentReply;
    use serde_json::{json, Value};

    /// Vessels in scan 1's world (mm): a trunk, two branches and a sac, enough to pin down a
    /// turn about every axis.
    fn vessels(p: DVec3) -> bool {
        let tubes = [
            (DVec3::new(-16.0, -6.0, -10.0), DVec3::new(-2.0, 0.0, -2.0), 2.4),
            (DVec3::new(-2.0, 0.0, -2.0), DVec3::new(14.0, 8.0, 4.0), 1.8),
            (DVec3::new(-2.0, 0.0, -2.0), DVec3::new(6.0, -12.0, 9.0), 1.5),
            (DVec3::new(6.0, -12.0, 9.0), DVec3::new(-6.0, -15.0, 12.0), 1.2),
        ];
        let near = |a: DVec3, b: DVec3, r: f64| {
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            (p - (a + (b - a) * t)).length() <= r
        };
        tubes.iter().any(|&(a, b, r)| near(a, b, r)) || (p - DVec3::new(14.0, 8.0, 7.5)).length() <= 3.5
    }

    /// How far scan 1's world point `p` lies from the vessels' surface (mm).
    fn surface_distance(p: DVec3) -> f64 {
        let tubes = [
            (DVec3::new(-16.0, -6.0, -10.0), DVec3::new(-2.0, 0.0, -2.0), 2.4),
            (DVec3::new(-2.0, 0.0, -2.0), DVec3::new(14.0, 8.0, 4.0), 1.8),
            (DVec3::new(-2.0, 0.0, -2.0), DVec3::new(6.0, -12.0, 9.0), 1.5),
            (DVec3::new(6.0, -12.0, 9.0), DVec3::new(-6.0, -15.0, 12.0), 1.2),
        ];
        let tube = |a: DVec3, b: DVec3, r: f64| {
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            (p - (a + (b - a) * t)).length() - r
        };
        // The signed distance of the union, near enough at the surface.
        let d = tubes.iter().map(|&(a, b, r)| tube(a, b, r)).fold((p - DVec3::new(14.0, 8.0, 7.5)).length() - 3.5, f64::min);
        d.abs()
    }

    /// A scan of the vessels: `world_to_vessels` takes the scan's world to scan 1's.
    pub(crate) fn scan(name: &str, dims: [usize; 3], spacing: f64, axes: [DVec3; 3], centre: DVec3, world_to_vessels: DMat4) -> LoadedVolume {
        let half = |a: usize| (dims[a] as f64 - 1.0) * 0.5 * spacing;
        let origin = centre - (axes[0] * half(0) + axes[1] * half(1) + axes[2] * half(2));
        let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], [spacing; 3], axes, origin);
        let n = dims.iter().product::<usize>();
        let values = (0..n)
            .into_par_iter()
            .map(|k| {
                let v = DVec3::new((k % dims[0]) as f64, ((k / dims[0]) % dims[1]) as f64, (k / (dims[0] * dims[1])) as f64);
                if vessels(world_to_vessels.transform_point3(g.world(v))) { 300.0 } else { 20.0 }
            })
            .collect();
        LoadedVolume::from_values(name, dims, values, g)
    }

    pub(crate) fn source(name: &str) -> Source {
        Source { name: name.into(), first_file: None, files: 0, label: name.into(), volumes: 1, save_dir: None, image: None, missing: false }
    }

    /// Segment the bright voxels of the scan in the views as one segment.
    pub(crate) fn segment_vessels(ws: &mut SegmentationWorkspace) {
        let vol = ws.volume.clone().unwrap();
        let seg = ws.seg.as_mut().unwrap();
        let k = seg.add_segment(Some("lumen".into())).unwrap();
        let label = seg.segments[k].label;
        for (l, &v) in seg.labels.iter_mut().zip(vol.values.iter()) {
            if v > 100.0 {
                *l = label;
            }
        }
        seg.changed(true);
    }

    pub(crate) fn act(ws: &mut SegmentationWorkspace, ctx: &egui::Context, action: &str, args: Value) -> Result<Value, String> {
        let a = crate::agent::actions().into_iter().find(|a| a.name == action).expect("listed");
        a.check(&args)?;
        let AgentReply::Now(r) = crate::agent::act(ws, action, &args, ctx) else { panic!("answered now") };
        for _ in 0..4000 {
            polymix_workspace::Workspace::tick(ws, ctx, true);
            if ws.running.is_none() && ws.scans.loading.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        r
    }

    /// The largest distance between where `pose` and `truth` put scan 2's points on the vessels.
    fn error_mm(pose: DMat4, truth: DMat4, vol: &LoadedVolume) -> f64 {
        let mut worst = 0.0f64;
        for k in (0..vol.values.len()).step_by(7).filter(|&k| vol.values[k] > 100.0) {
            let d = vol.dims;
            let q = vol.geometry.world(DVec3::new((k % d[0]) as f64, ((k / d[0]) % d[1]) as f64, (k / (d[0] * d[1])) as f64));
            worst = worst.max((pose.transform_point3(q) - truth.transform_point3(q)).length());
        }
        worst
    }

    #[test]
    fn open_scans_are_named_as_the_browser_lists_them_now() {
        let ctx = egui::Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        let v = |name: &str| scan(name, [8, 8, 8], 1.0, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO, DMat4::IDENTITY);
        let entry = |name: &str| Volume {
            format: mm_volume::model::Format::Nifti1,
            kind: mm_volume::model::Kind::Image,
            name: name.into(),
            files: Vec::new(),
            bytes: 0,
            geometry: None,
            data_type: None,
            fields: Vec::new(),
            warnings: Vec::new(),
            voxels: mm_volume::model::Voxels::Unsupported("test".into()),
            window: None,
            photometric: None,
            patient: None,
            frame_time_ms: None, frame_of_reference: None,
        };
        ws.finish_loading(Ok(v("a")), false);
        ws.source = Some(source("a"));
        ws.finish_second(Ok(v("b")), source("b"));
        for s in [ws.source.as_mut(), ws.scans.other.as_mut().and_then(|o| o.source.as_mut())].into_iter().flatten() {
            s.image = Some(Arc::new(entry(&s.name)));
        }
        let made = ws.mesh_origin().unwrap();
        // An overlay over each scan, both read before.
        for name in ["over a", "over b"] {
            let values = vec![0.0; 512];
            ws.state.as_mut().unwrap().fusion = Some(polymix_imaging::Fusion { source: name.into(), ..polymix_imaging::Fusion::new(name, values, polymix_imaging::ColourMap::Hot) });
            ws.switch_scan().unwrap();
        }
        let hidden = |n: &str| n.replace('a', "1").replace('b', "2");
        ws.name_images(&hidden);
        assert_eq!(ws.scan_labels(), ("1".to_string(), "2".to_string()));
        assert_eq!(ws.state.as_ref().unwrap().fusion.as_ref().unwrap().name, "over 1");
        assert_eq!(ws.scans.other.as_ref().unwrap().state.as_ref().unwrap().fusion.as_ref().unwrap().name, "over 2");
        // Meshes made before are still these scans', and other scans' are not.
        assert_eq!(ws.mesh_origin().unwrap().scans, made.scans);
        assert!(ws.apply_mesh_placement(&made.scans, DMat4::IDENTITY).is_ok());
        assert!(ws.apply_mesh_placement(&["x".to_string(), "2".to_string()].into(), DMat4::IDENTITY).is_err());
        ws.name_images(&|n| n.to_string());
        assert_eq!(ws.scan_labels(), ("a".to_string(), "b".to_string()));
    }

    #[test]
    fn two_scans_are_registered_switched_shown_and_compared() {
        let ctx = egui::Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        // Scan 1: an MRI-like grid; scan 2: finer, on turned axes, placed by its scanner a little
        // off (truth: scan 2's world → scan 1's).
        let first = scan("mri", [56, 52, 40], 0.8, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(0.0, -2.0, 0.0), DMat4::IDENTITY);
        let truth = DMat4::from_translation(DVec3::new(2.5, -1.5, 1.0)) * DMat4::from_axis_angle(DVec3::new(0.3, -0.5, 1.0).normalize(), 0.09);
        let r = DMat3::from_axis_angle(DVec3::new(1.0, 1.0, 0.2).normalize(), 0.5);
        let second = scan("cbct", [72, 72, 60], 0.5, [r.x_axis, r.y_axis, r.z_axis], DVec3::new(1.0, -3.0, 2.0), truth);
        ws.finish_loading(Ok(first), false);
        ws.source = Some(source("mri"));
        segment_vessels(&mut ws);
        assert!(act(&mut ws, &ctx, "two_scans", json!({"switch_to": 2})).is_err(), "no second scan yet");
        ws.finish_second(Ok(second), source("cbct"));
        assert_eq!(ws.scans.pose, DMat4::IDENTITY, "the scans overlap where their scanners put them");
        // Segment scan 2: in the views, then back to scan 1, the crosshair on the same anatomy.
        let cursor_world = ws.volume.as_ref().unwrap().geometry.world(ws.state.as_ref().unwrap().cursor);
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 2})).unwrap();
        assert_eq!(ws.source.as_ref().unwrap().label, "cbct");
        assert_eq!(ws.seg.as_ref().unwrap().dims, [72, 72, 60]);
        let there = ws.volume.as_ref().unwrap().geometry.world(ws.state.as_ref().unwrap().cursor);
        assert!((there - cursor_world).length() < 0.5, "crosshair {there} vs {cursor_world}");
        // MPR's planes go with it, and 2D ends it.
        ws.set_mpr(true);
        let turned = polymix_imaging::mpr::turned(polymix_imaging::grid_frames(ws.volume.as_ref().unwrap()), 0, 0.3);
        ws.state.as_mut().unwrap().frames = Some(turned);
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 1})).unwrap();
        let s = ws.state.as_ref().unwrap();
        assert!(s.mpr && s.frames.unwrap().iter().flatten().zip(turned.iter().flatten()).all(|(a, b)| a.abs_diff_eq(*b, 1e-9)), "(placed where their scanners put them)");
        ws.set_mpr(false);
        // (Scan 2 was left in MPR, as a slab.)
        ws.scans.other.as_mut().unwrap().state.as_mut().unwrap().slab.mode = polymix_imaging::SlabMode::Max;
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 2})).unwrap();
        let s = ws.state.as_ref().unwrap();
        assert!(!s.mpr && s.frames.is_none() && s.slab.mode == polymix_imaging::SlabMode::Off);
        segment_vessels(&mut ws);
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 1})).unwrap();
        assert_eq!(ws.source.as_ref().unwrap().label, "mri");
        let before = error_mm(ws.scans.pose, truth, ws.scans.other_volume().unwrap());
        // Register the segments.
        act(&mut ws, &ctx, "two_scans", json!({"register": true, "search_mm": 4})).unwrap();
        let (_, fit, _) = ws.scans.fit.expect("registered");
        let after = error_mm(ws.scans.pose, truth, ws.scans.other_volume().unwrap());
        eprintln!("two scans: {before:.2} → {after:.3} mm; surfaces {:.3} mm apart (median), {:.0} % within 1 mm", fit.median_mm, fit.within_1mm * 100.0);
        assert!(after < 0.4, "{after}");
        assert!(fit.median_mm < 0.3);
        let state = crate::agent::tests_state(&mut ws);
        assert_eq!(state["two_scans"]["in_views"], 2 - 1);
        assert!(state["two_scans"]["registration"]["fit"]["median_mm"].as_f64().unwrap() < 0.3);
        // Undo takes it back; redo again.
        assert!(ws.scans.undo_pose() && ws.scans.pose == DMat4::IDENTITY);
        assert!(ws.scans.redo_pose());

        // Shown over scan 1 where it is placed, half and half; the fade is kept across switches.
        ws.place_other();
        let f = ws.state.as_ref().unwrap().fusion.clone().expect("shown");
        assert!(ws.scans.is_ours(&f) && (f.opacity - 0.5).abs() < 1e-6);
        let (v1, v2) = ws.scan_pair().map(|(a, b)| (a.clone(), b.clone())).unwrap();
        let expect = v2.geometry.matrix().inverse() * ws.scans.pose.inverse() * v1.geometry.matrix();
        assert!(f.placed.as_ref().unwrap().to_voxel.abs_diff_eq(expect, 1e-9));
        act(&mut ws, &ctx, "two_scans", json!({"fade": 0.2})).unwrap();
        ws.place_other();
        assert!((ws.state.as_ref().unwrap().fusion.as_ref().unwrap().opacity - 0.2).abs() < 1e-6);
        ws.switch_scan().unwrap();
        ws.place_other();
        let f = ws.state.as_ref().unwrap().fusion.clone().expect("shown");
        assert!((f.opacity - 0.8).abs() < 1e-6, "scan 1 over scan 2: 1 − fade");
        assert!(f.placed.as_ref().unwrap().to_voxel.abs_diff_eq(v1.geometry.matrix().inverse() * ws.scans.pose * v2.geometry.matrix(), 1e-9));
        // T (or the overlay's controls) changing the opacity is read back as the fade.
        ws.state.as_mut().unwrap().fusion.as_mut().unwrap().opacity = 1.0;
        ws.read_back();
        assert_eq!(ws.scans.look.fade, 0.0);
        // Closing the overlay hides the other scan.
        ws.state.as_mut().unwrap().fusion = None;
        ws.read_back();
        assert!(!ws.scans.show);
        ws.switch_scan().unwrap();

        // Save and load the placement (ITK, fixed: scan 1); invert.
        let dir = std::env::temp_dir().join(format!("polymix-two-scans-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cbct to mri.tfm");
        let pose = ws.scans.pose;
        act(&mut ws, &ctx, "two_scans", json!({"save_transform": path.to_string_lossy(), "overwrite": true})).unwrap();
        act(&mut ws, &ctx, "two_scans", json!({"reset": true})).unwrap();
        act(&mut ws, &ctx, "two_scans", json!({"load_transform": path.to_string_lossy()})).unwrap();
        assert!(ws.scans.pose.abs_diff_eq(pose, 1e-6));
        let t = mm_image::read_itk_transform(&path).unwrap();
        assert!(t.matrix.abs_diff_eq(pose.inverse(), 1e-6), "the file maps scan 1's world to scan 2's");
        std::fs::remove_dir_all(&dir).ok();
        act(&mut ws, &ctx, "two_scans", json!({"invert": true})).unwrap();
        assert!(ws.scans.pose.abs_diff_eq(pose.inverse(), 1e-9));
        act(&mut ws, &ctx, "two_scans", json!({"undo": true})).unwrap();
        // By hand: turns and shifts about scan 2's centre.
        act(&mut ws, &ctx, "two_scans", json!({"shift_mm": [1.0, 2.0, 3.0], "turn_deg": [0.0, 0.0, 0.0]})).unwrap();
        let c = centre_of(&v2);
        assert!((ws.scans.pose.transform_point3(c) - (c + DVec3::new(1.0, 2.0, 3.0))).length() < 1e-6);
        act(&mut ws, &ctx, "two_scans", json!({"undo": true})).unwrap();
        assert!(ws.scans.pose.abs_diff_eq(pose, 1e-6));

        // By the centerlines instead, from scan 2 laid far off and turned: each scan's first.
        assert!(act(&mut ws, &ctx, "two_scans", json!({"register_centerlines": true})).unwrap_err().contains("Scan 1 has no centerline"));
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen", "max_branches": 3})).unwrap();
        assert!(act(&mut ws, &ctx, "two_scans", json!({"register_centerlines": true})).unwrap_err().contains("Scan 2 has no centerline"));
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 2})).unwrap();
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen", "max_branches": 3})).unwrap();
        for second_in_views in [true, false] {
            if !second_in_views {
                act(&mut ws, &ctx, "two_scans", json!({"switch_to": 1})).unwrap();
            }
            let off = DMat4::from_translation(DVec3::new(60.0, -35.0, 20.0)) * DMat4::from_axis_angle(DVec3::new(1.0, 0.4, 0.2).normalize(), 0.7);
            ws.scans.set_pose(off);
            act(&mut ws, &ctx, "two_scans", json!({"register_centerlines": true, "agree_mm": 0.75})).unwrap();
            let state = crate::agent::tests_state(&mut ws)["two_scans"]["centerline_registration"].clone();
            let e = error_mm(ws.scans.pose, truth, &v2);
            eprintln!("by centerlines: {e:.2} mm at worst; {:?}", ws.message);
            assert!(e < 1.5, "{e} {state}");
            assert_eq!(state["placement_changed_since"], false);
            assert_eq!(state["fits"][0]["chosen"], true);
            // A large part of a segment that took no part is said.
            let told = |ws: &SegmentationWorkspace| ws.lines_json()["cautions"].to_string().contains("took no part");
            assert!(!told(&ws));
            ws.scans.line_fits.as_mut().unwrap().left_out[1] = 0.4;
            assert!(told(&ws));
            assert!(act(&mut ws, &ctx, "two_scans", json!({"choose_fit": 99})).is_err());
            assert!(ws.scans.undo_pose() && ws.scans.pose == off, "one step back");
        }
        ws.scans.set_pose(pose);
        ws.vessels.result = None;

        // Compare the centerline's lumen with scan 2's, placed by the registration.
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen"})).unwrap();
        assert!(ws.vessels.result.is_some(), "{:?}", ws.message);
        act(&mut ws, &ctx, "compare", json!({"with": "other_scan", "other": "lumen"})).unwrap();
        let s = ws.compare.summary(0).expect("compared");
        let d = s.diameter.expect("diameters");
        eprintln!("compared at {} stations: ⌀ test − reference {:+.3} ± {:.3} mm, off the test {}", s.compared, d.mean, d.sd, s.off_test);
        assert!(s.compared > 10 && s.off_test * 10 < s.compared);
        assert!(d.mean.abs() < 0.4, "{d:?}");
        assert!(ws.compare.result.as_ref().unwrap().settings["transform"]["two_scans"].is_string());

        // Meshes: scan 2's, placed on scan 1 as registered, lie on scan 1's vessels (in LPS);
        // in scan 2's own space they lie off them by the scanners' misplacement.
        let make = |ws: &mut SegmentationWorkspace| {
            ws.make_mesh(&ctx);
            while ws.running.is_some() {
                polymix_workspace::Workspace::tick(ws, &ctx, true);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let (mut meshes, _) = ws.take_meshes();
            assert_eq!(meshes.len(), 1, "{:?}", ws.message);
            meshes.remove(0)
        };
        let off_vessels = |mesh: &mm_core::Mesh| {
            let mut d: Vec<f64> = mesh.positions().iter().map(|p| surface_distance(DVec3::new(-p.x, -p.y, p.z))).collect();
            d.sort_by(f64::total_cmp);
            d[d.len() / 2]
        };
        let (name, first_mesh, first_origin) = make(&mut ws);
        assert_eq!(name, "lumen · scan 1");
        ws.switch_scan().unwrap();
        let (name, placed, second_origin) = make(&mut ws);
        assert_eq!(name, "lumen · scan 2");
        assert!(ws.message.as_ref().unwrap().0.contains("placed on scan 1"));
        // Each mesh knows its scan: the placement read from the two unmoved is the scans'.
        let (o1, o2) = (first_origin.unwrap(), second_origin.unwrap());
        assert_eq!((o1.scan, o2.scan, &o1.scans), (1, 2, &o2.scans));
        let pose = ws.scans.pose;
        assert!(MeshOrigin::placement((&o1, DMat4::IDENTITY), (&o2, DMat4::IDENTITY)).abs_diff_eq(pose, 1e-9));
        // Scan 2's mesh moved in the Mesh tab: scan 2's placement follows when sent back
        // (undoable); one from other scans, or a mirror, is refused.
        let shift = DMat4::from_translation(DVec3::new(-3.0, 1.0, 0.5));
        let sent = MeshOrigin::placement((&o1, DMat4::IDENTITY), (&o2, shift));
        assert!(ws.apply_mesh_placement(&["other".to_string(), o1.scans[1].clone()].into(), sent).unwrap_err().contains("made from other"));
        assert!(ws.apply_mesh_placement(&o1.scans, DMat4::from_scale(DVec3::new(-1.0, 1.0, 1.0))).is_err());
        let said = ws.apply_mesh_placement(&o1.scans, sent).unwrap();
        assert!(said.contains("moved 3.20 mm"), "{said}");
        assert!(ws.scans.pose.abs_diff_eq(sent, 1e-9) && !sent.abs_diff_eq(pose, 1e-3));
        ws.scans.undo_pose();
        assert!(ws.scans.pose.abs_diff_eq(pose, 1e-12));
        act(&mut ws, &ctx, "two_scans", json!({"meshes_on_scan_1": false})).unwrap();
        let (_, own, own_origin) = make(&mut ws);
        // In scan 2's own space, its origin says so: lying there unmoved, it says the scanners
        // agree; moved onto scan 1's mesh by the placement, it gives that placement.
        let own_origin = own_origin.unwrap();
        assert!(MeshOrigin::placement((&o1, DMat4::IDENTITY), (&own_origin, DMat4::IDENTITY)).abs_diff_eq(DMat4::IDENTITY, 1e-9));
        let onto = o1.made * pose * own_origin.made.inverse();
        assert!(MeshOrigin::placement((&o1, DMat4::IDENTITY), (&own_origin, onto)).abs_diff_eq(pose, 1e-9));
        let (d1, d2, d_own) = (off_vessels(&first_mesh), off_vessels(&placed), off_vessels(&own));
        eprintln!("meshes off scan 1's vessels (median): scan 1 {d1:.3} mm, scan 2 placed {d2:.3} mm, in its own space {d_own:.3} mm");
        assert!(d1 < 0.3 && d2 < 0.3 && d_own > 1.0);
        // Sent back from the Mesh tab (scan 1's space), scan 2's mesh lands on scan 2's lumen.
        act(&mut ws, &ctx, "two_scans", json!({"meshes_on_scan_1": true})).unwrap();
        ws.import_mesh("back".into(), placed, &ctx);
        while ws.running.is_some() {
            polymix_workspace::Workspace::tick(&mut ws, &ctx, true);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let seg = ws.seg.as_ref().unwrap();
        let (a, b) = (seg.segments[0].label, seg.segments[1].label);
        assert!(ws.message.as_ref().is_some_and(|m| !m.1), "{:?}", ws.message);
        // (Segments do not overlap: the mesh's voxels took the lumen's; compare with a fresh
        // threshold of the image.)
        let vol = ws.volume.clone().unwrap();
        let (mut both, mut either) = (0usize, 0usize);
        for (&l, &v) in seg.labels.iter().zip(vol.values.iter()) {
            let (x, y) = (v > 100.0, l == b);
            both += (x && y) as usize;
            either += (x || y) as usize;
        }
        let _ = a;
        let jaccard = both as f64 / either.max(1) as f64;
        eprintln!("mesh sent back onto scan 2: Jaccard {jaccard:.3} with its lumen");
        assert!(jaccard > 0.75, "{jaccard}");
        ws.switch_scan().unwrap();

        // Closing scan 2 with its segments edited asks first.
        assert!(act(&mut ws, &ctx, "two_scans", json!({"close": true})).is_err());
        act(&mut ws, &ctx, "two_scans", json!({"close": true, "discard_edits": true})).unwrap();
        assert!(ws.scans.other.is_none() && ws.state.as_ref().unwrap().fusion.is_none());
    }

    #[test]
    fn nothing_is_registered_while_another_scan_2_is_read() {
        let ctx = egui::Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        let off = DMat4::from_translation(DVec3::new(4.0, -3.0, 2.0));
        ws.finish_loading(Ok(scan("mri", [56, 52, 40], 0.8, axes, DVec3::ZERO, DMat4::IDENTITY)), false);
        ws.source = Some(source("mri"));
        segment_vessels(&mut ws);
        ws.finish_second(Ok(scan("cbct", [56, 52, 40], 0.8, axes, DVec3::ZERO, off)), source("cbct"));
        ws.switch_scan().unwrap();
        segment_vessels(&mut ws);
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen"})).unwrap();
        ws.switch_scan().unwrap();
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen"})).unwrap();
        // Another image is opened as scan 2: until it is there, the scan 2 it replaces is not
        // registered, or the result would place the new one.
        let dir = std::env::temp_dir().join(format!("polymix-replace-scan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("other.nii");
        let other = scan("other", [40, 40, 40], 1.0, axes, DVec3::ZERO, DMat4::IDENTITY);
        mm_volume::write::nifti(&path, mm_volume::write::Data::F32(&other.values), other.dims, &other.geometry, "", mm_volume::write::Intent::None).unwrap();
        let mm_volume::scan::Found::Volume(v) = mm_volume::scan::classify(&path, std::fs::metadata(&path).unwrap().len()) else { panic!() };
        ws.open_second(&v, "other", None, &ctx).unwrap();
        for r in [ws.start_line_registration(&ctx), ws.start_registration(false, &ctx), ws.start_image_registration(&ctx), ws.start_every_method(&ctx), ws.register_points().map(|r| r.0), ws.switch_scan()] {
            assert!(r.is_err_and(|e| e.contains("Wait for the scan")));
        }
        assert!(ws.running.is_none());
        while ws.scans.loading.is_some() {
            polymix_workspace::Workspace::tick(&mut ws, &ctx, true);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!((ws.scan_labels().1.as_str(), ws.scans.pose), ("other", DMat4::IDENTITY), "{:?}", ws.message);
        // Nor is scan 2 replaced under a registration.
        ws.running = Some(Running { what: "Registering".into(), job: Job::spawn("Registering", ctx.clone(), |_| anyhow::bail!("done")), bypass: false });
        assert!(ws.open_second(&v, "other", None, &ctx).is_err());
    }

    /// Scan 1 in the views, scan 2 beside it a little off and on another grid, each with a segment.
    pub(crate) fn two_scans() -> SegmentationWorkspace {
        let mut ws = SegmentationWorkspace::new(&egui::Context::default(), None);
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        ws.finish_loading(Ok(scan("mri", [28, 26, 20], 1.6, axes, DVec3::ZERO, DMat4::IDENTITY)), false);
        ws.source = Some(source("mri"));
        segment_vessels(&mut ws);
        ws.finish_second(Ok(scan("cbct", [24, 24, 22], 1.5, axes, DVec3::new(2.0, -1.0, 1.0), DMat4::IDENTITY)), source("cbct"));
        ws.switch_scan().unwrap();
        segment_vessels(&mut ws);
        ws.switch_scan().unwrap();
        ws
    }

    #[test]
    fn the_other_scan_is_lent_to_the_workspace_and_given_back() {
        let mut ws = two_scans();
        ws.scans.set_pose(DMat4::from_translation(DVec3::new(1.0, 2.0, 3.0)));
        ws.effect = Some(Effect::ThresholdGrow);
        ws.follow_effect();
        ws.markers = vec![DVec3::splat(4.0)];
        ws.scans.other.as_mut().unwrap().state.as_mut().unwrap().cursor = DVec3::new(3.0, 5.0, 7.0);
        ws.place_other();
        let whole = |ws: &SegmentationWorkspace| {
            let o = ws.scans.other.as_ref().unwrap();
            let one = |v: &Option<Arc<LoadedVolume>>, seg: &Option<Segmentation>, st: &Option<ViewState>, markers: &Vec<DVec3>, made_for| {
                let (seg, st) = (seg.as_ref().unwrap(), st.as_ref().unwrap());
                (Arc::as_ptr(v.as_ref().unwrap()), seg.version, st.cursor, st.fusion.clone(), markers.clone(), made_for)
            };
            (one(&ws.volume, &ws.seg, &ws.state, &ws.markers, ws.made_for), one(&o.volume, &o.seg, &o.state, &o.markers, o.made_for), ws.scans.editing_second)
        };
        for second in [false, true] {
            if second {
                ws.switch_scan().unwrap();
            }
            let before = whole(&ws);
            let (v1, v2) = ws.scan_pair().map(|(a, b)| (a.clone(), b.clone())).unwrap();
            for (n, v) in [(0, &v1), (1, &v2), (1, &v2), (0, &v1)] {
                let (lent, to_other, pair) = ws.on_side(n, |ws| {
                    let pair = ws.scan_pair().unwrap();
                    (Arc::ptr_eq(ws.volume.as_ref().unwrap(), v), ws.scans.to_other_world(), Arc::ptr_eq(pair.0, &v1) && Arc::ptr_eq(pair.1, &v2))
                });
                assert!(lent && pair, "scan {}", n + 1);
                assert_eq!(to_other, if n == 0 { ws.scans.pose.inverse() } else { ws.scans.pose });
                assert!(whole(&ws) == before, "as it was after scan {}", n + 1);
            }
        }
    }

    #[test]
    fn points_and_shapes_in_progress_stay_with_their_scan() {
        let mut ws = two_scans();
        let vol = ws.volume.clone().unwrap();
        ws.settings.as_mut().unwrap().threshold = (100.0, 400.0);
        ws.effect = Some(Effect::ThresholdGrow);
        // (A frame's keys, which drop the points of the effect before.)
        let ctx = egui::Context::default();
        let frame = |ws: &mut SegmentationWorkspace| {
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0))), ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                ws.place_other();
                ws.keys(ui.ctx());
                ws.read_back();
                ws.views_ui(ui, None)
            });
        };
        frame(&mut ws);
        let inside = (0..vol.values.len()).find(|&i| vol.values[i] > 100.0).unwrap();
        let d = vol.dims;
        let seed = DVec3::new((inside % d[0]) as f64, ((inside / d[0]) % d[1]) as f64, (inside / (d[0] * d[1])) as f64);
        ws.place_point(crate::points::Set::Markers, seed);
        frame(&mut ws);
        ws.grow.as_mut().expect("a region from the seed").reach_to(6.0, &vol, ws.seg.as_ref().unwrap());
        let grown = ws.grow.as_ref().unwrap().count();
        assert!(grown > 1);
        // Scan 2 starts with none, and takes one of its own.
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert!(ws.markers.is_empty() && ws.grow.is_none());
        assert!(ws.points.shown(crate::points::Set::Markers, 0, seed).1 == 0.0, "none is selected there");
        ws.place_point(crate::points::Set::Markers, DVec3::splat(3.0));
        frame(&mut ws);
        // Scan 1's are as they were, with the reach they had.
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert_eq!(ws.markers, [seed]);
        assert_eq!(ws.grow.as_ref().map(|g| (g.count(), g.mm)), Some((grown, 6.0)));
        // Another effect chosen meanwhile: they are not for it, whether or not a frame passed.
        ws.switch_scan().unwrap();
        assert_eq!(ws.markers, [DVec3::splat(3.0)]);
        ws.effect = Some(Effect::DrawTube);
        ws.switch_scan().unwrap();
        assert!(ws.markers.is_empty() && ws.grow.is_none());
        ws.place_point(crate::points::Set::Markers, seed);
        frame(&mut ws);
        assert_eq!(ws.markers, [seed], "the new effect's own point stays");
        ws.switch_scan().unwrap();
        assert!(ws.markers.is_empty(), "scan 2's was for the effect before");
        // A shape half drawn waits on its scan too.
        ws.switch_scan().unwrap();
        ws.effect = Some(Effect::Draw);
        frame(&mut ws);
        let axial = ws.rects[0].center();
        for (pos, pressed) in [(axial, true), (axial, false), (axial + egui::vec2(40.0, 0.0), true), (axial + egui::vec2(40.0, 0.0), false)] {
            let input = |e| egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0))), events: vec![e], ..Default::default() };
            for e in [egui::Event::PointerMoved(pos), egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE }] {
                let _ = ctx.run_ui(input(e), |ui| ws.views_ui(ui, None));
            }
        }
        let drawn = ws.sketch.as_ref().expect("half drawn").points.clone();
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert!(ws.sketch.is_none());
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert_eq!(ws.sketch.as_ref().map(|s| &s.points), Some(&drawn));
        // So do a part selected, a seeded result and a local histogram's region.
        ws.effect = Some(Effect::SelectPart);
        frame(&mut ws);
        let labels = &ws.seg.as_ref().unwrap().labels;
        let i = labels.iter().position(|&l| l != 0).unwrap();
        ws.place_point(crate::points::Set::Markers, DVec3::new((i % d[0]) as f64, ((i / d[0]) % d[1]) as f64, (i / (d[0] * d[1])) as f64));
        frame(&mut ws);
        let part = ws.part.as_ref().expect("a part").id;
        ws.seeded = Some(crate::Seeded { effect: Effect::GrowFromSeeds, version: 7, labels: vec![1; vol.values.len()], seeds: vec![1] });
        ws.effect = Some(Effect::Threshold);
        let plane = mm_volume::slice::Plane::Axial;
        ws.local = Some(crate::sketch::LocalRegion { plane, slice: 3, on: None, outline: vec![(1.0, 1.0)], line: false, values: vec![1.0], hist: Histogram::of(&vol, 8) });
        ws.made_for = ws.effect;
        ws.flip();
        assert!(ws.part.is_none() && ws.seeded.is_none() && ws.local.is_none());
        ws.flip();
        assert_eq!((ws.part.as_ref().map(|p| p.id), ws.seeded.as_ref().map(|s| s.version), ws.local.as_ref().map(|l| l.slice)), (Some(part), Some(7), Some(3)));
    }

    #[test]
    fn an_overlay_lands_on_the_scan_it_was_chosen_for() {
        use polymix_workspace::Workspace;
        let ctx = egui::Context::default();
        let mut ws = two_scans();
        // One being read over the scan in the views, let go when told to.
        let choose = |ws: &mut SegmentationWorkspace, name: &'static str| {
            let (go, wait) = std::sync::mpsc::channel::<()>();
            let n = ws.volume.as_ref().unwrap().values.len();
            let job = Job::spawn("Loading the overlay", ctx.clone(), move |_| {
                wait.recv()?;
                Ok(Fusion { source: name.into(), ..Fusion::new(name, vec![0.0; n], ColourMap::Hot) })
            });
            ws.fusion_job = Some(OverlayLoad { job, cancel: Default::default() });
            go
        };
        let land = |ws: &mut SegmentationWorkspace, go: std::sync::mpsc::Sender<()>| {
            ws.tick(&ctx, false);
            assert!(!ws.script_idle() && ws.overlay_loading(), "being read, whichever scan is in the views");
            go.send(()).unwrap();
            for _ in 0..2000 {
                ws.tick(&ctx, false);
                if ws.script_idle() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            panic!("not read");
        };
        // What the frame does around the toolbar.
        let frame = |ws: &mut SegmentationWorkspace| {
            ws.place_other();
            ws.read_back();
        };
        let over = |st: &Option<ViewState>| st.as_ref().unwrap().fusion.as_ref().map(|f| f.name.clone());
        frame(&mut ws);
        assert_eq!(over(&ws.state).as_deref(), Some("cbct"));
        let go = choose(&mut ws, "vesselness");
        ws.switch_scan().unwrap();
        frame(&mut ws);
        land(&mut ws, go);
        frame(&mut ws);
        // Over scan 1, beside; scan 2 in the views still has scan 1 over it.
        assert!(ws.scans.editing_second && ws.takes_names());
        assert_eq!((over(&ws.scans.other.as_ref().unwrap().state).as_deref(), over(&ws.state).as_deref()), (Some("vesselness"), Some("mri")));
        assert!(ws.message.as_ref().is_some_and(|m| !m.1 && m.0.contains("scan 1")), "{:?}", ws.message);
        // It stands in for scan 2 while scan 1 is in the views, and hides it no longer than that.
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert_eq!((over(&ws.state).as_deref(), ws.scans.show), (Some("vesselness"), true));
        ws.switch_scan().unwrap();
        frame(&mut ws);
        assert_eq!(over(&ws.state).as_deref(), Some("mri"));
        ws.switch_scan().unwrap();
        ws.place_other();
        ws.close_overlay();
        ws.read_back();
        assert_eq!((over(&ws.state).as_deref(), ws.scans.show), (Some("cbct"), true));
        // Chosen for the scan in the views, it hides the other scan, as closing that one does.
        let go = choose(&mut ws, "n4");
        land(&mut ws, go);
        frame(&mut ws);
        assert_eq!((over(&ws.state).as_deref(), ws.scans.show), (Some("n4"), false));
        ws.close_overlay();
        frame(&mut ws);
        assert_eq!(over(&ws.state), None);
        ws.scans.show = true;
        ws.place_other();
        ws.close_overlay();
        ws.read_back();
        assert!(!ws.scans.show && over(&ws.state).is_none());
    }

    #[test]
    fn either_scans_slices_are_drawn_in_views_of_their_own() {
        let mut ws = two_scans();
        ws.effect = Some(Effect::Threshold);
        let ctx = egui::Context::default();
        let draw = |ws: &mut SegmentationWorkspace, order: [usize; 2]| {
            let mut ids = [Vec::new(), Vec::new()];
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0))), ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                for n in order {
                    let rects = std::array::from_fn(|k| egui::Rect::from_min_size(egui::pos2(300.0 * k as f32, 300.0 * n as f32), egui::vec2(296.0, 296.0)));
                    let live = n == ws.scans.editing_second as usize;
                    ids[n] = ws.on_side(n, |ws| {
                        let vol = ws.volume.clone().unwrap();
                        let show = ws.slice_views(ui, &vol, rects, live, Some(n));
                        ws.slice_overlays(ui, &vol, &show.maps, live);
                        // The effect's preview is the scan in use's; the other shows its segments.
                        assert_eq!(matches!(ws.overlay.0, Some(OverlayKey::Preview(..))), live, "scan {}", n + 1);
                        assert_eq!(matches!(ws.overlay.0, Some(OverlayKey::Labels(..))), !live, "scan {}", n + 1);
                        assert_eq!(show.maps.len(), 3);
                        show.responses.iter().map(|(_, r)| r.response.id).collect()
                    });
                }
            });
            ids
        };
        let first = draw(&mut ws, [0, 1]);
        assert_eq!(draw(&mut ws, [1, 0]), first, "the ids do not depend on the order");
        assert!(first[0].iter().all(|id| !first[1].contains(id)));
        ws.switch_scan().unwrap();
        assert_eq!(draw(&mut ws, [0, 1]), first, "nor on the scan in use");
    }

    #[test]
    fn planes_carried_by_an_affine_stay_at_right_angles() {
        let m = DMat4::from_cols_array_2d(&[[1.2, 0.1, 0.0, 0.0], [0.3, 0.9, -0.2, 0.0], [0.0, 0.25, 1.1, 0.0], [5.0, -3.0, 2.0, 1.0]]);
        let frames = polymix_imaging::PLANES.map(polymix_imaging::oblique::standard_frame);
        let out = frames.map(|f| carried(f, &m));
        for (f, g) in frames.iter().flatten().zip(out.iter().flatten()) {
            assert!((g.length() - 1.0).abs() < 1e-12 && f.dot(*g) > 0.9);
        }
        for a in 0..9 {
            for b in 0..9 {
                let (f, g) = (|n: usize| frames[n / 3][n % 3], |n: usize| out[n / 3][n % 3]);
                assert!((f(a).dot(f(b)) - g(a).dot(g(b))).abs() < 1e-12, "angles kept");
            }
        }
    }

    #[test]
    fn a_shift_drag_turns_about_the_crosshair() {
        let (c, n) = (DVec3::new(1.0, 2.0, 3.0), DVec3::Z);
        // A quarter turn of the pointer about the crosshair (off the plane too: only the turn in
        // it counts).
        let t = turn_step(c, n, c + DVec3::new(5.0, 0.0, 0.0), c + DVec3::new(0.0, 8.0, 2.0)).unwrap();
        assert!(t.transform_point3(c).abs_diff_eq(c, 1e-12), "the crosshair stays");
        assert!(t.transform_point3(c + DVec3::X * 3.0).abs_diff_eq(c + DVec3::Y * 3.0, 1e-12));
        assert!(t.transform_point3(c + DVec3::Z).abs_diff_eq(c + DVec3::Z, 1e-12), "around the normal");
        assert!(turn_step(c, n, c + DVec3::new(0.5, 0.0, 0.0), c + DVec3::Y * 4.0).is_none());
    }

    #[test]
    fn dragging_moves_the_other_scan_over_the_one_in_the_views() {
        let pose = DMat4::from_translation(DVec3::new(5.0, 0.0, 0.0)) * DMat4::from_rotation_z(0.2);
        let step = DMat4::from_translation(DVec3::new(0.0, 1.0, 0.0));
        let q = DVec3::new(3.0, 4.0, 5.0);
        // Scan 1 in the views: scan 2's points move by the step in scan 1's world.
        assert!(moved(pose, step, false).transform_point3(q).abs_diff_eq(pose.transform_point3(q) + DVec3::Y, 1e-12));
        // Scan 2 in the views: scan 1's points move by the step in scan 2's world.
        let p = DVec3::new(-1.0, 2.0, 0.5);
        let m = moved(pose, step, true);
        assert!(m.inverse().transform_point3(p).abs_diff_eq(pose.inverse().transform_point3(p) + DVec3::Y, 1e-12));
    }

    #[test]
    fn placement_fields_round_trip() {
        let c = DVec3::new(10.0, -20.0, 5.0);
        let p = [3.0, -2.0, 15.0, 1.5, -4.0, 2.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0];
        let back = pose_params(pose_of_params(&p, c), c);
        for (a, b) in p.iter().zip(back) {
            assert!((a - b).abs() < 1e-9, "{p:?} → {back:?}");
        }
        // The shift is of the centre.
        let m = pose_of_params(&[0.0, 0.0, 30.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], c);
        assert!((m.transform_point3(c) - (c + DVec3::new(1.0, 2.0, 3.0))).length() < 1e-9);
    }
}

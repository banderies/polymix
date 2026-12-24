//! The Volumes workspace: the volume selected in the Browser workspace, in three planes —
//! axial (top left), sagittal (bottom left) and coronal (bottom right) — beside a 3D view
//! (top right), with an editor on the left like 3D Slicer's Segment Editor: segments, effects
//! (threshold, paint, erase, flood fill, islands, margin, smoothing, logical operators),
//! masking, undo, saving, and meshes for the Mesh workspace.
//!
//! It depends only on `polymix-workspace` and the libraries (`mm-volume`, `mm-segment`,
//! `polymix-imaging`), never on another workspace: the shell hands it the Browser workspace's
//! selection through [`SegmentationWorkspace::show_volume`] and takes its meshes through
//! [`SegmentationWorkspace::take_meshes`].

mod agent;
/// The image's name at the head of the toolbar: a long one is cut off with …, so that the buttons
/// keep their row.
fn toolbar_name(ui: &mut egui::Ui, name: &str) -> egui::Response {
    const MOST: f32 = 180.0;
    let text = egui::RichText::new(name).strong();
    let wide = egui::WidgetText::from(text.clone()).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body).size().x;
    if wide <= MOST {
        return ui.label(text);
    }
    ui.add_sized([MOST, ui.spacing().interact_size.y], egui::Label::new(text).truncate())
}

#[cfg(test)]
mod bench;
mod card;
mod compare;
mod drag;
mod effects;
mod images;
mod import;
mod panel;
mod lines;
mod look;
mod mpr;
mod pair;
mod picture;
mod planar;
mod points;
mod profile;
mod saved;
mod scans;
pub use saved::SavedWork;
pub use scans::{save_placement, MeshOrigin, ScanPair};
mod segmentation;
mod sketch;
mod vessel_follow;
mod vessel_marks;
mod vessel_pane;
mod vessel_path;
mod vessels;
mod view3d;

use eframe::egui_wgpu;
use effects::{Effect, Histogram, IslandOp, LogicalOp, Op, Outcome, Settings, SmoothMethod};
use egui::{Color32, Rect};
use glam::DVec3;
use mm_core::Mesh;
use mm_segment::SegmentInfo;
use mm_volume::geometry::Geometry;
use mm_volume::load::{load_volume, LoadedVolume};
use mm_volume::model::Volume;
use mm_volume::slice::{plane_axes, Plane};
use polymix_imaging::{LabelOverlay, SliceOptions, SliceResponse, SliceView, ViewState, VolumeView3d};
use polymix_workspace::file_dialog;
use polymix_workspace::jobs::Job;
use polymix_workspace::Workspace;
use rayon::prelude::*;
use segmentation::{EditableArea, Masking, Mode, Overwrite, Segmentation};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// Largest volume loaded (voxels; 4 bytes each in memory).
const MAX_VOXELS: usize = 400_000_000;
const WARN: Color32 = Color32::from_rgb(240, 170, 90);
/// Keys of the Load and Save segmentation panels (see [`file_dialog`]).
const LOAD_DIALOG: &str = "segmentation.load";
const SAVE_DIALOG: &str = "segmentation.save";
/// Behind and between the views.
const BACKDROP: Color32 = Color32::from_rgb(12, 12, 14);
/// The planes, in the order of [`SegmentationWorkspace::views`].
const PLANES: [Plane; 3] = [Plane::Axial, Plane::Sagittal, Plane::Coronal];

/// The volume shown: enough of the Browser workspace's entry to recognise it again.
#[derive(Clone)]
struct Source {
    name: String,
    first_file: Option<PathBuf>,
    files: usize,
    /// Its name as the Browser workspace lists it (identifiers masked when hidden there).
    label: String,
    /// Volumes in a 4D set (only the first is shown).
    volumes: usize,
    /// Where images made from it (Mask volume, Split volume) are saved: with its scans, in
    /// the folder added in the Browser workspace that holds it.
    save_dir: Option<PathBuf>,
    /// The Browser workspace's entry itself: where its files are, for a project to read it again.
    image: Option<Arc<Volume>>,
    /// Its files were not found when a project was opened: an empty image is shown for it.
    missing: bool,
}

impl Source {
    fn new(v: &Volume, label: &str, save_dir: Option<PathBuf>) -> Self {
        Self { name: v.name.clone(), first_file: v.files.first().cloned(), files: v.files.len(), label: label.to_string(), volumes: v.geometry.as_ref().map_or(1, |g| g.dims[3]), save_dir, image: Some(Arc::new(v.clone())), missing: false }
    }

    fn is(&self, v: &Volume) -> bool {
        self.name == v.name && self.files == v.files.len() && self.first_file.as_ref() == v.files.first()
    }
}

/// An image's value as the status bar writes it.
fn value_text(value: f32) -> String {
    if value.fract() == 0.0 { format!("{value:.0}") } else { format!("{value:.3}") }
}

/// Whether a volume's grid is `g`'s, so a segmentation of one fits the other (e.g. an
/// N4-corrected copy of the same series).
fn same_grid(g: &Geometry, v: Option<&Geometry>) -> bool {
    v.is_some_and(|h| h.dims[..3] == g.dims[..3] && (h.matrix() - g.matrix()).to_cols_array().iter().all(|d| d.abs() < 1e-3))
}

/// A volume being read in the background.
struct Loading {
    job: Job<LoadedVolume>,
    progress: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
    /// Keep the segmentation (the new volume has the same grid).
    keep: bool,
}

impl Loading {
    fn start(v: &Volume, keep: bool, ctx: &egui::Context) -> Self {
        let v = v.clone();
        let progress = Arc::new(AtomicU32::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let (p, c) = (progress.clone(), cancel.clone());
        // The loader reports from several threads, so it gets its own progress and cancel
        // flags rather than the job's.
        let job = Job::spawn("Loading volume", ctx.clone(), move |_| {
            let report = move |f: f32| {
                p.store(f.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
                !c.load(Ordering::Relaxed)
            };
            load_volume(&v, MAX_VOXELS, &report)
        });
        Self { job, progress, cancel, keep }
    }

    fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }
}

impl Drop for Loading {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Whole-volume work in the background.
struct Running {
    what: String,
    job: Job<Outcome>,
    /// Its edits ignore the masking settings (Logical's Bypass masking).
    bypass: bool,
}

/// What the threshold preview was made from.
#[derive(Clone, Copy, PartialEq)]
struct PreviewKey {
    version: u64,
    range: (f32, f32),
    masking: Masking,
    label: u8,
}

/// What the slice views' labels show: the segmentation (at a version) or a preview, in the
/// segments' colours (at a style version).
#[derive(Clone, Copy, PartialEq, Hash)]
enum OverlayKey {
    Labels(u64, u64),
    Preview(u64, u64),
    /// Threshold grow's or Select part's region over the labels: (region id, its version, style).
    Region(u64, u64, u64),
}

/// What the views show of `seg` in the scan in use: the labels, or over them the region being
/// grown (Select part's `part`, or Threshold grow's), or the threshold `preview`.
fn shown_labels<'a>(part: Option<&'a drag::Reach>, grow: Option<&'a drag::Reach>, preview: Option<&'a (PreviewKey, u64, Vec<u8>)>, seg: Option<&'a Segmentation>) -> Option<(OverlayKey, &'a [u8])> {
    let style = seg.map_or(0, |s| s.style_version);
    match (part.or(grow.filter(|g| g.count() > 0)), preview, seg) {
        (Some(r), _, _) => Some((OverlayKey::Region(r.id, r.version, style), &r.overlay)),
        (None, Some((_, id, labels)), _) => Some((OverlayKey::Preview(*id, style), labels)),
        (None, None, Some(seg)) => Some((OverlayKey::Labels(seg.version, style), &seg.labels)),
        _ => None,
    }
}

/// The last brush dab of the stroke going on: where, how, and the label map's version after
/// it. While all of it holds, painting that dab again would change nothing.
#[derive(Clone, Copy, PartialEq)]
struct DabKey {
    at: DVec3,
    label: u8,
    erase: bool,
    radius: f64,
    tip: effects::Tip,
    masking: Masking,
    version: u64,
}

/// The Overlay menu's image being read in the background. Dropping it (another is chosen, or
/// the overlay is removed) stops the read.
struct OverlayLoad {
    job: Job<polymix_imaging::Fusion>,
    cancel: Arc<AtomicBool>,
}

impl Drop for OverlayLoad {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub struct SegmentationWorkspace {
    source: Option<Source>,
    volume: Option<Arc<LoadedVolume>>,
    loading: Option<Loading>,
    error: Option<String>,
    /// Cursor and window, shared by the views.
    state: Option<ViewState>,
    /// Axial, sagittal, coronal.
    views: [SliceView; 3],
    view3d: VolumeView3d,
    crosshair: bool,
    /// What is written and drawn over the slice views is shown (Space).
    info: bool,
    /// The crosshair setting from before MPR.
    crosshair_2d: Option<bool>,
    /// The planes changed under a left drag: it does nothing more until the button is up.
    press_again: bool,
    /// A menu was open when the left button went down: the click only closes it.
    press_closes_menu: bool,
    smooth: bool,
    /// The voxel under the pointer, and in which view.
    hover: Option<(Plane, DVec3)>,
    /// Where the views were drawn last frame: axial, 3D, sagittal, coronal (for scripts);
    /// `Rect::NOTHING` for a view hidden by another filling the view area.
    rects: [Rect; 4],
    /// The view (index into `rects`) filling the view area, if one was double-clicked.
    maximized: Option<usize>,
    script: VecDeque<String>,

    seg: Option<Segmentation>,
    hist: Option<Histogram>,
    settings: Option<Settings>,
    effect: Option<Effect>,
    masking: Masking,
    /// Fill opacity of segments in the slice views.
    opacity: f32,
    running: Option<Running>,
    /// Where the brush stroke in progress last was.
    stroke: Option<DVec3>,
    /// Its last dab.
    last_dab: Option<DabKey>,
    preview: Option<(PreviewKey, u64, Vec<u8>)>,
    previews_made: u64,
    /// What the slice views' labels show, and the version handed to them.
    overlay: (Option<OverlayKey>, u64),
    /// The outcome of the last edit (an error when true).
    message: Option<(String, bool)>,
    /// Meshes for the Mesh workspace.
    outbox: Vec<(String, Mesh, Option<MeshOrigin>)>,
    /// They were made for an agent (Mesh adds them without asking).
    outbox_by_agent: bool,
    /// Images saved for the Browser workspace (Mask volume).
    volume_outbox: Vec<PathBuf>,
    /// A volume selected in the Browser workspace whose grid does not fit the segmentation:
    /// waiting for the user to discard the segmentation or keep working.
    pending: Option<(Source, Volume)>,
    /// A selection the user chose not to switch to.
    declined: Option<Source>,
    /// The segment being renamed, the name typed so far and whether its field has had the
    /// keyboard focus.
    renaming: Option<(usize, String, bool)>,
    /// The operation running was an agent's: its outcome's message says so.
    agent_op: bool,
    /// Draw's or Scissors' shape in progress.
    sketch: Option<sketch::Sketch>,
    /// Level tracing's region under the pointer.
    traced: Option<sketch::Traced>,
    /// The effect in use before the current one, and the current one as last seen (`
    /// switches between the two).
    effects_seen: (Option<Effect>, Option<Effect>),
    /// The segment list shows segments whose names contain this, with this status.
    filter: (String, Option<segmentation::Status>),
    /// Points clicked for Draw tube and Surface cut (voxel coordinates).
    markers: Vec<DVec3>,
    /// The one of them (or of the centerline's ends) under the pointer, selected or dragged.
    points: points::Points,
    /// Grow from seeds' or Watershed's result, shown until applied or cancelled.
    seeded: Option<Seeded>,
    /// The brush stroke going on is in the 3D view.
    stroke_3d: bool,
    /// Scissors drawn in the 3D view: the shape so far (screen points) and where it started.
    scissors_3d: Option<(Vec<egui::Pos2>, egui::Pos2)>,
    /// How the views share the view area.
    layout: polymix_imaging::Layout,
    /// Pictures of the views being taken.
    pictures: picture::Pictures,
    /// Rulers, angles and regions measured in the slice views (their tool takes the left
    /// button before the effect).
    measure: polymix_imaging::Measurements,
    /// Centerline and cross-sections of a segment.
    vessels: vessels::Vessels,
    /// The vessel along its centerline, under the views.
    pane: vessel_pane::Pane,
    /// The centerline's segment compared with another lumen along it.
    compare: compare::Compare,
    /// Images that can be shown over this one (from the Browser workspace, asked for when the
    /// Overlay menu opens), and the one being loaded.
    overlay_choices: Vec<(Volume, String)>,
    wants_choices: bool,
    /// The Overlay menu was open last frame.
    overlay_menu_open: bool,
    fusion_job: Option<OverlayLoad>,
    /// An image opened or read may be named otherwise than the Browser tab names it now.
    names_due: bool,
    /// Threshold's local histogram: the region drawn and its values.
    local: Option<sketch::LocalRegion>,
    /// Segment statistics last measured (label, measures), for the label map at a version.
    stats: Option<(u64, Vec<(u8, mm_segment::SegmentStats)>)>,
    /// Threshold grow's region: from the seeds (`markers`) as far as the drags have reached.
    grow: Option<drag::Reach>,
    /// Select part's part: the same, in the seeds' segment.
    part: Option<drag::Reach>,
    /// The effect the points, shape and regions in progress were made for, as of when their scan
    /// last left the views.
    made_for: Option<Effect>,
    /// A second scan beside this one, where it lies on it, and how the two are shown.
    scans: scans::Scans,
    /// A project's segmentation work being read.
    restoring: Option<saved::Restoring>,
    /// A project just opened waiting for an answer, as unsaved work is open.
    offered: Option<saved::Offer>,
    /// What the project last saved or opened holds of the work ([`Self::content`]).
    in_project: Option<u64>,
    /// A project's segmentation could not be opened (the Mesh tab, which saves, is told).
    not_opened: bool,
    /// Save or open a project, asked for here: the Mesh workspace does it (see
    /// [`SegmentationWorkspace::take_project_request`]).
    project_request: Option<ProjectRequest>,
    /// How the tab is laid out (prototypes to compare).
    look: look::State,
}

/// The slice views as drawn this frame, those hidden left out.
struct SliceShow {
    responses: Vec<(Plane, SliceResponse)>,
    /// Where each was drawn.
    maps: Vec<polymix_imaging::ViewMap>,
    /// The view double-clicked (its index in [`SegmentationWorkspace::rects`]).
    toggle: Option<usize>,
}

/// What Volumes asks of the workspace that keeps project files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectRequest {
    /// To the project's file (asking for one when it has none).
    Save,
    SaveAs,
    SaveTo(PathBuf),
    Open,
}

/// The image the Volumes tab shows: its name, the crosshair (voxel coordinates) and the
/// window.
pub struct ShownImage {
    pub volume: Arc<LoadedVolume>,
    pub name: String,
    pub cursor: [f64; 3],
    pub window: (f64, f64),
    /// The image's world → the Mesh tab's (two scans: scan 2 placed on scan 1, as its meshes
    /// are).
    pub placed: glam::DMat4,
}

/// A seeded effect's result: the labels it gives each voxel of its region (0 elsewhere), for
/// the label map at `version`, from the seed labels `seeds`.
struct Seeded {
    effect: Effect,
    version: u64,
    labels: Vec<u8>,
    seeds: Vec<u8>,
}

impl SegmentationWorkspace {
    pub fn new(_ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        let saved = storage.filter(|_| !polymix_workspace::scripted()).and_then(|s| s.get_string("segmentation.look"));
        let chosen = saved.and_then(|k| look::Look::from_key(&k));
        Self {
            source: None,
            volume: None,
            loading: None,
            error: None,
            state: None,
            views: PLANES.map(SliceView::new),
            view3d: view3d::remembered(storage),
            crosshair: true,
            info: storage.filter(|_| !polymix_workspace::scripted()).and_then(|s| s.get_string("segmentation.info")).is_none_or(|v| v != "off"),
            crosshair_2d: None,
            press_again: false,
            press_closes_menu: false,
            smooth: true,
            hover: None,
            rects: [Rect::NOTHING; 4],
            maximized: None,
            script: VecDeque::new(),
            seg: None,
            hist: None,
            settings: None,
            effect: None,
            masking: Masking::default(),
            opacity: 0.5,
            running: None,
            stroke: None,
            last_dab: None,
            preview: None,
            previews_made: 0,
            overlay: (None, 0),
            message: None,
            outbox: Vec::new(),
            outbox_by_agent: false,
            volume_outbox: Vec::new(),
            pending: None,
            declined: None,
            renaming: None,
            agent_op: false,
            sketch: None,
            traced: None,
            effects_seen: (None, None),
            filter: (String::new(), None),
            markers: Vec::new(),
            points: points::Points::default(),
            seeded: None,
            stroke_3d: false,
            scissors_3d: None,
            layout: polymix_imaging::Layout::FourUp,
            pictures: picture::Pictures::default(),
            measure: polymix_imaging::Measurements::default(),
            vessels: vessels::Vessels::default(),
            pane: vessel_pane::Pane::default(),
            compare: compare::Compare::default(),
            overlay_choices: Vec::new(),
            wants_choices: false,
            overlay_menu_open: false,
            fusion_job: None,
            names_due: false,
            local: None,
            stats: None,
            grow: None,
            part: None,
            made_for: None,
            scans: scans::Scans { pair: pair::Pair::remembered(storage), ..Default::default() },
            restoring: None,
            offered: None,
            in_project: None,
            not_opened: false,
            project_request: None,
            look: look::State::new(chosen.unwrap_or_default()),
        }
    }

    /// Show `v`, the volume selected in the Browser workspace, listed there as `label`, whose
    /// derived images are saved in `save_dir`. The same volume is not read again; one on the
    /// same grid keeps the segmentation; one on another grid replaces it only after the user
    /// agrees, if there are segments.
    pub fn show_volume(&mut self, v: &Volume, label: &str, save_dir: Option<PathBuf>, ctx: &egui::Context) {
        // A project's work being opened comes first.
        if self.restoring.is_some() || self.offered.is_some() {
            return;
        }
        // Two scans: the selection is scan 1's. Scan 2 selected there is left as it is; another
        // volume replaces scan 1 (brought back into the views first).
        if self.is_other_scan(v) {
            return;
        }
        if !self.editing_first() && (self.source.as_ref().is_some_and(|s| s.is(v)) || self.switch_scan().is_err()) {
            return;
        }
        // (An image missing when its project was opened is read when it turns up.)
        if let Some(s) = self.source.as_mut().filter(|s| !s.missing || self.loading.is_some()) {
            if s.is(v) {
                if s.label != label {
                    s.label = label.to_string();
                }
                if s.save_dir != save_dir {
                    s.save_dir = save_dir;
                }
                self.pending = None;
                return;
            }
        }
        if self.declined.as_ref().is_some_and(|d| d.is(v)) {
            return;
        }
        let has_work = self.seg.as_ref().is_some_and(|s| !s.segments.is_empty());
        if has_work && !self.fits_grid(v) {
            if self.pending.as_ref().is_none_or(|(p, _)| !p.is(v)) {
                self.pending = Some((Source::new(v, label, save_dir), v.clone()));
            }
            return;
        }
        self.open(v, Source::new(v, label, save_dir), has_work, ctx);
    }

    /// Whether `v` has the grid of what is open.
    fn fits_grid(&self, v: &Volume) -> bool {
        let grid = self.volume.as_ref().map(|cur| &cur.geometry).or(self.seg.as_ref().and_then(|s| s.grid.as_ref()));
        grid.is_some_and(|g| same_grid(g, v.geometry.as_ref()))
    }

    /// Open `v`, known as `source`.
    fn open(&mut self, v: &Volume, source: Source, keep: bool, ctx: &egui::Context) {
        if !self.fits_grid(v) {
            // Placements on the scan 1 there was, and points marked in it, say nothing of this one.
            self.scans.tries.clear();
            self.scans.left_out.clear();
            self.scans.points = Default::default();
        }
        self.forget_volume(keep);
        if !keep && self.scans.other.is_some() {
            // Scan 2 is placed on this one: a project saved before it is read, or when it
            // cannot be, still has both.
            self.seg = Some(saved::nothing_on(v));
        }
        self.source = Some(source);
        self.loading = Some(Loading::start(v, keep, ctx));
    }

    /// Let go of the volume shown and all that belongs to it, but the segments, centerline and
    /// measurements to `keep`.
    fn forget_volume(&mut self, keep: bool) {
        // Free the old volume first: two large volumes may not fit in memory together.
        if let (Some(v), Some(s)) = (self.volume.take(), &mut self.seg) {
            s.grid = Some(v.geometry.clone());
        }
        self.hover = None;
        self.error = None;
        self.pending = None;
        self.declined = None;
        self.running = None;
        self.agent_op = false;
        self.stroke = None;
        self.last_dab = None;
        self.preview = None;
        self.sketch = None;
        self.traced = None;
        self.markers.clear();
        self.points = Default::default();
        self.seeded = None;
        self.local = None;
        self.stats = None;
        self.fusion_job = None;
        // The list is made again for the new volume.
        self.overlay_choices.clear();
        self.wants_choices = true;
        self.pane.let_go();
        if !keep {
            self.measure.clear();
            self.vessels = vessels::Vessels::default();
            self.forget_vessel_view();
        }
        if !keep {
            self.seg = None;
            self.state = None;
            self.crosshair = self.crosshair_2d.take().unwrap_or(self.crosshair);
            self.message = None;
        }
    }

    /// Save or open a project, asked for here (⌘S, ⇧⌘S, ⌘O or the panel), taken by the shell:
    /// project files hold the work of the Mesh tab as well, which writes them.
    pub fn take_project_request(&mut self) -> Option<ProjectRequest> {
        self.project_request.take()
    }

    /// How saving or opening a project went, for the status line.
    pub fn project_note(&mut self, text: String, error: bool) {
        self.say(text, error);
    }

    /// Meshes made for the Mesh workspace (Make mesh), taken by the shell, and whether they
    /// were made for an agent.
    /// Two scans open: each mesh with the scan it was made from.
    pub fn take_meshes(&mut self) -> (Vec<(String, Mesh, Option<MeshOrigin>)>, bool) {
        (std::mem::take(&mut self.outbox), std::mem::take(&mut self.outbox_by_agent))
    }

    /// Measure every segment (in the background; the table shows when done).
    fn measure(&mut self, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg)) = (&self.running, self.volume.clone(), &self.seg) else { return };
        let (wanted, version) = (seg.segments.iter().map(|s| s.label).collect::<Vec<_>>(), seg.version);
        // One copy of the label map; each segment's mask is made when it is measured.
        let (labels, dims) = (seg.labels.clone(), seg.dims);
        let job = Job::spawn("Measuring segments", ctx.clone(), move |progress| {
            let n = wanted.len().max(1);
            let mut rows = Vec::new();
            for (k, &label) in wanted.iter().enumerate() {
                if !progress(k as f32 / n as f32) {
                    anyhow::bail!("cancelled");
                }
                rows.extend(mm_segment::segment_stats(&mm_segment::Mask::from_labels(dims, &labels, label), &vol).map(|s| (label, s)));
            }
            Ok(Outcome::Stats { version, rows })
        });
        self.running = Some(Running { what: "Measuring segments".into(), job, bypass: false });
    }

    /// Make segments of the voxels inside a mesh from the Mesh workspace (in the background;
    /// the result arrives as a new segment).
    pub fn import_mesh(&mut self, name: String, mesh: Mesh, ctx: &egui::Context) {
        let Some(vol) = self.volume.clone() else {
            self.say(format!("{name}: select the volume to segment in the Browser tab first, then send the mesh again"), true);
            return;
        };
        if self.running.is_some() {
            self.say("Busy: send the mesh again when the work running has finished", true);
            return;
        }
        let what = format!("Mesh {name}");
        // Two scans: the Mesh tab's space is scan 1's.
        let geometry = self.mesh_geometry(&vol.geometry);
        let job = Job::spawn("Voxelising the mesh", ctx.clone(), move |_| Ok(Outcome::Imported { imported: import::voxelise(&mesh, &name, vol.dims, &geometry)?, what }));
        self.running = Some(Running { what: "Voxelising the mesh".into(), job, bypass: false });
    }

    /// Add the segments of a label map file (3D Slicer `.seg.nrrd`, NIfTI) on this volume.
    fn load_segmentation(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (None, Some(vol)) = (&self.running, self.volume.clone()) else { return };
        let what = path.file_name().map_or("the file".into(), |n| n.to_string_lossy().to_string());
        let job = Job::spawn("Loading segmentation", ctx.clone(), move |_| Ok(Outcome::Imported { imported: import::read_label_map(&path, &vol)?, what }));
        self.running = Some(Running { what: "Loading segmentation".into(), job, bypass: false });
    }

    /// Load segmentation…: the file comes back in [`Self::file_dialog_answers`].
    fn load_dialog(&mut self, ctx: &egui::Context) {
        let dialog = file_dialog::FileDialog::new()
            .set_title("Load segmentation")
            .add_filter("Segmentation or label map (.seg.nrrd, .nrrd, .nii, .nii.gz)", &["nrrd", "nhdr", "nii", "gz"]);
        file_dialog::pick_file(ctx, LOAD_DIALOG, dialog);
    }

    /// What the Load and Save segmentation panels chose, once they close.
    fn file_dialog_answers(&mut self, ctx: &egui::Context) {
        if let Some(p) = file_dialog::take(ctx, LOAD_DIALOG) {
            self.load_segmentation(p, ctx);
        }
        if let Some(p) = file_dialog::take(ctx, SAVE_DIALOG) {
            self.save_to(p, ctx);
        }
        self.compare_dialog_answers(ctx);
        self.picture_dialog_answers(ctx);
        self.scans_dialog_answers(ctx);
    }

    /// Images saved for the Browser workspace (it lists them), taken by the shell.
    pub fn take_volumes(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.volume_outbox)
    }

    fn finish_loading(&mut self, result: anyhow::Result<LoadedVolume>, keep: bool) {
        match result {
            Ok(vol) => {
                let hist = Histogram::of(&vol, 256);
                let keep = keep && self.seg.as_ref().is_some_and(|s| s.dims == vol.dims);
                if keep {
                    // Same grid: the segments, cursor and views stay; the window is the new
                    // volume's, and so are the values measured.
                    self.measure.image_changed(&vol);
                    if let Some(s) = &mut self.state {
                        s.window = vol.auto_window;
                    }
                } else {
                    self.seg = Some(Segmentation::new(vol.dims));
                    self.settings = Some(Settings::for_volume(&vol, &hist));
                    self.effect = None;
                    self.masking = Masking::default();
                    self.views = PLANES.map(SliceView::new);
                    self.view3d.reset_camera();
                    // (Where the last image was cropped means nothing in this one.)
                    self.view3d.crop = Default::default();
                }
                if self.state.is_none() {
                    self.state = Some(ViewState::new(&vol));
                }
                if self.settings.is_none() {
                    self.settings = Some(Settings::for_volume(&vol, &hist));
                }
                self.hist = Some(hist);
                self.volume = Some(Arc::new(vol));
            }
            Err(e) => {
                let msg = format!("{e:#}");
                if msg != "cancelled" {
                    self.error = Some(msg);
                }
            }
        }
    }

    // ------------------------------------------------------------------ editing

    fn say(&mut self, text: impl Into<String>, error: bool) {
        self.message = Some((text.into(), error));
    }

    /// Start `effect` on the whole volume (with the clicked voxel `seed` for click effects).
    fn start_op(&mut self, effect: Effect, seed: Option<[usize; 3]>, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg), Some(st)) = (&self.running, &self.volume, &mut self.seg, &self.settings) else { return };
        // Threshold and flood fill make a segment when there is none; the rest change one.
        if seg.selected.is_none() && !(matches!(effect, Effect::Threshold | Effect::FloodFill) && seg.add_segment(None).is_some()) {
            self.message = Some(("Select a segment first".into(), true));
            return;
        }
        let label = seg.selected_segment().map_or(1, |s| s.label);
        let bypass = effect == Effect::Logical && st.bypass_masking;
        // Split volume: an image per visible segment.
        if effect == Effect::SplitVolume {
            let visible: Vec<(String, u8)> = seg.segments.iter().filter(|s| s.visible).map(|s| (s.name.clone(), s.label)).collect();
            if visible.is_empty() {
                self.message = Some(("Split volume works on the visible segments: show some".into(), true));
                return;
            }
            let Some(dir) = self.source.as_ref().and_then(|s| s.save_dir.clone()) else {
                self.message = Some(("This volume has no folder to save into".into(), true));
                return;
            };
            let (pad, blank, vol, labels) = (st.split_pad_mm as f64, st.split_blank.then_some(st.mask_outside), vol.clone(), seg.labels.clone());
            let job = Job::spawn("Splitting the volume", ctx.clone(), move |progress| Ok(Outcome::Volumes { paths: effects::split_volume(&vol, &labels, &visible, pad, blank, &dir, progress)? }));
            self.running = Some(Running { what: "Splitting the volume".into(), job, bypass: false });
            return;
        }
        // A level set following the overlay (e.g. vesselness): its window maps to the speed.
        if effect == Effect::LevelSet && st.ls_overlay {
            let Some(f) = self.state.as_ref().and_then(|s| s.fusion.clone()).filter(|f| f.on_grid_of(vol)) else {
                self.message = Some(("Level set: show an overlay on this image's grid (e.g. vesselness, from the Overlay menu) to follow, or use the threshold range".into(), true));
                return;
            };
            let (segment, params, vol) = (seg.mask_of(label), st.level_set_params(), vol.clone());
            if segment.count() == 0 {
                self.message = Some(("Level set: paint or threshold a rough start inside the vessel first".into(), true));
                return;
            }
            let job = Job::spawn("Level set", ctx.clone(), move |progress| {
                let (c, w) = f.window;
                let speed: Vec<f32> = f.values.par_iter().map(|&v| (0.5 + (v as f64 - c) / w.max(1e-12)).clamp(0.0, 1.0) as f32).collect();
                let grown = mm_segment::level_set(&vol, &segment, Some(&speed), &params, progress)?;
                Ok(Outcome::Edit { label, mask: grown, mode: Mode::Set, what: "Level set (overlay)".into() })
            });
            self.running = Some(Running { what: "Level set".into(), job, bypass });
            return;
        }
        // Joint smoothing: every visible segment together, as one edit.
        if effect == Effect::Smoothing && st.smoothing == SmoothMethod::Joint {
            let visible: Vec<u8> = seg.segments.iter().filter(|s| s.visible).map(|s| s.label).collect();
            if visible.is_empty() {
                self.message = Some(("Joint smoothing works on the visible segments: show some".into(), true));
                return;
            }
            let (mut labels, sigma, vol) = (seg.labels.clone(), st.smoothing_mm as f64, vol.clone());
            let job = Job::spawn("Joint smoothing", ctx.clone(), move |_| {
                mm_segment::joint_smooth(&mut labels, vol.dims, vol.geometry.spacing, &visible, sigma);
                let edits = visible.iter().map(|&l| (l, mm_segment::Mask::from_labels(vol.dims, &labels, l), Mode::Set)).collect();
                Ok(Outcome::Edits { edits, what: "Joint smoothing".into() })
            });
            self.running = Some(Running { what: "Joint smoothing".into(), job, bypass });
            return;
        }
        // Margin, Smoothing and Hollow on every visible segment, one after another, as one edit.
        if st.apply_visible && matches!(effect, Effect::Margin | Effect::Smoothing | Effect::Hollow) {
            let visible: Vec<u8> = seg.segments.iter().filter(|s| s.visible).map(|s| s.label).collect();
            // One copy of the label map; each segment's mask is made when its turn comes.
            let (s, vol, labels, dims) = (st.clone(), vol.clone(), seg.labels.clone(), seg.dims);
            let job = Job::spawn(effect.label(), ctx.clone(), move |progress| {
                let n = visible.len().max(1);
                let mut edits = Vec::new();
                for (k, &label) in visible.iter().enumerate() {
                    if !progress(k as f32 / n as f32) {
                        anyhow::bail!("cancelled");
                    }
                    let segment = mm_segment::Mask::from_labels(dims, &labels, label);
                    if let Outcome::Edit { label, mask, mode, .. } = effects::run(effect, &s, &vol, Op { label, segment, other: None, seed: None, save_dir: None })? {
                        edits.push((label, mask, mode));
                    }
                }
                Ok(Outcome::Edits { edits, what: format!("{} (visible segments)", effect.label()) })
            });
            self.running = Some(Running { what: effect.label().to_string(), job, bypass });
            return;
        }
        let uses_segment = !matches!(effect, Effect::Threshold | Effect::FloodFill);
        let segment = if uses_segment { seg.mask_of(label) } else { mm_segment::Mask { dims: vol.dims, data: Vec::new() } };
        let other = (effect == Effect::Logical && st.logical.needs_other()).then(|| st.logical_other.map(|l| seg.mask_of(l))).flatten();
        let (s, vol, save_dir) = (st.clone(), vol.clone(), self.source.as_ref().and_then(|s| s.save_dir.clone()));
        let job = Job::spawn(effect.label(), ctx.clone(), move |_| effects::run(effect, &s, &vol, Op { label, segment, other, seed, save_dir }));
        self.running = Some(Running { what: effect.label().to_string(), job, bypass });
    }

    fn finish_op(&mut self, result: anyhow::Result<Outcome>, bypass: bool) {
        let agent = std::mem::take(&mut self.agent_op);
        let (Some(vol), Some(seg)) = (self.volume.clone(), &mut self.seg) else { return };
        let masking = if bypass { Masking::default() } else { self.masking };
        let message = match result {
            Ok(Outcome::Edit { label, mask, mode, what }) => {
                seg.checkpoint();
                let n = seg.apply(&vol, &mask, label, mode, &masking);
                seg.changed(true);
                (format!("{what}: {} voxels changed", polymix_workspace::style::format_count(n)), false)
            }
            Ok(Outcome::Seeded { effect, version, labels, seeds }) => {
                let n = labels.iter().filter(|&&l| l != 0).count();
                self.seeded = Some(Seeded { effect, version, labels, seeds });
                self.preview = None;
                (format!("{}: {} voxels in its region; Apply keeps the result", effect.label(), polymix_workspace::style::format_count(n)), false)
            }
            Ok(Outcome::Edits { edits, what }) => {
                seg.checkpoint();
                let n: usize = edits.iter().map(|(label, mask, mode)| seg.apply(&vol, mask, *label, *mode, &masking)).sum();
                seg.changed(true);
                (format!("{what}: {} voxels changed", polymix_workspace::style::format_count(n)), false)
            }
            Ok(Outcome::Split { label, slots, islands }) => {
                seg.checkpoint();
                let made = seg.split(&vol, label, &slots, islands);
                (format!("Split into {} segments", made + 1), false)
            }
            Ok(Outcome::Meshes(meshes, origin)) => {
                let n = meshes.len();
                self.outbox.extend(meshes.into_iter().map(|(name, mesh)| (name, mesh, origin.clone())));
                self.outbox_by_agent = agent;
                let placed = if self.to_mesh_world() != glam::DMat4::IDENTITY { ", placed on scan 1 as the scans are placed" } else { "" };
                (format!("{n} mesh(es) sent to the Mesh tab{placed}"), false)
            }
            Ok(Outcome::Imported { imported, what }) => {
                seg.checkpoint();
                let mut made = Vec::new();
                for f in &imported.segments {
                    let Some(k) = seg.push_segment(Some(f.name.clone())) else { break };
                    let s = &mut seg.segments[k];
                    if let Some(c) = f.colour {
                        s.colour = c;
                    }
                    if let Some(st) = segmentation::Status::ALL.into_iter().find(|x| x.key() == f.status) {
                        s.status = st;
                    }
                    made.push((f.label, s.label));
                }
                // The file's labels onto the new segments' (over whatever was there).
                let mut map = [0u8; 256];
                for &(from, to) in &made {
                    map[from as usize] = to;
                }
                seg.labels.par_iter_mut().zip(&imported.labels).for_each(|(l, &m)| {
                    if map[m as usize] != 0 {
                        *l = map[m as usize];
                    }
                });
                seg.changed(true);
                let notes = if imported.notes.is_empty() { String::new() } else { format!(" ({})", imported.notes.join("; ")) };
                (format!("{what}: {} segment(s) added{notes}", made.len()), false)
            }
            Ok(Outcome::Volumes { paths }) => {
                let n = paths.len();
                self.volume_outbox.extend(paths);
                (format!("Saved {n} cropped image(s) with the volume's scans (Browser tab)"), false)
            }
            Ok(Outcome::Centerline(r)) => {
                let (n, left_out) = (r.tree.branches.len(), r.tree.left_out);
                let narrow = r.narrowest.iter().enumerate().filter_map(|(k, x)| x.map(|(_, p)| (k, p))).max_by(|a, b| a.1.total_cmp(&b.1));
                self.vessels.placing = false;
                // (The other scan's vessel was followed until this one had its own.)
                let (led, followed, align) = (self.leads_vessel(), self.vessels_shown().following.is_some(), self.vessels_shown().align);
                self.vessels.take(*r);
                self.sync_path();
                let mut ended = "";
                if !led {
                    self.vessels.align = align;
                    ended = self.follow_into(followed, false, true).unwrap_or("");
                }
                let note = narrow.map_or(String::new(), |(k, p)| format!("; narrowest {p:.0}% (branch {})", k + 1));
                let out = if left_out > 0.02 { format!("; {:.0} % of the segment is in separate pieces that were not traced (raise Pieces to trace them)", 100.0 * left_out) } else { String::new() };
                let ended = if ended.is_empty() { String::new() } else { format!("; {ended}") };
                (format!("Centerline: {n} line(s){note}{out}{ended}"), false)
            }
            Ok(Outcome::CompareFile(file)) => (self.take_compare_file(*file), false),
            Ok(Outcome::Compared { result, file }) => {
                if let Some(f) = file {
                    self.take_compare_file(*f);
                }
                let n: usize = result.stations.iter().map(Vec::len).sum();
                let what = format!("Compared {} with {} at {n} stations", result.reference, result.test);
                self.compare.result = Some(*result);
                let s = self.compare.summary(self.vessels.branch.min(self.compare.result.as_ref().map_or(0, |r| r.stations.len().saturating_sub(1))));
                let note = s.and_then(|s| s.diameter).map_or(String::new(), |d| format!(": ⌀ test − reference {:+.2} ± {:.2} mm", d.mean, d.sd));
                (format!("{what}{note}"), false)
            }
            Ok(Outcome::Stats { version, rows }) => {
                let n = rows.len();
                self.stats = Some((version, rows));
                (format!("Measured {n} segment(s)"), false)
            }
            Ok(Outcome::Volume { path }) => {
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                self.volume_outbox.push(path);
                (format!("Saved “{name}” with the volume's scans (Browser tab)"), false)
            }
            Ok(Outcome::Registered(r)) => (self.registered(*r), false),
            Ok(Outcome::LinesRegistered(r)) => self.lines_registered(*r),
            Ok(Outcome::Tried(r)) => self.tried(*r),
            Ok(Outcome::Fitted { fit, pose }) => (self.fitted(fit, pose), false),
            Ok(Outcome::Saved { path, version, style_version }) => {
                if seg.version == version && seg.style_version == style_version {
                    seg.modified = false;
                }
                (format!("Saved {path}"), false)
            }
            Err(e) => (format!("{e:#}"), true),
        };
        self.message = Some(if agent { (format!("Agent: {}", message.0), message.1) } else { message });
    }

    /// A brush dab or stroke at `at` (voxel coordinates): a disc in `plane`'s slice, or a ball
    /// with the sphere brush or from the 3D view (`plane` `None`).
    fn brush(&mut self, vol: &LoadedVolume, plane: Option<Plane>, at: DVec3, erase: bool) {
        // (From the 3D view: a ball reaches past the cut faces of its crop.)
        let shown = if plane.is_none() { self.shown_by_crop(vol) } else { None };
        self.brush_as(vol, plane.map(|p| plane_axes(&vol.geometry, p).slice).into(), at, erase, shown.as_ref().map(|f| f as _));
    }

    /// As [`Self::brush`], with a brush shaped as `tip` (a ball with the sphere brush). The
    /// first dab of a stroke makes the undo step. `shown`: only voxels (indices) it says yes to.
    fn brush_as(&mut self, vol: &LoadedVolume, tip: effects::Tip, at: DVec3, erase: bool, shown: Option<&dyn Fn(usize) -> bool>) {
        let (Some(seg), Some(st)) = (&mut self.seg, &self.settings) else { return };
        if self.stroke.is_none() {
            if seg.selected.is_none() && (erase || seg.add_segment(None).is_none()) {
                return;
            }
            seg.checkpoint();
        }
        let Some(label) = seg.selected_segment().map(|s| s.label) else { return };
        let tip = if st.sphere { effects::Tip::Ball } else { tip };
        let from = self.stroke.unwrap_or(at);
        // Pixel mode: the voxels under the stroke only.
        let radius = if st.pixel_mode { 0.0 } else { st.brush_mm as f64 };
        // The dab at `from` ended the last step of the stroke; unless something changed since,
        // painting it again would change nothing.
        let key = |at: DVec3, version: u64| DabKey { at, label, erase, radius, tip, masking: self.masking, version };
        let painted = self.stroke.is_some() && self.last_dab == Some(key(from, seg.version));
        let mut voxels = effects::stroke(vol.dims, vol.geometry.spacing, from, at, radius, tip, painted);
        if let Some(shown) = shown {
            voxels.retain(|&i| shown(i));
        }
        seg.paint(vol, &voxels, label, erase, &self.masking);
        self.last_dab = Some(key(at, seg.version));
        self.stroke = Some(at);
    }

    /// Scissors drawn in the 3D view: fill or erase the voxels whose centres appear inside (or
    /// outside) `polygon` on the screen, through the whole depth.
    fn cut_3d(&mut self, vol: &LoadedVolume, polygon: &[egui::Pos2], project: impl Fn(DVec3) -> Option<egui::Pos2> + Sync) {
        let Some(op) = self.settings.as_ref().map(|s| s.scissors_op) else { return };
        if polygon.len() < 3 {
            return;
        }
        let outside = matches!(op, effects::ScissorsOp::EraseOutside | effects::ScissorsOp::FillOutside);
        let mut mask = mm_segment::Mask { dims: vol.dims, data: screen_cut(vol.dims, polygon, outside, project) };
        self.leave_cropped(vol, &mut mask);
        let (mode, fill) = match op {
            effects::ScissorsOp::FillInside | effects::ScissorsOp::FillOutside => (Mode::Add, true),
            _ => (Mode::Remove, false),
        };
        self.edit_now(vol, mask, mode, &format!("{} (3D)", op.label()), fill);
    }

    /// The 3D view's input for the effect in use: the voxel picked under the pointer while a
    /// stroke is drawn (⌘ / Ctrl + left drag) or on a click.
    fn input_3d(&mut self, vol: &LoadedVolume, effect: Option<Effect>, picked: Option<DVec3>, stroking: bool, clicked: bool, ctx: &egui::Context) {
        if !stroking && self.stroke_3d {
            self.stroke_3d = false;
            self.end_stroke();
        }
        let Some(v) = picked else { return };
        let seed = [0, 1, 2].map(|a| v[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
        match effect {
            Some(e @ (Effect::Paint | Effect::Erase)) => {
                self.stroke_3d = stroking;
                self.brush(vol, None, v, e == Effect::Erase);
                if !stroking {
                    self.end_stroke();
                }
            }
            Some(e @ (Effect::FloodFill | Effect::Islands)) if clicked => {
                if e == Effect::FloodFill || self.settings.as_ref().is_some_and(|s| s.islands.by_click()) {
                    self.start_op(e, Some(seed), ctx);
                }
            }
            Some(e) if e.takes_points() && clicked => self.place_point(points::Set::Markers, v),
            _ => {}
        }
    }

    fn end_stroke(&mut self) {
        self.last_dab = None;
        if self.stroke.take().is_some() {
            if let Some(seg) = &mut self.seg {
                // The 3D view catches up once per stroke (the slice views and the voxel
                // counts followed every dab).
                seg.stroke_finished();
            }
        }
    }

    /// The slice views' mouse input for the effect in use.
    fn view_input(&mut self, vol: &LoadedVolume, responses: &[(Plane, SliceResponse)], ctx: &egui::Context) {
        // A measuring tool, or placing the centerline's ends, has the left button: no effect
        // works meanwhile.
        if !self.points.took_right_click {
            self.measure.input(vol, responses);
        }
        if self.vessels.placing {
            if let Some(v) = responses.iter().find_map(|(_, r)| r.clicked_voxel) {
                self.place_point(points::Set::Ends, v);
            }
        }
        let effect = self.effect.filter(|_| self.running.is_none() && self.measure.tool.is_none() && !self.vessels.placing);
        if let Some(st) = &mut self.settings {
            for (_, r) in responses {
                if r.brush_wheel != 0.0 {
                    if st.brush_relative {
                        st.brush_percent = (st.brush_percent * 1.1f32.powf(r.brush_wheel)).clamp(0.5, 50.0);
                    } else {
                        st.brush_mm = (st.brush_mm * 1.1f32.powf(r.brush_wheel)).clamp(0.2, 50.0);
                    }
                }
            }
            // A brush relative to the view takes its size from the view under the pointer.
            if st.brush_relative {
                let spacing = vol.geometry.spacing;
                if let Some(map) = responses.iter().find(|(_, r)| r.left_drag_voxel.is_some() || r.hover_voxel.is_some()).map(|(_, r)| r.map) {
                    let side_mm = (map.rect.width().min(map.rect.height()) / map.points_per_mm(spacing).max(1e-6)) as f64;
                    st.brush_mm = (side_mm * st.brush_percent as f64 / 200.0).clamp(0.1, 500.0) as f32;
                }
            }
        }
        match effect {
            // A disc in the slice or on the oblique plane shown.
            Some(e @ (Effect::Paint | Effect::Erase)) => match responses.iter().find_map(|(_, r)| r.left_drag_voxel.map(|v| (r.map, v))) {
                Some((map, v)) => {
                    let tip = map.oblique.map_or(effects::Tip::Slice(map.axes.slice), |g| effects::Tip::Plane(planar::steps_along(&g)));
                    self.brush_as(vol, tip, v, e == Effect::Erase, None);
                }
                None if !self.stroke_3d => self.end_stroke(),
                None => {}
            },
            Some(e @ (Effect::FloodFill | Effect::Islands)) => {
                self.end_stroke();
                if let Some(v) = responses.iter().find_map(|(_, r)| r.clicked_voxel) {
                    let seed = [0, 1, 2].map(|a| v[a].round().clamp(0.0, vol.dims[a] as f64 - 1.0) as usize);
                    if e == Effect::FloodFill || self.settings.as_ref().is_some_and(|s| s.islands.by_click()) {
                        self.start_op(e, Some(seed), ctx);
                    }
                }
            }
            Some(e @ (Effect::Draw | Effect::LevelTracing | Effect::Scissors)) => {
                self.end_stroke();
                self.sketch_input(vol, e, responses);
            }
            Some(Effect::Threshold) if self.settings.as_ref().is_some_and(|s| s.local_histogram) => {
                self.end_stroke();
                self.sketch_input(vol, Effect::Threshold, responses);
            }
            Some(e) if e.takes_points() => {
                self.end_stroke();
                if let Some(v) = responses.iter().find_map(|(_, r)| r.clicked_voxel) {
                    self.place_point(points::Set::Markers, v);
                }
            }
            Some(Effect::Engrave) => {
                self.end_stroke();
                if let Some((map, v)) = responses.iter().find_map(|(_, r)| r.clicked_voxel.map(|v| (r.map, v))) {
                    self.engrave(vol, map.axes, map.oblique.as_ref(), v);
                }
            }
            _ => self.end_stroke(),
        }
        if let Some(e @ (Effect::ThresholdGrow | Effect::SelectPart)) = effect {
            if let Some((map, (d, _))) = responses.iter().find_map(|(_, r)| r.tool_drag.map(|t| (r.map, t))) {
                self.tool_drag(vol, e, d, map, ctx);
            }
        }
        if !matches!(effect, Some(Effect::Draw | Effect::Scissors | Effect::Threshold)) {
            self.sketch = None;
        }
        if self.effect != Some(Effect::Threshold) {
            self.local = None;
        }
        if !effect.is_some_and(|e| e.takes_points()) && self.running.is_none() {
            self.markers.clear();
        }
        if effect != Some(Effect::LevelTracing) {
            self.traced = None;
        }
    }

    /// Threshold grow's or Select part's ⌘ / Ctrl + right drag in a slice view: it moves the
    /// reach of the region from the seeds, wherever it starts. `map` is the view's: its zoom
    /// sets how far a point of drag reaches.
    fn tool_drag(&mut self, vol: &LoadedVolume, effect: Effect, d: polymix_imaging::ToolDrag, map: polymix_imaging::ViewMap, ctx: &egui::Context) {
        let region = if effect == Effect::ThresholdGrow { &mut self.grow } else { &mut self.part };
        match region {
            Some(r) => {
                r.drag(&d, 1.0 / map.points_per_mm(vol.geometry.spacing).max(1e-6) as f64);
                // The region follows on the next frame.
                ctx.request_repaint();
            }
            None if d.phase == polymix_imaging::DragPhase::Start => {
                let what = if effect == Effect::ThresholdGrow { "Click a seed point in the structure first (a voxel in the threshold range)" } else { "Click a seed point in a segment first" };
                self.message = Some((what.into(), true));
            }
            None => {}
        }
    }

    /// Keep Threshold grow's and Select part's regions those of their seeds, reach, segment,
    /// range and limits; neither while its effect is not in use.
    fn sync_regions(&mut self, vol: &LoadedVolume) {
        let (Some(seg), Some(st)) = (&self.seg, &self.settings) else {
            (self.grow, self.part) = (None, None);
            return;
        };
        if self.effect == Some(Effect::ThresholdGrow) {
            let label = seg.selected_segment().map(|s| s.label);
            drag::Reach::sync_grow(&mut self.grow, vol, seg, &self.markers, label, st.threshold, &self.masking, &mut self.previews_made);
        } else {
            self.grow = None;
        }
        if self.effect == Some(Effect::SelectPart) {
            drag::Reach::sync_part(&mut self.part, vol, seg, &self.markers, &mut self.previews_made);
        } else {
            self.part = None;
        }
    }

    /// Keep Threshold grow's region in its segment (one undo step).
    fn apply_grow(&mut self, vol: &LoadedVolume) {
        let (Some(seg), Some(r)) = (&mut self.seg, &self.grow) else { return };
        let message = r.apply_grow(vol, seg);
        self.message = Some((message, false));
    }

    /// Do `action` to Select part's part. The seeds stay: the part is made again over the
    /// labels as they are now.
    fn use_part(&mut self, vol: &LoadedVolume, action: drag::PartAction) {
        let (Some(seg), Some(part)) = (&mut self.seg, self.part.take()) else { return };
        let message = drag::use_part(&part, vol, seg, action);
        self.message = Some((message, false));
    }

    /// Make the preview (the segmentation as Apply would leave it): Threshold's, or a seeded
    /// effect's result; `None` otherwise.
    fn update_preview(&mut self, vol: &LoadedVolume) {
        let (Some(seg), Some(st)) = (&self.seg, &self.settings) else { return };
        let effect = self.effect.filter(|_| self.running.is_none());
        if !effect.is_some_and(|e| e.seeded()) {
            self.seeded = None;
        }
        if let (Some(e), Some(sd)) = (effect, &self.seeded) {
            if e == sd.effect {
                let key = PreviewKey { version: seg.version, range: (f32::NAN, f32::NAN), masking: self.masking, label: 0 };
                if self.preview.as_ref().is_none_or(|(k, _, _)| k.version != key.version || k.masking != key.masking || !k.range.0.is_nan()) {
                    // The last preview's buffer is filled again.
                    let mut labels = self.preview.take().map(|p| p.2).unwrap_or_default();
                    seg.seeded_preview(vol, &sd.labels, &sd.seeds, &self.masking, &mut labels);
                    self.previews_made += 1;
                    self.preview = Some((key, self.previews_made, labels));
                }
                return;
            }
        }
        let label = seg.selected_segment().map(|s| s.label).filter(|_| effect == Some(Effect::Threshold));
        let Some(label) = label else {
            self.preview = None;
            return;
        };
        let key = PreviewKey { version: seg.version, range: st.threshold, masking: self.masking, label };
        if self.preview.as_ref().is_none_or(|(k, _, _)| *k != key) {
            // Every frame of a drag over the range: one pass into the last preview's buffer.
            let mut labels = self.preview.take().map(|p| p.2).unwrap_or_default();
            seg.threshold_preview(vol, st.threshold, label, &self.masking, &mut labels);
            self.previews_made += 1;
            self.preview = Some((key, self.previews_made, labels));
        }
    }

    /// The label map with only the visible segments in it (the seeds of Grow from seeds and
    /// Watershed), and its version.
    fn seed_labels(&self) -> Option<(Vec<u8>, u64)> {
        let seg = self.seg.as_ref()?;
        let mut visible = [false; 256];
        for g in seg.segments.iter().filter(|g| g.visible) {
            visible[g.label as usize] = true;
        }
        Some((seg.labels.par_iter().map(|&l| if visible[l as usize] { l } else { 0 }).collect(), seg.version))
    }

    /// Start Grow from seeds or Watershed from the visible segments.
    fn start_seeded(&mut self, effect: Effect, ctx: &egui::Context) {
        let (None, Some(vol), Some(st), Some((labels, version))) = (&self.running, &self.volume, &self.settings, self.seed_labels()) else { return };
        let (s, vol) = (st.clone(), vol.clone());
        let job = Job::spawn(effect.label(), ctx.clone(), move |_| effects::run_seeded(effect, &s, &vol, labels, version));
        self.running = Some(Running { what: effect.label().to_string(), job, bypass: false });
    }

    /// Keep the seeded effect's result: each seed segment takes the voxels it was given.
    fn apply_seeded(&mut self) {
        let (Some(vol), Some(seg), Some(sd)) = (self.volume.clone(), &mut self.seg, self.seeded.take()) else { return };
        seg.checkpoint();
        let n = seg.apply_seeded(&vol, &sd.labels, &sd.seeds, &self.masking);
        seg.changed(true);
        self.preview = None;
        self.say(format!("{}: {} voxels changed", sd.effect.label(), polymix_workspace::style::format_count(n)), false);
    }

    /// Re-run a seeded effect after its seeds were edited (Auto-update).
    fn auto_update(&mut self, ctx: &egui::Context) {
        let (Some(e), Some(seg), Some(st)) = (self.effect, &self.seg, &self.settings) else { return };
        if self.running.is_none() && st.auto_update && self.seeded.as_ref().is_some_and(|sd| sd.effect == e && sd.version != seg.version) && self.stroke.is_none() {
            self.start_seeded(e, ctx);
        }
    }

    /// Draw tube or Surface cut from the points clicked.
    /// Guided vessel: the vessel through the points clicked, from the first to the last (in the
    /// background).
    fn start_guided(&mut self, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg), Some(st)) = (&self.running, self.volume.clone(), &mut self.seg, &self.settings) else { return };
        if self.markers.is_empty() {
            self.say("Guided vessel: click points along the vessel first", true);
            return;
        }
        if seg.selected.is_none() && seg.add_segment(None).is_none() {
            return;
        }
        let label = seg.selected_segment().map_or(1, |s| s.label);
        let points: Vec<[f64; 3]> = self.markers.iter().map(|p| p.to_array()).collect();
        let (range, radius, params) = (st.threshold, st.tube_mm as f64, st.level_set_params());
        let job = Job::spawn("Guided vessel", ctx.clone(), move |progress| {
            let mask = mm_segment::guided_vessel(&vol, &points, range, radius, &params, progress)?;
            if mask.count() == 0 {
                anyhow::bail!("nothing in the threshold range along the points: set the range to the vessel's values");
            }
            Ok(Outcome::Edit { label, mask, mode: Mode::Add, what: "Guided vessel".into() })
        });
        self.running = Some(Running { what: "Guided vessel".into(), job, bypass: false });
        self.markers.clear();
    }

    fn apply_markers(&mut self, effect: Effect) {
        let (Some(vol), Some(st)) = (self.volume.clone(), &self.settings) else { return };
        let (dims, spacing) = (vol.dims, vol.geometry.spacing);
        let mask = match effect {
            Effect::DrawTube if !self.markers.is_empty() => mm_segment::shapes::tube(dims, spacing, &self.markers, st.tube_mm as f64),
            Effect::SurfaceCut if self.markers.len() >= 4 => mm_segment::shapes::hull(dims, spacing, &self.markers),
            _ => {
                self.say(if effect == Effect::DrawTube { "Draw tube: click points along the structure first" } else { "Surface cut: click at least four points around the structure first" }, true);
                return;
            }
        };
        if mask.count() == 0 {
            self.say("The points span no volume: place them around the structure, not in one plane", true);
            return;
        }
        self.edit_now(&vol, mask, Mode::Add, effect.label(), true);
        self.markers.clear();
    }

    fn make_mesh(&mut self, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg), Some(st)) = (&self.running, &self.volume, &self.seg, &self.settings) else { return };
        let suffix = self.mesh_suffix();
        let chosen: Vec<(String, u8)> = seg.segments.iter().enumerate().filter(|(k, s)| if st.mesh_all_visible { s.visible } else { seg.selected == Some(*k) }).map(|(_, s)| (format!("{}{suffix}", s.name), s.label)).collect();
        if chosen.is_empty() {
            self.say("Select a segment first", true);
            return;
        }
        // Two scans: scan 2's surfaces where the placement puts it on scan 1.
        let (geometry, smoothing, labels, dims) = (self.mesh_geometry(&vol.geometry), st.mesh_smoothing_mm as f64, seg.labels.clone(), seg.dims);
        let origin = self.mesh_origin();
        let job = Job::spawn("Making meshes", ctx.clone(), move |progress| Ok(Outcome::Meshes(effects::meshes(&labels, dims, &chosen, &geometry, smoothing, progress)?, origin)));
        self.running = Some(Running { what: "Making meshes".into(), job, bypass: false });
    }

    /// Save segmentation…: the file comes back in [`Self::file_dialog_answers`].
    fn save_dialog(&mut self, ctx: &egui::Context) {
        let name: String = self.source.as_ref().map_or("Segmentation".into(), |s| s.label.chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { '_' }).collect());
        let dialog = file_dialog::FileDialog::new()
            .set_title("Save segmentation")
            .set_file_name(format!("{name}.seg.nrrd"))
            .add_filter("3D Slicer segmentation (.seg.nrrd)", &["nrrd"])
            .add_filter("NIfTI label map (.nii.gz)", &["gz", "nii"]);
        file_dialog::save_file(ctx, SAVE_DIALOG, dialog);
    }

    fn save_to(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (None, Some(vol), Some(seg)) = (&self.running, &self.volume, &self.seg) else { return };
        let (labels, dims, geometry, version, style_version) = (seg.labels.clone(), seg.dims, vol.geometry.clone(), seg.version, seg.style_version);
        let infos: Vec<SegmentInfo> = seg.segments.iter().map(|s| SegmentInfo { name: s.name.clone(), colour: [s.colour.r(), s.colour.g(), s.colour.b()], label: s.label, status: s.status.key().to_string() }).collect();
        let job = Job::spawn("Saving", ctx.clone(), move |_| {
            let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            if name.ends_with(".nii") || name.ends_with(".nii.gz") {
                let description = infos.iter().map(|s| format!("{}={}", s.label, s.name)).collect::<Vec<_>>().join(" ");
                mm_segment::write_nifti(&path, &labels, dims, &geometry, &description)?;
            } else {
                mm_segment::write_seg_nrrd(&path, &labels, dims, &geometry, &infos)?;
            }
            Ok(Outcome::Saved { path: path.display().to_string(), version, style_version })
        });
        self.running = Some(Running { what: "Saving".into(), job, bypass: false });
    }

    /// Another effect was chosen: points (seeds) belong to the effect they were placed for.
    fn follow_effect(&mut self) {
        if self.effect != self.effects_seen.1 {
            self.effects_seen = (self.effects_seen.1, self.effect);
            self.markers.clear();
        }
    }

    /// The keys, as in 3D Slicer's Segment Editor: ⌘Z / ⇧⌘Z undo and redo; Esc drops a shape
    /// in progress, then the effect; ← → ↑ ↓ the slice under the pointer; i intensity
    /// masking on / off (the threshold range); 1–0 the first ten effects, ⇧1–⇧0 the next;
    /// ` the effect used before; Space what is written and drawn over the slice views; − / + the brush; q / w the previous / next segment; in
    /// Draw, Enter fills and x takes back a point; m MPR and back to 2D, r the planes straight;
    /// b two scans side by side, or one over the other; v the vessel along its centerline; p a
    /// picture of the view, ⇧p copies it.
    fn keys(&mut self, ctx: &egui::Context) {
        self.follow_effect();
        use egui::{Key, Modifiers};
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space)) {
            self.info = !self.info;
        }
        self.picture_keys(ctx);
        self.pair_keys(ctx);
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::V)) && self.volume.is_some() {
            self.show_vessel(!self.vessel_shown());
        }
        if self.running.is_some() {
            return;
        }
        let drawing = self.effect == Some(Effect::Draw);
        let numbers = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9, Key::Num0];
        struct Pressed {
            redo: bool,
            undo: bool,
            escape: bool,
            enter: bool,
            back: bool,
            slices: i64,
            intensity: bool,
            toggle: bool,
            mpr: bool,
            straighten: bool,
            previous: bool,
            brush: i32,
            segment: i32,
            effect: Option<usize>,
        }
        let k = ctx.input_mut(|i| {
            let mut p = Pressed {
                redo: i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z),
                undo: i.consume_key(Modifiers::COMMAND, Key::Z),
                escape: i.consume_key(Modifiers::NONE, Key::Escape),
                enter: drawing && i.consume_key(Modifiers::NONE, Key::Enter),
                back: drawing && i.consume_key(Modifiers::NONE, Key::X),
                slices: 0,
                intensity: i.consume_key(Modifiers::NONE, Key::I),
                toggle: i.consume_key(Modifiers::NONE, Key::T),
                mpr: i.consume_key(Modifiers::NONE, Key::M),
                straighten: i.consume_key(Modifiers::NONE, Key::R),
                previous: i.consume_key(Modifiers::NONE, Key::Backtick),
                brush: 0,
                segment: 0,
                effect: None,
            };
            for (key, d) in [(Key::ArrowUp, 1), (Key::ArrowRight, 1), (Key::ArrowDown, -1), (Key::ArrowLeft, -1)] {
                if i.consume_key(Modifiers::NONE, key) {
                    p.slices += d;
                }
            }
            for (key, d) in [(Key::Minus, -1), (Key::Plus, 1), (Key::Equals, 1)] {
                if i.consume_key(Modifiers::NONE, key) {
                    p.brush += d;
                }
            }
            for (key, d) in [(Key::Q, -1), (Key::W, 1)] {
                if i.consume_key(Modifiers::NONE, key) {
                    p.segment += d;
                }
            }
            // (Shifted first: a plain key also matches with Shift held.)
            for (n, &key) in numbers.iter().enumerate() {
                if i.consume_key(Modifiers::SHIFT, key) {
                    p.effect = Some(10 + n);
                } else if i.consume_key(Modifiers::NONE, key) {
                    p.effect = Some(n);
                }
            }
            p
        });
        if let Some(seg) = &mut self.seg {
            if k.redo {
                seg.redo();
            } else if k.undo {
                seg.undo();
            }
            if k.segment != 0 && !seg.segments.is_empty() {
                let n = seg.segments.len() as i32;
                let at = seg.selected.map_or(if k.segment > 0 { -1 } else { n }, |s| s as i32);
                seg.selected = Some((at + k.segment).clamp(0, n - 1) as usize);
            }
        }
        if k.enter {
            if let Some(vol) = self.volume.clone() {
                self.finish_draw(&vol);
            }
        }
        if k.back {
            if let Some(s) = &mut self.sketch {
                s.points.pop();
            }
        }
        // The slice of the view under the pointer, towards the patient's S / A / R for ↑ →.
        if k.slices != 0 && (self.over_cross_section() || self.pane.hovered) {
            self.on_vessel(|ws| ws.step_along(k.slices as f64));
        } else if self.side_by_side() && k.slices != 0 {
            self.pair_slices(k.slices);
        } else if let (true, Some((plane, _)), Some(vol), Some(state)) = (k.slices != 0, self.hover, &self.volume, &mut self.state) {
            polymix_imaging::step_slices(vol, state, plane, k.slices);
        }
        if k.mpr {
            self.set_mpr(!self.in_mpr());
        } else if k.straighten {
            self.straighten();
        }
        if k.toggle {
            self.swap_compared();
        }
        if k.intensity {
            self.masking.intensity = match self.masking.intensity {
                Some(_) => None,
                None => self.settings.as_ref().map(|s| s.threshold),
            };
            self.say(if self.masking.intensity.is_some() { "Intensity masking on (the threshold range)" } else { "Intensity masking off" }, false);
        }
        if let Some(st) = &mut self.settings {
            if k.brush != 0 {
                st.brush_mm = (st.brush_mm * 1.1f32.powi(k.brush)).clamp(0.2, 50.0);
            }
        }
        if let Some(e) = k.effect.and_then(|n| Effect::ALL.get(n)) {
            self.effect = Some(*e);
            self.look.show_tool();
        }
        if k.previous {
            self.effect = self.effects_seen.0;
        }
        // Esc in a segment's new name only drops that name. (egui takes the keyboard from the
        // field before this runs, so the check at the top does not see it.)
        let escape = k.escape && self.renaming.take().is_none();
        // Esc drops a shape or points in progress first, then puts the measuring tool or the
        // effect away.
        if escape && self.scans.move_tool {
            self.scans.move_tool = false;
        } else if escape && self.vessels.placing {
            self.vessels.placing = false;
        } else if escape && self.measure.cancel_pending() {
            // (A measurement being made, its menu or its text.)
        } else if escape && self.sketch.is_none() && self.on_vessel(|ws| ws.vessels.marks.cancel()) {
            // (Points placed along a vessel, or the tool that places them.)
        } else if escape && self.measure.tool.is_some() {
            self.measure.choose(None);
        } else if escape && self.sketch.take().is_none() {
            if self.markers.is_empty() {
                self.effect = None;
            }
            self.markers.clear();
        }
    }

    // ------------------------------------------------------------------ scripts

    fn run_script_step(&mut self, step: String, ctx: &egui::Context) {
        let (cmd, arg) = step.split_once(':').unwrap_or((step.as_str(), ""));
        let nums = |s: &str| s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect::<Vec<_>>();
        let seg_label = |seg: &Option<Segmentation>, k: &str| k.parse::<usize>().ok().and_then(|k| seg.as_ref()?.segments.get(k).map(|s| s.label));
        match cmd {
            // Counts and positions only: never patients' names.
            "seg.log" => self.log(arg),
            "seg.ruler" | "seg.profile" | "seg.profile.edge" => self.profile_step(cmd, arg),
            "seg.picture" => self.picture_step(arg, ctx),
            "seg.pick3d" | "seg.planes3d" | "seg.view3d" | "seg.crop" => self.view3d_step(cmd, arg),
            // Two scans. seg.scan2:<part of a name> opens it as scan 2; seg.switch[:1|2] brings
            // a scan into the views; seg.fade:<0–1>; seg.pose:<turn R,A,S °>,<shift R,A,S mm>
            // [,<scale %>]; seg.pick:<scan 1|2>,<segment index | v (visible)>;
            // seg.register[:<motion>[,<search mm>]]; seg.fit; seg.scans_close.
            "seg.scan2" | "seg.scan2!" => {
                if self.scans.choices.is_empty() && cmd == "seg.scan2" {
                    // Ask the Browser tab for the list, and try once more when it has come.
                    self.scans.wants_choices = true;
                    self.script.push_front(format!("seg.scan2!:{arg}"));
                    return;
                }
                let found = self.scans.choices.iter().find(|(v, l, _, _)| l.contains(arg) || v.name.contains(arg)).cloned();
                let r = match found {
                    Some((v, label, dir, _)) => self.open_second(&v, &label, dir, ctx),
                    None => Err(format!("No image named like {arg:?} to open as scan 2")),
                };
                self.say_result(r);
            }
            "seg.switch" => {
                let want = arg.parse::<usize>().ok();
                let now = if self.scans.editing_second { 2 } else { 1 };
                if want != Some(now) {
                    let r = self.switch_scan();
                    self.say_result(r);
                }
            }
            "seg.fade" => {
                if let Ok(f) = arg.parse::<f32>() {
                    self.scans.show = true;
                    self.scans.look.fade = f.clamp(0.0, 1.0);
                }
            }
            "seg.pose" => {
                let x = nums(arg);
                if let (true, Some((_, b))) = (x.len() >= 6, self.scan_pair()) {
                    let c = b.geometry.world(DVec3::from_array(b.dims.map(|n| (n as f64 - 1.0) * 0.5)));
                    let mut p = scans::pose_params(self.scans.pose, c);
                    p[..6].copy_from_slice(&x[..6]);
                    if let Some(&s) = x.get(6) {
                        p[6..9].fill(s);
                    }
                    self.scans.set_pose(scans::pose_of_params(&p, c));
                }
            }
            "seg.pick" => {
                if let Some((n, k)) = arg.split_once(',') {
                    let n = n.trim().parse::<usize>().ok().filter(|n| (1..=2).contains(n));
                    let seg = n.and_then(|n| [self.seg_pair().0, self.seg_pair().1][n - 1]);
                    let pick = match (k.trim(), seg) {
                        ("v", _) => Some(scans::Pick::Visible),
                        (k, Some(seg)) => k.parse::<usize>().ok().and_then(|k| seg.segments.get(k)).map(|s| scans::Pick::Label(s.label)),
                        _ => None,
                    };
                    if let (Some(n), Some(p)) = (n, pick) {
                        self.scans.pick[n - 1] = p;
                    }
                }
            }
            "seg.register" | "seg.fit" => {
                let mut parts = arg.split(',');
                if let Some(m) = parts.next().and_then(|m| mm_image::Motion::ALL.into_iter().find(|x| x.key() == m.trim())) {
                    self.scans.motion = m;
                }
                if let Some(mm) = parts.next().and_then(|x| x.trim().parse::<f64>().ok()) {
                    self.scans.search_mm = mm.max(0.0);
                }
                let r = self.start_registration(cmd == "seg.fit", ctx);
                if r.is_err() {
                    self.say_result(r);
                }
            }
            "seg.scans_close" => {
                let r = self.close_second();
                self.say_result(r);
            }
            "seg.add" => {
                if let Some(seg) = &mut self.seg {
                    seg.add_segment((!arg.is_empty()).then(|| arg.to_string()));
                }
            }
            "seg.select" => {
                if let (Some(seg), Ok(k)) = (&mut self.seg, arg.parse::<usize>()) {
                    seg.selected = (k < seg.segments.len()).then_some(k);
                }
            }
            "seg.hide" => {
                if let (Some(seg), Ok(k)) = (&mut self.seg, arg.parse::<usize>()) {
                    if let Some(s) = seg.segments.get_mut(k) {
                        s.visible = !s.visible;
                        seg.changed(true);
                    }
                }
            }
            // seg.look:current|sections|stages|workbench; seg.stage:segment|align|analyze|export
            "seg.look" => self.look.look = look::Look::from_key(arg).unwrap_or_default(),
            "seg.stage" => self.look.stage = look::Stage::ALL.into_iter().find(|s| s.key() == arg).unwrap_or_default(),
            "seg.effect" => self.effect = Effect::ALL.into_iter().find(|e| e.key() == arg),
            "seg.apply" => match (self.effect, self.volume.clone()) {
                (Some(Effect::ThresholdGrow), Some(vol)) => self.apply_grow(&vol),
                (Some(e), _) => self.start_op(e, None, ctx),
                _ => {}
            },
            // seg.seed:i,j,k — a point (a seed) for the effect in use; seg.reach:mm — how far
            // Threshold grow's or Select part's region reaches from its seeds.
            "seg.seed" => {
                if let [i, j, k] = nums(arg).as_slice() {
                    self.markers.push(DVec3::new(*i, *j, *k));
                }
            }
            "seg.reach" => {
                if let Ok(mm) = arg.parse::<f64>() {
                    for r in [&mut self.grow, &mut self.part].into_iter().flatten() {
                        r.mm = mm;
                    }
                }
            }
            // seg.click:i,j,k — a click effect at a voxel.
            "seg.click" => {
                if let (Some(e), [i, j, k]) = (self.effect, nums(arg).as_slice()) {
                    self.start_op(e, Some([*i as usize, *j as usize, *k as usize]), ctx);
                }
            }
            "seg.area" => {
                let (a, k) = arg.split_once(',').unwrap_or((arg, ""));
                let l = seg_label(&self.seg, k).unwrap_or(0);
                self.masking.area = match a {
                    "inside_all" => EditableArea::InsideAll,
                    "outside_all" => EditableArea::OutsideAll,
                    "inside_visible" => EditableArea::InsideVisible,
                    "outside_visible" => EditableArea::OutsideVisible,
                    "inside" => EditableArea::Inside(l),
                    "outside" => EditableArea::Outside(l),
                    _ => EditableArea::Everywhere,
                };
            }
            "seg.range" => {
                self.masking.intensity = match nums(arg)[..] {
                    [lo, hi] => Some((lo as f32, hi as f32)),
                    _ => None,
                }
            }
            "seg.overwrite" => {
                self.masking.overwrite = match arg {
                    "visible" => Overwrite::Visible,
                    "none" => Overwrite::None,
                    _ => Overwrite::All,
                }
            }
            "seg.undo" => {
                if let Some(seg) = &mut self.seg {
                    seg.undo();
                }
            }
            "seg.redo" => {
                if let Some(seg) = &mut self.seg {
                    seg.redo();
                }
            }
            "seg.save" => self.save_to(PathBuf::from(arg), ctx),
            "seg.load" => self.load_segmentation(PathBuf::from(arg), ctx),
            // seg.answer:project / mine (the question of an opened project)
            "seg.answer" => self.answer_offer(arg == "project", ctx),
            "seg.save_project" => self.project_request = Some(ProjectRequest::SaveTo(PathBuf::from(arg))),
            "seg.offer" => self.answer_offer(arg == "open", ctx),
            "seg.measure" => self.measure(ctx),
            // seg.centerline[:most side branches[,pieces]]; seg.register_lines
            "seg.centerline" => {
                let n = nums(arg);
                self.vessels.max_branches = n.first().map(|&x| x as usize);
                self.vessels.pieces = n.get(1).map_or(1, |&x| x as usize);
                self.extract_centerline(ctx);
            }
            // seg.along:<mm>; seg.step_along:<mm>; seg.follow:on / off
            "seg.along" => self.on_vessel(|ws| ws.go_along(nums(arg).first().copied().unwrap_or(0.0))),
            "seg.step_along" => self.on_vessel(|ws| ws.go_along(ws.vessels.s + nums(arg).first().copied().unwrap_or(0.0))),
            "seg.follow" => self.on_vessel(|ws| ws.set_following(arg != "off")),
            // seg.compare:<n> — the centerline's segment with the other scan's segment n (from 1)
            "seg.compare" => {
                let segments = self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).map(|s| s.segments.iter().map(|s| s.label).collect::<Vec<_>>());
                self.compare.source = compare::Source::OtherScan;
                self.compare.other_segment = segments.unwrap_or_default().get(arg.parse::<usize>().unwrap_or(1).saturating_sub(1)).copied();
                self.start_compare(ctx, None, None);
            }
            // seg.narrowing:<mm>,<reference mm>[,<reference mm>]; seg.length:<from mm>,<to mm>
            "seg.narrowing" | "seg.length" => {
                let kind = if cmd == "seg.length" { vessel_marks::Kind::Length } else { vessel_marks::Kind::Narrowing };
                let r = self.on_vessel(|ws| ws.add_mark(kind, &nums(arg)).and_then(|()| ws.mark_text(ws.vessels.marks.items.len() - 1)));
                self.say_result(r);
            }
            // seg.path:<branch from 1>[,junction|start|tip <n>]
            "seg.path" => {
                let (branch, from) = arg.split_once(',').unwrap_or((arg, "junction"));
                let r = match (branch.trim().parse::<usize>(), vessel_path::start_from_key(from)) {
                    (Ok(b), Some(s)) if b > 0 => self.on_vessel(|ws| {
                        ws.vessels.pick(b - 1, s)?;
                        ws.sync_path();
                        Ok(())
                    }),
                    _ => Err(format!("seg.path: not a path: {arg}")),
                };
                self.say_result(r.map(|()| "The path was chosen".into()));
            }
            "seg.register_lines" => {
                let r = self.start_line_registration(ctx);
                self.say_result(r);
            }
            // seg.register_images[:<measure>[,near]]; seg.try_every; seg.place:<number in the
            // list>; seg.point (at the crosshair); seg.register_points
            "seg.register_images" => {
                let mut parts = arg.split(',').map(str::trim);
                if let Some(m) = parts.next().and_then(|m| mm_image::Measure::ALL.into_iter().find(|x| x.key() == m)) {
                    self.scans.measure = m;
                }
                self.scans.image_params.search = parts.next() != Some("near");
                let r = self.start_image_registration(ctx);
                self.say_result(r);
            }
            "seg.try_every" => {
                let r = self.start_every_method(ctx);
                self.say_result(r);
            }
            "seg.place" => {
                let r = self.choose_try(arg.parse::<usize>().unwrap_or(1).saturating_sub(1));
                self.say_result(r);
            }
            "seg.point" => {
                let r = self.add_match_point();
                self.say_result(r);
            }
            "seg.register_points" => {
                let r = self.register_points().map(|r| r.0);
                self.say_result(r);
            }
            // The banner's buttons for a volume on another grid.
            "seg.discard" => {
                if let Some((p, v)) = self.pending.take() {
                    self.open(&v, p, false, ctx);
                }
            }
            "seg.keep" => self.declined = self.pending.take().map(|(p, _)| p),
            // seg.mpr:on / off; seg.straighten
            "seg.mpr" => self.set_mpr(arg != "off"),
            "seg.straighten" => self.straighten(),
            // seg.maximize:axial|3d|sagittal|coronal|vessel — one view fills the view area
            // (anything else: back to all of them).
            "seg.maximize" => self.maximize(arg),
            _ if self.pair_step(cmd, arg) => {}
            _ if self.vessel_step(cmd, arg) => {}
            _ => {
                // Effect settings.
                let Some(st) = &mut self.settings else { return };
                match cmd {
                    "seg.threshold" => {
                        if let [lo, hi] = nums(arg)[..] {
                            st.threshold = (lo as f32, hi as f32);
                        }
                        self.effect = Some(Effect::Threshold);
                    }
                    "seg.brush" => st.brush_mm = arg.parse().unwrap_or(st.brush_mm),
                    "seg.sphere" => st.sphere = arg == "on",
                    "seg.island" => {
                        if let Some(op) = IslandOp::ALL.into_iter().find(|o| o.key() == arg) {
                            st.islands = op;
                        }
                        self.effect = Some(Effect::Islands);
                    }
                    "seg.min_island" => st.min_island = arg.parse().unwrap_or(st.min_island),
                    "seg.flood" => {
                        st.flood_use_threshold = arg == "threshold";
                        st.flood_tolerance = arg.parse().unwrap_or(st.flood_tolerance);
                        self.effect = Some(Effect::FloodFill);
                    }
                    "seg.diameter" => st.flood_min_diameter_mm = arg.parse().unwrap_or(0.0),
                    "seg.margin" => {
                        st.margin_mm = arg.parse().unwrap_or(st.margin_mm);
                        self.effect = Some(Effect::Margin);
                    }
                    // seg.draw:<tool>,<axial|sagittal|coronal>,<x,y,z of each point (voxels)>
                    "seg.draw" => {
                        let mut parts = arg.splitn(3, ',');
                        let (tool, plane, at) = (parts.next(), parts.next().unwrap_or("axial"), nums(parts.next().unwrap_or("")));
                        let points: Vec<[f64; 3]> = at.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
                        let r = crate::agent::act(self, "measure", &serde_json::json!({"tool": tool, "plane": plane, "points": points, "in_voxels": true, "text": if tool == Some("text") { "Text" } else { "" }}), ctx);
                        if let polymix_workspace::agent::AgentReply::Now(Err(e)) = r {
                            log::warn!("seg.draw: {e}");
                        }
                    }
                    "seg.smooth" => {
                        let (m, mm) = arg.split_once(',').unwrap_or((arg, ""));
                        if let Some(m) = SmoothMethod::ALL.into_iter().find(|x| x.key() == m) {
                            st.smoothing = m;
                        }
                        st.smoothing_mm = mm.parse().unwrap_or(st.smoothing_mm);
                        self.effect = Some(Effect::Smoothing);
                    }
                    // seg.hollow:<mm>[,outside|medial|inside]
                    "seg.hollow" => {
                        let (mm, side) = arg.split_once(',').unwrap_or((arg, ""));
                        st.hollow_mm = mm.parse().unwrap_or(st.hollow_mm);
                        if let Some(h) = effects::HOLLOW_SIDES.iter().find(|h| h.2 == side) {
                            st.hollow_side = h.0;
                        }
                        self.effect = Some(Effect::Hollow);
                    }
                    "seg.logical" => {
                        let (op, other) = arg.split_once(',').unwrap_or((arg, ""));
                        if let Some(o) = LogicalOp::ALL.into_iter().find(|x| x.key() == op) {
                            st.logical = o;
                        }
                        if let Some(l) = seg_label(&self.seg, other) {
                            st.logical_other = Some(l);
                        }
                        self.effect = Some(Effect::Logical);
                    }
                    "seg.mesh" => {
                        st.mesh_all_visible = arg == "all";
                        self.make_mesh(ctx);
                    }
                    _ => log::warn!("unknown Volumes script step {step}"),
                }
            }
        }
    }

    fn log(&mut self, tag: &str) {
        let rect = |r: &Rect| format!("{:.0},{:.0},{:.0},{:.0}", r.min.x, r.min.y, r.width(), r.height());
        let rects = ["axial", "3d", "sagittal", "coronal"].iter().zip(&self.rects).map(|(n, r)| format!("{n}={}", rect(r))).collect::<Vec<_>>().join(" ");
        let (Some(v), Some(s)) = (&self.volume, &self.state) else {
            println!("[segmentation] {tag} no volume ({}) {rects}", self.error.as_deref().unwrap_or(if self.loading.is_some() { "loading" } else { "none selected" }));
            return;
        };
        let zoom = self.views.iter().map(|v| format!("{:.2}", v.nav.zoom)).collect::<Vec<_>>().join(",");
        let pan = self.views.iter().map(|v| format!("{:.0}/{:.0}", v.nav.pan.x, v.nav.pan.y)).collect::<Vec<_>>().join(",");
        let planes = format!(" mpr={} turned={} slab={}/{:.1}", s.mpr, s.frames.is_some(), s.slab.mode.key(), s.slab.mm);
        let segments = match &mut self.seg {
            Some(seg) => {
                let counts = seg.counts().to_vec();
                let list = seg.segments.iter().map(|x| format!("{}:{}{}", x.label, counts[x.label as usize], if x.visible { "" } else { "(hidden)" })).collect::<Vec<_>>().join(",");
                format!(" segments=[{list}] selected={:?} undo={} redo={}", seg.selected, seg.can_undo(), seg.can_redo())
            }
            None => String::new(),
        };
        let mut message = self.message.as_ref().map(|(m, e)| format!(" message={}{m:?}", if *e { "ERROR " } else { "" })).unwrap_or_default();
        if let Some(o) = self.scans.other.as_ref().and_then(|o| o.volume.as_ref()) {
            let c = o.geometry.world(DVec3::from_array(o.dims.map(|n| (n as f64 - 1.0) * 0.5)));
            let centre = if self.scans.editing_second { v.geometry.world(DVec3::from_array(v.dims.map(|n| (n as f64 - 1.0) * 0.5))) } else { c };
            let p = scans::pose_params(self.scans.pose, centre);
            let fit = self.scans.fit.as_ref().map_or(String::new(), |(_, f, _)| format!(" fit={:.3}mm/{:.0}%", f.median_mm, f.within_1mm * 100.0));
            let shown = self.state.as_ref().and_then(|s| s.fusion.as_ref()).map_or("none", |f| if self.scans.is_ours(f) { "other-scan" } else { "overlay" });
            message += &format!(
                " scans=2 in-views={} move={} other={}x{}x{} fade={:.2} shown={shown} turn={:.2},{:.2},{:.2} shift={:.2},{:.2},{:.2} scale={:.2}{fit}",
                if self.scans.editing_second { 2 } else { 1 },
                self.scans.move_tool,
                o.dims[0], o.dims[1], o.dims[2],
                self.scans.look.fade, p[0], p[1], p[2], p[3], p[4], p[5], p[6]
            );
            message += &self.pair_log();
        }
        if self.pending.is_some() {
            message += " pending=another-grid";
        }
        message += &self.profile_log();
        message += &self.vessel_log();
        println!(
            "[segmentation] {tag} dims={}x{}x{} cursor={:.1},{:.1},{:.1} window={:.1},{:.1} zoom={zoom} pan={pan}{planes}{segments}{message} {rects}",
            v.dims[0], v.dims[1], v.dims[2], s.cursor.x, s.cursor.y, s.cursor.z, s.window.0, s.window.1
        );
    }

    // ------------------------------------------------------------------ UI parts

    /// Asks before a volume on another grid replaces the segmentation. It floats over the
    /// views, so they do not move.
    fn switch_prompt(&mut self, ctx: &egui::Context) {
        let Some((p, v)) = self.pending.clone().filter(|_| self.editing_first()) else { return };
        egui::Window::new("Open another volume?").anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 80.0)).collapsible(false).resizable(false).fade_in(false).show(ctx, |ui| {
            ui.label(format!("{} is selected in the Browser tab.", p.label));
            ui.label("Its voxel grid differs from this volume's, so opening it discards the segmentation.");
            ui.horizontal(|ui| {
                if ui.button("Discard and open").clicked() {
                    self.open(&v, p.clone(), false, ctx);
                }
                if ui.button("Keep segmenting").clicked() {
                    self.declined = Some(p);
                    self.pending = None;
                }
            });
        });
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        // The Overlay menu asks for its list as it opens (not every frame it is open).
        let was_open = std::mem::take(&mut self.overlay_menu_open);
        let wide = ui.available_width() > 1600.0;
        ui.horizontal_wrapped(|ui| {
            let paired = self.side_by_side();
            if paired {
                self.pair_heading(ui);
            }
            let Some(src) = &self.source else {
                ui.weak("No volume");
                return;
            };
            let name = (!paired).then(|| toolbar_name(ui, &src.label));
            if src.missing && !paired {
                ui.colored_label(WARN, "⚠ image not found").on_hover_text("The project's segments are here, on an empty image of the same grid: they can be meshed, saved and registered. To bring the image back, add its folder in the Browser tab and select it (scan 2: Replace scan 2)");
            }
            if let Some(v) = self.volume.as_ref().filter(|_| !paired) {
                let g = &v.geometry;
                let mut info = format!("{} × {} × {} · {:.2} × {:.2} × {:.2} mm · {}", v.dims[0], v.dims[1], v.dims[2], g.spacing[0], g.spacing[1], g.spacing[2], g.orientation());
                if src.volumes > 1 {
                    info += &format!(" · first of {} volumes", src.volumes);
                }
                if let Some(name) = name {
                    name.on_hover_text(format!("{}\n{info}", src.label));
                }
                // (In the tip only where it would take the row's last buttons to a second row.)
                if wide {
                    ui.weak(format!("{:.2} × {:.2} × {:.2} mm", g.spacing[0], g.spacing[1], g.spacing[2])).on_hover_text(info);
                }
                let oblique = g.obliquity_deg();
                if oblique > 1.0 {
                    ui.colored_label(WARN, format!("⚠ oblique {oblique:.0}°")).on_hover_text("The views follow the voxel grid: each shows the patient plane nearest to it");
                }
            }
            self.loading_bar(ui);
            if self.volume.is_some() && self.state.is_some() {
                ui.separator();
                self.mpr_switch(ui);
            }
            let (Some(v), Some(state)) = (&self.volume, &mut self.state) else { return };
            ui.separator();
            // (The window's numbers are in the bar under each view.)
            if ui.small_button("Auto").on_hover_text("1st–99th percentile of the volume").clicked() {
                state.window = v.auto_window;
            }
            mpr::display_in_a_row(ui, state, v);
            self.overlay_menu(ui, was_open);
            ui.separator();
            if ui.button("Fit").on_hover_text("Fit every view to the image (zoom and pan back to the start)").clicked() {
                for view in &mut self.views {
                    view.fit();
                }
                (0..3).for_each(|k| self.fit_pair(k));
                self.view3d.reset_camera();
                self.pane.fit();
            }
            if !paired {
                egui::ComboBox::from_id_salt("segmentation.layout").selected_text(self.layout.label()).width(96.0).show_ui(ui, |ui| {
                    for l in polymix_imaging::Layout::ALL {
                        if ui.selectable_value(&mut self.layout, l, l.label()).clicked() {
                            self.maximized = None;
                        }
                    }
                });
            }
            self.pair_button(ui);
            if !paired {
                self.vessel_button(ui);
            }
            polymix_imaging::layers::info_button(ui, &mut self.info);
            if !paired {
                self.picture_menu(ui);
            }
            ui.toggle_value(&mut self.crosshair, "Crosshair").on_hover_text("Show where the other two planes cut each view");
            ui.separator();
            self.measure.tool_buttons(ui);
            ui.toggle_value(&mut self.smooth, "Smooth").on_hover_text("Interpolate between voxels (off: each voxel is a sharp square)");
        });
        self.pair_row(ui);
        self.fusion_bar(ui);
    }

    fn fusion_bar(&mut self, ui: &mut egui::Ui) {
        self.no_overlay_row(ui);
        if let Some(f) = self.state.as_mut().and_then(|s| s.fusion.as_mut()) {
            if !polymix_imaging::layers::fusion_controls(ui, "segmentation", f) {
                self.close_overlay();
            }
        }
    }

    fn loading_bar(&self, ui: &mut egui::Ui) {
        if let Some(l) = &self.loading {
            ui.separator();
            ui.add(egui::ProgressBar::new(l.progress()).desired_width(160.0).text("Loading…"));
            if ui.button("Cancel").clicked() {
                l.cancel.store(true, Ordering::Relaxed);
            }
        }
    }

    /// The Overlay menu (`was_open`: last frame): another image over this one.
    fn overlay_menu(&mut self, ui: &mut egui::Ui, was_open: bool) {
        let mut pick = None;
        let menu = ui.menu_button("Overlay ▾", |ui| {
            if self.overlay_choices.is_empty() {
                ui.weak("No other image overlaps this one (images are listed in the Browser tab)");
            }
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                for (k, (_, label)) in self.overlay_choices.iter().enumerate() {
                    if ui.button(label).clicked() {
                        pick = Some(k);
                        ui.close();
                    }
                }
            });
        });
        if menu.inner.is_some() {
            self.overlay_menu_open = true;
            if !was_open {
                self.wants_choices = true;
            }
        }
        let button = menu.response.on_hover_text("Show another image over this one (fusion), or compare them (wipe, toggle): e.g. vesselness over the angiogram, or before / after N4").rect;
        // (In place of the button's arrow: the toolbar may be full, and would wrap for the moment
        // the sign is there.)
        if self.overlay_loading() {
            let at = egui::Rect::from_center_size(button.right_center() - egui::vec2(10.0, 0.0), egui::Vec2::splat(15.0));
            ui.painter().rect_filled(at, 2.0, ui.visuals().widgets.inactive.weak_bg_fill);
            let mut over = ui.new_child(egui::UiBuilder::new().max_rect(at));
            over.spacing_mut().interact_size.y = at.height();
            polymix_workspace::spinner(&mut over);
        }
        if let (Some(k), Some(vol)) = (pick, self.volume.clone()) {
            self.start_overlay(vol, k, ui.ctx());
        }
    }

    /// How high the texts at the bottom of the slice view of `plane` stand (points).
    fn foot(&self, plane: Plane) -> f32 {
        self.views.iter().find(|v| v.plane == plane).map_or(0.0, |v| v.foot())
    }

    /// Load overlay choice `k` (in the background) to show over `vol`.
    fn start_overlay(&mut self, vol: Arc<LoadedVolume>, k: usize, ctx: &egui::Context) {
        let Some((other, label)) = self.overlay_choices.get(k).cloned() else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        // Replacing the load in progress (another choice) stops it.
        let job = Job::spawn("Loading the overlay", ctx.clone(), move |progress| {
            // (The loader reports from several threads: no progress for it, but it stops when
            // the load is no longer wanted.)
            let o = load_volume(&other, MAX_VOXELS, &|_| !c.load(Ordering::Relaxed))?;
            progress(0.8);
            let values = polymix_imaging::Fusion::resampled(&vol, &o);
            Ok(polymix_imaging::Fusion { source: other.name.clone(), ..polymix_imaging::Fusion::new(label, values, polymix_imaging::ColourMap::Hot) })
        });
        self.fusion_job = Some(OverlayLoad { job, cancel });
    }

    /// The image shown, with the crosshair and window: for the image slices in the Mesh tab.
    pub fn view_for_mesh(&self) -> Option<ShownImage> {
        let (v, st, src) = (self.volume.as_ref()?, self.state.as_ref()?, self.source.as_ref()?);
        // (Side by side the crosshair may lie outside this scan.)
        let cursor = st.cursor.clamp(DVec3::ZERO, DVec3::from_array(v.dims.map(|n| n as f64 - 1.0)));
        Some(ShownImage { volume: v.clone(), name: src.label.clone(), cursor: cursor.to_array(), window: st.window, placed: self.to_mesh_world() })
    }

    /// Whether the Overlay menu asked for the images that can be shown over this one.
    pub fn wants_overlay_choices(&mut self) -> bool {
        std::mem::take(&mut self.wants_choices)
    }

    pub fn set_overlay_choices(&mut self, choices: Vec<(Volume, String)>) {
        self.overlay_choices = choices;
    }

    /// Whether an image opened since may be named otherwise than the Browser tab names it now.
    pub fn takes_names(&mut self) -> bool {
        std::mem::take(&mut self.names_due)
    }

    /// Name the images open (both scans, the overlays and what is being read) as `shown` gives
    /// them from their own names: *Hide identifiers* changed, whatever is selected in Browser.
    pub fn name_images(&mut self, shown: &dyn Fn(&str) -> String) {
        let other = self.scans.other.as_deref_mut();
        let (other, state, parked) = other.map_or((None, None, None), |o| (o.source.as_mut(), o.state.as_mut(), Some(&mut o.overlay_choices)));
        let reading = self.scans.loading.as_mut().map(|(_, s)| s).into_iter().chain(self.pending.as_mut().map(|(s, _)| s));
        for s in self.source.as_mut().into_iter().chain(other).chain(reading) {
            s.label = shown(s.image.as_ref().map_or(&s.name, |v| &v.name));
        }
        for f in self.state.as_mut().into_iter().chain(state).filter_map(|s| s.fusion.as_mut()).filter(|f| !f.source.is_empty()) {
            f.name = shown(&f.source);
        }
        for (v, label) in self.overlay_choices.iter_mut().chain(parked.into_iter().flatten()) {
            *label = shown(&v.name);
        }
    }

    fn status(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // (Side by side, the scan under the pointer may be the other.)
            let beside = self.hover_beside();
            let (volume, seg, hover) = beside.map_or((self.volume.as_ref(), self.seg.as_ref(), self.hover), |(v, seg, at)| (Some(v), seg, Some(at)));
            match (volume, hover) {
                (Some(v), Some((plane, p))) => {
                    let ijk = [p.x.round(), p.y.round(), p.z.round()];
                    let inside = (0..3).all(|a| ijk[a] >= 0.0 && (ijk[a] as usize) < v.dims[a]);
                    if inside {
                        let (i, j, k) = (ijk[0] as usize, ijk[1] as usize, ijk[2] as usize);
                        let ras = v.geometry.world(DVec3::new(i as f64, j as f64, k as f64));
                        let value = value_text(v.get(i, j, k)) + &self.value_beside();
                        let segment = seg.and_then(|s| s.index_of(s.labels[v.index(i, j, k)]).map(|x| format!(" · {}", s.segments[x].name))).unwrap_or_default();
                        ui.label(format!("{} · voxel {i}, {j}, {k} · R {:.1}  A {:.1}  S {:.1} mm · value {value}{segment}", plane.label(), ras.x, ras.y, ras.z));
                    }
                }
                _ => {
                    ui.weak(" ");
                }
            }
            let over_3d = ui.ctx().pointer_hover_pos().is_some_and(|p| self.rects[1].contains(p));
            let tool = self.effect.is_some_and(|e| self.settings.as_ref().is_some_and(|s| s.takes_left_button(e)));
            let mouse = self.effect.and_then(|e| e.mouse()).filter(|_| tool || matches!(self.effect, Some(Effect::Islands)));
            let moving = self.scans.move_tool && self.scans.other.is_some();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let hint = if moving && !over_3d && self.side_by_side() {
                    "Move: left drag moves the image under its crosshair, the other stays · ⇧ + left drag turns it · Right drag: pan · Wheel: slices · Esc: put Move away"
                } else if moving && !over_3d {
                    "Move: left drag moves the other scan · ⇧ + left drag turns it about the crosshair · Right drag: pan · Wheel: slices · Esc: put Move away"
                } else if let Some(m) = self.points.mouse_hint() {
                    m
                } else if over_3d && !self.clicks_in_3d() {
                    "Click: go there · Left drag: rotate · Right drag: pan · Middle drag or wheel: zoom · Double-click: fill the view area / back to four views"
                } else if over_3d {
                    "Left drag: rotate · Right drag: pan · Middle drag or wheel: zoom · Double-click: fill the view area / back to four views"
                } else if self.vessels.placing {
                    "Click: place an end of the centerline · Drag one: move it · Right-click it: delete · Right drag: pan · Middle drag: zoom · Wheel: slices · Esc: stop placing"
                } else if let Some(m) = self.measure.mouse_hint().filter(|_| !over_3d) {
                    m
                } else if let Some(m) = mouse {
                    m
                } else if tool {
                    "Left: the effect · Right drag: pan · Middle drag: zoom · Left + right drag: window / level · Wheel: slices · Esc: put the effect away"
                } else if self.pane.hovered {
                    self.vessels_shown().marks.hint().unwrap_or("Vessel — left drag: go along · Wheel or ↑ ↓: along · ⌥ + drag or ⇧ + wheel: turn · Right drag: pan · Middle drag: zoom · Left + right drag: window / level · Double-click: fill the view area")
                } else if self.over_cross_section() {
                    "Across the vessel — wheel, left drag or ↑ ↓: along the vessel (up: towards its end) · dots: turn the other two planes · R: straighten · M: back to 2D"
                } else if self.in_mpr() {
                    "MPR — lines: move the planes · dots: turn them · triangles: slab · M: back to 2D · R: straighten · Elsewhere, left drag: slices · Right drag: pan · Wheel: slices"
                } else if self.side_by_side() {
                    "Left drag: slices · Right drag: pan · Middle drag: zoom · Wheel: slices · Click: use this scan, move the crosshair · Double-click: this plane alone, or back · Hold L: move one scan alone"
                } else {
                    "Left drag: slices · Right drag: pan · Middle drag: zoom · Left + right drag: window / level · Wheel: slices · Click: move the crosshair · Double-click: fill the view area / back to four views"
                };
                // (Cut short where there is no room for it: all of it is in its tip.)
                ui.add(egui::Label::new(egui::RichText::new(hint).weak()).truncate());
            });
        });
    }

    fn views_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        let full = ui.available_rect_before_wrap();
        // The vessel's pane has its part of the area first, the views the rest.
        let (views, pane) = self.pane_split(full);
        if let Some(pane) = pane {
            ui.scope_builder(egui::UiBuilder::new().max_rect(views).id_salt("segmentation.views"), |ui| self.views_in(ui, render_state));
            self.on_vessel(|ws| ws.pane_ui(ui, pane, full));
        } else {
            self.views_in(ui, render_state);
        }
        if self.volume.is_some() && self.state.is_some() {
            self.drive_pictures(ui.ctx());
        }
    }

    /// The slice and 3D views in the space of `ui`.
    fn views_in(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        if self.side_by_side() {
            return self.pair_ui(ui, render_state);
        }
        let full = ui.available_rect_before_wrap();
        // Axial, 3D, sagittal and coronal as the layout places them; or one of them filling
        // the area.
        self.rects = match self.maximized {
            Some(m) => std::array::from_fn(|i| if i == m { full } else { Rect::NOTHING }),
            None => self.layout.rects(full, 2.0),
        };
        let Some(vol) = self.volume.clone().filter(|_| self.state.is_some()) else {
            ui.allocate_rect(full, egui::Sense::hover());
            self.empty_message(ui, full);
            return;
        };
        // The viewer controls under each slice view.
        for (k, at) in [0, 2, 3].into_iter().enumerate() {
            let r = self.rects[at];
            if r.is_positive() {
                let bar = Rect::from_min_max(egui::pos2(r.left(), r.bottom() - mpr::BAR), r.max);
                self.rects[at].max.y = bar.top();
                self.viewer_bar(ui, k, bar);
            }
        }
        // Planes turned any other way (⌥ + drag, along a vessel) are MPR's.
        if let Some(s) = &mut self.state {
            s.mpr |= s.frames.is_some() && !s.resliced;
        }
        self.follow_vessel(None, ui.input(|i| i.pointer.any_down()));
        let mut show = self.slice_views(ui, &vol, [self.rects[0], self.rects[2], self.rects[3]], true, None);
        self.slice_input(ui, &vol, &mut show);
        self.follow_input(vessel_follow::Went::of(&show.responses), ui.ctx());
        self.slice_overlays(ui, &vol, &show.maps, true);
        let toggle = if self.view_3d(ui, render_state, &vol, self.rects[1]) { Some(1) } else { show.toggle };
        if let Some(at) = toggle {
            self.maximized = if self.maximized.is_some() { None } else { Some(at) };
        }
    }

    /// The Move tool has the slice views' left button.
    fn moving(&self) -> bool {
        self.scans.move_tool && self.scans.other.is_some()
    }

    /// The colours the views show the segments in, Select part's part in its own.
    fn view_colours(&self) -> Vec<Color32> {
        let mut colours = self.seg.as_ref().map(|s| s.colours()).unwrap_or_default();
        if let (Some(mark), true) = (self.part.as_ref().and_then(|p| p.mark()), colours.len() == 256) {
            colours[mark as usize] = drag::PART_COLOUR;
        }
        colours
    }

    /// Draw the axial, sagittal and coronal views in `rects` (one that is not positive is
    /// hidden), with the segments. `live`: they are those of the scan in use, which the effect
    /// and its preview, the points placed and the Move tool work on; otherwise it is only looked
    /// at, moved through and measured in. `side`: the scan (0 or 1) when both are drawn. Its
    /// views then have ids of their own, whichever is drawn first.
    fn slice_views(&mut self, ui: &mut egui::Ui, vol: &Arc<LoadedVolume>, rects: [Rect; 3], live: bool, side: Option<usize>) -> SliceShow {
        let ctx = ui.ctx().clone();
        if side.is_none() {
            self.views.iter_mut().for_each(|v| v.quick = false);
        }
        if live {
            self.sync_regions(vol);
        }
        let colours = self.view_colours();
        let has_segments = self.seg.as_ref().is_some_and(|s| !s.segments.is_empty());
        let moving = (live || side.is_some()) && self.moving();
        let placing = live && self.vessels.placing;
        let effect = self.effect.filter(|_| live && self.running.is_none() && self.measure.tool.is_none() && !placing && !moving);
        // What is about to be drawn or placed has to be seen.
        if live {
            self.points_before(&ctx);
            self.measure.delete_key(&ctx);
        }
        self.vessels.marks.give_way(self.measure.tool, self.effect);
        self.info |= self.measure.take_used() || placing || self.vessels.marks.take_used();
        self.measure.hidden = !self.info_shown();
        let tool_drags = moving || placing || effect.is_some_and(|e| self.settings.as_ref().is_some_and(|s| s.takes_left_button(e)));
        let on_point = live && self.points.busy();
        // (A measurement under the pointer has the left button too, to be dragged.)
        let measuring = self.measure.takes_left(&ctx, vol, !tool_drags && !on_point);
        let swallow = live && self.scans.pair.swallow;
        let opts = SliceOptions {
            left_drag_scrolls: !tool_drags && !measuring && !on_point && !swallow,
            crosshair: self.crosshair,
            smooth: self.smooth,
            brush_mm: matches!(effect, Some(Effect::Paint | Effect::Erase)).then(|| self.settings.as_ref().map_or(5.0, |s| if s.pixel_mode { 0.3 } else { s.brush_mm })),
            tool_secondary_drag: matches!(effect, Some(Effect::ThresholdGrow | Effect::SelectPart)),
            info: self.info_shown(),
            chrome: !self.pictured(),
            held: on_point || self.measure.on_one() || swallow,
            beside: side.map(|n| pair::NAMES[n]),
            slices_of: side.and_then(|n| self.other_slices(n)),
            turning: self.leads_vessel() && self.vessels.following.is_some(),
            ..Default::default()
        };
        // Slice views: the labels (or the threshold preview) under a version of their own.
        if live {
            self.update_preview(vol);
        }
        let shown = shown_labels(self.part.as_ref().filter(|_| live), self.grow.as_ref().filter(|_| live), self.preview.as_ref().filter(|_| live), self.seg.as_ref());
        let previous = self.overlay;
        let overlay = shown.filter(|_| has_segments).map(|(key, labels)| {
            let version = if previous.0 == Some(key) { previous.1 } else { previous.1 + 1 };
            (key, LabelOverlay { labels, colours: &colours, opacity: self.opacity, version })
        });
        let leads = self.leads_vessel();
        let along_beside = self.across_beside().filter(|_| !leads);
        let state = self.state.as_mut().expect("checked above");
        let mut responses = Vec::new();
        let mut toggle = None;
        for (k, ((view, rect), at)) in self.views.iter_mut().zip(rects).zip([0, 2, 3]).enumerate() {
            if !rect.is_positive() {
                continue;
            }
            let mut place = egui::UiBuilder::new().max_rect(rect);
            if let Some(n) = side {
                place = place.scope_id(egui::Id::unique(("segmentation.view", n, k)));
            }
            let mut opts = opts;
            opts.along = along_beside == Some(k);
            if let Some(f) = self.vessels.following.as_mut().filter(|_| leads) {
                opts.centre = std::mem::take(&mut f.recentre[k]).then_some(state.cursor);
                opts.along = f.across == k;
                opts.note = self.vessels.path.as_ref().filter(|_| opts.along).map(|p| [self.vessels.s, p.path.length()]);
            }
            let r = ui.scope_builder(place, |ui| view.ui(ui, vol, state, overlay.as_ref().map(|o| &o.1), &opts)).inner;
            // Not while the left button is a tool's (a double click is two clicks of the tool).
            if r.double_clicked && opts.left_drag_scrolls {
                toggle = Some(at);
            }
            responses.push((view.plane, r));
        }
        if let Some((key, o)) = &overlay {
            self.overlay = (Some(*key), o.version);
        }
        let maps = responses.iter().map(|(_, r)| r.map).collect();
        SliceShow { responses, maps, toggle }
    }

    /// The mouse in the slice views of the scan in use, as [`Self::slice_views`] had it.
    fn slice_input(&mut self, ui: &egui::Ui, vol: &LoadedVolume, SliceShow { responses, maps, .. }: &mut SliceShow) {
        let ctx = ui.ctx();
        self.hover = responses.iter().find_map(|(p, r)| r.hover_voxel.map(|v| (*p, v)));
        if let Some(k) = self.hover.and_then(|(plane, _)| PLANES.iter().position(|p| *p == plane)) {
            self.scans.pair.pointed = k;
        }
        self.press_again &= ui.input(|i| i.pointer.primary_down());
        if self.press_again {
            responses.iter_mut().for_each(|(_, r)| r.left_drag_voxel = None);
        }
        if self.sketch.as_mut().is_some_and(|s| !s.follow(maps)) {
            self.sketch = None;
        }
        self.points_input(vol, responses);
        if self.moving() && self.side_by_side() {
            // (Either scan's image is dragged: see `pair_move`.)
        } else if self.moving() {
            let shift = ui.input(|i| i.modifiers.shift);
            self.move_input(vol, responses, shift);
        } else {
            self.view_input(vol, responses, ctx);
        }
        self.auto_update(ctx);
    }

    /// What is drawn over the slice views `maps`: with `live`, the effect's shapes and points
    /// too (see [`Self::slice_views`]).
    fn slice_overlays(&mut self, ui: &mut egui::Ui, vol: &LoadedVolume, maps: &[polymix_imaging::ViewMap], live: bool) {
        // (A picture shows nothing of the mouse.)
        let pointer = ui.ctx().pointer_hover_pos().filter(|_| !self.pictured());
        if self.pictured() {
            self.points.unlit();
        }
        if live && !self.images_alone() {
            self.paint_sketches(ui, pointer, maps);
        }
        let mask = self.pictures.mask.clone();
        self.measure.paint(ui, vol, maps, pointer, &*mask);
        if self.info_shown() {
            self.paint_match_points(ui, maps);
        }
        if self.corners_shown() {
            if self.side_by_side() {
                self.side_corners(ui, maps, live);
            } else {
                self.view_corners(ui, maps);
            }
        }
        if self.info_shown() {
            // (The point selected is one of the scan in use.)
            let points = (!live).then(|| std::mem::take(&mut self.points));
            self.paint_vessels(ui, maps);
            if let Some(p) = points {
                self.points = p;
            }
        }
        // (Side by side there is one window: the scan in use's graph, or else the other's.)
        if live || !self.scans.other.as_ref().is_some_and(|o| o.measure.profile.open) {
            self.profile_window(ui, vol, maps);
        }
    }

    /// The 3D view of the scan in use in `rect` (not positive: hidden), the other scan faded
    /// over it, and the mouse in it. Whether it was double-clicked.
    fn view_3d(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>, vol: &Arc<LoadedVolume>, rect: Rect) -> bool {
        let ctx = ui.ctx().clone();
        let colours = self.view_colours();
        let mut toggle = false;
        let fade = self.other_in_3d();
        let (info, pictured, alone) = (self.info_shown(), self.pictured(), self.images_alone());
        (self.view3d.lines, self.view3d.handles, self.view3d.chrome) = (info, !self.clicks_in_3d() && !pictured, !pictured);
        // The finished segments (not every brush dab).
        let state = self.state.as_mut().expect("checked above");
        let labels3d = self.seg.as_ref().filter(|s| !s.segments.is_empty()).map(|s| LabelOverlay { labels: &s.labels, colours: &colours, opacity: 1.0, version: s.version_3d });
        // The other scan, faded over this one as in the slices, each with its own segments.
        let to_other = self.scans.to_other_world();
        let other_colours = self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).filter(|s| fade > 0.0 && !s.segments.is_empty()).map(|s| s.colours());
        let over = self.scans.other.as_mut().and_then(|o| {
            let labels = o.seg.as_ref().zip(other_colours.as_ref()).map(|(s, colours)| LabelOverlay { labels: &s.labels, colours, opacity: 1.0, version: s.version_3d });
            Some(polymix_imaging::Over { view: &mut o.view3d, volume: o.volume.as_ref()?, window: o.state.as_ref()?.window, labels, to_world: to_other, opacity: fade })
        });
        let view3d = &mut self.view3d;
        // Effects in the 3D view: a click picks the voxel under the pointer; ⌘ / Ctrl + left
        // drag paints (plain drags turn the camera).
        let effect = self.effect.filter(|_| self.running.is_none() && self.measure.tool.is_none() && !self.vessels.placing);
        let paints = matches!(effect, Some(Effect::Paint | Effect::Erase));
        let scissors = effect == Some(Effect::Scissors);
        view3d.tool_drags = paints || scissors;
        view3d.held = self.points.in_3d();
        let (aim, mut over_3d) = (self.points.aim_3d(&ctx), None);
        let (mut picked, mut stroking, mut clicked) = (None, false, false);
        let (mut cut_3d, mut went) = (None, None);
        if rect.is_positive() {
            let r3 = ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| view3d.ui_with(ui, render_state, vol, state, labels3d.as_ref(), over)).inner;
            let on_point = aim.and_then(|p| view3d.pick(vol, state, labels3d.as_ref(), r3.rect, p));
            over_3d = Some((r3.clone(), on_point));
            if r3.double_clicked() && !self.points.in_3d() {
                toggle = true;
            }
            let command = ui.input(|i| i.modifiers.command);
            stroking = paints && command && r3.dragged_by(egui::PointerButton::Primary);
            // (Not one that closes a menu, which may lie over the view.)
            clicked = r3.clicked() && !r3.double_clicked() && !self.press_closes_menu;
            went = r3.interact_pointer_pos().filter(|_| !command && !self.points.in_3d());
            if stroking || clicked {
                picked = r3.interact_pointer_pos().and_then(|p| view3d.pick(vol, state, labels3d.as_ref(), r3.rect, p));
            }
            // Scissors in 3D: ⌘ / Ctrl + drag draws the shape; letting go cuts through the
            // whole depth along the view.
            if scissors {
                let shape = self.settings.as_ref().map_or(effects::ScissorsShape::FreeForm, |s| s.scissors_shape);
                match (command && r3.dragged_by(egui::PointerButton::Primary), r3.interact_pointer_pos()) {
                    (true, Some(p)) => {
                        let (pts, start) = self.scissors_3d.get_or_insert_with(|| (Vec::new(), p));
                        let a = *start;
                        match shape {
                            effects::ScissorsShape::FreeForm => {
                                if pts.last().is_none_or(|q| q.distance(p) >= 2.0) {
                                    pts.push(p);
                                }
                            }
                            effects::ScissorsShape::Rectangle => *pts = vec![a, egui::pos2(p.x, a.y), p, egui::pos2(a.x, p.y)],
                            effects::ScissorsShape::Circle => {
                                let r = a.distance(p);
                                *pts = (0..64).map(|k| a + egui::Vec2::angled(k as f32 / 64.0 * std::f32::consts::TAU) * r).collect();
                            }
                        }
                    }
                    _ => {
                        if let Some((pts, _)) = self.scissors_3d.take() {
                            cut_3d = Some((pts, view3d.projector(vol, r3.rect)));
                        }
                    }
                }
                if let Some((pts, _)) = self.scissors_3d.as_ref().filter(|_| !alone) {
                    ui.painter_at(r3.rect).add(egui::Shape::closed_line(pts.clone(), egui::Stroke::new(1.5, Color32::from_rgb(255, 230, 120))));
                }
            }
        }
        if let Some((polygon, project)) = cut_3d {
            self.cut_3d(vol, &polygon, project);
        }
        if over_3d.is_some_and(|(r, under)| self.points_input_3d(&r, under)) {
            (picked, clicked) = (None, false);
            // (The slice views, drawn before this one, show the point too.)
            ctx.request_repaint();
        }
        self.input_3d(vol, effect, picked, stroking, clicked, &ctx);
        if let Some(p) = went.filter(|_| clicked && !self.clicks_in_3d()) {
            self.go_to_seen(vol, rect, p);
            ctx.request_repaint();
        }
        if rect.is_positive() {
            self.paint_planes_3d(ui, vol, rect);
            if !alone {
                self.paint_points_3d(ui, vol, rect);
            }
            // The centerline, over it (it goes with the rest of what is drawn over the images).
            if info {
                self.paint_vessels_3d(ui, rect);
            }
            self.picture_note_3d(ui, rect);
        }
        toggle
    }

    fn empty_message(&self, ui: &mut egui::Ui, rect: Rect) {
        let painter = ui.painter_at(rect);
        let centre = rect.center();
        let weak = Color32::from_gray(150);
        let font = egui::FontId::proportional(15.0);
        if let Some(r) = &self.restoring {
            painter.text(centre, egui::Align2::CENTER_CENTER, format!("Opening the project's segmentation… {:.0}%", r.progress() * 100.0), font, weak);
        } else if let Some(l) = &self.loading {
            let name = self.source.as_ref().map(|s| s.label.as_str()).unwrap_or("volume");
            painter.text(centre, egui::Align2::CENTER_CENTER, format!("Loading {name}… {:.0}%", l.progress() * 100.0), font, weak);
        } else if let Some(e) = &self.error {
            painter.text(centre, egui::Align2::CENTER_CENTER, format!("Cannot show this volume: {e}"), font, WARN);
        } else {
            painter.text(centre, egui::Align2::CENTER_CENTER, "Select a series or volume in the Browser tab (⌘1) to see it here", font, weak);
        }
    }
}

impl Workspace for SegmentationWorkspace {
    fn name(&self) -> &'static str {
        "Volumes"
    }

    fn tick(&mut self, ctx: &egui::Context, active: bool) {
        if let Some(r) = self.loading.as_ref().and_then(|l| l.job.poll()) {
            let keep = self.loading.as_ref().is_some_and(|l| l.keep);
            self.loading = None;
            self.finish_loading(r, keep);
        }
        self.poll_restoring();
        self.tick_pictures(ctx);
        if let Some(r) = self.scans.loading.as_ref().and_then(|(l, _)| l.job.poll()) {
            let (_, source) = self.scans.loading.take().expect("polled");
            self.finish_second(r, source);
        }
        self.tick_asked(ctx);
        self.poll_overlays();
        if let Some(r) = self.running.as_ref().and_then(|r| r.job.poll()) {
            let bypass = self.running.take().is_some_and(|r| r.bypass);
            self.finish_op(r, bypass);
        }
        if (self.loading.is_some() || self.running.is_some() || self.scans.loading.is_some() || self.restoring.is_some()) && active {
            // Progress comes from worker threads that do not ask for repaints.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if active && self.loading.is_none() && self.running.is_none() && self.scans.loading.is_none() && self.restoring.is_none() {
            if let Some(step) = self.script.pop_front() {
                self.run_script_step(step, ctx);
                ctx.request_repaint();
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.file_dialog_answers(&ctx);
        // The second scan over this one, as placed now (the toolbar shows its controls).
        self.place_other();
        let project_key = |shift: bool, key| egui::KeyboardShortcut::new(if shift { egui::Modifiers::COMMAND | egui::Modifiers::SHIFT } else { egui::Modifiers::COMMAND }, key);
        for (shift, key, what) in [(true, egui::Key::S, ProjectRequest::SaveAs), (false, egui::Key::S, ProjectRequest::Save), (false, egui::Key::O, ProjectRequest::Open)] {
            if ctx.input_mut(|i| i.consume_shortcut(&project_key(shift, key))) {
                self.project_request = Some(what);
            }
        }
        self.keys(&ctx);
        self.note_open_menus(&ctx);
        self.look_strip(ui);
        if self.look.look == look::Look::Current {
            egui::Panel::top("segmentation.toolbar").show(ui, |ui| self.toolbar(ui));
            self.read_back();
            egui::Panel::bottom("segmentation.status").show(ui, |ui| self.status(ui));
            egui::Panel::left("segmentation.editor").resizable(true).default_size(340.0).show(ui, |ui| self.editor(ui));
        } else {
            self.look_panels(ui);
        }
        let render_state = frame.wgpu_render_state();
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(BACKDROP)).show(ui, |ui| self.views_ui(ui, render_state));
        self.switch_prompt(&ctx);
        self.offer_prompt(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string("segmentation.look", self.look.look.key().to_string());
        storage.set_string("segmentation.info", if self.info { "on" } else { "off" }.to_string());
        self.scans.pair.remember(storage);
        storage.set_string("segmentation.planes3d", if self.view3d.planes { "on" } else { "off" }.to_string());
    }

    fn title(&self) -> String {
        let edited = if self.seg.as_ref().is_some_and(|s| s.modified) { " (edited)" } else { "" };
        match &self.source {
            Some(_) if self.scans.other.is_some() => {
                let (a, b) = self.scan_labels();
                let n = if self.scans.editing_second { 2 } else { 1 };
                let how = if self.side_by_side() { format!("side by side, scan {n} in use") } else { format!("scan {n} in the views") };
                format!("Polymix — Volumes · {a} + {b} ({how}){edited}")
            }
            Some(s) => format!("Polymix — Volumes · {}{edited}", s.label),
            None => "Polymix — Volumes".into(),
        }
    }

    fn script_push(&mut self, step: String) {
        self.script.push_back(step);
    }

    fn script_idle(&self) -> bool {
        self.script.is_empty() && self.loading.is_none() && self.running.is_none() && !self.overlay_loading() && self.scans.loading.is_none() && self.restoring.is_none() && self.project_request.is_none() && !self.pictures.snaps.busy()
    }

    fn agent_tools() -> Vec<polymix_workspace::agent::AgentTool> {
        agent::tools()
    }

    fn agent_call(&mut self, tool: &str, args: &serde_json::Value, ctx: &egui::Context) -> polymix_workspace::agent::AgentReply {
        agent::call(self, tool, args, ctx)
    }

    fn agent_actions() -> Vec<polymix_workspace::agent::Action> {
        agent::actions()
    }

    fn agent_actions_about() -> &'static str {
        agent::ABOUT
    }

    fn agent_act(&mut self, action: &str, args: &serde_json::Value, ctx: &egui::Context) -> polymix_workspace::agent::AgentReply {
        agent::act(self, action, args, ctx)
    }
}

/// The voxels of a `dims` grid whose centres `project` puts inside `polygon` on the screen (or
/// outside it, or behind the camera, when `outside`): 1, the others 0.
fn screen_cut(dims: [usize; 3], polygon: &[egui::Pos2], outside: bool, project: impl Fn(DVec3) -> Option<egui::Pos2> + Sync) -> Vec<u8> {
    let [nx, ny, nz] = dims;
    let shape = ScreenPolygon::new(polygon);
    let mut data = vec![0u8; nx * ny * nz];
    data.par_chunks_mut(nx.max(1)).enumerate().for_each(|(r, row)| {
        let (j, k) = ((r % ny) as f64, (r / ny) as f64);
        // A row of voxels appears on the screen along the straight line between its ends (when
        // both are in front of the camera). With both ends a point or more past one side of
        // the shape's box, none of it can be inside.
        let ends = (project(DVec3::new(0.0, j, k)), project(DVec3::new((nx - 1) as f64, j, k)));
        let missed = ends.0.zip(ends.1).is_some_and(|(a, b)| shape.both_outside(a, b, 1.0));
        for (i, out) in row.iter_mut().enumerate() {
            let hit = !missed && project(DVec3::new(i as f64, j, k)).is_some_and(|p| shape.contains(p));
            *out = (hit != outside) as u8;
        }
    });
    data
}

/// A shape drawn on the screen, for telling whether points are inside it by the even-odd
/// rule. Its edges are sorted into bands across it, so that a point is tested against the few
/// edges crossing its band rather than against every edge; the others could not cross the
/// ray from it, so the answer is the same.
struct ScreenPolygon {
    lo: egui::Pos2,
    hi: egui::Pos2,
    /// Bands per point down the screen (1 unless the shape is very tall), and the last band.
    scale: f32,
    last: usize,
    /// The edges (a, b) crossing band `k` are `edges[starts[k]..starts[k + 1]]`.
    starts: Vec<usize>,
    edges: Vec<(egui::Pos2, egui::Pos2)>,
}

impl ScreenPolygon {
    /// Bands at most: a shape taller than this many points has bands of more than a point.
    const MAX_BANDS: usize = 1 << 14;

    fn new(polygon: &[egui::Pos2]) -> Self {
        let (lo, hi) = polygon.iter().fold((egui::pos2(f32::INFINITY, f32::INFINITY), egui::pos2(f32::NEG_INFINITY, f32::NEG_INFINITY)), |(a, b), p| (a.min(*p), b.max(*p)));
        let scale = if hi.y - lo.y > (Self::MAX_BANDS - 1) as f32 { (Self::MAX_BANDS - 1) as f32 / (hi.y - lo.y) } else { 1.0 };
        let last = ((hi.y - lo.y) * scale) as usize;
        let mut shape = Self { lo, hi, scale, last, starts: Vec::new(), edges: Vec::new() };
        let bands = last + 1;
        // Edge (polygon[i], polygon[j]) as the even-odd test pairs them; a level edge never
        // crosses the ray.
        let pairs = || (0..polygon.len()).map(|i| (polygon[i], polygon[(i + polygon.len() - 1) % polygon.len()])).filter(|(a, b)| a.y != b.y);
        let span = |(a, b): (egui::Pos2, egui::Pos2)| shape.band(a.y.min(b.y))..=shape.band(a.y.max(b.y));
        let mut starts = vec![0usize; bands + 1];
        for e in pairs() {
            for k in span(e) {
                starts[k + 1] += 1;
            }
        }
        for k in 0..bands {
            starts[k + 1] += starts[k];
        }
        let mut next = starts.clone();
        let mut edges = vec![(egui::Pos2::ZERO, egui::Pos2::ZERO); starts[bands]];
        for e in pairs() {
            for k in span(e) {
                edges[next[k]] = e;
                next[k] += 1;
            }
        }
        shape.starts = starts;
        shape.edges = edges;
        shape
    }

    /// The band of height `y` (within the shape's box). It never decreases as `y` grows, so
    /// an edge from `y0` to `y1` is in the band of every height between.
    fn band(&self, y: f32) -> usize {
        (((y - self.lo.y) * self.scale) as usize).min(self.last)
    }

    /// Both points are at least `margin` past the same side of the shape's box: so is the
    /// line between them.
    fn both_outside(&self, a: egui::Pos2, b: egui::Pos2, margin: f32) -> bool {
        (a.x < self.lo.x - margin && b.x < self.lo.x - margin) || (a.x > self.hi.x + margin && b.x > self.hi.x + margin) || (a.y < self.lo.y - margin && b.y < self.lo.y - margin) || (a.y > self.hi.y + margin && b.y > self.hi.y + margin)
    }

    fn contains(&self, p: egui::Pos2) -> bool {
        if p.x < self.lo.x || p.y < self.lo.y || p.x > self.hi.x || p.y > self.hi.y {
            return false;
        }
        let k = self.band(p.y);
        let mut c = false;
        for &(a, b) in &self.edges[self.starts[k]..self.starts[k + 1]] {
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                c = !c;
            }
        }
        c
    }
}

/// Segment statistics as CSV (a header row, then a row per segment still there).
fn stats_csv(rows: &[(u8, mm_segment::SegmentStats)], seg: &Segmentation) -> String {
    let mut out = String::from("segment,label,voxels,volume_ml,surface_cm2,mean,sd,median,min,max,max_diameter_mm,roundness,elongation,principal_1_mm,principal_2_mm,principal_3_mm,centre_r_mm,centre_a_mm,centre_s_mm\n");
    for (label, s) in rows {
        let Some(g) = seg.segments.iter().find(|g| g.label == *label) else { continue };
        let name = if g.name.contains([',', '"']) { format!("\"{}\"", g.name.replace('"', "\"\"")) } else { g.name.clone() };
        let [p1, p2, p3] = s.principal_mm;
        let [r, a, z] = s.centroid_ras;
        out += &format!(
            "{name},{label},{},{:.4},{:.4},{},{},{},{},{},{:.3},{:.4},{:.4},{p1:.3},{p2:.3},{p3:.3},{r:.3},{a:.3},{z:.3}\n",
            s.voxels,
            s.volume_mm3 / 1000.0,
            s.surface_mm2 / 100.0,
            s.mean,
            s.sd,
            s.median,
            s.min,
            s.max,
            s.feret_mm,
            s.roundness,
            s.elongation,
        );
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn xorshift(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The even-odd test against every edge, as the 3D scissors made it.
    fn inside_every_edge(polygon: &[egui::Pos2], p: egui::Pos2) -> bool {
        let (lo, hi) = polygon.iter().fold((egui::pos2(f32::INFINITY, f32::INFINITY), egui::pos2(f32::NEG_INFINITY, f32::NEG_INFINITY)), |(a, b), p| (a.min(*p), b.max(*p)));
        if p.x < lo.x || p.y < lo.y || p.x > hi.x || p.y > hi.y {
            return false;
        }
        let mut c = false;
        let mut j = polygon.len() - 1;
        for i in 0..polygon.len() {
            let (a, b) = (polygon[i], polygon[j]);
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                c = !c;
            }
            j = i;
        }
        c
    }

    #[test]
    fn banded_edges_tell_inside_as_every_edge_does() {
        let mut next = xorshift(17);
        let mut shapes: Vec<Vec<egui::Pos2>> = Vec::new();
        // Free-form loops as dragged, a circle, a rectangle, a self-crossing star, repeated
        // points and level edges, a shape taller than the bands allow at a point each, and a
        // tiny one.
        for k in 0..12 {
            let (c, r) = (egui::pos2(300.0 + next() as f32 * 200.0, 250.0 + next() as f32 * 200.0), 10.0 + next() as f32 * 250.0);
            let n = 20 + (next() * 600.0) as usize;
            shapes.push(
                (0..n)
                    .map(|i| {
                        let t = i as f32 / n as f32 * std::f32::consts::TAU;
                        let wobble = 1.0 + 0.3 * ((t * (k + 2) as f32).sin() + next() as f32 * 0.2);
                        c + egui::Vec2::angled(t) * r * wobble
                    })
                    .collect(),
            );
        }
        shapes.push((0..64).map(|k| egui::pos2(400.0, 300.0) + egui::Vec2::angled(k as f32 / 64.0 * std::f32::consts::TAU) * 123.4).collect());
        shapes.push(vec![egui::pos2(100.5, 80.25), egui::pos2(700.0, 80.25), egui::pos2(700.0, 500.75), egui::pos2(100.5, 500.75)]);
        shapes.push((0..10).map(|k| egui::pos2(400.0, 300.0) + egui::Vec2::angled(k as f32 * 0.8 * std::f32::consts::TAU) * 200.0).collect());
        shapes.push(vec![egui::pos2(10.0, 10.0), egui::pos2(10.0, 10.0), egui::pos2(50.0, 10.0), egui::pos2(50.0, 40.0), egui::pos2(30.0, 40.0), egui::pos2(30.0, 20.0), egui::pos2(10.0, 40.0)]);
        shapes.push(vec![egui::pos2(0.0, -30_000.0), egui::pos2(40.0, 25_000.0), egui::pos2(-35.0, 2.0)]);
        shapes.push(vec![egui::pos2(5.0, 5.0), egui::pos2(6.0, 5.5), egui::pos2(5.5, 5.9)]);
        for (s, polygon) in shapes.iter().enumerate() {
            let shape = ScreenPolygon::new(polygon);
            let (lo, hi) = (shape.lo, shape.hi);
            let mut points: Vec<egui::Pos2> = (0..20_000).map(|_| egui::pos2(lo.x - 5.0 + next() as f32 * (hi.x - lo.x + 10.0), lo.y - 5.0 + next() as f32 * (hi.y - lo.y + 10.0))).collect();
            // On the vertices, at the vertices' heights, on whole and half points.
            points.extend(polygon.iter().copied());
            points.extend(polygon.iter().map(|p| egui::pos2(p.x - 0.5, p.y)));
            points.extend(polygon.iter().map(|p| egui::pos2(p.x.round() + 0.5, p.y.round())));
            points.extend([egui::pos2(f32::NAN, lo.y + 1.0), egui::pos2(lo.x + 1.0, f32::NAN)]);
            for p in points {
                assert_eq!(shape.contains(p), inside_every_edge(polygon, p), "shape {s} at {p:?}");
            }
        }
    }

    #[test]
    fn scissors_cut_as_testing_every_voxel() {
        let mut next = xorshift(29);
        let dims = [37, 23, 19];
        let rect = Rect::from_min_size(egui::pos2(40.0, 30.0), egui::vec2(500.0, 380.0));
        for case in 0..40 {
            // A camera somewhere around the grid (sometimes inside it, so that some voxels are
            // behind it), looking near its middle.
            let centre = DVec3::new(18.0, 11.0, 9.0);
            let dir = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
            let eye = centre + dir * [6.0, 30.0, 60.0, 200.0][case % 4];
            let target = centre + DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 8.0;
            let look = glam::camera::rh::view::look_at_mat4(eye.as_vec3(), target.as_vec3(), glam::Vec3::Z);
            let m = (glam::camera::rh::proj::directx::perspective(0.4 + next() as f32 * 0.8, 1.3, 0.1, 1000.0) * look).as_dmat4();
            let project = move |v: DVec3| {
                let c = m * v.extend(1.0);
                if c.w <= 1e-9 {
                    return None;
                }
                Some(egui::pos2(rect.min.x + ((c.x / c.w + 1.0) * 0.5) as f32 * rect.width(), rect.min.y + ((1.0 - c.y / c.w) * 0.5) as f32 * rect.height()))
            };
            let c = rect.min + egui::vec2(next() as f32, next() as f32) * rect.size();
            let r = 5.0 + next() as f32 * 200.0;
            let n = [4, 12, 64, 300][case % 4];
            let polygon: Vec<egui::Pos2> = (0..n).map(|k| c + egui::Vec2::angled(k as f32 / n as f32 * std::f32::consts::TAU) * r * (1.0 + 0.4 * next() as f32)).collect();
            for outside in [false, true] {
                let every: Vec<u8> = (0..dims.iter().product::<usize>())
                    .map(|n| {
                        let v = DVec3::new((n % dims[0]) as f64, ((n / dims[0]) % dims[1]) as f64, (n / (dims[0] * dims[1])) as f64);
                        (project(v).is_some_and(|p| inside_every_edge(&polygon, p)) != outside) as u8
                    })
                    .collect();
                assert!(screen_cut(dims, &polygon, outside, project) == every, "case {case}");
            }
        }
    }

    /// A workspace showing a 24 × 20 × 16 volume of 0.8 × 0.6 × 1.1 mm voxels, values rising
    /// along i, with three segments.
    pub(crate) fn painting_ws() -> SegmentationWorkspace {
        let mut ws = SegmentationWorkspace::new(&egui::Context::default(), None);
        let dims = [24, 20, 16];
        let g = Geometry::from_axes([24, 20, 16, 1], [0.8, 0.6, 1.1], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let values = (0..dims.iter().product::<usize>()).map(|n| (n % 24) as f32 * 4.0).collect();
        ws.finish_loading(Ok(LoadedVolume::from_values("t", dims, values, g)), false);
        let seg = ws.seg.as_mut().unwrap();
        for _ in 0..3 {
            seg.add_segment(None);
        }
        ws
    }

    #[test]
    fn every_slice_tool_works_on_a_turned_mpr_plane() {
        let mut ws = painting_ws();
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
        };
        let button = |p, pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        let stroke = |ws: &mut SegmentationWorkspace, pts: &[egui::Pos2]| {
            frame(ws, vec![egui::Event::PointerMoved(pts[0])]);
            frame(ws, vec![button(pts[0], true)]);
            for w in pts.windows(2) {
                for s in 1..=4 {
                    frame(ws, vec![egui::Event::PointerMoved(w[0].lerp(w[1], s as f32 / 4.0))]);
                }
            }
            frame(ws, vec![button(pts[pts.len() - 1], false)]);
            frame(ws, Vec::new());
        };
        ws.set_mpr(true);
        ws.crosshair = false;
        let vol = ws.volume.clone().unwrap();
        // The axial plane tilted about the patient's left–right axis (turned in the sagittal view).
        ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 1, 0.6));
        frame(&mut ws, Vec::new());
        let plane = {
            let s = ws.state.as_ref().unwrap();
            polymix_imaging::oblique::ObliqueGrid::new(&vol, s.frames.unwrap()[0], s.cursor)
        };
        let reach = planar::reach(planar::steps_along(&plane));
        let c = ws.rects[0].center();
        // The voxels of the segment, and how far the farthest is from the plane.
        let taken = |ws: &SegmentationWorkspace| {
            let seg = ws.seg.as_ref().unwrap();
            let label = seg.selected_segment().unwrap().label;
            let far = |n: usize| plane.pixel(vol.geometry.world(DVec3::new((n % 24) as f64, (n / 24 % 20) as f64, (n / 480) as f64))).2.abs() * plane.px;
            let v: Vec<f64> = seg.labels.iter().enumerate().filter(|(_, &l)| l == label).map(|(n, _)| far(n)).collect();
            (v.len(), v.into_iter().fold(0.0, f64::max))
        };
        let square = [c + egui::vec2(-60.0, -60.0), c + egui::vec2(60.0, -60.0), c + egui::vec2(60.0, 60.0), c + egui::vec2(-60.0, 60.0)];

        // Paint: a disc on the plane, the voxels it passes through.
        ws.settings.as_mut().unwrap().brush_mm = 3.0;
        ws.effect = Some(Effect::Paint);
        stroke(&mut ws, &[c, c + egui::vec2(30.0, 0.0)]);
        let (n, far) = taken(&ws);
        assert!(n > 20 && far <= reach + 1e-9, "{n} voxels, up to {far} mm off");
        // A ball with the sphere brush.
        ws.settings.as_mut().unwrap().sphere = true;
        stroke(&mut ws, &[c, c + egui::vec2(3.0, 0.0)]);
        assert!(taken(&ws).1 > 2.0);
        let clear = |ws: &mut SegmentationWorkspace| {
            let seg = ws.seg.as_mut().unwrap();
            seg.labels.fill(0);
            seg.changed(true);
        };

        // Draw.
        clear(&mut ws);
        ws.effect = Some(Effect::Draw);
        stroke(&mut ws, &square);
        assert!(ws.sketch.as_ref().is_some_and(|s| s.points.len() > 8), "drawn on the plane");
        ws.finish_draw(&vol);
        let (drawn, far) = taken(&ws);
        assert!(drawn > 40 && far <= reach + 1e-9, "{drawn} voxels, up to {far} mm off");

        // Scissors: through the whole depth, then only near the plane.
        ws.effect = Some(Effect::Scissors);
        let st = ws.settings.as_mut().unwrap();
        (st.scissors_op, st.scissors_shape, st.scissors_range) = (effects::ScissorsOp::FillInside, effects::ScissorsShape::Rectangle, effects::ScissorsRange::Unlimited);
        stroke(&mut ws, &[square[0], square[2]]);
        let (deep, far) = taken(&ws);
        assert!(deep > 3 * drawn && far > 4.0, "{deep} voxels, up to {far} mm off");
        let st = ws.settings.as_mut().unwrap();
        (st.scissors_op, st.scissors_range, st.scissors_mm) = (effects::ScissorsOp::EraseOutside, effects::ScissorsRange::Symmetric, 100.0);
        stroke(&mut ws, &[c - egui::vec2(20.0, 20.0), c + egui::vec2(20.0, 20.0)]);
        assert!((1..deep / 3).contains(&taken(&ws).0));

        // Level tracing: the region under the pointer outlined, and a click adds it.
        clear(&mut ws);
        ws.effect = Some(Effect::LevelTracing);
        frame(&mut ws, vec![egui::Event::PointerMoved(c)]);
        assert!(ws.traced.as_ref().is_some_and(|t| !t.outline.is_empty() && t.voxels.len() > 20));
        stroke(&mut ws, &[c]);
        let (n, far) = taken(&ws);
        assert!(n > 20 && far <= reach + 1e-9, "{n} voxels, up to {far} mm off");

        // Threshold's local histogram, and Engrave.
        ws.effect = Some(Effect::Threshold);
        ws.settings.as_mut().unwrap().local_histogram = true;
        stroke(&mut ws, &[square[0], square[2]]);
        assert!(ws.local.as_ref().is_some_and(|l| l.on.is_some() && l.values.len() > 40));
        clear(&mut ws);
        ws.effect = Some(Effect::Engrave);
        let st = ws.settings.as_mut().unwrap();
        (st.engrave_text, st.engrave_mm, st.engrave_depth_mm, st.engrave_raise) = ("H".into(), 8.0, 1.0, true);
        stroke(&mut ws, &[c]);
        assert!(taken(&ws).0 > 10, "{:?}", ws.message);

        // A ruler and a region, on the plane.
        ws.effect = None;
        for tool in [polymix_imaging::MeasureTool::Ruler, polymix_imaging::MeasureTool::Region] {
            ws.measure.choose(Some(tool));
            stroke(&mut ws, &[c]);
            stroke(&mut ws, &[c + egui::vec2(50.0, 0.0)]);
        }
        let [ruler, region] = &ws.measure.items[..] else { panic!("{:?}", ws.measure.items) };
        assert!(ruler.frame.is_some() && (ruler.value - region.value).abs() < 1e-6 && ruler.value > 1.0);
        assert!(region.stats.as_ref().is_some_and(|s| s.voxels > 20));
    }

    #[test]
    fn what_is_over_the_images_and_measuring_by_hand() {
        let mut ws = painting_ws();
        ws.source = Some(crate::images::tests::source("scan"));
        let ctx = egui::Context::default();
        let frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0))), events, ..Default::default() };
            let out = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
            let mut texts = Vec::new();
            for s in &out.shapes {
                if let egui::Shape::Text(t) = &s.shape {
                    texts.push(t.galley.text().to_string());
                }
            }
            texts
        };
        let button = |p, pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        let drag = |ws: &mut SegmentationWorkspace, a: egui::Pos2, b: egui::Pos2| {
            frame(ws, vec![egui::Event::PointerMoved(a)]);
            frame(ws, vec![button(a, true)]);
            frame(ws, vec![egui::Event::PointerMoved(a.lerp(b, 0.5))]);
            frame(ws, vec![egui::Event::PointerMoved(b)]);
            frame(ws, vec![button(b, false)]);
            frame(ws, vec![])
        };
        let vol = ws.volume.clone().unwrap();
        let mut f = polymix_imaging::Fusion::new("other".to_string(), vol.values.to_vec(), polymix_imaging::ColourMap::Hot);
        f.opacity = 0.0;
        ws.state.as_mut().unwrap().fusion = Some(f);
        frame(&mut ws, vec![]);
        let shown = frame(&mut ws, vec![]);
        for text in ["scan", "+ other", "0 %"] {
            assert!(shown.iter().any(|t| t == text), "{text}: {shown:?}");
        }
        // The slider, dragged right in the axial view: more of the second image; no slice moves.
        let cursor = ws.state.as_ref().unwrap().cursor;
        let view = ws.rects[0];
        let at = |x: f32| egui::pos2(view.left() + x, view.bottom() - 37.0);
        drag(&mut ws, at(20.0), at(70.0));
        let opacity = ws.state.as_ref().unwrap().fusion.as_ref().unwrap().opacity;
        assert!((0.3..1.0).contains(&opacity), "{opacity}");
        assert_eq!(ws.state.as_ref().unwrap().cursor, cursor);
        // Hidden: nothing is written, and the corner is the image's again.
        ws.info = false;
        let shown = frame(&mut ws, vec![]);
        assert!(shown.iter().all(|t| !t.contains("scan") && !t.contains(" %") && !t.starts_with("Axial")), "{shown:?}");
        // Measuring brings it back; the line drawn can be dragged without the tool, and Esc
        // put the tool away.
        ws.measure.choose(Some(polymix_imaging::MeasureTool::Ruler));
        let c = view.center();
        drag(&mut ws, c, c + egui::vec2(60.0, 0.0));
        assert!(ws.info && ws.measure.items.len() == 1);
        let mm = ws.measure.items[0].value;
        let escape = egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        let _ = ctx.run_ui(egui::RawInput { events: vec![escape], ..Default::default() }, |ui| ws.keys(ui.ctx()));
        assert!(ws.measure.tool.is_none());
        drag(&mut ws, c + egui::vec2(60.0, 0.0), c + egui::vec2(30.0, 0.0));
        assert!((ws.measure.items[0].value / mm - 0.5).abs() < 0.03, "{} of {mm}", ws.measure.items[0].value);
        assert_eq!(ws.state.as_ref().unwrap().cursor, cursor);
        // Not while an effect has the left button.
        ws.effect = Some(Effect::Paint);
        let was = ws.measure.items.clone();
        drag(&mut ws, c + egui::vec2(30.0, 0.0), c + egui::vec2(50.0, 0.0));
        assert_eq!(ws.measure.items, was);
    }

    #[test]
    fn shapes_and_strokes_in_progress_when_the_planes_turn() {
        let mut ws = painting_ws();
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| ws.views_ui(ui, None));
        };
        let button = |p, pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        ws.crosshair = false;
        ws.set_mpr(true);
        ws.crosshair = false;
        let vol = ws.volume.clone().unwrap();
        frame(&mut ws, Vec::new());
        let c = ws.rects[0].center();
        // An outline begun on the axial slice.
        ws.effect = Some(Effect::Draw);
        for d in [egui::vec2(-50.0, -50.0), egui::vec2(50.0, -50.0), egui::vec2(50.0, 50.0)] {
            frame(&mut ws, vec![egui::Event::PointerMoved(c + d)]);
            frame(&mut ws, vec![button(c + d, true)]);
            frame(&mut ws, vec![button(c + d, false)]);
        }
        let voxels = |ws: &SegmentationWorkspace| -> Vec<DVec3> { ws.sketch.as_ref().map(|s| s.points.iter().map(|&p| s.map.unflat(p)).collect()).unwrap_or_default() };
        let before = voxels(&ws);
        assert!(before.len() >= 3);
        // Nothing turned: M, R and a slab leave it alone.
        ws.straighten();
        ws.set_mpr(false);
        frame(&mut ws, Vec::new());
        ws.set_mpr(true);
        ws.set_mpr(true);
        ws.crosshair = false;
        frame(&mut ws, Vec::new());
        assert_eq!(voxels(&ws), before);
        // The other two planes turned in the axial view: the outline is still on its plane.
        ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 0, 0.5));
        frame(&mut ws, Vec::new());
        let now = voxels(&ws);
        assert!(ws.sketch.as_ref().unwrap().map.oblique.is_some() && now.len() >= before.len());
        assert!(before.iter().zip(&now).all(|(a, b)| a.distance(*b) <= 0.5 + 1e-6), "{before:?} {now:?}");
        // Straight again and turned again, likewise.
        ws.straighten();
        frame(&mut ws, Vec::new());
        assert!(ws.sketch.as_ref().unwrap().map.oblique.is_none());
        assert!(before.iter().zip(&voxels(&ws)).all(|(a, b)| a.distance(*b) <= 1.0 + 1e-6));
        ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 0, 0.5));
        frame(&mut ws, Vec::new());
        // Its own plane turned: gone.
        let f = ws.state.as_ref().unwrap().frames.unwrap();
        ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(f, 1, 0.5));
        frame(&mut ws, Vec::new());
        assert!(ws.sketch.is_none());

        // A stroke with the planes put straight halfway: over until the button is pressed anew.
        ws.effect = Some(Effect::Paint);
        ws.settings.as_mut().unwrap().brush_mm = 1.0;
        let labelled = |ws: &SegmentationWorkspace| ws.seg.as_ref().unwrap().labels.iter().filter(|&&l| l != 0).count();
        frame(&mut ws, vec![egui::Event::PointerMoved(c)]);
        frame(&mut ws, vec![button(c, true)]);
        frame(&mut ws, vec![egui::Event::PointerMoved(c + egui::vec2(10.0, 0.0))]);
        assert!(ws.stroke.is_some());
        let n = labelled(&ws);
        ws.straighten();
        frame(&mut ws, vec![egui::Event::PointerMoved(c + egui::vec2(60.0, 40.0))]);
        assert!(ws.stroke.is_none() && labelled(&ws) == n, "nothing joined across the planes");
        frame(&mut ws, vec![button(c, false)]);
        frame(&mut ws, vec![button(c + egui::vec2(60.0, 40.0), true)]);
        assert!(ws.stroke.is_some() && labelled(&ws) > n);
        frame(&mut ws, vec![button(c + egui::vec2(60.0, 40.0), false)]);

        ws.crosshair = true;
        ws.set_mpr(true);
        ws.set_mpr(false);
        assert!(!ws.crosshair, "as it was before MPR");
    }

    #[test]
    fn points_placed_are_moved_and_deleted_in_the_views() {
        let mut ws = painting_ws();
        let vol = ws.volume.clone().unwrap();
        ws.settings.as_mut().unwrap().threshold = (-1e6, 1e6);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                ws.keys(ui.ctx());
                ws.views_ui(ui, None)
            });
        };
        let (left, right) = (egui::PointerButton::Primary, egui::PointerButton::Secondary);
        let drag = |ws: &mut SegmentationWorkspace, button, from: egui::Pos2, to: egui::Pos2| {
            let press = |pos, pressed| egui::Event::PointerButton { pos, button, pressed, modifiers: egui::Modifiers::NONE };
            for e in [egui::Event::PointerMoved(from), press(from, true), egui::Event::PointerMoved(to), press(to, false)] {
                frame(ws, vec![e]);
            }
            frame(ws, Vec::new());
        };
        let key = |ws: &mut SegmentationWorkspace, key| {
            for pressed in [true, false] {
                frame(ws, vec![egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: egui::Modifiers::NONE }]);
            }
        };
        frame(&mut ws, Vec::new());
        let c = ws.rects[0].center();
        let (a, b, d) = (c + egui::vec2(-60.0, -20.0), c + egui::vec2(60.0, -20.0), c + egui::vec2(20.0, 70.0));
        let there = |ws: &mut SegmentationWorkspace, p| {
            frame(ws, vec![egui::Event::PointerMoved(p)]);
            ws.hover.expect("over the image").1
        };
        let (va, vb, vd) = (there(&mut ws, a), there(&mut ws, b), there(&mut ws, d));
        for effect in [Some(Effect::ThresholdGrow), Some(Effect::GuidedVessel), Some(Effect::DrawTube), None] {
            // (With no effect: the centerline's ends.)
            ws.effect = effect;
            ws.vessels.placing = effect.is_none();
            frame(&mut ws, Vec::new());
            let points = |ws: &SegmentationWorkspace| if effect.is_none() { ws.vessels.ends.clone() } else { ws.markers.clone() };
            let cursor = ws.state.as_ref().unwrap().cursor;
            drag(&mut ws, left, a, a);
            drag(&mut ws, left, b, b);
            assert_eq!(points(&ws), [va, vb], "{effect:?}");
            // A click on one adds none; a drag moves it, and it alone.
            drag(&mut ws, left, a, a);
            assert_eq!(points(&ws).len(), 2, "{effect:?}");
            drag(&mut ws, left, b, d);
            let now = points(&ws);
            assert!(now.len() == 2 && now[0] == va && now[1].distance(vd) < 1e-6, "{effect:?}: {now:?}, {vd}");
            // A plain right drag from one pans still; a right click deletes it.
            let pan = ws.views[0].nav.pan;
            drag(&mut ws, right, d, d + egui::vec2(30.0, 0.0));
            assert!(points(&ws).len() == 2 && ws.views[0].nav.pan != pan, "{effect:?}");
            ws.views[0].nav.pan = pan;
            drag(&mut ws, right, a, a);
            assert_eq!(points(&ws).len(), 1, "{effect:?}");
            // Backspace deletes the one clicked, and then no other.
            drag(&mut ws, left, a, a);
            drag(&mut ws, left, d, d);
            key(&mut ws, egui::Key::Backspace);
            key(&mut ws, egui::Key::Backspace);
            assert_eq!(points(&ws), [va], "{effect:?}");
            assert_eq!(ws.state.as_ref().unwrap().cursor, cursor, "{effect:?}");
            drag(&mut ws, right, a, a);
            assert!(points(&ws).is_empty(), "{effect:?}");
        }
        // The region grown follows its seed, with the reach it had.
        ws.vessels.placing = false;
        ws.effect = Some(Effect::ThresholdGrow);
        frame(&mut ws, Vec::new());
        drag(&mut ws, left, a, a);
        ws.grow.as_mut().unwrap().reach_to(2.0, &vol, ws.seg.as_ref().unwrap());
        let seed = |v: DVec3| drag::voxel_index(vol.dims, v);
        assert!(ws.grow.as_ref().unwrap().voxel_list().contains(&seed(va)));
        drag(&mut ws, left, a, d);
        let g = ws.grow.as_ref().unwrap();
        assert!(g.count() > 1 && g.voxel_list().contains(&seed(vd)) && !g.voxel_list().contains(&seed(va)));
        // Pressed and let go within a frame, a tap on it selects it and adds none.
        let press = |pos, pressed| egui::Event::PointerButton { pos, button: left, pressed, modifiers: egui::Modifiers::NONE };
        let seeds = ws.markers.clone();
        frame(&mut ws, vec![egui::Event::PointerMoved(d), press(d, true), press(d, false)]);
        frame(&mut ws, Vec::new());
        assert_eq!(ws.markers, seeds);
        // One selection at a time: a measurement right-clicked takes it from the seed.
        ws.measure.items = vec![polymix_imaging::measure::measure(&vol, polymix_imaging::MeasureTool::Ruler, Plane::Axial, va.z.round() as usize, vec![va, vb])];
        frame(&mut ws, Vec::new());
        drag(&mut ws, right, a.lerp(b, 0.5), a.lerp(b, 0.5));
        assert_eq!(ws.measure.selected(), Some(0));
        key(&mut ws, egui::Key::Backspace);
        assert_eq!((ws.measure.items.len(), &ws.markers), (0, &seeds));
        // In the 3D view: placed on what is seen there, moved over it, deleted.
        frame(&mut ws, vec![egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE }]);
        ws.markers.clear();
        (ws.view3d.mode, ws.view3d.threshold) = (polymix_imaging::render3d::Mode3d::Surface, Some(-1.0));
        frame(&mut ws, Vec::new());
        let v3 = ws.rects[1];
        let (p, q) = (v3.center(), v3.center() + egui::vec2(24.0, 18.0));
        drag(&mut ws, left, p, p);
        assert_eq!(ws.markers.len(), 1, "a click places one");
        let at = |ws: &SegmentationWorkspace| ws.view3d.project(&vol, v3, ws.markers[0]).unwrap();
        assert!(at(&ws).distance(p) < 2.0);
        drag(&mut ws, left, p, p);
        assert_eq!(ws.markers.len(), 1, "a click on it adds none");
        drag(&mut ws, left, p, q);
        assert!(ws.markers.len() == 1 && at(&ws).distance(q) < 3.0, "{:?} for {q:?} (the camera stays)", at(&ws));
        drag(&mut ws, right, q, q);
        assert!(ws.markers.is_empty());
        // The centerline's ends can be moved without *Place ends*.
        ws.effect = None;
        ws.vessels.ends = vec![va];
        frame(&mut ws, Vec::new());
        let cursor = ws.state.as_ref().unwrap().cursor;
        drag(&mut ws, left, a, b);
        assert!(ws.vessels.ends[0].distance(vb) < 1e-6 && ws.state.as_ref().unwrap().cursor == cursor);
    }

    #[test]
    fn seeds_then_command_right_drags_from_anywhere_grow_a_preview_and_select_a_part() {
        let mut ws = painting_ws();
        let vol = ws.volume.clone().unwrap();
        // Values rise along i by 4 a voxel: the range takes i ≥ 10.
        ws.settings.as_mut().unwrap().threshold = (40.0, 100.0);
        ws.effect = Some(Effect::ThresholdGrow);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let mut frame = |ws: &mut SegmentationWorkspace, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                ws.keys(ui.ctx());
                ws.views_ui(ui, None)
            });
        };
        frame(&mut ws, Vec::new());
        // A point of the axial view over a voxel well inside the range.
        let axial = ws.rects[0];
        let at = (1..20)
            .map(|k| axial.left_center() + egui::vec2(axial.width() * k as f32 / 20.0, 0.0))
            .find(|&p| {
                frame(&mut ws, vec![egui::Event::PointerMoved(p)]);
                ws.hover.is_some_and(|(_, v)| v.x >= 15.0)
            })
            .expect("a voxel in range under the axial view");
        let click = |ws: &mut SegmentationWorkspace, frame: &mut dyn FnMut(&mut SegmentationWorkspace, Vec<egui::Event>), p: egui::Pos2| {
            let button = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
            frame(ws, vec![egui::Event::ModifiersChanged(egui::Modifiers::NONE), egui::Event::PointerMoved(p)]);
            frame(ws, vec![button(true)]);
            frame(ws, vec![button(false)]);
            frame(ws, Vec::new());
        };
        // ⌘ / Ctrl + right drag of `dx` points from `from`.
        let drag = |ws: &mut SegmentationWorkspace, frame: &mut dyn FnMut(&mut SegmentationWorkspace, Vec<egui::Event>), from: egui::Pos2, dx: f32| {
            let command = egui::Modifiers::COMMAND;
            let button = |p, pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Secondary, pressed, modifiers: command };
            frame(ws, vec![egui::Event::ModifiersChanged(command), egui::Event::PointerMoved(from)]);
            frame(ws, vec![button(from, true)]);
            for k in 1..=4 {
                frame(ws, vec![egui::Event::PointerMoved(from + egui::vec2(dx * k as f32 / 4.0, 0.0))]);
            }
            frame(ws, vec![button(from + egui::vec2(dx, 0.0), false)]);
            frame(ws, Vec::new());
            frame(ws, Vec::new());
        };
        let label = ws.seg.as_ref().unwrap().selected_segment().unwrap().label;
        let count = |ws: &SegmentationWorkspace| ws.seg.as_ref().unwrap().labels.iter().filter(|&&l| l == label).count();
        // No seed yet: a drag only says so.
        drag(&mut ws, &mut frame, at, 60.0);
        assert!(ws.grow.is_none() && ws.message.as_ref().is_some_and(|m| m.1), "{:?}", ws.message);
        click(&mut ws, &mut frame, at);
        assert_eq!(ws.markers.len(), 1, "a click places a seed");
        // A drag from elsewhere in the view grows a preview; the segment is unchanged.
        let elsewhere = axial.center() + egui::vec2(-axial.width() * 0.3, axial.height() * 0.2);
        drag(&mut ws, &mut frame, elsewhere, 60.0);
        let first = ws.grow.as_ref().map_or(0, |g| g.count());
        assert!(first > 10, "the preview grew: {first}, {:?}", ws.message);
        assert_eq!(count(&ws), 0, "nothing kept before Apply");
        // A second drag, from yet another place, goes on from there.
        drag(&mut ws, &mut frame, axial.center(), 60.0);
        let second = ws.grow.as_ref().unwrap().count();
        assert!(second > first, "{second} > {first}");
        assert!(ws.views.iter().all(|v| v.nav.pan == egui::Vec2::ZERO), "no pan meanwhile");
        // Apply keeps exactly the preview, in range only, as one undo step.
        ws.apply_grow(&vol);
        assert_eq!(count(&ws), second);
        assert!(ws.seg.as_ref().unwrap().labels.iter().zip(&vol.values).all(|(&l, &v)| l != label || (40.0..=100.0).contains(&v)), "only voxels in the range");
        // Select part: switching effects clears the seeds; a seed in the segment, a drag,
        // and the part is erased.
        ws.effect = Some(Effect::SelectPart);
        frame(&mut ws, Vec::new());
        assert!(ws.markers.is_empty(), "seeds belong to their effect");
        click(&mut ws, &mut frame, at);
        drag(&mut ws, &mut frame, elsewhere, 30.0);
        let n = ws.part.as_ref().expect("a part is selected").count();
        assert!(n > 0 && n < second, "{n} of {second}");
        ws.use_part(&vol, drag::PartAction::Erase);
        assert_eq!(count(&ws), second - n);
        // Undo: the part comes back; again: the growth goes, as one step.
        assert!(ws.seg.as_mut().unwrap().undo());
        assert_eq!(count(&ws), second);
        assert!(ws.seg.as_mut().unwrap().undo());
        assert_eq!(count(&ws), 0);
        // With another effect, ⌘ / Ctrl + right drag pans as a right drag does.
        ws.effect = Some(Effect::Paint);
        drag(&mut ws, &mut frame, at, 40.0);
        assert!(ws.views[0].nav.pan.x > 30.0, "{:?}", ws.views[0].nav.pan);
        assert_eq!(count(&ws), 0);
    }

    /// The labels after painting every dab of a step from `from` to `at`, as strokes did.
    fn paint_every_dab(reference: &[u8], ws: &SegmentationWorkspace, vol: &LoadedVolume, from: DVec3, at: DVec3, plane: Option<Plane>, erase: bool) -> Vec<u8> {
        let st = ws.settings.as_ref().unwrap();
        let seg = ws.seg.as_ref().unwrap();
        let disc = plane.filter(|_| !st.sphere).map(|p| plane_axes(&vol.geometry, p).slice);
        let radius = if st.pixel_mode { 0.0 } else { st.brush_mm as f64 };
        let spacing = vol.geometry.spacing;
        let mm = (0..3).map(|k| ((at[k] - from[k]) * spacing[k]).powi(2)).sum::<f64>().sqrt();
        let step = (radius * 0.5).max(spacing.iter().cloned().fold(f64::INFINITY, f64::min) * 0.5);
        let n = (mm / step).ceil().max(1.0) as usize;
        let mut voxels = Vec::new();
        for s in 0..=n {
            effects::dab(vol.dims, spacing, from.lerp(at, s as f64 / n as f64), radius, disc, &mut voxels);
        }
        voxels.sort_unstable();
        voxels.dedup();
        let mut copy = Segmentation::new(vol.dims);
        copy.labels = reference.to_vec();
        copy.segments = seg.segments.clone();
        copy.paint(vol, &voxels, seg.selected_segment().unwrap().label, erase, &ws.masking);
        copy.labels
    }

    #[test]
    fn brush_strokes_paint_what_all_their_dabs_do() {
        let mut next = xorshift(5);
        for case in 0..24 {
            let mut ws = painting_ws();
            let vol = ws.volume.clone().unwrap();
            let mut reference = ws.seg.as_ref().unwrap().labels.clone();
            let st = ws.settings.as_mut().unwrap();
            st.brush_mm = [0.3, 1.0, 2.2, 3.5][case % 4];
            st.sphere = case % 3 == 0;
            st.pixel_mode = case % 7 == 6;
            for stroke in 0..4 {
                let erase = (case + stroke) % 3 == 2;
                let plane = [Some(Plane::Axial), Some(Plane::Sagittal), None][(case + stroke) % 3];
                ws.seg.as_mut().unwrap().selected = Some((case + stroke) % 3);
                let mut from: Option<DVec3> = None;
                for step in 0..12 {
                    // Some steps do not move; between some, the masking, the segment or the
                    // labels change (the step's start is then painted again).
                    let at = match (from, step % 4) {
                        (Some(f), 3) => f,
                        _ => DVec3::new(next() * 23.0, next() * 19.0, next() * 15.0),
                    };
                    match (step + case) % 9 {
                        4 => ws.masking.area = [EditableArea::Everywhere, EditableArea::OutsideAll, EditableArea::Inside(2)][step % 3],
                        5 => ws.masking.intensity = if ws.masking.intensity.is_some() { None } else { Some((10.0, 60.0)) },
                        6 => ws.seg.as_mut().unwrap().selected = Some(step % 3),
                        7 if from.is_some() => {
                            let seg = ws.seg.as_mut().unwrap();
                            let i = (next() * seg.labels.len() as f64) as usize;
                            seg.labels[i] = 3;
                            reference[i] = 3;
                            seg.changed(true);
                        }
                        _ => {}
                    }
                    reference = paint_every_dab(&reference, &ws, &vol, from.unwrap_or(at), at, plane, erase);
                    ws.brush(&vol, plane, at, erase);
                    from = Some(at);
                    assert!(ws.seg.as_ref().unwrap().labels == reference, "case {case}, stroke {stroke}, step {step}");
                }
                ws.end_stroke();
            }
        }
    }

    #[test]
    fn saving_clears_the_edited_mark_only_for_what_was_saved() {
        let mut ws = painting_ws();
        let saved = |ws: &mut SegmentationWorkspace, version: u64, style_version: u64| ws.finish_op(Ok(Outcome::Saved { path: "s.seg.nrrd".into(), version, style_version }), false);
        let now = |ws: &SegmentationWorkspace| (ws.seg.as_ref().unwrap().version, ws.seg.as_ref().unwrap().style_version);
        let (v, s) = now(&ws);
        saved(&mut ws, v, s);
        assert!(!ws.seg.as_ref().unwrap().modified);
        // A colour changed while saving: still edited; saved again, not.
        ws.seg.as_mut().unwrap().restyled();
        assert!(ws.seg.as_ref().unwrap().modified);
        saved(&mut ws, v, s);
        assert!(ws.seg.as_ref().unwrap().modified);
        let (v, s) = now(&ws);
        assert_eq!(v, ws.seg.as_ref().unwrap().version, "a colour leaves the labels' version");
        saved(&mut ws, v, s);
        assert!(!ws.seg.as_ref().unwrap().modified);
        // A stroke: edited, the labels at a new version.
        let vol = ws.volume.clone().unwrap();
        ws.brush(&vol, Some(Plane::Axial), DVec3::new(5.0, 5.0, 5.0), false);
        ws.end_stroke();
        assert!(ws.seg.as_ref().unwrap().modified && now(&ws).0 > v);
        saved(&mut ws, v, s);
        assert!(ws.seg.as_ref().unwrap().modified);
    }
}

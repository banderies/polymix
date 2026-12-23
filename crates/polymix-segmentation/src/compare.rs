//! Compare along the centerline: the last centerline's segment (the reference) against another
//! lumen cut at the same stations (`mm_segment::compare`). The other lumen is another segment
//! of this image (a second operator, or the same one again), a label map of another scan placed
//! by a registration's transform (e.g. MRI against a cone-beam CT taken as the gold standard),
//! or a mesh file (Make mesh's surface against its mask; a printed model against its scan).
//!
//! The summary leaves out the stations within a radius of the branch's ends and any ranges
//! excluded (e.g. where one scan's contrast is poor); changing them needs no new comparison.
//! Copy and Save give every station and every ray as CSV, and Save a JSON record of what was
//! compared with which settings.

use crate::effects::Outcome;
use crate::import::{read_label_file, Found3d};
use crate::SegmentationWorkspace;
use egui::{Color32, Pos2, RichText, Stroke};
use glam::{DMat4, DVec3};
use mm_core::{Bvh, Mesh};
use mm_segment::compare::{away_from_ends, direction, summarise, Lumen, Station, Summary};
use mm_segment::{CompareParams, Mask};
use mm_volume::geometry::Geometry;
use polymix_workspace::file_dialog;
use polymix_workspace::jobs::Job;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FILE_DIALOG: &str = "segmentation.compare.file";
const TRANSFORM_DIALOG: &str = "segmentation.compare.transform";
const SAVE_DIALOG: &str = "segmentation.compare.save";
/// The plot's id (one is drawn at a time).
pub(crate) fn plot_id() -> egui::Id {
    egui::Id::unique("segmentation.compare.plot")
}
/// The reference in the plot (the centerline's colour) and the test.
const REFERENCE: Color32 = Color32::from_rgb(255, 150, 60);
const TEST: Color32 = Color32::from_rgb(90, 170, 255);

/// What the reference is compared with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    Segment,
    /// A segment of the other scan open (Two scans), placed by its placement there.
    OtherScan,
    LabelMap,
    Mesh,
}

impl Source {
    pub const ALL: [Source; 4] = [Source::Segment, Source::OtherScan, Source::LabelMap, Source::Mesh];

    pub fn label(self) -> &'static str {
        match self {
            Source::Segment => "Another segment here",
            Source::OtherScan => "The other scan's segment",
            Source::LabelMap => "A segmentation file",
            Source::Mesh => "A mesh file",
        }
    }

}

/// A file read to compare with (one is kept at a time; boxed when sent between threads).
#[allow(clippy::large_enum_variant)]
pub(crate) enum TestFile {
    Labels { path: PathBuf, geometry: Geometry, dims: [usize; 3], labels: Arc<Vec<u8>>, segments: Vec<Found3d>, notes: Vec<String> },
    Mesh { path: PathBuf, mesh: Arc<Mesh> },
}

impl TestFile {
    pub fn path(&self) -> &Path {
        match self {
            TestFile::Labels { path, .. } | TestFile::Mesh { path, .. } => path,
        }
    }

    fn source(&self) -> Source {
        match self {
            TestFile::Labels { .. } => Source::LabelMap,
            TestFile::Mesh { .. } => Source::Mesh,
        }
    }

    /// Read `path` as `source` (a label map or a mesh file).
    pub fn read(path: &Path, source: Source) -> anyhow::Result<Self> {
        Ok(match source {
            Source::Mesh => TestFile::Mesh { path: path.to_path_buf(), mesh: Arc::new(mm_io::read_mesh(path)?.mesh) },
            _ => {
                let f = read_label_file(path)?;
                TestFile::Labels { path: path.to_path_buf(), geometry: f.geometry, dims: f.dims, labels: Arc::new(f.labels), segments: f.segments, notes: f.notes }
            }
        })
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().to_string())
}

/// The settings of Compare and its last result.
pub(crate) struct Compare {
    pub source: Source,
    /// The other segment (Source::Segment).
    pub segment: Option<u8>,
    /// The other scan's segment (Source::OtherScan).
    pub other_segment: Option<u8>,
    pub file: Option<TestFile>,
    /// The label map file's segment compared.
    pub file_label: u8,
    /// The mesh file's coordinates are LPS (as Make mesh and 3D Slicer write them), not RAS.
    pub mesh_lps: bool,
    /// A registration's transform (as read: RAS, its fixed scan's world → its moving scan's).
    pub transform: Option<(PathBuf, DMat4)>,
    /// The transform was made by registering this scan to the test's (it is used inverted);
    /// otherwise the test's scan was registered to this one.
    pub this_moved: bool,
    pub rays: usize,
    /// Leave out the stations within a radius of a branch's ends.
    pub skip_ends: bool,
    /// Ranges left out of the summary: (branch, from mm, to mm).
    pub exclude: Vec<(usize, f64, f64)>,
    pub exclude_input: (f64, f64),
    pub result: Option<CompareResult>,
}

impl Default for Compare {
    fn default() -> Self {
        Self {
            source: Source::Segment,
            segment: None,
            other_segment: None,
            file: None,
            file_label: 0,
            mesh_lps: true,
            transform: None,
            this_moved: false,
            rays: 36,
            skip_ends: true,
            exclude: Vec::new(),
            exclude_input: (0.0, 0.0),
            result: None,
        }
    }
}

/// A comparison: the stations of every branch of the centerline.
pub(crate) struct CompareResult {
    /// The reference segment, and the label map's version when compared.
    pub label: u8,
    pub version: u64,
    pub reference: String,
    /// What it was compared with, and the same without file names (for agents: file names
    /// can carry patient names).
    pub test: String,
    pub test_kind: String,
    /// Inputs and settings (for the saved record).
    pub settings: Value,
    pub stations: Vec<Vec<Station>>,
    /// The centerline whose branches the stations are on, and where the other scan was placed
    /// and which of its segments' versions was cut (when it was compared with).
    pub centerline: u64,
    pub scan: Option<OtherScan>,
}

/// The other scan as it was compared with: its placement, and its segments' number and version.
pub(crate) type OtherScan = (DMat4, u64, u64);

impl Compare {
    /// The stations of branch `k` the summary uses.
    pub fn used(&self, k: usize, stations: &[Station]) -> Vec<bool> {
        let ends = if self.skip_ends { away_from_ends(stations) } else { vec![true; stations.len()] };
        stations
            .iter()
            .zip(ends)
            .map(|(s, keep)| keep && !self.exclude.iter().any(|&(b, lo, hi)| b == k && s.distance_mm >= lo.min(hi) - 1e-9 && s.distance_mm <= lo.max(hi) + 1e-9))
            .collect()
    }

    /// Branch `k`'s summary.
    pub fn summary(&self, k: usize) -> Option<Summary> {
        let st = self.result.as_ref()?.stations.get(k)?;
        Some(summarise(st, &self.used(k, st)))
    }

    /// The file's segment to compare: `wanted` (label or name), else one named as the
    /// reference, else the first.
    pub fn pick_label(segments: &[Found3d], wanted: Option<&str>, reference: &str) -> Result<u8, String> {
        if let Some(w) = wanted {
            return segments
                .iter()
                .find(|s| w.parse::<u8>().ok() == Some(s.label) || s.name.eq_ignore_ascii_case(w))
                .map(|s| s.label)
                .ok_or_else(|| format!("the file has no segment {w}; it has {}", segments.iter().map(|s| format!("{} {}", s.label, s.name)).collect::<Vec<_>>().join(", ")));
        }
        segments.iter().find(|s| s.name.eq_ignore_ascii_case(reference)).or(segments.first()).map(|s| s.label).ok_or_else(|| "the file has no segments".into())
    }

    /// The reference's world → the test's: the transform, inverted when this scan was the one
    /// registered.
    fn world(&self) -> DMat4 {
        match &self.transform {
            Some((_, m)) if self.this_moved => m.inverse(),
            Some((_, m)) => *m,
            None => DMat4::IDENTITY,
        }
    }
}

/// The test lumen, made ready for the comparison's worker.
enum TestInput {
    Mask { mask: Mask, geometry: Geometry, world: DMat4 },
    /// In the reference's RAS.
    Mesh(Mesh),
}

/// A mesh read from a file (LPS or RAS, in the test's world) placed in the reference's RAS.
fn placed_mesh(mesh: &Mesh, lps: bool, world: DMat4) -> Mesh {
    let to_reference = world.inverse();
    let mut m = mesh.clone();
    for p in m.positions_mut() {
        let q = if lps { DVec3::new(-p.x, -p.y, p.z) } else { *p };
        *p = to_reference.transform_point3(q);
    }
    m
}

impl SegmentationWorkspace {
    /// Read a file to compare with (in the background).
    pub(crate) fn read_compare_file(&mut self, path: PathBuf, source: Source, ctx: &egui::Context) {
        if self.running.is_some() {
            return;
        }
        let what = format!("Reading {}", file_name(&path));
        let job = Job::spawn(what.clone(), ctx.clone(), move |_| Ok(Outcome::CompareFile(Box::new(TestFile::read(&path, source)?))));
        self.running = Some(crate::Running { what, job, bypass: false });
    }

    /// A file read to compare with: kept, and its segment chosen.
    pub(crate) fn take_compare_file(&mut self, file: TestFile) -> String {
        let reference = self.reference_name().unwrap_or_default();
        let c = &mut self.compare;
        c.source = file.source();
        let msg = match &file {
            TestFile::Labels { segments, notes, path, .. } => {
                c.file_label = Compare::pick_label(segments, None, &reference).unwrap_or(0);
                let note = if notes.is_empty() { String::new() } else { format!(" ({})", notes.join("; ")) };
                format!("{}: {} segment(s){note}", file_name(path), segments.len())
            }
            TestFile::Mesh { path, mesh } => format!("{}: {} triangles", file_name(path), polymix_workspace::style::format_count(mesh.triangle_count())),
        };
        c.file = Some(file);
        msg
    }

    /// The last centerline's segment's name.
    pub(crate) fn reference_name(&self) -> Option<String> {
        let (r, seg) = (self.vessels.result.as_ref()?, self.seg.as_ref()?);
        seg.index_of(r.label).map(|k| seg.segments[k].name.clone())
    }

    /// Why there is nothing to compare, and what to do. (Side by side the vessel shown can be the
    /// other scan's: a comparison is made with that one in use.)
    pub(crate) fn no_reference(&self) -> String {
        if self.leads_vessel() {
            return "extract a centerline first; its segment is the reference".into();
        }
        let [this, that] = [self.scans.editing_second as usize, self.vessel_scan()].map(|n| n + 1);
        format!("scan {this} has no centerline, whose segment would be the reference: extract one, or use scan {that} to compare along its")
    }

    /// Compare the last centerline's segment with the lumen chosen (in the background). With
    /// `read`, the file is read first (and kept), its segment `wanted` (label or name).
    pub(crate) fn start_compare(&mut self, ctx: &egui::Context, read: Option<(PathBuf, Source)>, wanted: Option<String>) {
        if self.running.is_some() {
            return;
        }
        let (Some(vol), Some(seg), Some(r)) = (self.volume.clone(), &self.seg, &self.vessels.result) else {
            self.say(format!("Compare: {}", self.no_reference()), true);
            return;
        };
        let label = r.label;
        let Some(k) = seg.index_of(label) else {
            self.say("Compare: the centerline's segment is gone; extract the centerline again", true);
            return;
        };
        let reference_name = seg.segments[k].name.clone();
        let mut reference = seg.mask_of(label);
        let branches = r.tree.branches.clone();
        let version = seg.version;
        let centerline = r.id;
        let scan = (self.compare.source == Source::OtherScan && read.is_none()).then(|| self.other_scan()).flatten();
        let c = &self.compare;
        let params = CompareParams { step_mm: self.vessels.step_mm.max(0.05), rays: c.rays.clamp(4, 360) };
        let mut world = c.world();
        let mut transform = c.transform.as_ref().map(|(p, _)| json!({"file": file_name(p), "registered": if c.this_moved { "this scan to the test's" } else { "the test's scan to this one" }}));
        // What the worker compares with: a segment here, or a file (kept, or read first).
        enum Spec {
            Mask(Mask, Geometry, DMat4, String),
            /// The other scan's segment: (mask, geometry, world, what it is, the same without
            /// the scan's name).
            Scan(Mask, Geometry, DMat4, String, String),
            Labels { geometry: Geometry, dims: [usize; 3], labels: Arc<Vec<u8>>, label: u8, name: String, segment: String },
            Mesh(Arc<Mesh>, bool, String),
            Read(PathBuf, Source, Option<String>),
        }
        let spec = if let Some((path, source)) = read {
            Spec::Read(path, source, wanted)
        } else {
            match c.source {
                Source::Segment => {
                    let Some(other) = c.segment.filter(|&l| l != label && seg.index_of(l).is_some()) else {
                        self.say("Compare: choose the other segment", true);
                        return;
                    };
                    let name = seg.segments[seg.index_of(other).unwrap()].name.clone();
                    Spec::Mask(seg.mask_of(other), vol.geometry.clone(), DMat4::IDENTITY, format!("segment “{name}”"))
                }
                Source::OtherScan => {
                    let other = self.scans.other.as_ref().and_then(|o| Some((o.volume.as_ref()?, o.seg.as_ref()?, o.source.as_ref()?)));
                    let Some((ov, os, src)) = other else {
                        self.say("Compare: open a second scan (under Two scans) and segment the vessel in it", true);
                        return;
                    };
                    let Some(k) = c.other_segment.and_then(|l| os.index_of(l)) else {
                        self.say("Compare: choose the other scan's segment", true);
                        return;
                    };
                    // This scan's world → the other's, as the scans are placed.
                    world = self.scans.to_other_world();
                    let rows: Vec<Vec<f64>> = (0..3).map(|r| (0..4).map(|k| world.col(k)[r]).collect()).collect();
                    transform = Some(json!({"two_scans": "the placement in Two scans (registered or set by hand)", "reference_world_to_test_world_rows": rows}));
                    let name = os.segments[k].name.clone();
                    let n = if self.scans.editing_second { 1 } else { 2 };
                    Spec::Scan(os.mask_of(os.segments[k].label), ov.geometry.clone(), world, format!("segment “{name}” of scan {n} ({})", src.label), format!("segment “{name}” of the other scan (scan {n})"))
                }
                Source::LabelMap => match &c.file {
                    Some(TestFile::Labels { path, geometry, dims, labels, segments, .. }) => {
                        let name = segments.iter().find(|s| s.label == c.file_label).map_or(format!("label {}", c.file_label), |s| s.name.clone());
                        Spec::Labels { geometry: geometry.clone(), dims: *dims, labels: labels.clone(), label: c.file_label, name: format!("“{name}” of {}", file_name(path)), segment: name }
                    }
                    _ => {
                        self.say("Compare: choose the label map file", true);
                        return;
                    }
                },
                Source::Mesh => match &c.file {
                    Some(TestFile::Mesh { path, mesh }) => Spec::Mesh(mesh.clone(), c.mesh_lps, file_name(path)),
                    _ => {
                        self.say("Compare: choose the mesh file", true);
                        return;
                    }
                },
            }
        };
        let mesh_lps = c.mesh_lps;
        let rays = params.rays;
        let job = Job::spawn("Comparing along the centerline", ctx.clone(), move |progress| {
            let mut kept = None;
            let in_labels = |name: &str| format!("segment “{name}” of a label map file");
            let (mut input, test, test_kind) = match spec {
                Spec::Mask(m, g, w, name) => (TestInput::Mask { mask: m, geometry: g, world: w }, name.clone(), name),
                Spec::Scan(m, g, w, name, kind) => (TestInput::Mask { mask: m, geometry: g, world: w }, name, kind),
                Spec::Labels { geometry, dims, labels, label, name, segment } => (TestInput::Mask { mask: Mask::from_labels(dims, &labels, label), geometry, world }, name, in_labels(&segment)),
                Spec::Mesh(mesh, lps, name) => (TestInput::Mesh(placed_mesh(&mesh, lps, world)), name, "a mesh file".into()),
                Spec::Read(path, source, wanted) => {
                    let file = TestFile::read(&path, source)?;
                    let made = match &file {
                        TestFile::Labels { geometry, dims, labels, segments, .. } => {
                            let label = Compare::pick_label(segments, wanted.as_deref(), &reference_name).map_err(anyhow::Error::msg)?;
                            let name = segments.iter().find(|s| s.label == label).map_or(String::new(), |s| s.name.clone());
                            (TestInput::Mask { mask: Mask::from_labels(*dims, labels, label), geometry: geometry.clone(), world }, format!("“{name}” of {}", file_name(&path)), in_labels(&name))
                        }
                        TestFile::Mesh { mesh, .. } => (TestInput::Mesh(placed_mesh(mesh, mesh_lps, world)), file_name(&path), "a mesh file".into()),
                    };
                    kept = Some(Box::new(file));
                    made
                }
            };
            // Cavities filled, as for the centerline and its cross-sections.
            mm_segment::ops::fill_holes(&mut reference);
            if let TestInput::Mask { mask, .. } = &mut input {
                mm_segment::ops::fill_holes(mask);
            }
            progress(0.2);
            let reference_lumen = Lumen::Mask { mask: &reference, geometry: &vol.geometry, world: DMat4::IDENTITY };
            let bvh;
            let test_lumen = match &input {
                TestInput::Mask { mask, geometry, world } => Lumen::Mask { mask, geometry, world: *world },
                TestInput::Mesh(mesh) => {
                    bvh = Bvh::build(mesh);
                    Lumen::Mesh { mesh, bvh: &bvh }
                }
            };
            let n = branches.len().max(1);
            let mut stations = Vec::with_capacity(branches.len());
            for (i, b) in branches.iter().enumerate() {
                stations.push(mm_segment::compare(&reference_lumen, &test_lumen, b, &params));
                if !progress(0.2 + 0.8 * (i + 1) as f32 / n as f32) {
                    anyhow::bail!("cancelled");
                }
            }
            let settings = json!({
                "reference": {"segment": reference_name, "of": "the image shown in Volumes"},
                "test": test,
                "transform": transform,
                "mesh_coordinates": matches!(input, TestInput::Mesh(_)).then_some(if mesh_lps { "LPS" } else { "RAS" }),
                "station_step_mm": params.step_mm,
                "rays": rays,
                "polymix": env!("CARGO_PKG_VERSION"),
            });
            Ok(Outcome::Compared { result: Box::new(CompareResult { label, version, reference: reference_name, test, test_kind, settings, stations, centerline, scan }), file: kept })
        });
        self.running = Some(crate::Running { what: "Comparing along the centerline".into(), job, bypass: false });
    }

    fn other_scan(&self) -> Option<OtherScan> {
        self.scans.other.as_ref().and_then(|o| o.seg.as_ref()).map(|s| (self.scans.pose, s.id, s.version))
    }

    /// The comparison is of the centerline shown, and nothing it was made from changed since.
    pub(crate) fn comparison_is_current(&self) -> bool {
        let (Some(c), Some(r), Some(seg)) = (&self.compare.result, &self.vessels.result, &self.seg) else { return false };
        c.centerline == r.id && c.version == seg.version && (c.scan.is_none() || c.scan == self.other_scan())
    }

    /// The answers of Compare's file panels (every frame).
    pub(crate) fn compare_dialog_answers(&mut self, ctx: &egui::Context) {
        if let Some(p) = file_dialog::take(ctx, FILE_DIALOG) {
            let source = if self.compare.source == Source::Mesh { Source::Mesh } else { Source::LabelMap };
            self.read_compare_file(p, source, ctx);
        }
        if let Some(p) = file_dialog::take(ctx, TRANSFORM_DIALOG) {
            match mm_image::read_itk_transform(&p) {
                Ok(t) => {
                    self.say(format!("Transform {} read", file_name(&p)), false);
                    self.compare.transform = Some((p, t.matrix));
                }
                Err(e) => self.say(format!("{}: {e:#}", file_name(&p)), true),
            }
        }
        if let Some(p) = file_dialog::take(ctx, SAVE_DIALOG) {
            match self.save_comparison(&p) {
                Ok(m) => self.say(m, false),
                Err(e) => self.say(format!("Saving the comparison: {e:#}"), true),
            }
        }
    }

    /// Write the comparison: stations CSV at `path`, rays CSV and a JSON record beside it.
    pub(crate) fn save_comparison(&self, path: &Path) -> anyhow::Result<String> {
        let r = self.compare.result.as_ref().ok_or_else(|| anyhow::anyhow!("nothing compared yet"))?;
        let stem = path.with_extension("");
        let stem = stem.to_string_lossy();
        let stations = PathBuf::from(format!("{stem}.csv"));
        let rays = PathBuf::from(format!("{stem} rays.csv"));
        let record = PathBuf::from(format!("{stem}.json"));
        std::fs::write(&stations, stations_csv(&self.compare))?;
        std::fs::write(&rays, rays_csv(r))?;
        std::fs::write(&record, serde_json::to_string_pretty(&record_json(&self.compare, false))?)?;
        Ok(format!("Saved {}, {} and {}", file_name(&stations), file_name(&rays), file_name(&record)))
    }

    /// The Compare section of the panel.
    pub(crate) fn compare_section(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let idle = self.running.is_none();
        let mut start = false;
        let mut go_to = None;
        let mut save = false;
        let (Some(seg), centerline) = (&self.seg, &self.vessels.result) else { return };
        let reference = centerline.as_ref().and_then(|r| seg.index_of(r.label).map(|k| (r.label, seg.segments[k].name.clone())));
        let segments: Vec<(u8, String)> = seg.segments.iter().map(|s| (s.label, s.name.clone())).collect();
        // The other scan open (Two scans): its number and segments.
        let other_scan = self.scans.other.as_ref().filter(|o| o.volume.is_some()).map(|o| (if self.scans.editing_second { 1 } else { 2 }, o.seg.as_ref().map(|s| s.segments.iter().map(|x| (x.label, x.name.clone())).collect::<Vec<_>>()).unwrap_or_default()));
        let shown = self.vessels.branch;
        let current = self.comparison_is_current();
        let none = self.no_reference();
        let title = if self.compare.result.is_some() { "Compare along the centerline (done)" } else { "Compare along the centerline" };
        crate::look::fold(ui, "segmentation.compare", title, false, |ui| {
            let c = &mut self.compare;
            crate::look::hint(ui, "The centerline's segment against another lumen, cut by the same planes: a saved segmentation (a repeat or a second operator on this scan; or another scan, placed by its registration's transform), a mesh file, or another segment here.");
            let Some((ref_label, ref_name)) = &reference else {
                crate::look::hint(ui, format!("To compare, {none}."));
                return;
            };
            ui.label(format!("Reference: {ref_name}"));
            egui::ComboBox::from_id_salt("segmentation.compare.source").selected_text(c.source.label()).show_ui(ui, |ui| {
                for s in Source::ALL {
                    ui.selectable_value(&mut c.source, s, s.label());
                }
            });
            match c.source {
                Source::Segment => {
                    let others: Vec<&(u8, String)> = segments.iter().filter(|s| s.0 != *ref_label).collect();
                    if others.is_empty() {
                        crate::look::hint(ui, "There is no other segment. Segments cannot overlap: to compare a repeat segmentation of this vessel, save one and choose it as a file.");
                    } else {
                        let text = c.segment.and_then(|l| others.iter().find(|s| s.0 == l)).map_or("Choose…".into(), |s| s.1.clone());
                        egui::ComboBox::from_id_salt("segmentation.compare.segment").selected_text(text).show_ui(ui, |ui| {
                            for s in &others {
                                ui.selectable_value(&mut c.segment, Some(s.0), &s.1);
                            }
                        });
                    }
                }
                Source::OtherScan => match &other_scan {
                    None => {
                        let place = crate::look::two_scans_place(ui);
                        crate::look::hint(ui, format!("Open a second scan under Two scans ({place}), segment the vessel in it and place it on this one (Register)."));
                    }
                    Some((n, segs)) if segs.is_empty() => {
                        crate::look::hint(ui, format!("Scan {n} has no segments yet: switch to it and segment the vessel."));
                    }
                    Some((n, segs)) => {
                        let text = c.other_segment.and_then(|l| segs.iter().find(|s| s.0 == l)).map_or("Choose…".into(), |s| s.1.clone());
                        ui.horizontal(|ui| {
                            ui.label(format!("Scan {n}'s"));
                            egui::ComboBox::from_id_salt("segmentation.compare.other_scan").selected_text(text).show_ui(ui, |ui| {
                                for s in segs {
                                    ui.selectable_value(&mut c.other_segment, Some(s.0), &s.1);
                                }
                            });
                        });
                        crate::look::hint(ui, "Placed on this scan as Two scans places it.");
                    }
                },
                Source::LabelMap | Source::Mesh => {
                    let mesh = c.source == Source::Mesh;
                    ui.horizontal(|ui| {
                        if ui.add_enabled(idle, egui::Button::new("Choose file…")).clicked() {
                            let dialog = if mesh {
                                file_dialog::FileDialog::new().set_title("Mesh to compare with").add_filter("Mesh (.stl, .obj, .ply, .off, .3mf)", &["stl", "obj", "ply", "off", "3mf"])
                            } else {
                                file_dialog::FileDialog::new().set_title("Label map to compare with").add_filter("Segmentation or label map (.seg.nrrd, .nrrd, .nii, .nii.gz)", &["nrrd", "nhdr", "nii", "gz"])
                            };
                            file_dialog::pick_file(&ctx, FILE_DIALOG, dialog);
                        }
                        match &c.file {
                            Some(f) if f.source() == c.source => ui.label(file_name(f.path())),
                            _ => crate::look::hint(ui, "none"),
                        };
                    });
                    if let Some(TestFile::Labels { segments: found, .. }) = c.file.as_ref().filter(|_| !mesh) {
                        let text = found.iter().find(|s| s.label == c.file_label).map_or("Choose…".into(), |s| s.name.clone());
                        egui::ComboBox::from_id_salt("segmentation.compare.file_label").selected_text(text).show_ui(ui, |ui| {
                            for s in found {
                                ui.selectable_value(&mut c.file_label, s.label, &s.name);
                            }
                        });
                    }
                    if mesh {
                        ui.checkbox(&mut c.mesh_lps, "LPS coordinates").on_hover_text("As Make mesh and 3D Slicer write meshes; off for RAS");
                    }
                    ui.horizontal(|ui| {
                        if ui.add_enabled(idle, egui::Button::new("Transform…")).on_hover_text("A registration's .tfm (from Browser → Prepare → Register, or 3D Slicer): needed when the file is of another scan").clicked() {
                            file_dialog::pick_file(&ctx, TRANSFORM_DIALOG, file_dialog::FileDialog::new().set_title("Registration transform").add_filter("ITK transform (.tfm)", &["tfm", "txt"]));
                        }
                        match &c.transform {
                            Some((p, _)) => {
                                ui.label(file_name(p));
                                if ui.small_button("✕").on_hover_text("No transform: the file is of this scan").clicked() {
                                    c.transform = None;
                                }
                            }
                            None => {
                                crate::look::hint(ui, "none (same scan)");
                            }
                        }
                    });
                    if c.transform.is_some() {
                        ui.radio_value(&mut c.this_moved, false, "The test's scan was registered to this one");
                        ui.radio_value(&mut c.this_moved, true, "This scan was registered to the test's");
                    }
                }
            }
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut c.rays).speed(1).range(8..=360));
                ui.label("rays");
                ui.checkbox(&mut c.skip_ends, "Leave out the ends").on_hover_text("Stations within a radius of a branch's ends, where cuts run short");
            });
            start = crate::look::primary(ui, idle, "Compare").clicked();
            let Some(r) = &c.result else { return };
            if !current {
                crate::look::hint(ui, "(the segments or the centerline changed since: compare again)");
            }
            ui.label(RichText::new(format!("{} against {}", r.reference, r.test)).small());
            let k = shown.min(r.stations.len().saturating_sub(1));
            let Some(stations) = r.stations.get(k) else { return };
            let used = c.used(k, stations);
            let s = summarise(stations, &used);
            if r.stations.len() > 1 {
                crate::look::hint(ui, format!("Branch {} (choose it in Centerline)", k + 1));
            }
            if let Some(i) = compare_plot(ui, stations, &used) {
                go_to = Some((DVec3::from(stations[i].ras), DVec3::from(stations[i].normal)));
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("━ reference").color(REFERENCE).small());
                ui.label(RichText::new("━ test").color(TEST).small());
                crate::look::hint(ui, "equivalent ⌀; grey: left out");
            });
            if s.compared > 0 && s.off_test * 2 > s.compared {
                ui.colored_label(ui.visuals().error_fg_color, "The test misses the centerline at most stations: check the transform and which way round it was made.");
            }
            summary_grid(ui, &s, stations, &mut go_to);
            // Ranges left out of this branch's summary.
            ui.horizontal(|ui| {
                ui.label("Leave out");
                ui.add(egui::DragValue::new(&mut c.exclude_input.0).speed(0.5).range(0.0..=10_000.0).suffix(" mm"));
                ui.label("to");
                ui.add(egui::DragValue::new(&mut c.exclude_input.1).speed(0.5).range(0.0..=10_000.0).suffix(" mm"));
                if ui.button("Add").on_hover_text("e.g. where one scan's contrast is poor").clicked() && c.exclude_input.0 != c.exclude_input.1 {
                    c.exclude.push((k, c.exclude_input.0, c.exclude_input.1));
                }
            });
            let mut remove = None;
            for (n, &(_, lo, hi)) in c.exclude.iter().enumerate().filter(|(_, e)| e.0 == k) {
                ui.horizontal(|ui| {
                    crate::look::hint(ui, format!("{:.1} – {:.1} mm left out", lo.min(hi), lo.max(hi)));
                    if ui.small_button("✕").clicked() {
                        remove = Some(n);
                    }
                });
            }
            if let Some(n) = remove {
                c.exclude.remove(n);
            }
            ui.horizontal(|ui| {
                if ui.button("Copy stations").on_hover_text("Every station of every branch, both lumens and their differences, as CSV").clicked() {
                    ui.ctx().copy_text(stations_csv(c));
                }
                if ui.button("Copy rays").on_hover_text("The distance to the wall along every ray of every station, both lumens, as CSV").clicked() {
                    ui.ctx().copy_text(rays_csv(r));
                }
                save = ui.button("Save…").on_hover_text("Stations and rays as CSV, and a JSON record of what was compared and the summary").clicked();
            });
        });
        if start {
            self.start_compare(&ctx, None, None);
        }
        if save {
            let r = self.compare.result.as_ref();
            let name: String = r.map_or("comparison".into(), |r| format!("{} vs {}", r.reference, r.test)).chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { '_' }).collect();
            file_dialog::save_file(&ctx, SAVE_DIALOG, file_dialog::FileDialog::new().set_title("Save the comparison").set_file_name(format!("{name}.csv")).add_filter("CSV", &["csv"]));
        }
        if let Some((ras, tangent)) = go_to {
            self.go_to_section(ras, tangent);
        }
    }
}

fn signed(x: f64, digits: usize) -> String {
    format!("{x:+.digits$}")
}

/// The summary as a grid; a click on a narrowest or smallest station goes there.
fn summary_grid(ui: &mut egui::Ui, s: &Summary, st: &[Station], go_to: &mut Option<(DVec3, DVec3)>) {
    let at = |i: usize| (DVec3::from(st[i].ras), DVec3::from(st[i].normal));
    egui::Grid::new("segmentation.compare.summary").num_columns(2).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
        ui.label(RichText::new("Stations").small().strong());
        let mut text = format!("{} compared, {} left out", s.compared, s.left_out);
        if s.test_empty > 0 {
            text += &format!("; no test lumen at {}", s.test_empty);
        }
        if s.reference_empty > 0 {
            text += &format!("; no reference lumen at {}", s.reference_empty);
        }
        ui.label(text);
        ui.end_row();
        for (name, a, unit, digits) in [("⌀ test − ref", s.diameter, " mm", 2), ("Area test − ref", s.area_percent, "%", 1), ("Wall distance", s.radial, " mm", 2)] {
            let Some(a) = a else { continue };
            ui.label(RichText::new(name).small().strong());
            let (lo, hi) = a.limits();
            ui.label(format!("{}{unit} ± {:.digits$} (limits {} to {})", signed(a.mean, digits), a.sd, signed(lo, digits), signed(hi, digits)))
                .on_hover_text("Mean ± SD over the stations compared (wall distance: over every ray); limits of agreement: mean ± 1.96 SD");
            ui.end_row();
        }
        if !s.by_direction.is_empty() {
            ui.label(RichText::new("By direction").small().strong());
            let parts: Vec<String> = s.by_direction.iter().map(|(c, a)| format!("{c} {}", signed(a.mean, 2))).collect();
            ui.label(format!("{} mm", parts.join("  "))).on_hover_text("Wall distance, test − reference, by the patient direction each ray points to most (R, L, A, P, S, I)");
            ui.end_row();
        }
        if let Some((mean, max)) = s.centre_offset {
            ui.label(RichText::new("Centroid offset").small().strong());
            ui.label(format!("{mean:.2} mm mean, {max:.2} largest")).on_hover_text("Distance between the two cuts' centres: steady along the vessel suggests the scans are not quite lined up");
            ui.end_row();
        }
        if s.reference_narrowest.is_some() || s.test_narrowest.is_some() {
            ui.label(RichText::new("Narrowest").small().strong());
            ui.horizontal(|ui| {
                for (who, x) in [("ref", s.reference_narrowest), ("test", s.test_narrowest)] {
                    if let Some((i, pct)) = x {
                        if crate::look::link(ui, format!("{who} {pct:.0}% at {:.1} mm", st[i].distance_mm)).on_hover_text("Narrowing against the branch's median diameter outside it; a click goes there").clicked() {
                            *go_to = Some(at(i));
                        }
                    }
                }
            });
            ui.end_row();
        }
        if s.reference_smallest.is_some() || s.test_smallest.is_some() {
            ui.label(RichText::new("Smallest area").small().strong());
            ui.horizontal(|ui| {
                for (who, x, test) in [("ref", s.reference_smallest, false), ("test", s.test_smallest, true)] {
                    if let Some(i) = x {
                        let a = if test { st[i].test.area_mm2 } else { st[i].reference.area_mm2 };
                        if crate::look::link(ui, format!("{who} {a:.1} mm² at {:.1} mm", st[i].distance_mm)).clicked() {
                            *go_to = Some(at(i));
                        }
                    }
                }
            });
            ui.end_row();
        }
    });
}

/// Both lumens' equivalent diameter along the branch (stations left out shaded); the station
/// clicked, if any.
fn compare_plot(ui: &mut egui::Ui, st: &[Station], used: &[bool]) -> Option<usize> {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(360.0), 120.0), egui::Sense::hover());
    let response = ui.interact(rect, plot_id(), egui::Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    if st.len() < 2 {
        return None;
    }
    let (d0, d1) = (st[0].distance_mm, st[st.len() - 1].distance_mm.max(st[0].distance_mm + 1e-6));
    let top = st.iter().map(|s| s.reference.equivalent_diameter_mm.max(s.test.equivalent_diameter_mm)).fold(0.0, f64::max).max(1e-3) * 1.1;
    let inner = rect.shrink2(egui::vec2(28.0, 12.0));
    let at = |d: f64, y: f64| Pos2::new(inner.min.x + ((d - d0) / (d1 - d0)) as f32 * inner.width(), inner.max.y - (y / top) as f32 * inner.height());
    let text = ui.visuals().weak_text_color();
    // Stations left out: grey columns.
    let half = 0.5 * (d1 - d0) / (st.len() - 1) as f64;
    for (s, &u) in st.iter().zip(used) {
        if !u {
            let x0 = at(s.distance_mm - half, 0.0).x.max(inner.min.x);
            let x1 = at(s.distance_mm + half, 0.0).x.min(inner.max.x);
            painter.rect_filled(egui::Rect::from_x_y_ranges(x0..=x1, inner.y_range()), 0.0, text.gamma_multiply(0.12));
        }
    }
    painter.text(Pos2::new(rect.min.x + 4.0, inner.min.y), egui::Align2::LEFT_TOP, format!("{top:.1}"), egui::FontId::proportional(10.0), text);
    painter.text(Pos2::new(rect.min.x + 4.0, inner.max.y), egui::Align2::LEFT_BOTTOM, "0", egui::FontId::proportional(10.0), text);
    painter.text(Pos2::new(inner.max.x, rect.max.y - 1.0), egui::Align2::RIGHT_BOTTOM, format!("{d1:.0} mm along"), egui::FontId::proportional(10.0), text);
    for (colour, test) in [(REFERENCE, false), (TEST, true)] {
        // Lines through the stations with a lumen, broken where there is none.
        let mut run: Vec<Pos2> = Vec::new();
        for s in st {
            let c = if test { &s.test } else { &s.reference };
            if c.is_empty() {
                if run.len() > 1 {
                    painter.add(egui::Shape::line(std::mem::take(&mut run), Stroke::new(1.5, colour)));
                }
                run.clear();
            } else {
                run.push(at(s.distance_mm, c.equivalent_diameter_mm));
            }
        }
        if run.len() > 1 {
            painter.add(egui::Shape::line(run, Stroke::new(1.5, colour)));
        }
    }
    let pointer = response.hover_pos()?;
    let d = d0 + ((pointer.x - inner.min.x) / inner.width()).clamp(0.0, 1.0) as f64 * (d1 - d0);
    let i = (0..st.len()).min_by(|&a, &b| (st[a].distance_mm - d).abs().total_cmp(&(st[b].distance_mm - d).abs()))?;
    let s = &st[i];
    painter.vline(at(s.distance_mm, 0.0).x, inner.y_range(), Stroke::new(1.0, text));
    let diff = if s.both() { format!(", Δ {} mm ({}%)", signed(s.test.equivalent_diameter_mm - s.reference.equivalent_diameter_mm, 2), signed(100.0 * (s.test.area_mm2 / s.reference.area_mm2 - 1.0), 0)) } else { String::new() };
    painter.text(
        at(d0, top * 0.98),
        egui::Align2::LEFT_TOP,
        format!(" {:.1} mm: ref ⌀ {:.2}, test ⌀ {:.2}{diff}", s.distance_mm, s.reference.equivalent_diameter_mm, s.test.equivalent_diameter_mm),
        egui::FontId::proportional(10.0),
        ui.visuals().text_color(),
    );
    response.clicked().then_some(i)
}

fn num(x: f64, digits: usize) -> String {
    if x.is_finite() { format!("{x:.digits$}") } else { String::new() }
}

/// Every station of every branch: both cuts and their differences.
pub(crate) fn stations_csv(c: &Compare) -> String {
    let mut csv = String::from("branch,distance_mm,r_mm,a_mm,s_mm,used,ref_area_mm2,test_area_mm2,area_diff_mm2,area_diff_percent,ref_equivalent_diameter_mm,test_equivalent_diameter_mm,equivalent_diameter_diff_mm,ref_min_diameter_mm,ref_max_diameter_mm,test_min_diameter_mm,test_max_diameter_mm,centroid_offset_mm,mean_wall_distance_diff_mm,ref_inscribed_radius_mm\n");
    let Some(r) = &c.result else { return csv };
    for (k, st) in r.stations.iter().enumerate() {
        let used = c.used(k, st);
        for (s, u) in st.iter().zip(used) {
            let both = s.both();
            let diffs: Vec<f64> = s.test.radii_mm.iter().zip(&s.reference.radii_mm).map(|(t, r)| t - r).filter(|d| d.is_finite()).collect();
            let mean_wall = if diffs.is_empty() { f64::NAN } else { diffs.iter().sum::<f64>() / diffs.len() as f64 };
            csv += &format!(
                "{},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                k + 1,
                s.distance_mm,
                s.ras[0],
                s.ras[1],
                s.ras[2],
                u as u8,
                num(s.reference.area_mm2, 4),
                num(s.test.area_mm2, 4),
                if both { num(s.test.area_mm2 - s.reference.area_mm2, 4) } else { String::new() },
                if both { num(100.0 * (s.test.area_mm2 / s.reference.area_mm2 - 1.0), 2) } else { String::new() },
                num(s.reference.equivalent_diameter_mm, 4),
                num(s.test.equivalent_diameter_mm, 4),
                if both { num(s.test.equivalent_diameter_mm - s.reference.equivalent_diameter_mm, 4) } else { String::new() },
                num(s.reference.min_diameter_mm, 4),
                num(s.reference.max_diameter_mm, 4),
                num(s.test.min_diameter_mm, 4),
                num(s.test.max_diameter_mm, 4),
                s.centre_offset_mm().map_or(String::new(), |x| num(x, 4)),
                num(mean_wall, 4),
                num(s.radius_mm, 4),
            );
        }
    }
    csv
}

/// Every ray of every station: its direction and both lumens' distance to the wall along it.
pub(crate) fn rays_csv(r: &CompareResult) -> String {
    let mut csv = String::from("branch,distance_mm,ray,angle_deg,dir_r,dir_a,dir_s,direction,ref_wall_mm,test_wall_mm,diff_mm\n");
    for (k, st) in r.stations.iter().enumerate() {
        for s in st {
            let n = s.reference.radii_mm.len();
            for j in 0..n {
                let d = s.ray(j, n);
                let (a, b) = (s.reference.radii_mm[j], s.test.radii_mm[j]);
                csv += &format!("{},{:.3},{},{:.1},{:.4},{:.4},{:.4},{},{},{},{}\n", k + 1, s.distance_mm, j, 360.0 * j as f64 / n as f64, d.x, d.y, d.z, direction(d), num(a, 4), num(b, 4), num(b - a, 4));
            }
        }
    }
    csv
}

fn agreement_json(a: Option<mm_segment::Agreement>, digits: i32) -> Value {
    use polymix_workspace::agent::round;
    a.map_or(Value::Null, |a| {
        let (lo, hi) = a.limits();
        json!({"n": a.n, "mean": round(a.mean, digits), "sd": round(a.sd, digits), "limits": [round(lo, digits), round(hi, digits)]})
    })
}

/// A branch's summary as JSON (for agents and the saved record).
pub(crate) fn summary_json(s: &Summary, st: &[Station]) -> Value {
    use polymix_workspace::agent::round;
    let station = |i: usize| json!({"distance_mm": round(st[i].distance_mm, 2), "ras_mm": polymix_workspace::agent::vec3(st[i].ras, 2)});
    json!({
        "stations_compared": s.compared,
        "stations_left_out": s.left_out,
        "no_test_lumen": s.test_empty,
        "no_reference_lumen": s.reference_empty,
        "stations_off_the_test_lumen": s.off_test,
        "equivalent_diameter_diff_mm": agreement_json(s.diameter, 3),
        "area_diff_mm2": agreement_json(s.area, 3),
        "area_diff_percent": agreement_json(s.area_percent, 2),
        "wall_distance_diff_mm": agreement_json(s.radial, 3),
        "wall_distance_diff_by_direction_mm": s.by_direction.iter().map(|(c, a)| (c.to_string(), agreement_json(Some(*a), 3))).collect::<serde_json::Map<_, _>>(),
        "centroid_offset_mm": s.centre_offset.map(|(m, x)| json!({"mean": round(m, 3), "largest": round(x, 3)})),
        "reference_narrowest": s.reference_narrowest.map(|(i, p)| { let mut v = station(i); v["narrowing_percent"] = json!(round(p, 1)); v }),
        "test_narrowest": s.test_narrowest.map(|(i, p)| { let mut v = station(i); v["narrowing_percent"] = json!(round(p, 1)); v }),
        "reference_smallest": s.reference_smallest.map(|i| { let mut v = station(i); v["area_mm2"] = json!(round(st[i].reference.area_mm2, 3)); v }),
        "test_smallest": s.test_smallest.map(|i| { let mut v = station(i); v["area_mm2"] = json!(round(st[i].test.area_mm2, 3)); v }),
    })
}

/// A station as JSON: both cuts and their differences (for agents).
pub(crate) fn station_json(s: &Station, used: bool) -> Value {
    use polymix_workspace::agent::{round, vec3};
    let cut = |c: &mm_segment::Cut| {
        (!c.is_empty()).then(|| json!({"area_mm2": round(c.area_mm2, 3), "equivalent_diameter_mm": round(c.equivalent_diameter_mm, 3), "min_diameter_mm": round(c.min_diameter_mm, 3), "max_diameter_mm": round(c.max_diameter_mm, 3)}))
    };
    let mut v = json!({"distance_mm": round(s.distance_mm, 2), "ras_mm": vec3(s.ras, 2), "used": used, "reference": cut(&s.reference), "test": cut(&s.test)});
    if s.both() {
        v["equivalent_diameter_diff_mm"] = json!(round(s.test.equivalent_diameter_mm - s.reference.equivalent_diameter_mm, 3));
        v["area_diff_percent"] = json!(round(100.0 * (s.test.area_mm2 / s.reference.area_mm2 - 1.0), 2));
        v["centroid_offset_mm"] = json!(s.centre_offset_mm().map(|x| round(x, 3)));
    }
    v
}

/// What was compared, with which settings, and each branch's summary; for agents without
/// file names.
pub(crate) fn record_json(c: &Compare, for_agent: bool) -> Value {
    let Some(r) = &c.result else { return Value::Null };
    let mut v = r.settings.clone();
    if for_agent {
        v["test"] = json!(r.test_kind);
        if let Some(t) = v.get_mut("transform").and_then(Value::as_object_mut) {
            t.remove("file");
        }
    }
    v["leave_out_ends"] = json!(c.skip_ends);
    v["left_out_mm"] = c.exclude.iter().map(|&(b, lo, hi)| json!({"branch": b + 1, "from": lo.min(hi), "to": lo.max(hi)})).collect();
    v["differences"] = json!("test − reference");
    v["branches"] = r.stations.iter().enumerate().map(|(k, st)| {
        let mut s = summary_json(&summarise(st, &c.used(k, st)), st);
        s["branch"] = json!(k + 1);
        s
    }).collect();
    v
}

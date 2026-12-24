//! Volumes' work as a project file keeps it, beside the Mesh and Assembly tabs': for one
//! scan or two, the segments and their label maps, the crosshair and window, the measurements,
//! the masking and centerline settings, and how scan 2 is placed on scan 1.
//!
//! The images are not copied into the project (they are large, and stay where they are): it
//! keeps where their files are, and they are read again when it is opened. An image that is not
//! there any more costs no work: its segments open on an empty image of the same grid, can be
//! meshed, saved and registered as before, and go back over the image once it is selected in
//! the Browser tab. The centerline is extracted again; undo steps and comparisons are not kept.
//!
//! Entries: `segmentation/work.json`, and a label per voxel (one byte, x fastest) for each scan
//! in `segmentation/scan_1.labels` and `segmentation/scan_2.labels`.

use crate::effects::{Histogram, Settings};
use crate::scans::{Pick, Scan};
use crate::segmentation::{EditableArea, LabelBlocks, Masking, Overwrite, Segment, Segmentation, Status};
use crate::vessels::{self, VesselResult, Vessels};
use crate::{SegmentationWorkspace, Source, MAX_VOXELS};
use anyhow::{bail, Context, Result};
use egui::Color32;
use glam::{DMat4, DVec3};
use mm_image::{Measure, Motion};
use mm_volume::geometry::Geometry;
use mm_volume::load::{load_volume, LoadedVolume};
use mm_volume::model::Volume;
use mm_volume::slice::Plane;
use polymix_imaging::{MeasureTool, ViewState};
use polymix_workspace::jobs::Job;
use serde_json::{json, Value};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

const WORK: &str = "segmentation/work.json";
/// The version of `work.json` written; a newer one is not read.
const VERSION: u64 = 1;

fn labels_entry(scan: usize) -> String {
    format!("segmentation/scan_{}.labels", scan + 1)
}

/// The work of the Volumes tab at one moment. Copying it copies no label map.
#[derive(Clone)]
pub struct SavedWork {
    about: Value,
    /// Scan 1's label map, and scan 2's.
    labels: Vec<LabelBlocks>,
    /// Which state of the work it is ([`SegmentationWorkspace::work_version`]); work read from
    /// a file has one of its own.
    pub version: u64,
    /// Which state the work itself is in, however it is shown (see
    /// [`SegmentationWorkspace::work_saved`]).
    pub content: u64,
    /// No file the user saved holds it (it was recovered after a crash, or is as it was in the
    /// tab).
    pub unsaved: bool,
}

/// Set in the version of work in the tab, and clear in that of work read from a file.
const LIVE: u64 = 1 << 63;
/// In `about`: the work was open when another project was opened beside it.
const BESIDE: &str = "beside_another_project";

impl std::fmt::Debug for SavedWork {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "SavedWork({} scan(s), version {})", self.labels.len(), self.version)
    }
}

impl SavedWork {
    /// Hand the project's entries (name, bytes) to `put`, one after the other.
    pub fn write(&self, put: &mut dyn FnMut(&str, &[u8]) -> Result<()>) -> Result<()> {
        put(WORK, &serde_json::to_vec_pretty(&self.about)?)?;
        for (k, l) in self.labels.iter().enumerate() {
            put(&labels_entry(k), &l.labels())?;
        }
        Ok(())
    }

    /// Read them back through `get` (an entry's bytes, if there); `None` when the project has
    /// no segmentation work.
    pub fn read(get: &mut dyn FnMut(&str) -> Result<Option<Vec<u8>>>) -> Result<Option<Self>> {
        let Some(text) = get(WORK)? else { return Ok(None) };
        let about: Value = serde_json::from_slice(&text).context("the project's segmentation cannot be read")?;
        if about["version"].as_u64().is_none_or(|v| v > VERSION) {
            bail!("the project's segmentation was saved by a newer Polymix");
        }
        let scans = about["scans"].as_array().filter(|s| (1..=2).contains(&s.len())).context("the project's segmentation has no scans")?;
        let mut labels = Vec::new();
        for (k, s) in scans.iter().enumerate() {
            let g = geometry(s)?;
            let bytes = get(&labels_entry(k))?.with_context(|| format!("the project is missing scan {}'s label map", k + 1))?;
            if Some(bytes.len()) != voxels(&g) {
                bail!("scan {}'s label map does not have the size of its grid", k + 1);
            }
            labels.push(LabelBlocks::of(&bytes));
        }
        static READ: AtomicU64 = AtomicU64::new(1);
        Ok(Some(Self { about, labels, version: READ.fetch_add(1, Ordering::Relaxed), content: 0, unsaved: false }))
    }

    /// This work for an autosave that holds the objects of another project just opened: said
    /// when it is recovered.
    pub fn beside_another_project(mut self) -> Self {
        self.about[BESIDE] = true.into();
        self
    }

    /// The same images' grids, segments and measurements (in the slices and along vessels),
    /// placed the same.
    fn same_as(&self, o: &Self) -> bool {
        let scans = |w: &Self| w.about["scans"].as_array().cloned().unwrap_or_default();
        let (a, b) = (scans(self), scans(o));
        // (A project of before they were kept has no such list: none.)
        let along = |v: &Value| v["centerline"]["along"].as_array().cloned().unwrap_or_default();
        let place = |w: &Self| w.about["two_scans"]["scan_2_world_to_scan_1_columns"].clone();
        a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| ["grid", "segments", "measurements"].iter().all(|k| a[k] == b[k]) && along(a) == along(b)) && place(self) == place(o) && self.labels == o.labels
    }
}

fn voxels(g: &Geometry) -> Option<usize> {
    g.dims[0].checked_mul(g.dims[1])?.checked_mul(g.dims[2])
}

/// No segments, on `v`'s grid as far as its header tells.
pub(crate) fn nothing_on(v: &Volume) -> Segmentation {
    let g = v.geometry.clone().filter(|g| voxels(g).is_some_and(|n| (1..=MAX_VOXELS).contains(&n)));
    let g = g.unwrap_or_else(|| Geometry::from_axes([1; 4], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO));
    let mut seg = Segmentation::new([g.dims[0], g.dims[1], g.dims[2]]);
    seg.grid = Some(g);
    seg
}

fn geometry(scan: &Value) -> Result<Geometry> {
    let g: Geometry = serde_json::from_value(scan["grid"].clone()).context("a scan's grid cannot be read")?;
    let m = g.matrix();
    if !m.is_finite() || m.determinant().abs() < 1e-12 || g.dims[..3].contains(&0) || voxels(&g).is_none_or(|n| n > MAX_VOXELS) {
        bail!("a scan's grid makes no sense");
    }
    Ok(g)
}

/// The numbers of a JSON array, when it has just `N`.
pub(crate) fn nums<const N: usize>(v: &Value) -> Option<[f64; N]> {
    v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
}

fn label_of(v: &Value) -> Option<u8> {
    v.as_u64().and_then(|l| u8::try_from(l).ok()).filter(|l| *l > 0)
}

/// What a scan is written from: the one in the views (the workspace's fields), or the other.
struct ScanRef<'a> {
    source: &'a Source,
    /// Its image's, or while that is being read or could not be, the segments'.
    grid: &'a Geometry,
    seg: &'a Segmentation,
    state: Option<&'a ViewState>,
    masking: &'a Masking,
    settings: Option<&'a Settings>,
    vessels: &'a Vessels,
    /// Whether the planes follow a vessel: one setting for both scans, that of the one in the views.
    follow: bool,
    measure: &'a polymix_imaging::Measurements,
    view3d: &'a polymix_imaging::VolumeView3d,
}

impl ScanRef<'_> {
    fn json(&self) -> Value {
        // Where the image is; not what its header says of the patient.
        let image = self.source.image.as_ref().map(|v| {
            let mut v = Volume::clone(v);
            (v.warnings, v.patient) = (Vec::new(), None);
            // (But for the kind of scanner, which says what unit the values have.)
            v.fields.retain(|f| f.name == "Modality");
            serde_json::to_value(v).unwrap_or(Value::Null)
        });
        let (area, area_label) = match self.masking.area {
            EditableArea::Everywhere => ("everywhere", None),
            EditableArea::InsideAll => ("inside_all", None),
            EditableArea::InsideVisible => ("inside_visible", None),
            EditableArea::OutsideAll => ("outside_all", None),
            EditableArea::OutsideVisible => ("outside_visible", None),
            EditableArea::Inside(l) => ("inside", Some(l)),
            EditableArea::Outside(l) => ("outside", Some(l)),
        };
        let v = self.vessels;
        json!({
            "name": self.source.label,
            "image": image,
            "save_dir": self.source.save_dir,
            "grid": self.grid,
            "segments": self.seg.segments.iter().map(|s| json!({
                "name": s.name,
                "colour": [s.colour.r(), s.colour.g(), s.colour.b()],
                "visible": s.visible,
                "label": s.label,
                "status": s.status.key(),
            })).collect::<Vec<_>>(),
            "selected": self.seg.selected,
            "cursor": self.state.map(|s| s.cursor.to_array()),
            "window": self.state.map(|s| [s.window.0, s.window.1]),
            "planes": self.state.map(crate::view3d::planes_json),
            "view3d": crate::view3d::saved_json(self.view3d),
            "threshold": self.settings.map(|s| [s.threshold.0, s.threshold.1]),
            "masking": {
                "area": area,
                "area_label": area_label,
                "intensity": self.masking.intensity.map(|(a, b)| [a, b]),
                "overwrite": match self.masking.overwrite { Overwrite::All => "all", Overwrite::Visible => "visible", Overwrite::None => "none" },
            },
            "measurements": self.measure.items.iter().map(|m| json!({
                "tool": m.tool.key(),
                "plane": m.plane.label(),
                "slice": m.slice,
                "frame": m.frame.map(|f| f.map(|v| v.to_array())),
                "points": m.points.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
                "rings": m.rings,
                "text": m.note,
                "everywhere": m.everywhere,
                "edges": crate::profile::edges_json(m),
            })).collect::<Vec<_>>(),
            "profile_of": self.measure.profiled(),
            "centerline": {
                "min_branch_mm": v.min_branch_mm,
                "max_branches": v.max_branches,
                "pieces": v.pieces,
                "step_mm": v.step_mm,
                "ends": v.ends.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
                // The path shown: to the tip of this branch, from there.
                "branch": v.branch,
                "from": crate::vessel_path::start_key(v.start),
                "follow": self.follow,
                "along": v.marks.items.iter().map(crate::vessel_marks::to_json).collect::<Vec<_>>(),
                // The segment it was extracted from, as it is.
                "of": v.result.as_ref().filter(|r| r.version == self.seg.version).map(|r| r.label),
            },
        })
    }

    /// The segments, measurements and centerline ends: what takes work to make again.
    fn hash_content(&self, h: &mut impl Hasher) {
        (self.seg.id, self.seg.version, self.seg.style_version).hash(h);
        for s in &self.seg.segments {
            (&s.name, s.colour.to_array(), s.label, s.status.key()).hash(h);
        }
        for m in &self.measure.items {
            (m.tool.key(), m.plane.label(), m.slice, &m.rings, &m.note, m.everywhere).hash(h);
            hash_points(&m.points, h);
            hash_points(m.frame.as_ref().map_or(&[], |f| f.as_slice()), h);
        }
        hash_points(&self.vessels.ends, h);
        self.vessels.marks.items.hash(h);
    }

    /// Everything [`Self::json`] writes.
    fn hash(&self, h: &mut impl Hasher) {
        self.hash_content(h);
        (&self.source.name, &self.source.label, &self.source.first_file, &self.source.save_dir, self.seg.selected).hash(h);
        self.seg.segments.iter().for_each(|s| s.visible.hash(h));
        if let Some(s) = self.state {
            hash_points(&[s.cursor], h);
            (s.window.0.to_bits(), s.window.1.to_bits()).hash(h);
            format!("{:?}{:?}{:?}", s.mpr, s.frames.filter(|_| !s.resliced), s.slab).hash(h);
        }
        self.settings.map(|s| (s.threshold.0.to_bits(), s.threshold.1.to_bits())).hash(h);
        format!("{:?}", self.masking).hash(h);
        crate::view3d::saved_json(self.view3d).to_string().hash(h);
        self.measure.profiled().hash(h);
        self.measure.items.iter().for_each(|m| format!("{:?}", m.edges).hash(h));
        let v = self.vessels;
        (v.max_branches, v.pieces, v.min_branch_mm.to_bits(), v.step_mm.to_bits(), v.result.as_ref().map(|r| (r.label, r.version)), v.branch, v.start, self.follow).hash(h);
    }
}

fn hash_points(points: &[DVec3], h: &mut impl Hasher) {
    points.len().hash(h);
    points.iter().for_each(|p| p.to_array().map(f64::to_bits).hash(h));
}

/// What a project just opened holds for this tab (`None`: nothing), which waits for the user to
/// say whether it replaces their unsaved work, and the image selected in the Browser tab then.
pub(crate) type Offer = (Option<SavedWork>, Option<Source>);

/// A project's work being read: the images again, from their files.
pub(crate) struct Restoring {
    job: Job<Vec<Read>>,
    progress: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
    work: SavedWork,
}

impl Restoring {
    pub fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }
}

impl Drop for Restoring {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// A scan read: its image (empty when `missing` says why), labels and centerline.
struct Read {
    volume: LoadedVolume,
    hist: Histogram,
    seg: Segmentation,
    centerline: Option<VesselResult>,
    missing: Option<String>,
}

fn read_segments(v: &Value) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    for s in v.as_array().into_iter().flatten() {
        let Some(label) = label_of(&s["label"]).filter(|l| out.iter().all(|x| x.label != *l)) else { continue };
        let [r, g, b] = nums::<3>(&s["colour"]).unwrap_or([128.0, 174.0, 128.0]).map(|c| c as u8);
        out.push(Segment {
            name: s["name"].as_str().map_or_else(|| format!("Segment_{label}"), str::to_string),
            colour: Color32::from_rgb(r, g, b),
            visible: s["visible"].as_bool().unwrap_or(true),
            label,
            status: Status::ALL.into_iter().find(|x| s["status"] == x.key()).unwrap_or_default(),
        });
    }
    out
}

fn read_vessels(v: &Value) -> Vessels {
    let d = Vessels::default();
    Vessels {
        min_branch_mm: v["min_branch_mm"].as_f64().map_or(d.min_branch_mm, |x| x.clamp(0.5, 200.0)),
        max_branches: v["max_branches"].as_u64().map(|n| n as usize),
        pieces: v["pieces"].as_u64().map_or(1, |n| n.clamp(1, 50) as usize),
        step_mm: v["step_mm"].as_f64().map_or(d.step_mm, |x| x.clamp(0.1, 10.0)),
        align: v["follow"].as_bool().unwrap_or(d.align),
        marks: crate::vessel_marks::Marks::of(v["along"].as_array().into_iter().flatten().filter_map(crate::vessel_marks::from_json).collect()),
        ends: v["ends"].as_array().into_iter().flatten().filter_map(nums::<3>).map(DVec3::from).collect(),
        ..d
    }
}

fn read_masking(v: &Value) -> Masking {
    let l = label_of(&v["area_label"]);
    let area = match (v["area"].as_str().unwrap_or(""), l) {
        ("inside_all", _) => EditableArea::InsideAll,
        ("inside_visible", _) => EditableArea::InsideVisible,
        ("outside_all", _) => EditableArea::OutsideAll,
        ("outside_visible", _) => EditableArea::OutsideVisible,
        ("inside", Some(l)) => EditableArea::Inside(l),
        ("outside", Some(l)) => EditableArea::Outside(l),
        _ => EditableArea::Everywhere,
    };
    let overwrite = match v["overwrite"].as_str() {
        Some("visible") => Overwrite::Visible,
        Some("none") => Overwrite::None,
        _ => Overwrite::All,
    };
    Masking { area, intensity: nums::<2>(&v["intensity"]).map(|[a, b]| (a as f32, b as f32)), overwrite }
}

/// Read scan `about` with its label map (in a job).
fn read_scan(about: &Value, labels: &LabelBlocks, going: &(dyn Fn(f32) -> bool + Sync)) -> Result<Read> {
    let grid = geometry(about)?;
    let dims = [grid.dims[0], grid.dims[1], grid.dims[2]];
    let image: Option<Volume> = serde_json::from_value(about["image"].clone()).ok();
    let read = match &image {
        None => Err("where its image is was not saved".to_string()),
        Some(v) => match load_volume(v, MAX_VOXELS, &|f| going(0.9 * f)) {
            Ok(l) if l.dims == dims => Ok(l),
            Ok(_) => Err("its image has another size than when the project was saved".into()),
            Err(e) => Err(format!("{e:#}")),
        },
    };
    if !going(0.9) {
        bail!("cancelled");
    }
    let (volume, missing) = match read {
        Ok(v) => (v, None),
        // An empty image of the same grid, so that the segments are there to work with.
        Err(why) => (LoadedVolume::from_values(about["name"].as_str().unwrap_or("image"), dims, vec![0.0; dims.iter().product()], grid), Some(why)),
    };
    let segments = read_segments(&about["segments"]);
    let selected = about["selected"].as_u64().map(|k| k as usize).filter(|k| *k < segments.len());
    let seg = Segmentation::restored(dims, labels.labels(), segments, selected);
    // The centerline again, from the same segment with the same settings.
    let v = read_vessels(&about["centerline"]);
    let centerline = label_of(&about["centerline"]["of"]).filter(|l| seg.index_of(*l).is_some()).and_then(|label| {
        let mask = seg.mask_of(label);
        vessels::extract(&mask, &volume.geometry, &v.params(), v.step_mm, label, seg.version, &|f| going(0.9 + 0.1 * f)).ok()
    });
    Ok(Read { hist: Histogram::of(&volume, 256), volume, seg, centerline, missing })
}

impl SegmentationWorkspace {
    /// The scan in the views, for writing.
    fn scan_here(&self) -> Option<ScanRef<'_>> {
        let seg = self.seg.as_ref()?;
        Some(ScanRef {
            source: self.source.as_ref()?,
            grid: self.volume.as_ref().map(|v| &v.geometry).or(seg.grid.as_ref())?,
            seg,
            state: self.state.as_ref(),
            masking: &self.masking,
            settings: self.settings.as_ref(),
            vessels: &self.vessels,
            follow: self.vessels_shown().align,
            measure: &self.measure,
            view3d: &self.view3d,
        })
    }

    /// Scan 1 and, if there is one, scan 2.
    fn scan_refs(&self) -> Vec<ScanRef<'_>> {
        let here = self.scan_here();
        let other = self.scans.other.as_deref().and_then(|o| {
            let seg = o.seg.as_ref()?;
            let grid = o.volume.as_ref().map(|v| &v.geometry).or(seg.grid.as_ref())?;
            Some(ScanRef { source: o.source.as_ref()?, grid, seg, state: o.state.as_ref(), masking: &o.masking, settings: o.settings.as_ref(), vessels: &o.vessels, follow: self.vessels_shown().align, measure: &o.measure, view3d: &o.view3d })
        });
        let both = if self.scans.editing_second { [other, here] } else { [here, other] };
        both.into_iter().flatten().collect()
    }

    /// Which state the work is in: another after every change worth saving. `None` when there
    /// is no work to save (an image merely looked at is not).
    pub fn work_version(&self) -> Option<u64> {
        // A project's work being read is still that project's.
        if let Some(w) = self.waiting_work() {
            return Some(w.version);
        }
        let scans = self.scan_refs();
        if scans.len() < 2 && scans.iter().all(|s| s.seg.segments.is_empty() && s.measure.items.is_empty() && s.vessels.marks.items.is_empty()) {
            return None;
        }
        let mut h = std::hash::DefaultHasher::new();
        scans.iter().for_each(|s| s.hash(&mut h));
        let s = &self.scans;
        (s.editing_second, s.meshes_on_first, s.pick[0].key(), s.pick[1].key(), s.motion.key()).hash(&mut h);
        let p = &s.line_params;
        (s.search_mm.to_bits(), p.search, p.max_turn_deg.to_bits(), p.scale, p.agree_mm.to_bits(), s.show, s.look.fade.to_bits()).hash(&mut h);
        s.pose.to_cols_array().map(f64::to_bits).hash(&mut h);
        (s.measure.key(), s.image_params.search, s.image_params.max_turn_deg.to_bits()).hash(&mut h);
        s.points.iter().for_each(|p| hash_points(p, &mut h));
        s.pair.hash(&mut h);
        self.pane.hash(&mut h);
        Some(h.finish() | LIVE)
    }

    fn waiting_work(&self) -> Option<&SavedWork> {
        self.restoring.as_ref().map(|r| &r.work)
    }

    /// Which state the work itself is in: not how it is shown, nor the tools' settings.
    fn content(&self) -> u64 {
        let mut h = std::hash::DefaultHasher::new();
        self.scan_refs().iter().for_each(|s| s.hash_content(&mut h));
        self.scans.pose.to_cols_array().map(f64::to_bits).hash(&mut h);
        self.scans.points.iter().for_each(|p| hash_points(p, &mut h));
        h.finish()
    }

    /// There is work here that no file holds: segments edited since they were saved, or
    /// measurements or a placement of scan 2 that the last project does not have.
    fn has_unsaved_work(&self) -> bool {
        if let Some(r) = &self.restoring {
            return r.work.unsaved;
        }
        let scans = self.scan_refs();
        let placed = scans.len() == 2 && (!self.scans.undo.is_empty() || self.scans.points.iter().any(|p| !p.is_empty()));
        (placed || scans.iter().any(|s| (s.seg.modified && !s.seg.segments.is_empty()) || !s.measure.items.is_empty() || !s.vessels.marks.items.is_empty())) && self.in_project != Some(self.content())
    }

    /// It waits for the user to say whether an opened project replaces the unsaved work here.
    /// Until then that project cannot be saved: it is not settled what it holds.
    pub fn asking(&self) -> bool {
        self.offered.is_some()
    }

    /// The work as it is now, for a project file.
    pub fn work(&self) -> Option<SavedWork> {
        let version = self.work_version()?;
        if let Some(w) = self.waiting_work() {
            return Some(w.clone());
        }
        let scans = self.scan_refs();
        let s = &self.scans;
        let p = &s.line_params;
        let about = json!({
            "version": VERSION,
            "scans": scans.iter().map(ScanRef::json).collect::<Vec<_>>(),
            "two_scans": (scans.len() == 2).then(|| json!({
                "scan_in_views": if s.editing_second { 2 } else { 1 },
                "scan_2_world_to_scan_1_columns": s.pose.to_cols_array(),
                "scan_2_meshes_on_scan_1": s.meshes_on_first,
                "register_with": [s.pick[0].key(), s.pick[1].key()],
                "motion": s.motion.key(),
                "search_mm": s.search_mm,
                "centerlines": {"search_everywhere": p.search, "max_turn_deg": p.max_turn_deg, "scale": p.scale, "agree_mm": p.agree_mm},
                "images": {"measure": s.measure.key(), "search_everywhere": s.image_params.search, "max_turn_deg": s.image_params.max_turn_deg},
                "matched_points_ras": s.points.iter().map(|p| p.iter().map(|p| p.to_array()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "show": s.show,
                "fade": s.look.fade,
                "side_by_side": s.pair.json(),
            })),
            "vessel_view": self.pane.json(),
        });
        Some(SavedWork { about, labels: scans.iter().map(|s| s.seg.label_blocks()).collect(), version, content: self.content(), unsaved: self.has_unsaved_work() })
    }

    /// A saved project holds the work with this [`SavedWork::content`]: if that is what is here
    /// (seen from elsewhere since, perhaps), it is not lost by closing it.
    pub fn work_saved(&mut self, content: u64) {
        if self.waiting_work().is_none() && self.content() == content {
            let other = self.scans.other.as_mut().and_then(|o| o.seg.as_mut());
            self.seg.iter_mut().chain(other).for_each(|s| s.modified = false);
            self.in_project = Some(self.content());
        }
    }

    /// Take up the work of a project just opened (`None`: it has none, and the work open here
    /// is not its): at once when nothing unsaved is open, else after asking (then true).
    /// `selected`: the image selected in the Browser tab, which does not replace the project's
    /// until another is.
    pub fn open_work(&mut self, work: Option<SavedWork>, selected: Option<&Volume>, ctx: &egui::Context) -> bool {
        // The Mesh tab's work was recovered, and with it what there was here then: what is open
        // here now may be newer, saved or not.
        let recovered = work.as_ref().filter(|w| w.unsaved).zip(self.work());
        if recovered.as_ref().is_some_and(|(w, here)| w.same_as(here)) {
            return self.asking();
        }
        let ask = recovered.is_some() || self.has_unsaved_work();
        let offer = (work, selected.map(|v| Source::new(v, &v.name, None)));
        if ask {
            self.offered = Some(offer);
        } else {
            self.take_up(offer, ctx);
        }
        self.asking()
    }

    fn take_up(&mut self, (work, selected): Offer, ctx: &egui::Context) {
        match work {
            Some(w) => self.restore(w, selected, ctx),
            None if self.work_version().is_some() => {
                self.close_work();
                self.say("The project opened has no segmentation: the one open before is closed", false);
            }
            None => self.offered = None,
        }
    }

    /// Close the scans open and all that belongs to them.
    fn close_work(&mut self) {
        self.offered = None;
        self.restoring = None;
        self.scans = crate::scans::Scans { pair: self.scans.pair.like(), ..Default::default() };
        self.forget_volume(false);
        self.source = None;
        self.loading = None;
        self.in_project = None;
    }

    /// Replace what is open with `work` (its images are read in the background).
    pub(crate) fn restore(&mut self, work: SavedWork, selected: Option<Source>, ctx: &egui::Context) {
        self.close_work();
        self.declined = selected;
        let (progress, cancel) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicBool::new(false)));
        let (p, c, w) = (progress.clone(), cancel.clone(), work.clone());
        let job = Job::spawn("Opening the segmentation", ctx.clone(), move |_| {
            let scans = w.about["scans"].as_array().cloned().unwrap_or_default();
            let n = scans.len().max(1) as f32;
            scans
                .iter()
                .zip(&w.labels)
                .enumerate()
                .map(|(k, (about, labels))| {
                    read_scan(about, labels, &|f| {
                        p.store(((k as f32 + f.clamp(0.0, 1.0)) / n).to_bits(), Ordering::Relaxed);
                        !c.load(Ordering::Relaxed)
                    })
                    .with_context(|| format!("scan {}", k + 1))
                })
                .collect()
        });
        self.restoring = Some(Restoring { job, progress, cancel, work });
    }

    /// Whether a project's segmentation could not be opened since the last call.
    pub fn take_not_opened(&mut self) -> bool {
        std::mem::take(&mut self.not_opened)
    }

    /// The project's images read: its work is taken up.
    pub(crate) fn poll_restoring(&mut self) {
        let Some(r) = self.restoring.as_ref().and_then(|r| r.job.poll()) else { return };
        let work = self.restoring.take().map(|r| r.work.clone()).expect("polled");
        let read = match r {
            Ok(r) => r,
            Err(e) => {
                self.not_opened = true;
                return self.say(format!("The project's segmentation could not be opened: {e:#}"), true);
            }
        };
        let (abouts, mut missing) = (work.about["scans"].as_array().cloned().unwrap_or_default(), Vec::new());
        let mut scans = Vec::new();
        for (about, r) in abouts.iter().zip(read) {
            let name = about["name"].as_str().unwrap_or("image").to_string();
            if let Some(why) = &r.missing {
                missing.push(format!("{name}: {why}"));
            }
            let image: Option<Volume> = serde_json::from_value(about["image"].clone()).ok();
            let dir = about["save_dir"].as_str().map(PathBuf::from);
            let source = match &image {
                Some(v) => Source::new(v, &name, dir),
                None => Source { name: name.clone(), first_file: None, files: 0, label: name.clone(), volumes: 1, save_dir: dir, image: None, missing: false },
            };
            scans.push(self.restored_scan(about, r, source));
        }
        for s in scans.iter_mut().filter_map(|s: &mut Scan| s.seg.as_mut()) {
            s.modified = work.unsaved;
        }
        let mut scans = scans.into_iter();
        let Some(mut first) = scans.next() else { return };
        self.exchange(&mut first);
        self.scans.other = scans.next().map(Box::new);
        self.show_vessel(false);
        self.pane = crate::vessel_pane::Pane::of(&work.about["vessel_view"]);
        let t = &work.about["two_scans"];
        if self.scans.other.is_some() {
            let s = &mut self.scans;
            if let Some(m) = nums::<16>(&t["scan_2_world_to_scan_1_columns"]).map(|m| DMat4::from_cols_array(&m)).filter(|m| m.is_finite() && m.determinant().abs() > 1e-9) {
                s.pose = m;
            }
            s.meshes_on_first = t["scan_2_meshes_on_scan_1"].as_bool().unwrap_or(true);
            for n in 0..2 {
                s.pick[n] = t["register_with"][n].as_str().and_then(|k| k.parse().ok()).map_or(Pick::Visible, Pick::Label);
            }
            s.motion = Motion::ALL.into_iter().find(|m| t["motion"] == m.key()).unwrap_or(s.motion);
            s.search_mm = t["search_mm"].as_f64().unwrap_or(0.0).clamp(0.0, 60.0);
            let (p, l) = (&mut s.line_params, &t["centerlines"]);
            p.search = l["search_everywhere"].as_bool().unwrap_or(p.search);
            p.scale = l["scale"].as_bool().unwrap_or(p.scale);
            p.max_turn_deg = l["max_turn_deg"].as_f64().unwrap_or(p.max_turn_deg).clamp(5.0, 180.0);
            p.agree_mm = l["agree_mm"].as_f64().unwrap_or(p.agree_mm).clamp(0.25, 5.0);
            let i = &t["images"];
            s.measure = Measure::ALL.into_iter().find(|m| i["measure"] == m.key()).unwrap_or(s.measure);
            s.image_params.search = i["search_everywhere"].as_bool().unwrap_or(true);
            s.image_params.max_turn_deg = i["max_turn_deg"].as_f64().unwrap_or(s.image_params.max_turn_deg).clamp(5.0, 180.0);
            for (n, p) in s.points.iter_mut().enumerate() {
                *p = t["matched_points_ras"][n].as_array().into_iter().flatten().filter_map(nums::<3>).map(DVec3::from_array).filter(|p| p.is_finite()).collect();
            }
            s.show = t["show"].as_bool().unwrap_or(true);
            s.look.fade = t["fade"].as_f64().map_or(0.5, |f| f.clamp(0.0, 1.0) as f32);
            if t["scan_in_views"] == 2 {
                // (The crosshair, the planes and the crop as they were left there, not carried
                // over from scan 1.)
                let at = self.scans.other.as_ref().and_then(|o| Some((o.state.as_ref()?, &o.view3d)));
                let at = at.map(|(s, v)| ((s.cursor, s.mpr, s.frames, s.slab), (v.planes, v.crop)));
                let _ = self.switch_scan();
                if let (Some(s), Some((slices, in_3d))) = (&mut self.state, at) {
                    (s.cursor, s.mpr, s.frames, s.slab) = slices;
                    (self.view3d.planes, self.view3d.crop) = in_3d;
                }
            }
            self.restore_pair(&work.about);
        }
        // Left in MPR: as when it is switched on, with the lines it is worked by.
        if let Some(s) = self.state.as_mut().filter(|s| s.mpr) {
            s.mpr = false;
            self.set_mpr(true);
        }
        self.wants_choices = true;
        self.names_due = true;
        self.in_project = (!work.unsaved).then(|| self.content());
        if missing.is_empty() && work.about[BESIDE] == true {
            self.say("Recovered your segmentation. The objects recovered with it are of another project, opened just before", false);
        } else if missing.is_empty() {
            self.say("Opened the project's segmentation", false);
        } else {
            self.say(format!("Opened the project's segments, but an image was not found, and is shown empty ({}). To bring it back, add its folder in the Browser tab and select it", missing.join("; ")), true);
        }
    }

    fn restored_scan(&self, about: &Value, r: Read, mut source: Source) -> Scan {
        source.missing = r.missing.is_some();
        let mut state = ViewState::new(&r.volume);
        if let Some(c) = nums::<3>(&about["cursor"]) {
            state.cursor = DVec3::from_array([0, 1, 2].map(|a| c[a].clamp(0.0, r.volume.dims[a] as f64 - 1.0)));
        }
        if let Some([c, w]) = nums::<2>(&about["window"]).filter(|w| w[1] > 0.0) {
            state.window = (c, w);
        }
        crate::view3d::read_planes(&about["planes"], &mut state);
        let mut settings = Settings::for_volume(&r.volume, &r.hist);
        if let Some([a, b]) = nums::<2>(&about["threshold"]) {
            settings.threshold = (a as f32, b as f32);
        }
        let mut measure = polymix_imaging::Measurements::default();
        for (n, m) in about["measurements"].as_array().into_iter().flatten().enumerate() {
            let Some(tool) = MeasureTool::ALL.into_iter().find(|t| m["tool"] == t.key()) else { continue };
            let Some(plane) = [Plane::Axial, Plane::Sagittal, Plane::Coronal].into_iter().find(|p| m["plane"] == p.label()) else { continue };
            let points: Vec<DVec3> = m["points"].as_array().into_iter().flatten().filter_map(nums::<3>).map(DVec3::from).collect();
            let slice = m["slice"].as_u64().unwrap_or(0) as usize;
            let axis = mm_volume::slice::plane_axes(&r.volume.geometry, plane).slice;
            if tool.takes(points.len()) && slice < r.volume.dims[axis] {
                // (On an oblique plane: its right, down and normal.)
                let frame: Vec<DVec3> = m["frame"].as_array().into_iter().flatten().filter_map(nums::<3>).map(DVec3::from).collect();
                let mut made = match <[DVec3; 3]>::try_from(frame) {
                    Ok(f) => polymix_imaging::measure::measure_oblique(&r.volume, tool, plane, f, points),
                    Err(_) => polymix_imaging::measure::measure(&r.volume, tool, plane, slice, points),
                };
                made.note = m["text"].as_str().unwrap_or_default().to_string();
                made.everywhere = m["everywhere"].as_bool().unwrap_or(false);
                // (A 3D freehand region's outlines, if they are of its points.)
                let rings: Vec<usize> = m["rings"].as_array().into_iter().flatten().filter_map(|n| n.as_u64()).map(|n| n as usize).collect();
                let whole = rings.iter().try_fold(0usize, |a, &n| a.checked_add(n)) == Some(made.points.len());
                if tool == MeasureTool::Freehand3d && whole && rings.iter().all(|n| *n >= 3) {
                    made.rings = rings;
                    made.evaluate(&r.volume);
                }
                crate::profile::read_edges(&m["edges"], &mut made);
                measure.items.push(made);
                // (Its index then may be another now, where one before it could not be read.)
                if about["profile_of"].as_u64() == Some(n as u64) {
                    measure.profile = polymix_imaging::profile::ProfileUi { open: true, item: Some(measure.items.len() - 1) };
                }
            }
        }
        let mut vessels = read_vessels(&about["centerline"]);
        vessels.result = r.centerline;
        let c = &about["centerline"];
        let start = c["from"].as_str().and_then(crate::vessel_path::start_from_key).unwrap_or_default();
        vessels.pick_or_branch(c["branch"].as_u64().unwrap_or(0) as usize, start);
        let mut scan = Scan::loaded(r.volume, source);
        scan.seg = Some(r.seg);
        scan.state = Some(state);
        scan.settings = Some(settings);
        scan.masking = read_masking(&about["masking"]);
        scan.vessels = vessels;
        scan.measure = measure;
        scan.view3d.planes = self.view3d.planes;
        crate::view3d::read_saved(&about["view3d"], &mut scan.view3d);
        scan
    }

    /// Whether to replace unsaved work by an opened project's.
    pub(crate) fn offer_prompt(&mut self, ctx: &egui::Context) {
        let Some((work, _)) = &self.offered else { return };
        let (title, text, take) = match work {
            Some(w) if w.unsaved => ("Go back to the recovered segmentation?", "The scene recovered holds segmentation work too, as it was when it was autosaved. What is open here differs from it, and may be newer.", "Discard mine and go back"),
            Some(_) => ("Open the project's segmentation?", "The project just opened holds segmentation work too, and the work open here is not saved.", "Discard mine and open the project's"),
            None => ("Keep the segmentation open here?", "The project just opened has no segmentation, and the work open here is not saved.", "Discard mine"),
        };
        let mut answer = None;
        egui::Window::new(title).anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 80.0)).collapsible(false).resizable(false).fade_in(false).show(ctx, |ui| {
            ui.label(text);
            ui.horizontal(|ui| {
                if ui.button(take).clicked() {
                    answer = Some(true);
                }
                if ui.button("Keep mine").on_hover_text("Saving the project then saves your work in it, in place of its own").clicked() {
                    answer = Some(false);
                }
            });
        });
        if let Some(open) = answer {
            self.answer_offer(open, ctx);
        }
    }

    pub(crate) fn answer_offer(&mut self, open: bool, ctx: &egui::Context) {
        if let Some(offer) = self.offered.take().filter(|_| open) {
            self.take_up(offer, ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scans::tests::{act, scan, segment_vessels};
    use glam::DMat3;
    use polymix_workspace::Workspace;
    use std::collections::BTreeMap;
    use std::path::Path;

    /// `vol` as an image file and its entry, as the Browser tab has it.
    fn on_disk(dir: &Path, name: &str, vol: &LoadedVolume) -> Volume {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        mm_volume::write::nifti(&path, mm_volume::write::Data::F32(&vol.values), vol.dims, &vol.geometry, "", mm_volume::write::Intent::None).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let mm_volume::scan::Found::Volume(v) = mm_volume::scan::classify(&path, size) else { panic!("an image") };
        *v
    }

    /// Tick until nothing is loading.
    fn settle(ws: &mut SegmentationWorkspace, ctx: &egui::Context) {
        for _ in 0..4000 {
            ws.tick(ctx, true);
            if ws.loading.is_none() && ws.restoring.is_none() && ws.running.is_none() && ws.scans.loading.is_none() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        panic!("still busy");
    }

    /// The Viewer tab's *Open both in Volumes*, as the shell does it.
    #[test]
    fn two_scans_of_the_viewer_open_placed_as_there() {
        use polymix_imaging::image_ref::ImageRef;
        let dir = std::env::temp_dir().join(format!("polymix-viewer-pair-{}", std::process::id()));
        let image = |name: &str| {
            let v = on_disk(&dir, name, &scan(name, [20, 20, 16], 1.0, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO, DMat4::IDENTITY));
            ImageRef { label: v.name.clone(), volume: Arc::new(v), save_dir: None, from: None }
        };
        let (a, b, c) = (image("a.nii"), image("b.nii"), image("c.nii"));
        let ctx = egui::Context::default();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        let open = |ws: &mut SegmentationWorkspace, first: &ImageRef, second: &ImageRef, pose| {
            ws.open_pair(first, second, pose);
            for _ in 0..4000 {
                ws.show_volume(&first.volume, &first.label, None, &ctx);
                ws.tick(&ctx, true);
                if ws.scans.asked.is_none() && ws.loading.is_none() && ws.scans.loading.is_none() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            ws.placed_pair()
        };
        let pose = DMat4::from_translation(DVec3::new(4.0, 5.0, 6.0));
        assert_eq!(open(&mut ws, &a, &b, pose), Some((a.key(), b.key(), pose)));
        // Open already, the other way round: only placed.
        assert_eq!(open(&mut ws, &b, &a, pose), Some((a.key(), b.key(), pose.inverse())));
        assert!(ws.scans.undo_pose());
        // Other scans take their place, but not that of segments made in scan 2.
        assert_eq!(open(&mut ws, &c, &b, pose), Some((c.key(), b.key(), pose)));
        ws.switch_scan().unwrap();
        crate::scans::tests::segment_vessels(&mut ws);
        ws.open_pair(&a, &c, pose);
        assert!(ws.scans.asked.is_none() && ws.placed_pair() == Some((c.key(), b.key(), pose)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn first() -> LoadedVolume {
        scan("mri", [56, 52, 40], 0.8, [DVec3::X, DVec3::Y, DVec3::Z], DVec3::new(0.0, -2.0, 0.0), DMat4::IDENTITY)
    }

    fn second() -> LoadedVolume {
        let r = DMat3::from_axis_angle(DVec3::new(1.0, 1.0, 0.2).normalize(), 0.5);
        scan("cbct", [72, 72, 60], 0.5, [r.x_axis, r.y_axis, r.z_axis], DVec3::new(1.0, -3.0, 2.0), DMat4::IDENTITY)
    }

    /// Through a project's entries and back.
    fn through_a_file(w: &SavedWork) -> SavedWork {
        let mut entries = BTreeMap::new();
        w.write(&mut |n, b| {
            entries.insert(n.to_string(), b.to_vec());
            Ok(())
        })
        .unwrap();
        SavedWork::read(&mut |n| Ok(entries.get(n).cloned())).unwrap().expect("there")
    }

    fn labels(ws: &SegmentationWorkspace) -> Vec<Vec<u8>> {
        ws.scan_refs().iter().map(|s| s.seg.labels.clone()).collect()
    }

    fn scratch(what: &str) -> PathBuf {
        std::env::temp_dir().join(format!("polymix-saved-{what}-{}", std::process::id()))
    }

    #[test]
    fn two_scans_come_back_as_they_were() {
        let (dir, ctx) = (scratch("two"), egui::Context::default());
        let (v1, v2) = (on_disk(&dir, "mri.nii", &first()), on_disk(&dir, "cbct.nii", &second()));
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v1, "MRI", Some(dir.clone()), &ctx);
        settle(&mut ws, &ctx);
        assert!(ws.work_version().is_none() && ws.work().is_none(), "an image merely looked at is no work");
        segment_vessels(&mut ws);
        let k = ws.seg.as_mut().unwrap().add_segment(Some("sinus, left".into())).unwrap();
        ws.seg.as_mut().unwrap().segments[k].visible = false;
        ws.seg.as_mut().unwrap().segments[k].colour = Color32::from_rgb(1, 2, 3);
        ws.finish_second(load_volume(&v2, MAX_VOXELS, &|_| true), Source::new(&v2, "CBCT", None));
        act(&mut ws, &ctx, "two_scans", json!({"switch_to": 2})).unwrap();
        segment_vessels(&mut ws);
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen", "max_branches": 3})).unwrap();
        ws.scans.set_pose(DMat4::from_translation(DVec3::new(3.0, 4.0, 5.0)) * DMat4::from_rotation_x(0.2));
        ws.state.as_mut().unwrap().cursor = DVec3::new(10.0, 20.0, 30.0);
        ws.state.as_mut().unwrap().window = (150.0, 333.0);
        ws.masking.area = EditableArea::InsideVisible;
        // Measured on a slice, and on a plane turned from it.
        let vol = ws.volume.clone().unwrap();
        let (c, frame) = (DVec3::splat(20.0), polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 1, 0.4)[0]);
        let edge = vol.geometry.matrix().inverse().transform_point3(vol.geometry.world(c) + frame[1] * 4.0);
        ws.measure.items = vec![
            polymix_imaging::measure::measure(&vol, MeasureTool::Ruler, Plane::Axial, 20, vec![c, c + DVec3::X]),
            polymix_imaging::measure::measure_oblique(&vol, MeasureTool::Region, Plane::Axial, frame, vec![c, edge]),
            polymix_imaging::measure::measure(&vol, MeasureTool::Sphere, Plane::Coronal, 20, vec![c, c + DVec3::X * 3.0]),
        ];
        let corners = |z: f64| [(10.0, 10.0), (20.0, 10.0), (15.0, 20.0)].map(|(x, y)| DVec3::new(x, y, z));
        let mut drawn = polymix_imaging::measure::measure(&vol, MeasureTool::Freehand3d, Plane::Axial, 20, [corners(20.0), corners(21.0)].concat());
        (drawn.rings, drawn.note, drawn.everywhere) = (vec![3, 3], "bulb".into(), true);
        drawn.evaluate(&vol);
        ws.measure.items.push(drawn);
        // Each change is another state.
        let version = ws.work_version().unwrap();
        ws.measure.show_profile(0);
        assert_ne!(ws.work_version(), Some(version), "a graph opened");
        let version = ws.work_version().unwrap();
        for (image, dark) in [(vol.name.as_str(), false), ("other mri", true)] {
            ws.measure.items[0].set_edge(image, Some(polymix_imaging::profile::EdgeSetting { base: 20.5, peak: 300.0, percent: 40.0, dark }));
        }
        assert_ne!(ws.work_version(), Some(version), "the levels of a width");
        let version = ws.work_version().unwrap();
        ws.scans.meshes_on_first = !ws.scans.meshes_on_first;
        assert_ne!(ws.work_version(), Some(version));
        let version = ws.work_version();
        ws.scans.points = [vec![DVec3::new(1.0, -2.0, 3.5)], vec![DVec3::X, DVec3::Y]];
        assert_ne!(ws.work_version(), version, "matched points are work");
        ws.scans.measure = Measure::Vessels;
        ws.scans.image_params.max_turn_deg = 90.0;
        // The 3D view cropped, along turned planes; scan 1's in another way.
        let version = ws.work_version();
        let cropped = polymix_imaging::Crop3d { bounds: Some(polymix_imaging::CropBox { half: DVec3::new(5.0, 6.0, 7.0), ..polymix_imaging::CropBox::whole(&vol) }), cut: polymix_imaging::Cut::Plane { view: 1, flip: true } };
        (ws.view3d.crop, ws.view3d.planes) = (cropped, false);
        assert_ne!(ws.work_version(), version, "a crop");
        let version = ws.work_version();
        ws.set_mpr(true);
        ws.state.as_mut().unwrap().frames = Some(polymix_imaging::mpr::turned(polymix_imaging::grid_frames(&vol), 1, 0.4));
        ws.state.as_mut().unwrap().slab.mm = 7.5;
        assert_ne!(ws.work_version(), version, "turned planes");
        ws.scans.other.as_mut().unwrap().view3d.crop.cut = polymix_imaging::Cut::Slab { view: 0 };
        let version = ws.work_version();
        let last = ws.vessels.result.as_ref().unwrap().tree.branches.len() - 1;
        ws.vessels.pick(last, mm_segment::PathStart::Root).unwrap();
        // Measured along it.
        ws.add_mark(crate::vessel_marks::Kind::Length, &[1.0, 4.0]).unwrap();
        ws.add_mark(crate::vessel_marks::Kind::Narrowing, &[2.0, 4.5, 1.0]).unwrap();
        let i = &mut ws.vessels.marks.items[1];
        (i.rule, i.of, i.average_mm, i.note) = (mm_segment::ReferenceRule::InLine, mm_segment::DiameterOf::Smallest, 0.75, "at the bend".into());
        ws.vessels.align = false;
        assert_ne!(ws.work_version(), version, "the path shown is saved");
        // The vessel view, turned along the path of the scan in the views.
        let version = ws.work_version();
        ws.show_vessel(true);
        ws.pane.set_across(31.0);
        (ws.pane.both, ws.pane.curved, ws.pane.share) = (true, false, 0.5);
        ws.turn_vessel(77.0);
        assert_ne!(ws.work_version(), version, "the vessel view");
        let work = ws.work().unwrap();
        assert_eq!(Some(work.version), ws.work_version());

        let mut back = SegmentationWorkspace::new(&ctx, None);
        back.open_work(Some(through_a_file(&work)), Some(&v1), &ctx);
        // While its images are read the work is there to be saved again, whole.
        let meanwhile = back.work().expect("the project's");
        assert_eq!(meanwhile.about, work.about);
        // What is selected in the Browser tab does not replace it.
        back.show_volume(&v1, "MRI", None, &ctx);
        settle(&mut back, &ctx);
        back.show_volume(&v1, "MRI", None, &ctx);
        settle(&mut back, &ctx);
        assert_eq!(labels(&back), labels(&ws));
        assert!(back.scans.editing_second && back.source.as_ref().unwrap().label == "CBCT");
        assert_eq!(*back.volume.as_ref().unwrap().values, *ws.volume.as_ref().unwrap().values);
        assert!(back.scans.pose.abs_diff_eq(ws.scans.pose, 1e-12));
        assert_eq!(back.scans.meshes_on_first, ws.scans.meshes_on_first);
        assert_eq!((&back.scans.points, back.scans.measure, back.scans.image_params), (&ws.scans.points, ws.scans.measure, ws.scans.image_params));
        let s = back.state.as_ref().unwrap();
        assert_eq!((s.cursor, s.window), (DVec3::new(10.0, 20.0, 30.0), (150.0, 333.0)));
        assert_eq!((back.view3d.crop, back.view3d.planes), (cropped, false), "scan 2's own");
        assert_eq!((s.mpr, s.frames, s.slab), { let s = ws.state.as_ref().unwrap(); (s.mpr, s.frames, s.slab) });
        assert_eq!(back.masking.area, EditableArea::InsideVisible);
        assert_eq!(back.measure.items, ws.measure.items);
        assert_eq!((back.measure.profiled(), back.measure.items[0].edges.len()), (Some(0), 2));
        let tree = |ws: &SegmentationWorkspace| ws.vessels.result.as_ref().map(|r| r.tree.branches.len());
        assert!(tree(&back).is_some() && tree(&back) == tree(&ws), "{:?}", tree(&back));
        assert_eq!((back.vessels.branch, back.vessels.start, back.vessels.align), (last, mm_segment::PathStart::Root, false));
        assert_eq!(back.vessels.marks.items, ws.vessels.marks.items);
        back.sync_path();
        assert_eq!((back.pane.json(), back.pane.turn_deg), (ws.pane.json(), 77.0));
        assert!(back.vessel_shown());
        assert_eq!(work.about["scans"][0]["centerline"]["follow"], false, "one setting for both scans");
        assert!(ws.vessels.marks.items.len() == 2 && !back.has_unsaved_work());
        // Saved again, it is the same but for the moment (nothing is lost by a second round).
        let again = back.work().unwrap();
        for (a, b) in [(&again.about["scans"], &work.about["scans"]), (&again.about["two_scans"], &work.about["two_scans"]), (&again.about["vessel_view"], &work.about["vessel_view"])] {
            assert_eq!(a, b);
        }
        assert!(!back.seg.as_ref().unwrap().modified, "in a project already");
        act(&mut back, &ctx, "two_scans", json!({"switch_to": 1})).unwrap();
        let g = &back.seg.as_ref().unwrap().segments[1];
        assert_eq!((g.name.as_str(), g.visible, g.colour), ("sinus, left", false, Color32::from_rgb(1, 2, 3)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// MPR is worked by its lines: opened in it, they are there, whatever 2D had.
    #[test]
    fn slices_that_follow_the_other_scan_are_not_kept_as_turned_planes() {
        let mut ws = crate::scans::tests::two_scans();
        ws.set_side_by_side(true).unwrap();
        let ctx = egui::Context::default();
        for _ in 0..3 {
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))), ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                ws.place_other();
                ws.views_ui(ui, None)
            });
        }
        let s = ws.scans.other.as_ref().unwrap().state.as_ref().unwrap();
        assert!(s.resliced && s.frames.is_some());
        let mut back = s.clone();
        crate::view3d::read_planes(&crate::view3d::planes_json(s), &mut back);
        assert!(!back.mpr && back.frames.is_none());
    }

    #[test]
    fn a_project_left_in_mpr_has_its_lines() {
        let (dir, ctx) = (scratch("mpr"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        for mpr in [true, false] {
            ws.set_mpr(mpr);
            let mut back = SegmentationWorkspace::new(&ctx, None);
            back.crosshair = false;
            back.open_work(Some(through_a_file(&ws.work().unwrap())), Some(&v), &ctx);
            settle(&mut back, &ctx);
            assert_eq!((back.in_mpr(), back.crosshair), (mpr, mpr));
            back.set_mpr(false);
            assert!(!back.crosshair, "2D as it was");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A project without the graph and the levels (an older one), and one whose graphed distance
    /// comes after a measurement that cannot be read.
    #[test]
    fn graphs_of_older_and_damaged_projects() {
        let (dir, ctx) = (scratch("graphs"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let vol = ws.volume.clone().unwrap();
        let line = |x: f64| polymix_imaging::measure::measure(&vol, MeasureTool::Ruler, Plane::Axial, 20, vec![DVec3::new(x, 20.0, 20.0), DVec3::new(x, 25.0, 20.0)]);
        ws.measure.items = vec![line(10.0), line(12.0), line(14.0)];
        ws.measure.show_profile(2);
        let work = ws.work().unwrap();
        let open = |change: &dyn Fn(&mut Value)| {
            let mut w = through_a_file(&work);
            change(&mut w.about["scans"][0]);
            let mut back = SegmentationWorkspace::new(&ctx, None);
            back.open_work(Some(w), Some(&v), &ctx);
            settle(&mut back, &ctx);
            (back.measure.items.len(), back.measure.profiled())
        };
        assert_eq!(open(&|_| {}), (3, Some(2)));
        assert_eq!(open(&|s| s["measurements"][0]["tool"] = json!("no such tool")), (2, Some(1)));
        assert_eq!(open(&|s| s["profile_of"] = json!(7)), (3, None));
        let old = |s: &mut Value| {
            s.as_object_mut().unwrap().remove("profile_of");
            s["measurements"].as_array_mut().unwrap().iter_mut().for_each(|m| drop(m.as_object_mut().unwrap().remove("edges")));
        };
        assert_eq!(open(&old), (3, None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segments_whose_image_is_gone_wait_for_it() {
        let (dir, ctx) = (scratch("gone"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let work = through_a_file(&ws.work().unwrap());
        std::fs::rename(dir.join("mri.nii"), dir.join("elsewhere.nii")).unwrap();
        let mut back = SegmentationWorkspace::new(&ctx, None);
        back.open_work(Some(work), None, &ctx);
        settle(&mut back, &ctx);
        assert_eq!(labels(&back), labels(&ws));
        assert!(back.source.as_ref().unwrap().missing);
        assert!(back.message.as_ref().is_some_and(|m| m.1 && m.0.contains("not found")), "{:?}", back.message);
        // Saved like that, the project still knows its image.
        assert_eq!(back.work().unwrap().about["scans"][0]["image"], ws.work().unwrap().about["scans"][0]["image"]);
        // It turns up again and is selected: the segments go back over it.
        std::fs::rename(dir.join("elsewhere.nii"), dir.join("mri.nii")).unwrap();
        back.show_volume(&v, "MRI", None, &ctx);
        settle(&mut back, &ctx);
        assert!(!back.source.as_ref().unwrap().missing);
        assert_eq!(*back.volume.as_ref().unwrap().values, *ws.volume.as_ref().unwrap().values);
        assert_eq!(labels(&back), labels(&ws));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsaved_segments_are_not_replaced_without_asking() {
        let (dir, ctx) = (scratch("ask"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let mut theirs = ws.work().unwrap();
        ws.seg.as_mut().unwrap().segments[0].name = "mine".into();
        for keep in [true, false] {
            let mine = ws.work_version();
            // (Asked again for another project opened meanwhile.)
            for _ in 0..2 {
                assert!(ws.open_work(Some(theirs.clone()), None, &ctx));
                assert!(ws.asking() && ws.restoring.is_none());
            }
            assert_eq!(ws.work_version(), mine, "an autosave holds what no file does");
            ws.answer_offer(!keep, &ctx);
            settle(&mut ws, &ctx);
            assert_eq!(ws.seg.as_ref().unwrap().segments[0].name, if keep { "mine" } else { "lumen" });
        }
        // Saved in a project they are not asked about; recovered after a crash they are.
        let seg = ws.seg.as_mut().unwrap();
        (seg.segments[0].name, seg.modified) = ("mine".into(), true);
        ws.work_saved(1);
        assert!(ws.seg.as_ref().unwrap().modified, "that was another state");
        let content = ws.work().unwrap().content;
        // (Seen from elsewhere since, it is still that work.)
        ws.state.as_mut().unwrap().cursor.x += 1.0;
        ws.work_saved(content);
        assert!(!ws.has_unsaved_work());
        // What is recovered may be older than what is open, saved or not.
        theirs.unsaved = true;
        assert!(ws.open_work(Some(theirs.clone()), None, &ctx));
        ws.answer_offer(true, &ctx);
        assert!(ws.restoring.is_some());
        settle(&mut ws, &ctx);
        // Recovered again it is what is open already; it is in no file.
        assert!(!ws.open_work(Some(theirs.clone()), None, &ctx) && ws.restoring.is_none());
        theirs.unsaved = false;
        assert!(ws.open_work(Some(theirs), None, &ctx));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Measurements and the placement of scan 2 take work too, though the segments are saved.
    #[test]
    fn a_new_measurement_or_placement_is_not_replaced_without_asking() {
        let (dir, ctx) = (scratch("beside"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        ws.finish_second(Ok(second()), Source::new(&v, "CBCT", None));
        let saved = |ws: &mut SegmentationWorkspace| {
            let work = ws.work().unwrap();
            ws.work_saved(work.content);
            assert!(!ws.has_unsaved_work());
            work
        };
        saved(&mut ws);
        ws.scans.set_pose(DMat4::from_translation(DVec3::X));
        assert!(ws.has_unsaved_work());
        saved(&mut ws);
        let ruler = |ws: &mut SegmentationWorkspace, x: f64| {
            let vol = ws.volume.clone().unwrap();
            ws.measure.items = vec![polymix_imaging::measure::measure(&vol, MeasureTool::Ruler, Plane::Axial, 5, vec![DVec3::splat(5.0), DVec3::new(x, 5.0, 5.0)])];
        };
        ruler(&mut ws, 9.0);
        assert!(ws.has_unsaved_work());
        let before = saved(&mut ws);
        // As many measurements, but another; and settings: saved again, not taken as the same.
        ruler(&mut ws, 12.0);
        assert!(ws.has_unsaved_work() && ws.work_version() != Some(before.version));
        let v = saved(&mut ws).version;
        ws.masking.area = EditableArea::InsideAll;
        assert!(ws.work_version() != Some(v) && !ws.has_unsaved_work(), "a setting is saved, not asked about");
        // A mark along the vessel is work, also when it is all that what was recovered after a
        // crash has more than what is open.
        ws.scans.other = None;
        act(&mut ws, &ctx, "centerline", json!({"segment": "lumen"})).unwrap();
        let without = saved(&mut ws);
        assert!(!without.about["scans"][0]["centerline"]["along"].as_array().unwrap().is_empty() || ws.vessels.marks.items.is_empty());
        ws.add_mark(crate::vessel_marks::Kind::Length, &[1.0, 6.0]).unwrap();
        assert!(ws.has_unsaved_work());
        let mut with = ws.work().unwrap();
        with.unsaved = true;
        assert!(with.same_as(&with) && !with.same_as(&without));
        ws.vessels.marks.items.clear();
        assert!(ws.open_work(Some(with), None, &ctx) && ws.asking(), "asked, not dropped");
        ws.answer_offer(false, &ctx);
        // A project of before there were marks is the same as one without any, and opens.
        let mut old = without.clone();
        let c = old.about["scans"][0]["centerline"].as_object_mut().unwrap();
        assert!(["along", "branch", "from", "follow"].iter().all(|k| c.remove(*k).is_some()));
        assert!(old.same_as(&without));
        let v = read_vessels(&old.about["scans"][0]["centerline"]);
        assert!(v.marks.items.is_empty() && v.align);
        // Marks that make no sense are left out.
        let bad = json!({"along": [{"kind": "length", "segment": 1, "points": [[0, 0, 0]]}, {"kind": "narrowing", "segment": 1, "points": [[0, 0, 0], [1, null, 2]]}, {"kind": "width"}, {"kind": "length", "segment": 1, "points": [[0, 0, 0], [0, 0, 5]]}]});
        assert_eq!(read_vessels(&bad).marks.items.len(), 1);
        saved(&mut ws);
        // How the view is looked at alone is nothing to ask about either.
        ws.state.as_mut().unwrap().cursor.x += 1.0;
        assert!(!ws.open_work(None, None, &ctx), "all of it is in the last project");
        assert!(ws.work_version().is_none() && ws.seg.is_none() && ws.scans.other.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_2_keeps_its_placement_while_another_scan_1_is_read_or_cannot_be() {
        let (dir, ctx) = (scratch("placed"), egui::Context::default());
        let (v, w) = (on_disk(&dir, "mri.nii", &first()), on_disk(&dir, "gone.nii", &first()));
        std::fs::remove_file(dir.join("gone.nii")).unwrap();
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        ws.finish_second(Ok(second()), Source::new(&v, "CBCT", None));
        ws.scans.set_pose(DMat4::from_translation(DVec3::X));
        ws.scans.points = [vec![DVec3::Y], vec![DVec3::Y]];
        ws.register_points().unwrap();
        ws.scans.set_pose(DMat4::from_translation(DVec3::X));
        ws.show_volume(&w, "gone", None, &ctx);
        for what in ["being read", "could not be read"] {
            assert!(ws.volume.is_none(), "{what}");
            let work = through_a_file(&ws.work().expect(what));
            assert_eq!(work.labels.len(), 2, "{what}");
            assert_eq!(nums::<16>(&work.about["two_scans"]["scan_2_world_to_scan_1_columns"]), Some(DMat4::from_translation(DVec3::X).to_cols_array()));
            settle(&mut ws, &ctx);
        }
        // Another that can be read takes its place.
        ws.show_volume(&on_disk(&dir, "third.nii", &first()), "third", None, &ctx);
        settle(&mut ws, &ctx);
        assert!(ws.volume.is_some() && ws.work().unwrap().labels.len() == 2);
        // The points marked and the placements found hold for the same grid, not for another.
        assert_eq!((ws.scans.points[0].len(), ws.scans.tries.len()), (1, 1));
        ws.show_volume(&on_disk(&dir, "other.nii", &second()), "other", None, &ctx);
        settle(&mut ws, &ctx);
        assert!(ws.volume.is_some() && ws.scans.other.is_some());
        assert!(ws.scans.points.iter().all(Vec::is_empty) && ws.scans.tries.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn work_that_cannot_be_opened_is_told_and_each_read_is_a_state_of_its_own() {
        let (dir, ctx) = (scratch("cannot"), egui::Context::default());
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let here = ws.work().unwrap();
        let (a, mut b) = (through_a_file(&here), through_a_file(&here));
        assert!(a.version != b.version && a.version != here.version && b.version != here.version);
        b.about["scans"][0]["grid"] = Value::Null;
        let mut back = SegmentationWorkspace::new(&ctx, None);
        back.open_work(Some(b), None, &ctx);
        settle(&mut back, &ctx);
        assert!(back.work_version().is_none());
        assert!(back.take_not_opened() && !back.take_not_opened());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segments_are_saved_while_another_image_is_read_over_them_or_cannot_be() {
        let (dir, ctx) = (scratch("over"), egui::Context::default());
        let (v, w) = (on_disk(&dir, "mri.nii", &first()), on_disk(&dir, "corrected.nii", &first()));
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let saved = ws.work().unwrap();
        std::fs::remove_file(dir.join("corrected.nii")).unwrap();
        ws.show_volume(&w, "corrected", None, &ctx);
        for what in ["being read", "could not be read"] {
            assert!(ws.volume.is_none(), "{what}");
            let work = ws.work().expect(what);
            assert_eq!(work.about["scans"][0]["grid"], saved.about["scans"][0]["grid"], "{what}");
            assert_eq!(work.labels[0].labels(), saved.labels[0].labels(), "{what}");
            settle(&mut ws, &ctx);
        }
        // The first image goes back under them without a question.
        ws.show_volume(&v, "MRI", None, &ctx);
        assert!(ws.pending.is_none());
        settle(&mut ws, &ctx);
        assert!(ws.volume.is_some() && ws.work().unwrap().labels[0].labels() == saved.labels[0].labels());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_segmentation_started_over_is_another_state() {
        let ctx = egui::Context::default();
        let mut versions = Vec::new();
        for _ in 0..2 {
            let mut ws = SegmentationWorkspace::new(&ctx, None);
            ws.source = Some(Source { name: "a".into(), first_file: None, files: 0, label: "a".into(), volumes: 1, save_dir: None, image: None, missing: false });
            ws.finish_loading(Ok(first()), false);
            ws.seg.as_mut().unwrap().add_segment(None);
            versions.push(ws.work_version().unwrap());
        }
        assert_ne!(versions[0], versions[1], "a save would keep the first one's label map");
    }

    #[test]
    fn broken_entries_are_refused() {
        let (ctx, dir) = (egui::Context::default(), scratch("broken"));
        let v = on_disk(&dir, "mri.nii", &first());
        let mut ws = SegmentationWorkspace::new(&ctx, None);
        ws.show_volume(&v, "MRI", None, &ctx);
        settle(&mut ws, &ctx);
        segment_vessels(&mut ws);
        let work = ws.work().unwrap();
        let read = |about: &Value, labels: Option<Vec<u8>>| SavedWork::read(&mut |n| Ok(if n == WORK { Some(about.to_string().into_bytes()) } else { labels.clone() }));
        let whole = work.labels[0].labels();
        assert!(read(&work.about, Some(whole.clone())).unwrap().is_some());
        assert!(read(&work.about, None).unwrap_err().to_string().contains("missing scan 1's label map"));
        assert!(read(&work.about, Some(whole[1..].to_vec())).unwrap_err().to_string().contains("size"));
        let mut newer = work.about.clone();
        newer["version"] = json!(99);
        assert!(read(&newer, Some(whole.clone())).unwrap_err().to_string().contains("newer"));
        let mut bad = work.about.clone();
        bad["scans"][0]["grid"]["dims"] = json!([u32::MAX, u32::MAX, u32::MAX, 1]);
        assert!(read(&bad, Some(whole)).is_err());
        assert!(SavedWork::read(&mut |_| Ok(None)).unwrap().is_none());
        // Nothing of the image's header is written.
        assert_eq!(work.about["scans"][0]["image"]["fields"], json!([]));
        assert!(work.about["scans"][0]["image"]["patient"].is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

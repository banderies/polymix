# Segmentation workflow: 3D Slicer → Polymix tools

Every tool the image → segmentation → mesh workflow needs, with its status and the tab it
belongs in: 3D Slicer's Segment Editor (core effects, the SegmentEditorExtraEffects
extension, the vessel tools of SlicerVMTK), the image preparation done before segmenting (N4
bias correction, denoising, registration, …), the viewer features they share, and what
happens to segments afterwards. Goal: at least everything Slicer does. Sources: the
[Segment Editor guide](https://slicer.readthedocs.io/en/latest/user_guide/modules/segmenteditor.html),
[SegmentEditorExtraEffects](https://github.com/lassoan/SlicerSegmentEditorExtraEffects) and
SlicerVMTK.

**Which tab:** a tool lives in the tab of what it produces: images in **Browser**, segments
(label maps) in **Volumes**, surfaces in **Mesh**. A derived image (bias-corrected,
denoised, resampled, vesselness) joins the Browser's catalog as a Derived volume and can then be
chosen as the Volumes tab's source volume. Hand-offs are the exception: Make mesh and
Mask volume sit where the work finishes (Volumes) as buttons that send the result to the
tab that owns it.

| Tab | Sections |
|---|---|
| Browser | [7. Image preparation](#7-image-preparation--browser-tab) |
| Volumes | [1](#1-foundations-needed-by-most-tools)–[6](#6-ai-assisted-segmentation-slicer-extensions) |
| Browser and Volumes | [8. Viewer features](#8-viewer-features--browser-and-volumes-tabs-polymix-imaging) |
| Mesh | [9. After segmentation](#9-after-segmentation--mesh-tab) |

**Status:** ✅ done · 🟡 partial (see notes) · ❌ missing · ⚪ low priority.
**Engine** is the GUI-free algorithm (`crates/mm-segment`, unit-tested); **UI** is the tool in
the Volumes tab (`crates/polymix-segmentation`). A tool is finished when both are ✅.

**Mouse:** with no tool active, Polymix's slice views keep the user's mapping (left drag =
slices, right = pan, middle = zoom, left + right = window / level, wheel = slices). A tool that
needs the left button takes it (`SliceOptions::left_drag_scrolls = false` →
`SliceResponse::left_drag_voxel`); right drag stays pan, so where Slicer uses a right click
(Draw: fill) Polymix uses Enter or a double-click. In the cross-section of a vessel that is
followed, and in the vessel view, left drag and wheel go along the vessel; in the vessel view
⌥ + drag or ⇧ + wheel turns it about itself, and the rest is as in the slices.

---

## 1. Foundations (needed by most tools)

| Slicer | Engine | UI | Notes |
|---|---|---|---|
| Segments in one segmentation: binary label maps, shared layers when they do not overlap | 🟡 | 🟡 | One `u8` label map (up to 255 segments); no overlapping segments yet |
| Segment list: Add, Remove, rename, colour + terminology, visibility (eye), state flag (Not started / In progress / Completed / Flagged), layer column, filter bar, q / w = previous / next segment | — | ✅ | Add, Remove, rename (double-click), colour, visibility, volume in mL, status dot (click cycles; saved in `.seg.nrrd`), filter by name and status, q / w; terminology ⚪ |
| Segments in the slice views: fill and outline, opacity per segment | — | ✅ | Fill (opacity slider) and outline; one opacity for all segments |
| Show 3D: segment surfaces kept up to date while editing, smoothing factor (0 = none, 0.1 weak, ≥ 0.5 strong) | — | ✅ | Surfaces update after each edit / brush stroke; smoothing 0–8 (blur passes over the segments' occupancy) |
| Undo / redo (z / y), last 10 states | ✅ | ✅ | ⌘Z / ⇧⌘Z and buttons; 10 run-length-encoded states; a brush stroke is one step |
| Masking — Editable area: Everywhere, Inside / Outside all segments, Inside / Outside all visible segments, Inside / Outside one segment | ✅ | ✅ | |
| Masking — Editable intensity range (i toggles; preview with Threshold) | ✅ | ✅ | Threshold's Use for masking sets it; i toggles it |
| Masking — Modify other segments: Overwrite all (default), Overwrite visible, Allow overlap | 🟡 | 🟡 | Overwrite all / visible, and Keep other segments in place of Allow overlap (needs layers) |
| Source volume and segmentation geometry: Specify geometry (oversampling, ROI extent, Pad output) | ❌ | 🟡 | Labels follow the volume's grid; selecting a volume on the same grid (e.g. its N4-corrected copy) keeps the segments, another grid asks before discarding them |
| Effects in the 3D view (Paint, Scissors, Islands clicks) | — | ✅ | `VolumeView3d::pick` (first shown segment, else the surface / window centre / brightest voxel as rendered): a click paints a ball, picks an island or a flood-fill seed, or places a Draw tube / Surface cut / Guided vessel point; ⌘ / Ctrl + drag paints or draws Scissors (plain drags turn the camera) |
| Shortcuts: ← / → slice, Shift + move = scroll to the pointer, Ctrl + wheel zoom, Esc, ` = last two effects (Space hides what is over the images, as in Visage), 1–0 / Shift + 1–0 = effects, i = intensity masking | — | ✅ | All but Shift + move (⚪); − / + resize the brush |

## 2. Segment Editor effects (Slicer core)

| Slicer effect and options | Engine | UI | Notes |
|---|---|---|---|
| **Threshold** — range slider over the histogram; live preview; Automatic threshold (Otsu, Huang, IsoData, Kittler-Illingworth, Li, Maximum entropy, Moments, Renyi entropy, Shanbhag, Triangle, Yen) and how it is used (lower, upper, or around the automatic value); range from a local histogram (box, circle or line drawn on a slice); Use for masking | ✅ | ✅ | All eleven automatic methods (`mm_segment::autothreshold`), from the threshold up or up to it; local histogram: a box, circle or line dragged on a slice, its histogram shown, the range from its minimum / 5th percentile / average to its average / 95th percentile / maximum |
| **Paint** — brush radius in mm or % of the view; click = one dab, drag = stroke (applied on release); Sphere brush (3D); Pixel mode; Edit in 3D views; Shift + wheel and − / + resize | ✅ | ✅ | Radius in mm or % of the view, disc or sphere, Pixel mode, brush outline in the views, Shift + wheel and − / +; applied live; in the 3D view ⌘ / Ctrl + drag |
| **Draw** — click points or drag a line on a slice; double-click / right click fills; x deletes the last point, a / Enter applies | ✅ | ✅ | Right click → Enter / double-click (right drag pans); `mm_segment::shapes::polygon_prism` |
| **Erase** — Paint that removes; with Editable area = a segment, erased voxels move into that segment (split a segment) | ✅ | ✅ | Shares Paint's brush; the split works |
| **Level tracing** — moving the pointer outlines the same-intensity region under it on the slice; click applies | ✅ | ✅ | Brighter or darker than the pointer's value (`shapes::trace_level`) |
| **Grow from seeds** — fast GrowCut from ≥ 2 visible seed segments; Initialize / Update / Auto-update / Cancel / Apply; seed locality; preview | ✅ | ✅ | `mm_segment::grow_from_seeds` (competing shortest paths, as fast GrowCut); margin around the seeds |
| **Fill between slices** — morphological contour interpolation across any number of skipped slices; Initialize / Update / Auto-update / Cancel / Apply; shape only | ✅ | ✅ | `mm_segment::fill_between_slices` (signed-distance interpolation), any plane |
| **Margin** — grow or shrink by mm; Apply to visible segments | ✅ | ✅ | Apply to visible segments is one undo step |
| **Hollow** — shell of a given thickness; current segment as the inside, medial or outside surface; Apply to visible segments | ✅ | ✅ | `mm_segment::hollow`: cut from a lightly smoothed sub-voxel distance (shells within ~7%, where plain grow / shrink come out ~16% thin), always closed. For a printed wall, Thicken in the Mesh tab is exact |
| **Smoothing** — Median, Opening, Closing (kernel in mm), Gaussian (σ), Joint smoothing (all visible segments together, watertight boundaries); Apply to all or brush a region | ✅ | 🟡 | Median, Opening, Closing, Fill holes, Gaussian, Joint (`mm_segment::joint_smooth`: no gaps or overlaps between the visible segments, hidden ones untouched), Apply to visible segments; brushing a region ❌ |
| **Scissors** — Erase inside / Erase outside / Fill inside / Fill outside; free-form, circle or rectangle (lines can snap horizontal / vertical); slice cut: Unlimited, Positive, Negative, Symmetric with thickness; slice or 3D views; Apply to visible segments | ✅ | ✅ | In the slice views (with slice ranges), and in the 3D view: ⌘ / Ctrl + drag, cutting through the whole depth along the view. Line snapping ⚪ |
| **Islands** — Keep largest; Remove small (minimum size); Split islands to segments; Keep selected; Remove selected; Add selected (click an empty region) | ✅ | ✅ | All six; island clicks in the slice views |
| **Logical operators** — Copy, Add, Subtract, Intersect, Invert, Clear, Fill; Bypass masking | ✅ | ✅ | All seven; Bypass masking |
| **Mask volume** — Fill inside, Fill outside, or Fill inside and outside (binary) with fill values; Soft edge (Gaussian σ); output to a new or the same volume | ✅ | ✅ | Always a new image among the derived images (Browser tab) |

## 3. SegmentEditorExtraEffects

| Slicer effect and options | Engine | UI | Notes |
|---|---|---|---|
| **Local threshold** — ⌘ / Ctrl-click adds the structure under the pointer within a threshold range (set visually, from a local histogram, or a slider); Minimum diameter stops leaks through narrow necks; region of interest; algorithm GrowCut, Watershed or Masking, with feature size | ✅ | 🟡 | As Flood fill with the threshold range, a minimum diameter (opening) and edges refined by Grow from seeds or Watershed within a feature size; ROI ❌ |
| **Flood filling** — similar-intensity voxels connected to the click (intensity tolerance, neighbourhood size) | ✅ | ✅ | Tolerance around the clicked value or the threshold range; minimum diameter stops leaks |
| Points and seeds edited where they are | — | ✅ | Threshold grow, Select part, Guided vessel, Draw tube, Surface cut and the centerline's ends: drag a point in a slice view, or over the surface in the 3D view, to move it; right-click it (or click it, then Backspace) to delete it. A region grown from it follows; the centerline takes its new ends with Extract centerline. The landmarks matched between two scans too: a drag moves one in the scan in the views only (the other scan's rings let clicks by, so that the match can be marked under them), and deleting one deletes its match, as the pairs go by their order |
| **Draw tube** — tube through clicked points with a radius (catheters, nerves, vessels) | ✅ | ✅ | `shapes::tube` (centripetal Catmull–Rom); points in slice views or the 3D view |
| **Fast marching** — grows the current segment, target size (% of volume) limits leaks | ✅ | ✅ | `mm_segment::fast_march` |
| **Watershed** — complete segmentation from seeds, object scale smooths the result | ✅ | ✅ | `mm_segment::watershed` (seeded, on the smoothed gradient) |
| **Surface cut** — smooth closed blob through points placed on its surface | ✅ | ✅ | `shapes::hull` (the points' convex hull) |
| **Split volume** — crop the volume around each segment into separate volumes | ✅ | ✅ | One image per visible segment, a margin in mm, optionally a value outside the segment; saved among the derived images |
| **Engrave** — emboss or engrave text into a segment | ✅ | ✅ | Click in a slice view: the text (A–Z, 0–9, - . + / :, Polymix's own letters) reads left to right there, cut in or raised, a letter height and a depth through the slices |

## 4. Vessels (SlicerVMTK) — the main Polymix workflow

| Slicer tool | Engine | UI | Notes |
|---|---|---|---|
| **Vesselness filtering** — Frangi filter: minimum / maximum vessel diameter, contrast, suppression of plates and blobs; result as a volume to threshold | ✅ | ✅ | In the Browser tab (§7): `mm_image::vessel`, Frangi / Sato / Jerman |
| **Level set segmentation** — geodesic active contours from seeds, on the image or its vesselness | ✅ | ✅ | `mm_segment::level_set` (Caselles 1997, narrow band): Level set effect from the segment, on the threshold range or following the overlay shown (e.g. vesselness) |
| **Guided arterial segmentation** — vessels grown along seed points / a rough centerline | ✅ | ✅ | `mm_segment::guided_vessel`: Guided vessel effect — a minimal path through the clicked points, a thin tube along it grown to the wall by a level set |
| **Extract centerline** — centerline network / tree with radii, from a segment | ✅ | ✅ | `mm_segment::centerlines` (TEASAR, Sato 2000): Centerline section, ends placed by clicking or found; *At most n side branches* keeps the longest, *n pieces* traces that many separate parts; bumps, thin fins, flattened lumens and holes inside a rough segment give no branches; drawn in the slice and 3D views |
| **Cross-section analysis** — diameter and area along a centerline | ✅ | ✅ | `mm_segment::{cross_sections, stenosis}`: area, equivalent / min / max diameter every 0.5 mm; the narrowest section and its narrowing; a diameter plot (a click goes there, the planes turned with the vessel); CSV |
| *(not in Slicer)* **A path along the vessel** — the line all distances count on | ✅ | ✅ | `mm_segment::VesselPath`: to the tip of a branch, from where it leaves its parent, from the start of the centerline, or from another branch's tip. Directions are carried along it without spinning (a rotation-minimising frame), so a view along it neither flips nor turns on a bend. In the graph the mouth of a side branch is shaded: the wider vessel is measured there |
| *(not in Slicer)* **Following a vessel** — the slices go along it | ✅ | ✅ | *Follow* (Centerline section, vessel view): the view most nearly across the vessel becomes its cross-section and stays it; the other two run along the vessel. In the cross-section the wheel, a left drag and the arrow keys go along the vessel instead of through the slices; every slice tool and measurement works there. Tilting the cross-section ends it. Side by side, both scans show the same section, and while the scan in use has no centerline of its own it goes on along the other's, with the vessel view: what is measured along that vessel is in the Centerline section there too, a measurement of either scan is gone to on the plane it was made on, and a change of the placement brings the other scan to it |
| *(not in Slicer)* **The vessel view** — the vessel straightened, and its course stretched out flat | ✅ | ✅ | `polymix_imaging::strip`, `vessel_pane.rs`: *Vessel* in the toolbar or `V` opens a pane under the views, in every layout and side by side. Left: the vessel straightened, start at the left, with its diameters under it on the same axis. Distances across it are true, along it on the centerline only (inside a bend it is stretched; past a dotted line it repeats itself), so there is no ruler in it. Right (*Curved*): its course unrolled, every length true. *Turn* turns the vessel about itself (the course: about the line from its start to its farthest point) and the slices along it while they follow; *across* is how many mm are shown; *Zoom to vessel* shows that many mm of the cross-section. Two scans: *Blended* as the slider has them (or by wipe or toggle, with `T`, as in the slices; side by side, where the slices have no bar for it, the choice is in the pane), or *Both*, scan 1 above scan 2 at the same places, each with its own window and segments (scan 2 where its placement puts it). Settings are kept in projects |
| *(not in Slicer)* **Narrowing and length along the vessel** — between places chosen by hand | ✅ | ✅ | `vessel_marks.rs`: *Narrowing*: click the narrow place in the graph or the vessel view, then one or two normal ones; % by diameter and by area, against their mean or the line between them, equivalent or smallest diameter, each reference averaged over a length if wanted. A reference in the mouth of a branch is refused. *Length*: along the vessel between two places, with the straight distance and the diameters. Points are dragged; the result of the one selected stands over the vessel view's pictures (*As shown* pictures have it too). With a comparison along the same centerline the other lumen's numbers stand beside them. Kept in projects as points of the patient, so a new centerline measures them again; *Copy measurements* as CSV |
| *(not in Slicer)* **Two scans: register by images, segments, centerlines or matched points** — e.g. a cone-beam CT beside a T1 post-contrast MRI | ✅ | ✅ | Volumes → Two scans: open a second scan beside the first (from the Browser tab's images, the same patient's first); each keeps its own segmentation, centerline and views, one over the other (the crosshair stays on the same anatomy) or side by side (§8). Segment the same vessels in both, then Register: `mm_image::register_segments` fits scan 2's segment surface to scan 1's distance map (robust Geman–McClure, coarse-to-fine; parts seen in one scan only are tolerated), rigid by default, Rigid + scale for a CBCT whose magnification is off, from the placement as it is or searching ± mm around it; the surfaces' median distance before → after. *Register by images* needs no segments (`mm_image::ImagePair`): the scan covering less is looked up in the other, a cone-beam field's padding left out, over three resolutions, searching shifts and turns or refining the placement as it is; by *Edges* (normalised gradient fields; the default, best in small fields), *Mutual information* (normalised, what clinical fusion uses for CT with MR), *Bright vessels* (vesselness; a DSA that shows nothing else) or *Correlation* (scans of the same kind). It warns when a different placement fits nearly as well, when little overlaps, and when the measure does not suit the scans. *Match points* fits scan 2 to landmarks marked in both at the crosshair (three or more; the point that disagrees is named). *Try every method* runs all that suit the scans and what is segmented, places scan 2 where independent methods agree (within 5 mm at the field's corners), says when none does, and lists every placement found: click one to see it. All are one undo step. *Register by centerlines* places scan 2 by the two centerlines instead (extract each scan's first), from wherever it lies: for segments clean enough to give the vessels' courses; otherwise clean the meshes in the Mesh tab and use Edit → Register Centerlines there. By hand: turn / shift (and scale) fields about scan 2's centre, the Move tool (drag moves the other scan in a slice view, ⇧ + drag turns it about the crosshair; side by side, either scan's image is dragged under its own crosshair and the other stays; turning needs the plane angle linked, and not linked each stays cut as it is), Undo / Redo, Reset, Centre, Invert. Save / Load as an ITK `.tfm` (fixed: scan 1, as Register writes). Make mesh from scan 2 places its surfaces on scan 1 as registered (names end “· scan 1” / “· scan 2”), so both scans' meshes line up in the Mesh tab, with scan 2's image slices there and meshes sent back; a checkbox keeps them in scan 2's own space instead. Aligning there works too: each mesh knows its scan, and the Mesh tab counts every move, turn and scale made to it (Transform, Align, Point Pairs, Register Centerlines, Align To Target, the 3D mouse; kept through undo and in projects, `scans.txt`), so right-click a mesh of either scan → Send placement to Volumes (scan 2 placed on scan 1 as the meshes lie, undoable in Two scans) or Save placement as .tfm…, as often as wanted. Agents: `segmentation_do two_scans`; `mesh_edit send_placement_to_segmentation` / `save_placement` |
| *(not in Slicer)* **Compare along a centerline** — a second lumen against the centerline's segment, section by section | ✅ | ✅ | `mm_segment::compare`: the same planes cut the other lumen: another segment, the other scan's segment (Two scans, placed as registered), a label map (its own grid, placed by an ITK `.tfm` from Register, either direction) or a mesh (LPS or RAS). Per station: area, equivalent / min / max diameter, wall distance along 36 rays, centroid offset; summary (ends and chosen ranges left out): mean, SD and limits of agreement of test − reference, wall distance by patient direction, each lumen's narrowest. Copy / Save CSV of stations and rays, JSON of the settings; agents: `segmentation_do compare`, `segmentation_compare` |

## 5. Segmentations module, statistics, import and export

| Slicer | Engine | UI | Notes |
|---|---|---|---|
| Export segments as a label map: NIfTI, `.seg.nrrd` with segment names and colours | ✅ | ✅ | Save segmentation…; Slicer and the Browser tab read them back |
| Import a label map / `.seg.nrrd` / NIfTI labels as segments | ✅ | ✅ | Load segmentation…: `.seg.nrrd` (names, colours, status) or NIfTI (names from Polymix's description); another grid is resampled by position (nearest) |
| Export segments as models (STL / OBJ / PLY), closed-surface smoothing | ✅ | 🟡 | Make mesh → Mesh tab (closed, manifold, LPS like Slicer), exported from there |
| **Send to the Mesh tab** (Polymix) | ✅ | ✅ | Selected or every visible segment; arrives through Mesh's import (Append / Replace) |
| Import a model as a segment (voxelise) | ✅ | ✅ | Mesh tab: right-click an object → Send to Volumes; LPS or RAS chosen by overlap, inside by winding number |
| Copy / move segments between segmentations; convert representations | ❌ | ❌ | ⚪ |
| **Segment statistics** — voxel count, volume (mm³, cm³), surface area, mean / SD / min / max / median intensity, centroid, bounding box, Feret diameter, roundness, elongation | ✅ | ✅ | `mm_segment::segment_stats` (surface within 1% on balls); Statistics section with a CSV copy; agents: `segmentation_statistics` |
| Standard terminology (anatomical names and colours) | ❌ | ❌ | ⚪ |

## 6. AI-assisted segmentation (Slicer extensions)

| Slicer extension | Engine | UI | Notes |
|---|---|---|---|
| TotalSegmentator (automatic whole-body, includes vessels on CT) | ❌ | ❌ | ⚪ external model |
| MONAI Auto3DSeg / MONAI Label | ❌ | ❌ | ⚪ external model |
| nnInteractive (segment from clicks, boxes, scribbles) | ❌ | ❌ | ⚪ external model |
| Brain mask / skull stripping (SynthStrip, HD-BET) | ❌ | ❌ | A mask for N4, cropping and editable area; a classic (non-AI) fallback is possible |

## 7. Image preparation — Browser tab

Image → image. Each result is a Derived volume (with where it came from, e.g. "N4 of Series 8")
that the Volumes tab can segment. **Engine** is GUI-free code (`mm-volume` or a new
crate), **UI** the Browser tab. Parked ideas (slice geometry regularization, CT padding, CTA bone
removal, TOF slab correction, skull stripping, …): [future_work.md](future_work.md).

| Tool | Engine | UI | Notes |
|---|---|---|---|
| **N4 bias field correction** — removes MR coil shading; mask (automatic Otsu, or a segment), shrink factor, iterations per level, B-spline control-point spacing, convergence; corrected volume and the bias field | ✅ | ✅ | `mm_image::n4` (Tustison 2010: Wiener histogram sharpening + B-spline fit, levels); automatic head mask; segment as mask ❌ |
| **Denoising** — Gaussian, median, curvature / gradient anisotropic diffusion (edge-preserving), non-local means | ✅ | ✅ | `mm_image::{filter, denoise}`; noise σ estimate shown before / after |
| **Resample** — isotropic or chosen spacing; linear, cubic or windowed-sinc interpolation | ✅ | ✅ | `mm_image::resample` (Catmull-Rom cubic, Lanczos-3 sinc; anti-aliased when shrinking) |
| **Crop** to a box drawn in the views; pad | ✅ | 🟡 | Box by voxel ranges (outlined on the thumbnail) or *Fit to the head*; drawing it in the views ❌ |
| **Reorient** — to standard axes; flip / permute axes when a header is wrong | ✅ | ✅ | `mm_image::grid`: any axis code (RAS, LPS, …), mirror across a patient axis, swap header axes |
| **Registration** — rigid / affine (deformable later) between series of a patient; resample one onto another's grid | ✅ | ✅ | `mm_image::register` (mutual information or correlation, pyramid); ITK `.tfm` for Slicer; deformable ❌ |
| **Subtraction** — post − pre contrast after registration | ✅ | ✅ | The other image is registered (optional) and resampled onto this one's grid |
| **Intensity normalisation** — rescale, percentile clip, z-score, histogram matching | ✅ | ✅ | `mm_image::intensity`; statistics inside the head (optional) |
| **Vessel enhancement** — Frangi / Sato / Jerman vesselness, multi-scale (min / max diameter) | ✅ | ✅ | `mm_image::vessel`; bright or dark vessels |
| **MIP / MinIP slab volumes** | ✅ | ✅ | `mm_image::slab` (sliding, any plane, max / min / mean); as a viewing option (§8) ❌ |
| 4D: choose a time point or echo, average, split | ✅ | ✅ | Every time point of DICOM 4D series is kept; pick / mean / max / min / save each |
| 4D flow MRI velocity fields (phase contrast) | ✅ | ✅ | `mm_image::pc`: velocities, mean / peak speed, magnitude-weighted angiogram (VENC, phase range guessed, per-axis flip); flow through a plane ❌ |
| **Save derived volumes** (NIfTI / NRRD) | ✅ | ✅ | `mm_volume::write::nifti` (u8 / i16 / f32); saved to `<data dir>/volume/derived`, listed as *Derived images* |
| De-identified export (identifiers stripped, optional defacing) | ✅ | ✅ | `mm_volume::deid`: DICOM PS3.15 basic profile subset (UIDs replaced, dates shiftable, private tags dropped, screenshots skipped), NIfTI / Analyze / NRRD / MetaImage free text cleared, files named after the label; defacing ❌ |

## 8. Viewer features — Browser and Volumes tabs (`polymix-imaging`)

| Feature | Status | Notes |
|---|---|---|
| Before / after comparison (toggle or split view) | ✅ | Compare with (Browser's viewer) / Overlay (Volumes): wipe with a divider, or toggle (T) |
| Two volumes overlaid: foreground over background, opacity, colour map | ✅ | `layers::Fusion`: resampled by position onto the shown grid; window, colour map, opacity |
| A fader between two scans | ✅ | Volumes with two scans: the other scan, sampled where its placement puts each pixel (`layers::Placed`; black past its edge, so the far end shows it alone), blended over the one in the views; a short slider in the bottom left corner of each view slides from scan 1 alone to scan 2 alone (drag, click, wheel; double-click: half and half; T: one end, then the other). Wipe and Toggle work too. The 3D view fades with it: the other scan, where it is placed, seen by the same camera, each with its own segments (`render3d::Over`) |
| Two scans side by side, linked | ✅ | Volumes with two scans: **Side by side** in the toolbar, or `B`. *Plane* (A, S or C, one of both scans), *Plane + 3D*, or all three planes in *Columns* or *Rows*; scan 1 is at the left or above, and a double-click makes a plane large and small again. The scan in use has a yellow strip: click a view, or a name in the toolbar, to use the other; nothing moves by it. **Linked ▾**: position and scroll, zoom and pan, plane angle and slab, and (off at first) window, each on its own. The scans are linked through scan 2's placement, so both show the same planes of the same anatomy at the same size; in 2D the scan in use shows its own slices and the other is resliced to them. `L` unlinks and links; held down, only the scan moved moves. How far apart that leaves them is said (“3.2 mm apart ▾”) and kept until *Align again*, or *Use as placement*. The pointer's place is a small cross in the other scan, where the slice (the thicker scan's) or slab shown holds it, and that scan's value is in the status bar too. Where a scan ends before the plane, its view says how far off it is. While one scan is moved, a thick slab of the other is drawn with half the pixels, and in full 0.15 s after. The layout, the links and the distance are kept in projects; agents: `two_scans` (`polymix-segmentation/src/pair.rs`) |
| Window presets (CT brain / bone / angio; MR automatic) and colour maps | ✅ | Window ▾ (automatic, file, full range, six CT windows); grey, hot, rainbow, viridis and single hues |
| Histogram while the window / level is dragged | ✅ | `polymix_imaging::histogram`: bottom left of the view, log counts, the window's ends and ramp; volume in slice views, the slice in the thumbnail |
| Thick-slab MIP in the slice views | ✅ | MIP / MinIP / mean over a thickness in mm, on grid and oblique planes |
| Oblique reslicing: rotate a plane, plane along a vessel | ✅ | ⌥ + drag turns the other two planes about a view; Straighten; the planes turned with a vessel at a centerline section. Every slice tool (Paint, Draw, Scissors, Level tracing, Threshold's local histogram, Engrave) and the measurements work on a turned plane, on the voxels it passes through (`polymix-segmentation/src/planar.rs`) |
| MPR as in Visage 7 | ✅ | Volumes: **2D / MPR** in the toolbar, in the bar under each view, or `M`. Coloured view frames and scout lines (blue axial, green coronal, red sagittal): drag the crossing or a line to move planes, a dot to turn them, a triangle for the slab; arrows show which way each view looks. *2D* puts the stock views back (planes, thin slices, and the zoom and pan of before); ⟲ (`R`) straightens only the planes (`polymix_imaging::mpr`). One slab thickness for the three views |
| Layouts: one view, 1 × 3, 2 × 2; maximise a view | ✅ | Four-up, 3D over the three planes, three planes in a row; double-click fills the view area with a view and back |
| A vessel straightened (lumen view), its course (curved view), cross-sections along it | ✅ | §4: *Vessel* or `V`. Drawn with the slices' colours, slab, second scan and segments |
| A viewer in the Browser tab (for preparing images) | ✅ | *Viewer*: three planes under the browser with the same controls and Compare with |
| Measurements and annotations in the views, as in Visage 7 | ✅ | *Measure ▾* and five buttons in the toolbar: distance, perpendicular, vertical, ratio; angle, angle of two lines, Cobb's (a chain of lines); circular, elliptic, freehand, point, spherical and 3D freehand ROIs (area or volume, mean ± SD, min, max); arrow, text and circle annotations. Drag or click to draw; drag an end to change; click one to select it and Backspace to delete it; right-click for *Show on all slices*, *Set size as default*, text, copy, delete. Kept in projects; agents have them too. Not taken over: Calibrate (volumes have a scale), spine labelling, balloon contours |
| Everything over the images shown or hidden (Visage's Toggle All) | ✅ | **Space** or *Info* in the toolbar: names, position, window, directions, crosshair, MPR lines, measurements, matched points, centerline, opacity slider |
| Values along a distance, as graphs | ✅ | Right-click a distance → its graph (or the graph button in Measurements): one graph per image shown, at the same places, over one axis in mm; pointing at one marks the place in the slices, a click goes there. *Width at a level* only when ticked: background, structure and percentage are typed. Copy values; agents: `segmentation_profile` |
| A click in the 3D view brings the slices there | ✅ | `pick3d`: Surface the surface, MIP the brightest voxel, Volume the first structure that stands out from the haze before it (a vessel in tissue that touches it) and gives a fair share of the pixel, but a body apart in front of it when that gives more than three times its light; a shown segment before the image; the other scan where it shows more, its surface at its own threshold. Not while a tool uses the click, nor the click that closes a menu. *Planes*: the slice planes outlined and the crosshair (hollow while something hides it) |
| The 3D view cropped by a box, a slab or a slice's plane | ✅ | *Crop ▾* in the 3D view: a box (dots on its sides, or size and centre typed; along the grid or the slice planes) and one cut that follows a slice: only its slab, or one side hidden. Image, segments and the second scan are cut at the same place (a box around a small scan cuts a larger one over it), cut surfaces closed; 3D clicks, Paint, Erase and Scissors reach only what is left. The data stay whole; kept in projects |
| Names of the images in the views' top left corner | ✅ | One line each, brighter as more of it shows; masked by Hide identifiers |
| Pictures of a view, or of all of them | ✅ | The camera in the toolbar (which view, *As shown* or *Image alone*, *Save*, *Copy*, *Save as…*), a camera on each view in Volumes (the vessel view's in its bar), or **P** over a view (over none: all of them) and **Shift+P** to copy. The view as it is on the screen, at the screen's resolution, without its buttons, sliders and handles (of a distance's graph, only its marks on the line); one scan's view or both scans side by side; the vessel view, without its bar, while it shows a vessel. *Image alone* leaves out everything over the image but the segments and the overlay; of the vessel view's graph the diameters and their scale stay, without the place and the measurements. Saved as PNG in *Polymix pictures* in the folder of the image (all views side by side: scan 1's; the vessel: that of the scan whose centerline it is), numbered and never over another file; an image without a folder asks where. Hide identifiers covers the names and the texts typed at measurements; the image's own pixels are not looked at. Agents: `picture` |

## 9. After segmentation — Mesh tab

| Feature | Status | Notes |
|---|---|---|
| Receive segment meshes (`MeshWorkspace::add_meshes`) | ✅ | Through the import prompts |
| Image slices in the Mesh 3D view, to check the surface against the image | ✅ | View → Image slices: the Volumes tab's image through its crosshair (or placed by sliders), LPS or RAS |
| Mesh → segment (voxelise; round trip for fixes) | ✅ | Right-click an object → Send to Volumes |
| Aneurysm morphology: neck width, dome height, aspect and size ratios | ❌ | ⚪ on surface + centerline |
| Smoothing, remeshing, trim branch, flow extensions, centerline, CFD check | ✅ | See [feature_parity.md](feature_parity.md) |

---

## Suggested order (vessel segmentation → CFD mesh)

1. Foundations: segment list, labels drawn in the slice and 3D views, undo / redo, masking
   (editable area, intensity range, overwrite modes); source volume picker.
2. Threshold (preview, automatic), Islands, Paint / Erase (sphere brush), Local threshold and
   Flood filling. In Browser: N4, crop, resample, saving derived volumes, and a viewer to
   compare before and after.
3. Make mesh → Mesh tab; save `.seg.nrrd` / NIfTI.
4. Margin, Smoothing, Logical operators, Scissors, Hollow; thick-slab MIP in the views.
5. Grow from seeds, Fill between slices, Level tracing, Draw.
6. Vessel tools: vesselness, level set, draw tube, centerline; registration and subtraction.
7. Statistics, Mask volume, import of label maps and models, the remaining extra effects,
   denoising, AI.

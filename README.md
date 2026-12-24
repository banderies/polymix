# Polymix

An open-source mesh editor in the spirit of Autodesk Meshmixer, written in Rust and aimed at
cleaning up medical segmentations (e.g. cerebral vessels from 3D Slicer) for CFD.

* Native and GPU-rendered (wgpu/Metal); stays interactive on multi-million-triangle meshes,
  and all heavy operations run in the background with live previews.
* Meshmixer-style workflow, panels and hotkeys (brush/lasso selection, Inspector, Remesh,
  Reduce, Smooth, Erase & Fill, Plane Cut, Make Solid, Transform, Sculpt, Space hotbox…).
* Vessel / CFD tools Meshmixer never had: square branch trimming, flow extensions, centerline
  with branch lengths and diameters, CFD readiness check (incl. self-intersections), deviation
  analysis against the original segmentation, and named boundary patches with multi-solid STL
  export.

> **Not a medical device.** Polymix is research software. It is not cleared or approved for
> clinical use and must not be used for diagnosis, treatment planning or any other clinical
> decision. Check every result yourself.

## Download

**[Polymix for macOS (Apple Silicon)](https://github.com/banderies/polymix/releases/latest/download/Polymix-macos-arm64.zip)**:
the latest build. Earlier versions and release notes are under
[Releases](https://github.com/banderies/polymix/releases).

Unzip it and move `Polymix.app` to Applications. It needs macOS 11 or later on an Apple
Silicon Mac; on anything else, build it from source (see [Build & run](#build--run)).

The app is not signed with an Apple Developer ID, so macOS blocks it the first time: open it
once, then go to System Settings → Privacy & Security and click **Open Anyway**. Or, in
Terminal:

```sh
xattr -dr com.apple.quarantine /Applications/Polymix.app
```

## Workspaces

Polymix's workspaces are tabs at the top of the window (⌘1 to ⌘5):

- **Browser**: find, organise and preview medical images (DICOM, NIfTI, NRRD, …) in a folder.
- **Viewer**: several scans at once in a grid of windows, linked, laid over each other and registered.
- **Volumes**: view, measure, segment and register the image selected in Browser, in three planes and in 3D, with
  3D Slicer's Segment Editor tools; segments go to Mesh as surfaces.
- **Mesh**: the mesh editor described below.
- **Assembly**: parts sent from Mesh, joined and posed ([docs/assemble.md](docs/assemble.md)).

**Browser** (*Add folder…*): Polymix looks through the folder and everything under it,
recognising files by their contents rather than their names (DICOM files often have none), and
skips tool folders (virtual environments, version control). It lists:

- **DICOM** organised like 3D Slicer's DICOM browser: Patient → Study (date, description,
  accession) → Series, with a series split into volumes where it mixes orientations, echoes or
  sizes; localizers, derived images (reformats, projections, maps) and non-image objects
  (screenshots, reports) are marked. Enhanced multi-frame files work, and every common pixel
  compression (JPEG baseline and lossless, JPEG-LS, JPEG 2000, RLE, deflate), all in Rust.
- **NIfTI** (`.nii`, `.nii.gz`, NIfTI-2), **Analyze** (`.hdr` + `.img`), **NRRD** (including
  Slicer `.seg.nrrd` segmentations), **MetaImage** (`.mha`, `.mhd`), **FreeSurfer MGH / MGZ**,
  multi-page **TIFF** and folders of 2D images (JPEG, PNG, BMP, TIFF slices), by folder,
  marked as image, label map, segmentation, vector field or time series.
- What it recognised but cannot read yet (MINC, Imaris, MRC, …), what failed, and what it
  skipped.

**List** / **Thumbnails** in the toolbar chooses how the images under each study and folder are
shown: as rows, or as cards with a slice each. On a card, **left drag** up and down scrolls
through its slices (a clip's frames); the **wheel** does too on the selected card, and scrolls
the page over the others. The choice is remembered.

Select a series or file for its header (grouped: patient, study, series, equipment,
acquisition, geometry, pixel) and a slice in the radiological convention. Warnings flag
missing or uneven slices, gantry tilt, missing orientation and pixel formats not viewable yet.
**Hide identifiers** masks names, IDs, birth dates and accession numbers, including inside
file names. Folders are remembered and rescans only read changed files. Images and folders
can also be opened from the Finder (*Open With → Polymix*, or dropped on the Dock icon).

*Prepare image* (under the slice) works on the selected image in the background: N4 bias
correction, denoising, resampling, crop / pad, reorientation and header fixes, registration to
another scan (rigid / affine, saved with a `.tfm` for 3D Slicer), subtraction, intensity
normalisation, vessel enhancement (Frangi / Sato / Jerman), MIP / MinIP slabs, 4D time points,
phase-contrast velocities, and de-identified copies for sharing. Results are saved as NIfTI
images under *Derived images* and can be segmented like any other image. *Viewer* shows the
selected image in three planes under the browser; *Compare with* puts another image over it
or beside it (blend, a wipe with a divider, or toggle with T), e.g. before and after N4.

**Viewer** works like Visage 7's viewers: 1 to 16 windows (the grid button, or **1**, **2**, **3**,
**4**, **6**, **8**, **9**), each with any image in any plane (**A**, **S**, **C**; at first the
plane the image was made in).

- **Studies** (**N**) opens the study browser, a pop-up with the patient's studies as thumbnails.
  Drag an image into a window to replace what is there; drop it on the *name* in the top left
  corner to lay it over that image, with an opacity slider. Double-click shows it in the active
  window. A window's name can be dragged too: two windows change places.
- **Hang** fills the windows: a study's series in order, the newest study with the one before it,
  one image in three planes, or an arrangement of your own (*Keep this arrangement…*).
- **Linked**: windows of the same plane scroll together by the position in the patient, whatever
  their slices; a click brings every window to that point. Hold **⇧** (or **L**) to move one window
  alone: it stays that far from the others until *Together*, or *Use as placement*. **L** links or
  unlinks a window. Zoom and pan are linked too, window / level if you want.
- **Register** (**R**; there by itself with an overlay): *Register* this scan *to* that one. The
  reference, with every window that shows it, never moves; with an overlay it is the image
  underneath unless you choose otherwise. *Automatic* works by the images, *Move* by hand. The other
  series of the moved scan's examination go along (same DICOM frame of reference) unless you untick
  that. Windows say *≈ not registered* where two scans lie only as their scanners put them.
  Placements last until Polymix quits: *More ▾ → Save transform…* keeps one as a `.tfm`. *Open both in
  Volumes* registers by surfaces or centerlines instead, and the result can be taken back.

**Volumes** shows the image selected in Browser: axial, sagittal and coronal planes with
a shared crosshair, and a 3D view (maximum intensity projection, volume rendering, or the
surface above a threshold). Segments are drawn over the image and as surfaces in 3D. The
effects follow 3D Slicer's Segment Editor (keys too: 1–0 / ⇧1–⇧0 effects, ` the one
before, i intensity masking, q / w segments): Threshold (eleven automatic methods, or the
range from a box, circle or line dragged over the structure), Paint and Erase, Draw, Level
tracing, Scissors, Islands, Margin, Hollow, Smoothing (median, opening, closing, Gaussian,
joint), Logical operators, Grow from seeds, Watershed, Fill between slices, Flood fill, Fast
marching, Draw tube, Surface cut, Mask volume and Split volume, with Slicer's masking rules
(editable area, intensity range, which segments may be overwritten) and undo. For vessels:
*Level set* grows a rough segment to the vessel wall (on the threshold range, or following a
vesselness overlay), *Guided vessel* segments a vessel through points clicked along it, and
*Centerline* gives the segment's centerline tree (with at most as many side branches as you
allow, the longest) with the diameter along each branch, its
narrowest section (a click there turns the planes across and along the vessel) and a CSV of
the cross-sections. *Follow* takes the slices along the vessel, one of them always across it. *Vessel*
(V) shows it straightened, with its diameters under it and its course stretched out flat beside it,
for one scan or both; narrowing and length are measured between places you click. *Compare along the centerline* cuts another lumen with the same planes and
gives the differences station by station: a repeat or second operator's saved segmentation,
another scan's (say MRI against cone-beam CT) placed by its registration's `.tfm`, or a mesh
(Make mesh's surface against its mask). It reports bias and limits of agreement for diameter,
area and wall distance, the wall distance by direction, the narrowest of each, and CSVs of
every station and ray. In the 3D view a click paints, picks an island or a flood-fill seed, or
places a point; ⌘ / Ctrl + drag paints.
*Statistics* measures every segment (volume, surface, intensities, largest diameter,
roundness, elongation; copy as CSV). *Make mesh* sends segments to Mesh as closed surfaces;
*Save* / *Load segmentation* read and write 3D Slicer `.seg.nrrd` and NIfTI label maps; and a
mesh comes back as a segment from Mesh (right-click an object → *Send to Volumes*).

The image tabs share their display: window presets (CT and automatic), colour maps, thick
slabs (MIP, MinIP, mean), layouts (four-up, 3D over the planes, planes in a row), *Overlay*
(another image over this one, with an opacity slider in the views' bottom left corner), and oblique
planes (**⌥ + drag** in a view turns the other two; *Straighten* puts them back).

**Measure ▾** (and the pictures beside it) has Visage's tools for the slice views: distances
(plain, perpendicular, vertical, ratio), angles (three points, two lines, Cobb's), regions of
interest (circle, ellipse, freehand, point, sphere, 3D freehand: area or volume, mean ± SD, min,
max), and arrows, texts and circles. Drag to draw one (or click its points), drag its ends to change
it, click it and press Backspace to delete it, right-click it for the rest. The graph of a distance
(right-click it, or the graph button in the list of measurements) shows the values along it, one
graph per image shown; the width at a level of your choice is measured when you tick it.

The views name the images they show in their top left corner. **Space** (or *Info* in the toolbar)
hides everything over the images (names, positions, crosshair, measurements, slider) and brings it
back.

**P** saves a picture of the view under the pointer, or of all the views when it is over none;
**Shift+P** copies it. The camera in the toolbar has the choices (which view, *As shown* or *Image
alone*, *Save as…*), and each view in Volumes has a camera of its own. Pictures leave out buttons
and handles and go into *Polymix pictures* in the folder of the image, never over another file.
With *Hide identifiers* on, names stay covered in them.

*MPR* in the Volumes tab (the toolbar, the bar under each view, or **M**) works as in
Visage: each view has a coloured frame and shows the other two planes as lines in their colours.
Drag where the lines cross to move both planes, a line to move its plane, a **dot** to turn them,
or a **triangle** to open a slab (MIP, MinIP or average). Every segmentation tool works on the
turned planes; while one has the left button only the dots and triangles are handles. **2D** (or
M again) puts the stock views back, with the zoom and pan from before; ⟲ (or **R**) only
straightens the planes. The bar under each view also sets the window, slab thickness and zoom.

In the Mesh tab, View → *Image slices* shows the Volumes tab's image as three planes among the
meshes, to check a surface against the image.

Every image view uses the same mouse: **left drag** scrolls through slices, **right drag**
pans, **middle drag** zooms, **left + right drag** sets window / level, the **wheel** scrolls
slices (⌘ + wheel zooms) and a **click** moves the crosshair. While the window / level is
dragged, a histogram in the bottom left of the view shows the image's values with the window
over them. In the Volumes tab a **double-click** makes a view fill the view area, and
another brings the four views back (**Fit** resets zoom and pan, **Auto** the window); in the
Browser tab's thumbnail a double-click resets. In the 3D view, left drag rotates (left + right
drag sets the window there too), and a click brings the slices to what is seen there, unless a
tool uses the click. *Planes* outlines the slices in it, and *Crop ▾* shows only what is in a box
(typed, or by the dots on its sides), in the slab of a slice view, or on one side of a slice; the
image itself stays whole.

Each workspace is independent: if one runs into an internal error it stops on its own (its
tab shows what happened, with a Restart button and a log in the data folder) and the
others keep working. Dropped files go to the workspace that opens them (meshes and
`.polymix` projects to Mesh, images and folders to Browser).

## Agent access (MCP)

AI agents such as Claude Code can work with the open session over the [Model Context
Protocol](https://modelcontextprotocol.io). They can read the mesh scene with per-object
statistics and the selection, the image catalog and headers, the segmentation, the log, a
screenshot and the panels on screen, and every tool's state (a stent's picked ends, a
measurement, a preview's checks) as data. If you allow changes, they can also select, edit,
run tools (typed settings such as Remesh's edge length, a tool's actions such as placing a
stent's ends, clicks on the model, or any panel's buttons and sliders), segment images
(threshold, paint, islands, margin, … and make meshes), prepare images, undo, and open and
export files. Use it to debug Polymix or to have an
agent help with the data on screen. To turn it on, click **Agents** at the right of the tab
bar, tick *Let AI agents read this session* (and *Let agents make changes* if you want them
to), then press **Add to Claude Code**.

The server listens on this computer only and needs a token. Every change an agent makes is an
undo step labelled "Agent: …". Patient identifiers are always masked for agents and dates are
cut to the year. Tools, privacy rules and design: [docs/agent_access.md](docs/agent_access.md).

## Build & run

Requires Rust (<https://rustup.rs>).

```sh
cargo run -p polymix --release                 # start the app
cargo run -p polymix --release -- vessel.stl   # open a file directly
scripts/make_app.sh                            # build dist/Polymix.app (double-clickable)
scripts/release.sh                             # build it and publish it as a GitHub release
cargo test --workspace --release               # run the test suite
scripts/prune_target.py                        # delete old builds from target/ (--dry-run to look first)
git config core.hooksPath .githooks            # once per clone: prune target/ after every commit
```

Cargo never deletes old builds, so `target/` grows by gigabytes a day. `prune_target.py` keeps
the newest binary of each target, everything those binaries and the last day's builds were made
from, and nothing else; rebuilds stay as fast as before. `make_app.sh` runs it after its build,
and with the hook above every commit runs it in the background (log in `target/prune.log`).

Synthetic test meshes (a messy branching vessel with an aneurysm, holes and floating
fragments, plus a 1.3M-triangle sphere):

```sh
cargo run -p polymix --example gen_test_meshes --release -- test_meshes
```

## Typical vessel → CFD workflow

1. **Import** the segmentation (STL/OBJ/PLY/OFF/3MF; drag & drop works). As in Meshmixer,
   *Preferences → File → Flip Z-Y axis on import/export* (on by default) turns Z-up files
   (scanner / RAS, most CAD) upright in the Y-up view and turns them back on export, so the
   exported file keeps its original coordinates. With the flip off, view Z-up data with
   *View → Up axis → Z up*. Optionally *Edit → Duplicate object* first to keep the original
   for a later deviation check.
2. **Analysis → Inspector** (`I`): click markers to fix individual holes / non-manifold
   vertices / floating parts, or **Auto Repair All** (`Q`). Fill mode Minimal / Flat / Smooth.
3. Remove unwanted pieces: **Edit → Separate Shells** (`Shift+Y`), or **Select** (`S`), paint
   or lasso the region, then `X` (Discard) or `F` (Erase & Fill: delete and fill smoothly).
4. **Smooth**: select a bumpy region and press `Cmd+F` (Max Smoothness fairs it into its
   surroundings), smooth the whole model (Shape Preserving, volume-preserving), or use the
   *Robust smooth* sculpt brush.
5. **Vessel → Trim branch**: click a branch where an inlet/outlet should be. It is cut
   perpendicular to the vessel axis (only that branch) and capped; caps become patches named
   `outlet_N`. **Plane Cut** is available for general cuts (drag a line; Shift+click a vessel to
   cut it square; the red half is removed).
6. **Vessel → Flow extensions**: extrude straight, optionally circular extensions (length in
   diameters or mm) from the selected ends, or size each by hand (*Set by hand*: a diameter and
   length in mm per end, e.g. to fit a hose, tapering to it from the opening over a set
   length, then straight, optionally with a barb for the hose to grip: its width on top of
   the diameter and how far back from the end it sits are set; for a model you will thicken,
   add the barb in Thicken instead), either square to each cut or on along the vessel (a line
   fitted to its centerline over the last few diameters inside the end, so a slanted cut still
   runs straight on), and any end aimed by hand by dragging the tip of its arrow; caps keep
   their patch names, and each extension's wall becomes a patch of its own (`extension_N`),
   apart from the vessel wall.
7. **Edit → Remesh** (`R`) for uniform, well-shaped triangles. **Make Solid** rebuilds a
   guaranteed closed, manifold, non-self-intersecting surface when the input is messy.
8. **Vessel → Check for CFD**: watertight, manifold, single shell, outward orientation,
   self-intersections, triangle quality, patches — each with a one-click fix.
9. **Vessel → Boundary patches**: name wall/inlet/outlets (or *Auto-name*: largest cap =
   inlet) and export a multi-solid ASCII STL (OpenFOAM `snappyHexMesh`, Fluent, CFX,
   SimVascular) or one STL per patch. Plain export: **Export** (`Cmd+E`).

Treatment variants: **Vessel → Virtual stent** places a stent between two clicked
cross-sections (or two *Measure → Vessel diameter* rings) and reshapes the vessel around it:
diameter and length (centred on the two ends along the stent's own axis), *Straightness*
(follow the centerline ↔ the smoothest G0 / G1 / G2 path between the ends), *Stiffness* (how
far narrower wall opens to the stent; wider wall is left alone), *End blend* (for each end), and *Covered*
(the lumen becomes the stent's tube: dilated stretches narrowed, side branches sealed off).
Previewed live; kept in place or as a copy. Details and limits:
[docs/virtual_stenting.md](docs/virtual_stenting.md).

Printed flow models: cut the inlets and outlets square (**Vessel → Trim branch**, or Plane
Cut), then **Vessel → Thicken into a shell** (also **Edit → Thicken**): a wall of the given
thickness (e.g. 2 mm) grown outward (the lumen keeps its shape), inward or centred, the cut
ends kept open with flat rims. The new side comes from a distance field, so it never folds
into itself at a bifurcation or a tight bend as moving the surface along its normals would,
and the result is a closed, manifold wall ready to print. For a hose pushed over a flow
extension's end (extended open, uncapped), tick that end under *Barbs*: a barb of the width
(on top of the wall's outside diameter) and setback from the rim you set is joined to the
wall's outside by an exact boolean, so its crest and back face stay sharp, and the lumen
keeps its shape.

To set the print on a bench, **Edit → Stand** (also under Vessel) adds a base under the model
and legs holding it up off it: drag a line under the model (seen from the side) to put the
base's top there, or size and place it in the panel (rounded rectangle or ellipse, fit to the
model); click the model to add a leg and drag its root or foot to move it. Each leg is a
column with a broad flared root and foot (column, root and foot diameters per leg). The root
is draped over the surface and sunk only part way into the wall, stopping well short of the
next surface below, so uniting the stand changes only the model's outer surface: a hollow
vessel's lumen is left exactly as it was. Legs that would cut into the model (rooted in a
crotch, or running into another branch) are flagged and not made.

To listen to a stenosis with a contact microphone, **Edit → Mic Pad** (also under Vessel)
adds a flat-topped pad standing off the wall: click the model where it goes and its line (the
pad's length) is drawn on the wall, along the vessel; drag the line's ends to turn it about
that point, or drag the point to move it. The panel sets the base's length and width (the
most the pad joins the wall over), the height up to the flat top and a draft angle that
leans the sides out, so the top is wider than the base (its size is shown). The pad joins
the wall only where it faces the pad: where the wall turns away more steeply than the
contact slope (45° by default; past a vessel's crown), the base is cut back and the pad's
sides lean out from there to the top, so a square pad on a narrow vessel is a wedge rather
than a block wrapped round it. Under that contact the pad goes straight down into the wall,
its underside following the surface and stopping well short of the next surface below, as a
Stand leg's root does: the lumen is untouched. Pads that another branch would lie over, or
whose sides would reach into the wall beside them, are flagged and not made.

Analysis extras: **Centerline** (vessel tree through the centres of the largest spheres inside
the lumen, as VMTK's, with loops around fenestrations; every point and segment is checked to lie
inside the lumen; per-branch length and inscribed diameters, CSV / VTK export for
ParaView/VMTK), **Measure** (cross-section equivalent diameter, distances), **Deviation**
(signed distance to a reference with colour map, mean/RMS/95th percentile/Hausdorff — handy for
reporting how much a cleanup changed the geometry), **Units/Dimensions**.

**Registering two scans.** Volumes → *Two scans* → *Try every method* places one scan on another by every means that suits
them and says which agree: by the images themselves (edges, mutual information, bright vessels,
correlation; nothing needs segmenting), by centerlines and by segments. Each can be run alone, or
scan 2 placed by matched points. Check the result with the opacity slider: a computed match is a proposal.

**By their vessels alone.** Two scans may share nothing but the vessels, as a T1
post-contrast MRI and a cone-beam CT made from DSA share the dural venous sinuses. Segment them in
both (Volumes → *Two scans*), then either extract a centerline in each and press *Register by
centerlines* there, or make meshes, clean them, and use *Edit → Register Centerlines* in Mesh and
send the placement back. Neither needs a start or picked points. What speaks against a match is
said: a lone, evenly curved vessel (the sagittal sinus alone) fits in more places than one.
By hand, hold `M` (or a 3D mouse button) and move the object with the 3D mouse.

Work queue: [docs/ROADMAP.md](docs/ROADMAP.md) · Meshmixer parity status: [docs/feature_parity.md](docs/feature_parity.md).

## Navigation & hotkeys

| Action | Mouse / key |
|---|---|
| Tumble (free trackball in every direction; *View → Free rotation* off = turntable) | Shift + middle-drag (Fusion 360 mode), right-drag, or Alt + left-drag |
| Pan | Middle-drag, Shift + right-drag, or Alt + Shift + left-drag; the point you grab follows the cursor exactly (off the model, the object's centre of mass does) |
| Zoom | Scroll / pinch, Alt + right-drag (Meshmixer mode), or Alt + Cmd + left-drag. The wheel heads for the point under the cursor (or the centre of the view), each step a fraction of the distance to it, so it slows near the surface and never zooms through the model; speed and both choices in *Preferences → General → Scroll zoom* |
| Navigation scheme | *View → Navigation*: Fusion 360 (default) or Meshmixer, as in Meshmixer's preferences, or Custom: *Preferences → General → Mouse buttons* sets Orbit / Pan / Zoom for each middle and right drag (plain, Shift, Alt) |
| Brush size / strength (Select, Sculpt) | Shift + scroll (or Control / Option / Command: *Preferences → General → Brush size scroll*), Cmd + middle-drag or `[` `]` / Cmd + right-drag (a plain right-drag always navigates) |
| `S` | Opens Select with nothing selected (accepting the open tool, e.g. Erase & Fill) |
| 3D mouse (3Dconnexion SpaceMouse, macOS) | Move the cap the way you want the model to move; Menu button = Hotbox, Fit = focus. Pan and zoom are measured at the centre of rotation and slow down as you close in on it (*Up close* speed). Hold `M` (or a button set to *Hold to move the object*) and the cap moves the active object instead of the view; Esc puts it back. Settings and a live readout under *View → 3D mouse…*; needs the 3DxWare driver |
| Fit / wireframe / hotbox | `F` or the *Fit* button beside the view cube (frames the visible objects) / `W` / `Space` |
| Select / Inspector / Transform | `S` / `I` / `T` |
| Accept / Cancel / Undo / Redo | `Enter` / `Esc` / `Cmd+Z` / `Shift+Cmd+Z` |
| Switching tools | Opening another tool (hotkey, palette, menu) accepts the current one, as in Meshmixer; only `Esc` / Cancel discards |
| With a selection | `T` transform the selected faces, `Shift+T` soft transform, `X` discard, `F` erase & fill, `D` extrude, `Cmd+D` offset, `R` remesh, `Shift+R` reduce, `Cmd+F` smooth, `B` smooth boundary, `Y` separate, `Cmd+B` bridge, `E` connected, `I` invert, `G` groups, `O` optimise boundary, `<` `>` shrink/grow, `[` `]` brush size, `S` clear selection |
| Select tool | Drag on the model: paint · Drag from the background: lasso (closed loop selects inside) or laser cut (open curve selects the smaller side, through the model) · Double-click a triangle at an open edge: select the ring around that hole (then `F` to erase & fill it cleanly; with the rings of two holes selected, `F` lofts them together with a tube: Minimal / Straight / Smooth, G0 / G1 / G2 at each end, Round, Fair, Along the axis (the tube follows a curve joining the vessels' axes, its cross-section morphing without pinching), Context per end (how far back along each vessel the tube takes its direction from), Follow the vessel centerlines, Blend (tidy ragged openings and smooth the join into the vessels), Remesh the join; Vessel → Bridge boundaries previews the tube live before Join) · Double-click elsewhere: connected part · Shift: deselect |

Shading: *View → Sharp edges* (on by default) keeps hard corners on CAD parts crisp: edges
that bend more than the crease angle (default 40°) are shaded sharp, so flat faces render flat.
Smooth organic surfaces such as segmentations are unaffected; turn it off to smooth everything.

## Tools

| Category | Tools |
|---|---|
| Select | Sphere brush (fixed size on the model), lasso and laser lasso (through or visible only), hole-border ring, grow/shrink, connected, invert, groups, optimise boundary · Discard, Erase & Fill, Extrude / Offset, Separate, Duplicate, Flip normals, face groups · Smooth, Remesh, Reduce on the selection |
| Sculpt | Robust smooth, Smooth, Inflate, Flatten, Drag, the draw and pinch brushes and the rest of Meshmixer's set; spacing, brush textures turned with the stroke, a screen stencil; symmetry across any plane; Stamp (a library of shapes, icons and text for labelling prints, plus your own) |
| Edit | Transform (gizmo + numeric, local / world frame, sizes, snapping, centre, drop to ground, principal axes; Face Transform on a selection), Align (picked face to ground / origin / another surface), Plane Cut, Mirror, Make Solid (colours from vertices or the texture), Remesh, Reduce, Smooth, Offset / Hollow (with escape holes), Thicken (a shell with open ends), Boolean (union/difference/intersection; exact or volumetric), Add Tube, Stand (a base and legs to display a print), Mic Pad (a flat pad off the wall for a contact microphone), Fit Primitive (`P` in Select; an adjust gizmo), Create Pivot (incl. from the last tool, symmetric, linked to the target, pivot-to-pivot Align), Align / Attract To Target, Bridge, Separate Shells, Combine, Duplicate, Flip normals |
| Vessel | Trim branch, Flow extensions, Cap open ends, Thicken into a shell, Stand, Mic Pad, Measure diameter, Centerline, Virtual stent, Boundary patches / CFD export, Check for CFD |
| Analysis | Inspector, Measure (distance, thickness, gaps, cylinder fit, vessel diameter, snapping), Mesh Query (normals, quality, curvature), Units / Dimensions (incl. scale from measurements), Clearance, Check for CFD, Deviation; centre of mass in the statistics |
| View & files | Textures (OBJ `vt` and `map_Kd`, or right-click → Texture…), UV checker, X-ray, grid size, image slices from the Volumes tab; Import reference (a see-through guide), Import parts folder, export one file per region or per object |

## Project layout

| Crate | Contents |
|---|---|
| `mm-core` | Dynamic triangle mesh (edge split/flip/collapse, vertex split), BVH, selections, topology, self-intersection test, primitives |
| `mm-io` | STL (binary/ASCII), OBJ, PLY, OFF, 3MF readers and writers |
| `mm-remesh` | Isotropic remeshing (feature/boundary preserving, region), quadric-error reduction |
| `mm-repair` | Hole filling (minimal/flat/smooth, Liepa), Laplacian/Taubin smoothing, thin-plate fairing, Inspector auto-repair |
| `mm-edit` | Plane cut (incl. local vessel cuts), caps, flow extensions, extrude, offset, bridge, mirror, transforms |
| `mm-solid` | Fast winding numbers, sparse narrow-band SDF, manifold surface extraction (Make Solid), offsets, SDF booleans |
| `polymix` | The application (egui + wgpu), centerline extraction, CFD tools |

Polymix's algorithms are independent implementations of published methods (references in the source).

## Funding

Polymix was developed with support from the National Institute of Biomedical Imaging and
Bioengineering (NIBIB) of the National Institutes of Health under Award Number T32EB001631.
The content is solely the responsibility of the authors and does not necessarily represent
the official views of the National Institutes of Health.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT),
at your option.

Polymix is not affiliated with or endorsed by Autodesk. Meshmixer is a trademark of
Autodesk, Inc.

# Polymix roadmap

The work queue for reaching (and passing) Meshmixer parity. Items are worked **in order**,
top to bottom; each is ticked in the commit that finishes it. Status and notes for every
Meshmixer feature live in [feature_parity.md](feature_parity.md).

Order: first what every session touches (navigation, input, hotkeys), then the daily
selection → repair workflow, then deformation, analysis, display, files, sculpting, and
modeling extras.

**Out of scope — 3D printing** (modern slicers do this better): Print / printers / printer bed,
Overhangs & supports, Orientation, Layout/Packing, Slicing, Make Slices, Stability, Strength,
Thickness, Export SVG. The Inspector (Analysis) stays — it is done; so do Hollow's escape
holes and Thicken (M18), which printed flow models need.

---

## M1 — Navigation, input and hotkeys

- [x] **M1.1 Navigation modes.** Preference *Fusion 360* (MMB pan, Shift+MMB tumble, wheel zoom;
      the user's Meshmixer setting, default) / *Meshmixer* (RMB or Alt+LMB tumble, Alt+MMB /
      Shift+RMB / Alt+Shift+LMB pan, Alt+RMB and Alt+⌘+LMB zoom). View → Navigation; mapping per
      Meshmixer's hotkeys.pdf (live check pending: Meshmixer was closed).
- [x] **M1.2 3D mouse (3Dconnexion SpaceMouse).** 6-DoF camera navigation (pan/zoom/tumble
      around the view's axes, matching the free-rotation setting), device buttons (Fit, views),
      sensitivity and axis-invert settings; macOS first via the 3Dconnexion driver, with a
      device abstraction for Windows/Linux later. Done on macOS (View → 3D mouse…,
      `polymix --probe-3dmouse` checks the axis mapping on a device); Windows (3DxWare) and
      Linux (spacenavd) backends still to add.
- [x] **M1.3 Brush size on the mouse wheel** in Select/Sculpt where Meshmixer does it (per
      navigation mode), RMB-drag expand/contract of the selection. Wheel (Meshmixer nav) or
      Shift+wheel (Fusion 360 nav); right-drag grows/shrinks by surface distance in Select and
      sets strength in Sculpt.
- [x] **M1.4 Hotkeys.** `A` accept; Alt+←/→ undo/redo; Alt+Shift+←/→ undo/redo skipping tool
      changes; ⌘⇧O object browser; selection: `B` Smooth Boundary, ⌘F Smooth, `Y` Separate,
      `J` Join, `P` Fit Primitive, ⌘B Bridge (bound as the tools land); Remesh/Reduce in-tool
      D/F density ±10, T adaptive, G preserve groups. Done except `P` (M4.6).
- [x] **M1.5 View commands.** Recenter at cursor (Alt+click / View menu), Previous/Next view (⌘[ ⌘]),
      Show grid.

## M2 — Selection

- [x] **M2.1 Smooth Boundary** (Smoothness, Preserve Shape, Iterations, Border Rings, Preserve
      Mesh Boundary, Preserve Group Borders, Create New Groups).
- [x] **M2.2 Erase & Fill parity**: Flat Minimal / Flat Remeshed / Smooth MVC, Refine, Smooth,
      Scale, Bulge, Create New Groups.
- [x] **M2.3 Modify menu**: Select Visible, Expand to Same Groups (non-connected).
- [x] **M2.4 Brush modes**: Sphere / SphereDisc / Unwrap (geodesic) brush; Allow Back Faces and
      Restrict To Exterior Faces for the brush; Symmetry plane (mirror across the object's centre on
      X, Y or Z; arbitrary planes later).
- [x] **M2.5 Expand modes**: Geodesic Distance / Crease Angle / Vertex Color with Crease Angle
      Threshold (drives RMB-drag expand and brush spread). Vertex Color mode comes with vertex
      colours (M6.2).
- [x] **M2.6 Lasso Mode**: multi-curve loop drawn on the surface, rotating between curves.
- [x] **M2.7 Extract** (Shift+D) and Extrude/Offset parity (Harden, Density, Direction Normal /
      Constant / Axis, EndType Offset / Flat, Soft Transition, Connected, Preserve Boundary /
      Groups, Accuracy, Regularity). Offset's Connected / Accuracy / Preserve Groups wait for a
      live check of their meaning in Meshmixer.
- [x] **M2.8 Magic wand** selection (Select → Wand: click a face, angle threshold).

## M3 — Repair and topology

- [x] **M3.1 Close Cracks** (weld coincident open edges, T-junctions; Edit → Close Cracks).
- [x] **M3.2 Weld Boundaries** and **Join** (selection boundaries; `J`).
- [x] **M3.3 Bridge between two selected regions** (Meshmixer style, ⌘B) and **Tube Handle**.
- [x] **M3.4 Generate Face Groups** (Edge Angle / Normal Angle, Angle / Size thresholds).
- [x] **M3.5 Remesh parity**: Linear Subdivision, Regularity, Transition, Threshold, Meshmixer density
      scale and defaults, Preserve vs Smooth group borders.
- [x] **M3.6 Reduce / Smooth parity**: Uniform reduce; Uniform Triangles, Preserve Group Borders,
      Per-Group Membranes smoothing; Smoothing Scale, Constraint Rings.
- [x] **M3.7 Plane Cut parity**: Fixed Fill, Slice Groups.
- [x] **M3.8 Make Solid parity**: Sharp Edge Preserve, Offset Distance, group transfer,
      Cull Edges Threshold. (Colour Transfer Mode needs vertex colours and moves to M6.2.)
- [x] **M3.9 Exact mesh booleans** (Precise / Max Quality) alongside the volumetric one.

## M4 — Transform, deformation and targets

- [x] **M4.1 Transform parity**: World / Local frame, snapping, absolute coords/sizes.
- [x] **M4.2 Transform selection** (Face Transform, T with a selection).
- [x] **M4.3 Soft Transform** (Shift+T) and **Warp**.
- [x] **M4.4 Align** (source/destination picking: base point, surface, world origin/axes).
- [x] **M4.5 Target surface**: Set/Clear Target (menu + object browser), Transparent Target,
      Align To Target, Attract To Target, "Project to Target" options.
- [x] **M4.6 Fit Primitive** (Square, Rectangle, Cylinder, Spheres, Disc, Linear Sweep, Convex
      Hull, Height Field).
- [x] **M4.7 Add Tube** (spline tube between points; vessel bypass/repair).

## M5 — Analysis and measurement

- [x] **M5.1 Measure parity**: point coordinates, normal, axis X/Y/Z, min/max interior/exterior,
      fit cylinder, snapping (vertices / edges / group borders), set target length.
- [x] **M5.2 Mesh Query**: per-triangle/vertex info, curvature and normal colour modes.
- [x] **M5.3 Units/Dimensions from measurements** (set scale from a measured length).
- [x] **M5.4 Clearance** (minimum distance between objects).
- [x] **M5.5 Centerline through the lumen**: the Centerline tool's rings (geodesic level sets)
      put points in the tissue at confluences (the torcula), fenestrations and tight bends.
      It now follows the centres of the largest spheres inside the lumen
      (`centerline::compute_lumen`): the capped lumen voxelized by signed ray crossings, each
      voxel's exact distance to the wall, voxel steps kept only where they stay inside (a
      septum thinner than a voxel still parts its sides), TEASAR to every end, loops closed
      round fenestrations (only round tissue, and channels at least a quarter of the vessel's
      width), blind side branches on request (tube-shaped, leading away from the tree), each
      point centred in its cross-section by moves that cannot leave the lumen. Every point
      (winding number) and segment (ray) is then checked against the surface and the result
      shown in the panel; radii are inscribed-sphere radii. The stent tool traces its vessel on
      this tree (kept per shape of the mesh; each vertex the wall of the centerline whose tube
      is nearest), and the loft's *Follow the vessel centerlines* on it within twelve opening
      radii of each opening. The rings are gone.

## M6 — Display and shading

- [x] **M6.1 Normal modes**: Vertex / Face / Group normals (Preferences + Hotbox).
- [x] **M6.2 Vertex colours**: display, colour mode (Group / Vertex / Constant), OBJ/PLY export;
      Make Solid's Color Transfer Mode (No Colors / Vertex-to-Vertex / Material-to-Vertex).
- [x] **M6.3 Hotbox parity**: camera drag buttons, background colour, brush Size/Strength.
- [x] **M6.4 Material library** (clay variants, glossy, metal, resin).
- [x] **M6.5 View cube** (own design) with clickable faces/edges.
- [x] **M6.6 Meshmixer-style light theme** and an original icon set for the palette and tools.

## M7 — Files and application shell

- [x] **M7.1 Preferences window** (navigation, colour/normal modes, view, file and dialog
      options).
- [x] **M7.2 Flip Z-Y axis on import/export** (on by default, as in the user's install).
- [x] **M7.3 Import prompts**: Append / Replace, auto-fix scale / position of appended meshes,
      "remember my choice".
- [x] **M7.4 Project files**: save/open a scene (objects, groups, patch names, view, history-free).
- [x] **M7.5 Autosave and crash recovery.**
- [x] **M7.7 One project for every tab**: ⌘S in Mesh, Assembly or Volumes (and autosave)
      writes the work of all three; Volumes' is in `segmentation/`
      (`polymix_segmentation::SavedWork`), its images by reference.
- [x] **M7.6 Formats**: AMF import/export; COLLADA, VRML, SMESH export; export selection only;
      Import Bunny / Sphere / Plane.
- [x] **M7.7 History**: Discard Undo History, Copy.

## M8 — Sculpting

- [x] **M8.1 Brush set**: Draw, Draw2, Draw3, DrawMax, Move, Push, Pinch, Spikes, Nudge,
      ZipperEdge, Attract, BubbleSmooth, ShrinkSmooth.
- [x] **M8.2 Dynamic refinement** while sculpting (Refine, Reduce, Smooth, Adaptivity; R / T).
- [x] **M8.3 Volume vs Surface brushes**, Depth, Lazyness, Flow, Volumetric, falloff curves,
      secondary brush (Shift), toggles B / G / A, hotkeys 1 / 2 / 3 (Shift+S comes with M8.5).
- [x] **M8.4 Mesh density brushes**: Refine, Reduce, AdaptiveReduce.
- [x] **M8.5 Symmetry and SymSnap.**

## M9 — Modeling extras

- [x] **M9.1 Stamp tool** (polygon stencils).
- [x] **M9.2 Parts library** (Meshmix) and Drop Part; Convert To Open/Solid Part, Stamp.
- [x] **M9.3 Make Pattern.**
- [x] **M9.4 Vertex painting** (PaintVertex, SmoothColor).
- [x] **M9.5 Unwrap / UV layout**, Generate Complex, Hair, Pivots.

## M10 — Loft (join two holes with a tube)

Erase & Fill's *Loft* fill type, picked automatically when the selection is the edge rings of
two holes (double-click each open edge, then `F`).

- [x] **M10.1 Loft**: shapes Minimal / Straight / Smooth; End 1 / End 2 continuity G0
      (position) or G1 (leaves along the surrounding wall, per boundary vertex) with tension;
      twist, bulge, refine; End 1 / End 2 marked in the view; warning when the tube runs into
      the surface.
- [x] **M10.2 G2 ends**: the vessel's bend behind each opening (curvature of the ring
      centres, tighter on the inside of the bend) continued by quintic Hermite columns; G1
      directions corrected for the bend, tension 1 = circular arc. *Fair*: thin-plate or
      triharmonic (new order-3 fairing) smoothing of the tube's middle with the end rows kept
      and the row radii restored; *Round*: circular middle cross-section.
- [x] **M10.3 One loft for every tube join**: ⌘B Bridge / Tube Handle and Vessel → Bridge
      boundaries use the loft and its settings, so all three behave the same (Bridge: Straight;
      Tube Handle: Smooth, leaving *out of the opening* along its normal; Bridge boundaries:
      Smooth along the wall, first marker picked = End 1). The ends are lined up by turning one
      opening's shape the way the tube turns (handles no longer half-twist), ragged openings
      are sampled by angle and smoothed away from the ends (no folded rows), and every join
      warns when the tube crosses the surface.
- [x] **M10.4 Natural joins**: *Context* (default 50 %) takes each end's direction, bend and
      taper from the vessel's axis fitted behind the opening (slices of the wall by distance
      along the surface, up to five diameters back) instead of the opening's last row of
      triangles, so a ragged or lumpy end no longer steers the tube; *Blend* (default 50 %)
      tidies ragged openings (one-triangle teeth cut, notches filled, outline relaxed along the
      wall; nothing that would pinch the surface) and smooths the tube and a band of each
      vessel behind it with Taubin steps fading across the band; *Remesh the join* (default
      on) gives the tube and the bands even triangles. The end bands are stitched avoiding
      folded triangles. On a ragged, lumpy test vessel: 1,613 crossings and 268 folded edges
      before, none after.
- [x] **M10.5 Along the axis, centerlines, preview**: *Along the axis* sweeps the tube along
      a Hermite spine joining the two vessels' axes (each end's continuity and tension), its
      columns polar offsets about the spine in rotation-minimising frames that morph from one
      opening's to the other's (radius with each vessel's taper, angle and axial offset), so
      turned or differently shaped openings do not pinch (a quarter-turned pair keeps its
      radius where straight blending shrinks it to 70 %). *Context* is set per end. *Follow
      the vessel centerlines* traces each vessel's centerline from its opening (the
      Centerline tool's algorithm) and fits the end's axis to it (`mm_edit::loft_guided`).
      Vessel → Bridge boundaries previews the tube live (built in the background once the
      settings settle); Join keeps it.

## M11 — Workspaces and shell

Three top-level workspaces, **Browser | Volumes | Mesh** (at first named Volume and Segmentation), for the whole
DICOM / NIfTI → segmentation → mesh pipeline. Each lives in its own crate and is called
through a crash guard, so a bug in one cannot stop the others.

- [x] **M11.1 Workspace shell**: `polymix-workspace` crate (the `Workspace` trait, crash
      guard with a panic hook writing `<data dir>/logs/crash-*.log`, `Job`, `data_dir`);
      the tab bar (⌘1 / ⌘2 / ⌘3); the Mesh workspace unchanged under it; background work
      (`tick`) for every workspace each frame; dropped files and command-line paths routed to
      the workspace that opens them; per-workspace window titles; a crashed workspace shows a
      card with Restart / Copy details / Show log. Test scripts: the shell owns waits, keys,
      screenshots and `ws:` / `crash:` / `restart:`; other steps go to the shown workspace.

## M12 — Volume data (`mm-volume`)

The library behind the Browser workspace: no GUI, fully unit-tested.

- [x] **M12.1 Model and geometry**: catalog entries, DICOM patient / study / series tree,
      geometry (dims, spacing, RAS affine, orientation codes, obliquity), kinds (image, label
      map, segmentation, derived, localizer, non-image).
- [x] **M12.2 NIfTI-1 / NIfTI-2 / Analyze 7.5 headers.**
- [x] **M12.3 NRRD** (`.nrrd`, `.nhdr` + data file, Slicer `.seg.nrrd`).
- [x] **M12.4 DICOM headers and organisation** like 3D Slicer's DICOM browser: Patient →
      Study → Series; series split into volumes (orientation, size, echo, time, …); slice
      order, spacing checks (missing / irregular / duplicate slices), gantry tilt, localizers,
      non-image objects; DICOMDIR.
- [x] **M12.5 Enhanced (multi-frame) DICOM** geometry from functional groups.
- [x] **M12.6 Folder scanner and catalog cache**: magic-byte detection, default skipped
      folders (venv, .git, …), parallel, cancellable, fault-tolerant; incremental rescans.
- [x] **M12.7 Slices** for thumbnails (NIfTI / Analyze / NRRD / DICOM, pure-Rust JPEG
      Lossless, RLE, deflate).
- [x] **M12.8 More formats and codecs**: MetaImage (`.mha`, `.mhd` + raw / zlib), FreeSurfer
      MGH / MGZ, folders of 2D images (JPEG, PNG, BMP, TIFF, natural name order), multi-page
      TIFF (ImageJ / OME voxel sizes); JPEG 2000 (openjp2) and JPEG-LS (own T.87 decoder,
      checked against CharLS) DICOM pixels; whole volumes loaded in memory (`load`), DICOM
      decoded in parallel.

## M13 — Volume browser

- [x] **M13.1 Browser UI**: Add folder / Rescan / Cancel, sources, the DICOM tree and the
      other-files table, filters, search, details panel, Hide identifiers.
- [x] **M13.2 Thumbnail** with slice slider and window / level.
- [x] **M13.2b Thumbnail view** (*List* / *Thumbnails*): a card with a slice for each image
      under its study or folder, scrolled through in place; only cards in sight are read.
- [x] **M13.3 Open from the Finder**: Open With / double-click / Dock icon for images and
      folders (Apple Event handler); the opened file is selected after its scan.

## M14 — Volume viewer

Lives in the Volumes tab, which shows the volume selected in Browser. Views are shared
(`polymix-imaging`) so every image view behaves the same.

- [x] **M14.1 Mouse controls for image views**: left drag slices, right drag pan, middle drag
      zoom, left + right drag window / level (with a histogram of the image and the window in
      the bottom left while dragging), wheel slices (captured over the view), click for the
      crosshair, double-click fills the view area with a view and back (resets the thumbnail).
- [x] **M14.2 Three planes**: axial, sagittal and coronal (radiological convention) with a
      shared crosshair, orientation letters, label overlays, value under the pointer.
- [x] **M14.3 3D view**: GPU ray casting (MIP, shaded volume rendering, threshold surface)
      with label surfaces in front; left drag turns, right drag pans, middle drag / wheel
      zooms, left + right drag sets the window and level as in the slice views (the turn
      made before the second button went down is undone; histogram shown while dragging).
- [x] **M14.4 Viewing**: window presets (CT brain, subdural, soft tissue, angio, bone, lung;
      automatic, from the file, full range), colour maps (grey, hot, rainbow, viridis, single
      hues), thick slabs in the slice views (MIP, MinIP, mean), layouts (four-up, 3D over the
      three planes, three planes in a row), a second image over the first or compared with it
      (blend, wipe, toggle with T; resampled by position when the grids differ), rulers,
      angles and regions (area and statistics), oblique planes (⌥ + drag turns the other two
      planes about a view; *Straighten*), the planes turned with a vessel at a centerline
      section (`polymix_imaging::{layers, measure, oblique}`).
- [x] **M14.8 Measuring and view information as in Visage 7**: sixteen tools (distances, angles,
      regions of interest in 2D and 3D, annotations) drawn by dragging or clicking, changed by
      their ends and a right-click menu; image names in the views' top left corner and a short
      opacity slider at the bottom left; Space hides everything over the images.
- [x] **M14.5 Viewer in the Browser tab**: *Viewer* shows the selected image in three planes
      under the browser, with the same controls and *Compare with* (derived images first:
      before and after N4, denoising, registration).
- [x] **M14.7 MPR as in Visage 7** (Volumes): scout lines with handles to move, turn and
      thicken the three planes, coloured view frames, a bar of viewer controls under each view,
      and *2D* to go back to the stock views; the slice tools and measurements on turned planes.
- [x] **M14.6 Image slices in the Mesh 3D view**: the Volumes tab's image as three
      planes among the meshes (through its crosshair, LPS like meshes made from segments, or
      RAS), depth-tested, see-through, outlined in Slicer's colours (View → Image slices).

- [x] **M14.9 Viewer tab** (`polymix-viewer`): a grid of windows, linked by one point of the
      patient, not by slice numbers or offsets (`link`); scans placed by frame of reference, so that
      registering one moves its examination and never the reference (`space`); overlays, hanging
      protocols (`protocol`), registration by the images or by hand (`register`); the study browser
      over it is the Browser workspace's (`polymix_volume::navigator`), images handed over as
      `polymix_imaging::image_ref::ImageRef`.

## M15 — Segmentation

Every tool, effect by effect against 3D Slicer's Segment Editor (plus image preparation in
the Browser tab and the viewer features they share), with engine and UI status:
[segmentation_tools.md](segmentation_tools.md).

- [x] **M15.1 Engine** (`mm-segment`, no GUI): masks, threshold, region growing, islands,
      grow / shrink / open / close in mm (exact distance transforms), majority smoothing,
      hole filling; a mask to a closed, manifold mesh (smoothed distance field →
      `mm_solid::mesh_implicit`, LPS or RAS); NIfTI and Slicer `.seg.nrrd` label maps.
- [x] **M15.2 Tools in the Volumes tab** (see the tracking doc): every Segment Editor
      effect — Threshold with the eleven automatic methods and a local histogram, Paint /
      Erase (mm or % of the view, sphere, pixel mode), Draw, Level tracing, Scissors,
      Islands, Margin, Hollow, Smoothing (median, opening, closing, fill holes, Gaussian,
      joint), Logical operators, Grow from seeds, Watershed, Fill between slices, Flood fill
      / Local threshold, Fast marching, Draw tube, Surface cut, Mask volume, Split volume,
      Engrave; segment status and filter, Slicer's keys, Apply to visible segments, Bypass
      masking; Paint, island, flood-fill and point clicks in the 3D view; segment
      statistics. Vessel tools (`mm_segment::{levelset, centerline}`): Level set (geodesic
      active contour from the segment, on the threshold range or an overlay such as
      vesselness), Guided vessel (minimal path through clicked points, then a level set),
      Centerline (TEASAR tree with radii) with cross-sections along each branch, the
      narrowest one and a diameter plot. Scissors also cut in the 3D view. Left: brushing a
      smoothing region (⚪).
- [x] **M15.3 Hand-off**: *Make mesh* sends the segment to the Mesh tab; save and load label
      maps (`.seg.nrrd`, NIfTI; another grid resampled by position); a mesh from the Mesh tab
      (right-click → *Send to Volumes*) becomes a segment.
- [x] **M15.4 Image preparation in the Browser tab** (`mm-image`; Browser → *Prepare image*): N4
      bias correction, denoising (Gaussian, median, gradient / curvature diffusion, non-local
      means), resampling, crop / pad, reorientation and header fixes, rigid / affine
      registration (mutual information, `.tfm` for Slicer), subtraction, intensity
      normalisation and histogram matching, vesselness (Frangi / Sato / Jerman), MIP / MinIP
      slabs, 4D time points, phase-contrast velocities, de-identified export. Results are
      NIfTI images in `<data dir>/volume/derived`, listed and selectable like any image.

## M16 — Virtual stenting

Treated-anatomy variants for flow studies: a stent placed between two vessel cross-sections
reshapes the vessel around it ([virtual_stenting.md](virtual_stenting.md)). First use: dural
venous sinus stenosis with bare self-expanding stents.

- [x] **M16.1 Placement**: ends clicked as cross-sections (or Measure's last two vessel
      diameters); the vessel's centerline traced from end 1 through end 2 and on past both
      (the longest way on at each junction, or one clicked where two or more could be the
      vessel);
      the stent centred on the ends along its own axis. *Straightness* blends the centerline
      with the smoothest path between the ends (G0 line, G1 / G2 Hermite spline of least
      length × ∫κ²).
- [x] **M16.2 Bare stent**: gripped slices carried onto the stent's axis (none where the stent
      floats in a wider lumen), the vessel returning past each end along a least-bending path
      within *End blend* (set per end); wall inside the stent pushed out by *Stiffness*, faded
      over *End blend*; side branches follow with distance; stretched wall remeshed. Nothing past the
      end blend changes, and only the stretch's own wall is carried (not wall passing near
      it).
- [x] **M16.3 Covered stent**: the stretch cut out and replaced by the stent's tube (wider wall
      narrowed to the stent, side branches and aneurysms sealed off and removed).
- [x] **M16.4 Tool**: live preview with the stent as a wireframe, readouts (lengths,
      overhangs, narrowest lumen before → after) and warnings (axis outside the vessel, new
      crossings, sharp return, moved open ends); edit in place or as a copy.
- [x] **M16.6 Deformed wall** (branch `stent-deform-texture`, first pass): instead of joining
      the stent's tube, the wall the stent touches is pushed onto it (past each end, easing
      out over the end blend) and the wall next to it bends with it as a thin elastic plate on
      an elastic foundation (bending + `4 / spread⁴` × the displacement²,
      `FairSolver::with_foundation`), rounding off the edge of contact over *Wall spread*;
      pushes that would crush or fold the wall are held back and the tube is joined there
      instead.
- [x] **M16.7 Strut texture** (same branch): laser-cut rings (crowns, ring length, gap,
      bridges for closed / open cells) or a braid (wires, braid angle, crossings twice as
      high), raised on the lumen as a heightfield after refining the wall along the struts
      (edges a third of a strut's width): bare struts stand off the wall by their unembedded
      thickness, covered ones on or under the fabric; the share of strut length on the wall
      is reported (malapposed struts left out).
- [ ] **M16.5** Covered-stent refinements, braided foreshortening, malapposed struts, mechanics,
      device catalogue, several stents: see [virtual_stenting.md § Future work](virtual_stenting.md#future-work).

## M18 — Printed models

Hollow vessel models for printing and benchtop flow.

- [x] **M18.1 Thicken** (`mm_edit::thicken`; Edit → Thicken, Vessel → Thicken into a shell):
      a wall of a given thickness outward, inward or centred on the surface, the cut ends
      kept open with flat rims. The new side is a level set of the lumen's distance field
      (the lumen closed by straight prolongations of each end); exact booleans subtract a
      short cylinder standing on each end and the lumen, so the rims are exactly flat and
      walls meeting near an end are cut cleanly; the kept surface is untouched (rebuilt from
      the field when it runs into itself). Stair steps in concave creases are smoothed
      (Taubin); the new wall is remeshed away from the rims; anything that would make the
      wall run into itself is undone. Tests: a tube each way (radii, volume, flat rims,
      measured thickness), a bend tighter than the wall, a too-narrow end reported, a closed
      surface.
- [x] **M18.2 Escape holes** (Edit → Offset / Hollow): clicked on the object, straight through
      the wall along the surface normal (radius, taper), or one at the lowest point; cut by
      exact booleans.
- [x] **M18.3 Stand** (`mm_edit::stand`; Edit → Stand, Vessel → Stand): a base under the
      model (drawn as a line across a side view, or sized in the panel, fit to the model) and
      legs from clicked points down to it, to set a print on a bench — part of the model, not
      print supports. A leg is a distance field (draped flared root, Hermite column, flared
      foot) meshed on a grid; the root's plug stops 60% of the way to the next surface down
      its axis, so an exact union changes only the outer wall (a thickened vessel's lumen is
      untouched: tested on a tube shell and the synthetic vessel). Legs rooted under rising
      geometry or running into the model are flagged and not made. Tests: closed slabs on a
      tilted plane, legs on a ball and on a hollow tube (lumen triangles all kept), short
      legs, collisions, the tool's clicks, drags, drawn base, settings and accept modes.
- [x] **M18.4 Mic Pad** (`mm_edit::pad`; Edit → Mic Pad, Vessel → Mic Pad): a flat-topped
      pad standing off the wall over a stenosis, for a contact microphone (with ultrasound
      gel). A click places its centre; its line (the pad's length) runs along the vessel (the
      direction least like the surface normals around the point) and is drawn on the wall;
      dragging the line's ends turns it about the centre. The pad joins the wall over its
      contact: the largest rectangle about the centre, within the base (length × width), over
      which the surface turns away from the pad by no more than the contact slope (45° by
      default) and has no sudden rise (found on a ray grid, refined about what was found); the
      pad rises `height` to a flat top, its sides leaning out by the draft angle from the
      base's size, and from a cut-back contact's edge straight to the top's (a wedge, so a
      square pad on a narrow vessel does not wrap round it). The contact rests on the highest
      point of the surface under it, square to the mean normal. It is an explicit mesh (a
      grid underside on rays down the axis, flat sides and top): below the contact it goes
      straight down into the wall and stops 60% of the way to the next surface (as a Stand
      root), so an exact union changes only the outer wall. Flagged and not made: another
      branch over the pad or rising into its contact (found past a sudden rise from the
      centre), or its sides reaching more than 60% through the wall beside it. Tests: a ball,
      a hollow tube along / across / on its side / wider than it (lumen triangles all kept), a
      square pad on a tube (joins its crown only, 90° its whole width), a torus's inner rim
      (rests on the line's ends), branches over and beside, the tool's click, end and centre
      drags, settings and accept.
- [x] **M18.5 Text Label** (`mm_edit::label`; Sculpt → Text Label, Edit → Text Label): text
      raised on (or cut into) a flat face on the surface, to label a printed model. The text
      is the label font (capitals, digits, `- . + / :`; lower case as capitals), in centred
      lines 1.5 letter heights apart. The face is the text's box plus a margin, in the plane
      through the clicked point square to the surface's mean normal there (`LabelPose`: the
      text's angle about the normal, two tilts up to ±60° — about the text's line and across
      it — and an offset along the normal, all 0 by default). The face is extruded into the
      wall: inside its outline the surface becomes the face — filled up to it where the
      surface is below (a plate, straight sides, its underside 60% of the way into the wall
      at most; straight down past the surface where the face overhangs), cut down to it
      where the surface rises above (tilted or sunk), refused when the cut goes more than 60%
      of the way through the wall — so the inside of a hollow model is never touched. The
      letters are prisms (ear-clipped caps, holes in letters kept) raised on the face or cut
      into it (refused past 60% of the wall); face groups label_N (face and plate) and
      label_N_text (letters, for a second colour). `apply_label` does it with booleans on the
      whole object (30–60 ms on a 43k-triangle vessel), in the background as the label
      changes, the result shown when ready and used by Accept; the plan and the label on its
      own follow every edit (a few ms). A click places it reading upright in the view, along
      the vessel where the surface runs one way; dragging the text line's ends turns it;
      flip, upright, along-the-vessel and through-the-point buttons. Tests: text layout, the
      face through the clicked point filling down to a vessel, a face sunk into the wall cut
      flat (and refused too deep), a tilted face filled on one side and cut on the other, one
      wider than the vessel, engraved (floors at depth, too deep refused), the lumen kept in
      every case; the tool's click, end and centre drags, the background result shown and
      accepted, Accept waiting for it, blocked placements, settings.

## M19 — The rest of Meshmixer parity

Everything [feature_parity.md](feature_parity.md) still listed as missing, except what is out of
scope (printing) or Autodesk content (the art library).

- [x] **M19.1 Sculpt**: dab spacing; brush textures (scale, rotation, strength, tile, invert)
      turned with the stroke (AlignToStroke); a screen stencil fixed to the view; own patterns
      or grey PNG / JPEG images (`mm_edit::brush_alpha`); a free symmetry plane (Set gizmo,
      from the view, 3 points, the selection's best-fit plane, typed), shared with Select.
- [x] **M19.2 Edit**: Offset's Connected / Accuracy / Preserve Groups; Fit Primitive's adjust
      gizmo (handles on the fitted frame); Soft Transform's Refine Mesh; Create Pivot's
      Existing Pivot / From Last Tool, Create Symmetric, Link To Target and pivot-to-pivot
      Align; UV layout editing and Set UVs (planar, cylindrical, spherical, box); Filter
      Complex; Make Solid's Material-to-Vertex colours.
- [x] **M19.3 Stamps, hair and parts**: a stamp library (shapes, icons, text in Polymix's own
      letters, the user's stamps; holes kept), Convert To Stamp end to end; Grow Hair's Fill
      Density and Hair Patch; parts folders in Meshmix.
- [x] **M19.4 Display and files**: textures (OBJ `vt` and `map_Kd`, Texture…, lit or unlit),
      X-ray, grid size, centre of mass; Import reference; export one file per region or per
      object.

## M17 — Agent access (MCP)

LLM agents (Claude Code, Claude Desktop, Cursor, …) read and later drive the running app over
the Model Context Protocol, for debugging and for help with the data on screen
([agent_access.md](agent_access.md)).

- [x] **M17.1 Read-only tools**: `polymix-mcp` crate (`rmcp` Streamable HTTP server on
      127.0.0.1, bearer token in the data folder, Origin / Host checks, stateless for both
      the 2026-07-28 and older protocols); calls queued to the UI thread and answered between
      frames, heavy work snapshotted and run off it (`AgentReply::Later`);
      `Workspace::agent_tools` / `agent_call`; tools `app_status`, `app_screenshot`,
      `app_log`, `mesh_scene`, `mesh_object`, `mesh_selection`, `volume_catalog`,
      `volume_info`, `segmentation_state`; identifiers always masked for agents, dates cut to
      the year, catalog name tokens masked in every reply, screenshots of the image tabs only
      with Hide identifiers; Agents button and window in the tab bar.
- [x] **M17.2 Commands**: `MeshCommand` (`app/command.rs`), the one list of what the Mesh
      workspace does without the mouse, run by menus, hotkeys, test scripts and agents through
      `MeshWorkspace::execute`; agent tools `mesh_select`, `mesh_objects`, `mesh_edit`,
      `mesh_history`, `mesh_view`, `mesh_tool` (open / set / accept / cancel / click a surface
      point, facing it if hidden), `mesh_file`, `mesh_tool_state`, `mesh_tools`,
      `volume_browse` (since replaced by `volume_do`), `app_show`, `app_wait`; typed settings for every operation tool
      (`OpSpec::Params`: serde + schemars, doc comments as descriptions); every panel read and
      worked through egui's AccessKit tree (`app_ui`, `app_ui_action`); a second permission,
      *Let agents make changes*, agents cannot grant themselves; changes shown in their
      workspace and labelled "Agent: …" in the undo history; read / change / destructive hints
      for clients.
- [x] **M17.3 Agent API**: every Mesh tool reports its full state (`Tool::state`: picked
      points, readouts, previews, warnings) and offers typed actions (`Tool::actions` / `act`,
      run with `mesh_tool` run); typed settings for every tool with settings; Volume and
      Segmentation offer theirs (`Workspace::agent_actions` / `agent_act`), which the shell
      lists as `volume_do` and `segmentation_do`, their descriptions generated from the
      actions and each call checked against them. Segmentation: segments, every effect with its
      settings, masking, undo, meshes for the Mesh tab, saving, views. Volume: selection,
      slices, window, folders, image preparation. Screenshots and panel reads become the
      fallback.
- [ ] **M17.4 Long work and batch**: job handles for long operations (start → poll
      `job_status`, cancel); a headless `polymix --mcp-stdio` mode on the `mm-*` crates for
      batch pipelines without a window.

## Later

- **DICOM extras**: Siemens mosaics, DICOM SEG and RT structure sets, High-Throughput JPEG
  2000, DICOMDIR records.
- **More formats**: see [volume_formats.md](volume_formats.md).
- **More image preparation**: see [future_work.md](future_work.md).

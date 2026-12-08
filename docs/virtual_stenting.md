# Virtual stenting

**Vessel → Virtual stent** places a stent between two cross-sections of a vessel and reshapes
the vessel around it. The result is a treated-anatomy variant for flow studies (CFD). The
first use is dural venous sinus stenosis, treated with bare (uncovered) self-expanding stents.
Covered stents (stent grafts) are modelled as well.

The geometry is in `mm_edit::stent` ([`place_stent`], [`apply_stent`]) and, for the struts,
`mm_edit::stent_struts`; the tool is `crates/polymix/src/tools/stent.rs`.

## Using it

- **Ends.** Click the vessel wall at both ends of the stretch to treat. Each click makes a
  cross-section, a green ring like *Measure → Vessel diameter*. Clicking again moves the
  nearer end; **Clear** starts over.
  - From **Measure**: make two *Vessel diameter* measurements, then press *Place stent
    between the last two*.
- **Which way on.** Past each end the trace follows the vessel the way that runs on
  furthest, so a short side branch or sprout near an end is not mistaken for it. Where two or
  more ways past an end each run on for at least twice that end's diameter, close enough to
  the end to change the result (within the stent's overhang and that end's blend, plus a
  diameter), they are drawn over the model: the way followed in green, the others in blue.
  Click a blue one to follow it instead; the centerline is traced again. **Clear** forgets
  the picks.
- **Stent.**
  - **Diameter**: the nominal, fully expanded diameter.
  - **Length**: measured along the stent's own axis.
  - Defaults: the wider end's diameter rounded to 0.5 mm, and the centerline length between
    the ends rounded up to the next 5 mm. Typing a value keeps it.
  - Mesh units are taken as millimetres.
- **Placement.** The stent is centred on the two ends. For example, ends 35 mm apart along
  the centerline with a 40 mm stent: it reaches 2.5 mm past each end. A shorter stent stops
  equally short of each.
- **Settings.**

  | Setting | What it does |
  |---|---|
  | Straightness | 0 %: the stent follows the vessel's centerline. 100 %: it takes the smoothest path between the two ends (where a free stent held at both would settle). In between, a blend. Where the stent grips the wall, the vessel moves with it. |
  | Smoothest path G0 / G1 / G2 | How that path meets the ends. **G0**: a straight line between their centres. **G1**: leaves each end square to its cross-section. **G2**: also continues the vessel's bend there. |
  | Stiffness | Radial force. Along the stent, in each direction across it, the lumen lies this share of the way from the vessel's own wall to the stent's radius: a 2 mm vessel, a 6 mm stent and 50 % give 4 mm. So the vessel's shape eases into the round stent: 100 %, a perfect tube of the stent's diameter; 0 %, the vessel as it is. Wall wider than the stent is never pulled in (unless covered). |
  | End blend (end 1, end 2) | How far past each end of the stent the wall eases back to its own shape and course (0–40 mm), set for each end on its own. **Nothing beyond it changes.** A stent straightened across a bend needs one long enough for the vessel to turn back onto its course (the tool warns when it is too short). |
  | Covered (stent graft) | The lumen along the stent becomes the stent's tube; see below. |
  | Wall: Deform / Join the tube | Bare stent. **Deform** (default): the wall the stent touches is pushed onto it, the push easing out over the *End blend* past each end, and the wall next to it bends with it as an elastic shell (*Wall spread*). **Join the tube**: the stent's tube is joined to the lumen (a mesh union); wall it opens takes the tube's surface, and the wall around it stays exactly as it was. |
  | Wall spread | Deform: how far the wall beside what the stent pushes bends with it (0–10 mm, default 1.5): where the stent stops touching the wall (a flat sinus's wings, a bulge, a branch's mouth) the wall rounds off instead of creasing, dipping slightly inside its old place just beyond. About √(radius × wall thickness): 1–2 mm for a stiff dural sinus, more for a compliant vein. 0: only wall the stent pushes moves. |
  | Strut texture | Raise the stent's struts on the lumen (see *Strut texture* below): pattern (laser-cut rings or braided), strut width and thickness, crowns, ring length, gap and bridges (rings), wires and braid angle (braided), *Embedded* (bare: the share of a strut's thickness pressed into the wall), *Struts outside the fabric* (covered). |
  | Remesh the reshaped wall | Even triangles where the wall was stretched or squeezed (recommended for CFD). |
  | Edit in place | Reshape the object itself. Otherwise the result is a new object named after the stent, and the original is hidden. |

- **Preview.** The result is previewed as the settings change, with the stent drawn as a
  wireframe and its ends in orange. **Apply** (or Enter) keeps it.
- **Readouts:**
  - the centerline length between the ends, and the stent axis' length between them;
  - the minimal lumen diameter between the ends: the largest sphere inside the lumen at its
    narrowest (the standard measure of a stenosis);
  - how far the stent reaches past (or stops short of) each end;
  - the narrowest lumen diameter before → after;
  - for a covered stent, the side-branch ends it sealed off;
  - with struts: their total length, the share of it lying on the wall, and the triangles the
    refinement added.
- **Warnings:**
  - the stent's axis leaves the vessel;
  - the reshaped wall runs into itself (new crossings only);
  - the vessel must bend back sharply within the end blend past an end (lengthen that end's
    blend or lower the straightness);
  - the reshaping moves an open end (inlet or outlet) of the mesh;
  - the wall could not be deformed (it would run into itself), so the tube was joined instead;
  - struts float in a lumen wider than the stent (malapposed): how much of their length is
    left out.

## How it works

### The vessel's centerline

- The lumen's centerline tree, as in the Centerline tool (`centerline::compute_lumen`:
  through the centres of the largest spheres inside the lumen, every point and segment
  inside it): from the model's widest open end to the others, blind side branches too,
  traced once per shape of the mesh and kept for the next pair of ends. Where an end's
  cross-section lies off that tree (or the model has no open ends), it is traced from end 1's
  centre instead. The path runs along it from end 1 through end 2 and on past both ends.
  At each junction past an end it takes the way that runs on furthest (all of it, not only
  what the stent reaches; the shortest distance along the tree to the way's farthest point),
  or the way picked there (a point on it, kept with the ends). Round a loop, where both sides
  join again (a fenestration), it takes the straighter side. Junctions where two or more ways
  run on for twice the end's diameter or more are offered for picking.
- Each vertex is wall of the vessel whose centerline tube (its spheres swept along it) is
  nearest, as VMTK splits branches; those of the path are the stented vessel's own wall, even
  at a junction or either side of a septum. Side branches and anything else joined near it
  follow with distance along the surface.
- The path's radii are the vessel's mean half-width across its cross-section (sixteen rays,
  `centerline::section_radii`), which bound the wall the stent carries; a flat sinus's
  inscribed sphere is much narrower than its wings. The path is smoothed over half that
  radius.
- **Through the centres of inscribed spheres between the ends**, on a finer grid. Between the
  ends the path is the lumen's centerline through the centres of the largest spheres inside
  it, as VMTK's Voronoi centerlines run (`centerline::inscribed_path`):
  - The lumen is voxelized in a tube a few radii around the traced path (inside by the parity
    of ray crossings, the mesh's open ends capped), and each voxel gets its distance to the
    wall (an exact distance transform).
  - The path is the cheapest between the deepest voxels near the two ends, each step costing
    1 / distance², so it keeps to the middle and cannot wander into another vessel.
  - It is smoothed, and each point climbs within its cross-section to where the wall is
    farthest (exact distances, finer than the grid). Its radii are the spheres' radii, which
    also give the minimal lumen diameter.
  - Where the lumen does not connect the ends at the grid's resolution, the path is centred
    on cross-sections instead (their centroids, or their largest inscribed circles).
  - Where this centerline meets the traced one at each end (the deepest point of the lumen
    near the end can lie a little aside), the two are eased together over one and a half of
    the vessel's radii there, so the path has no corner.
- The stent's ends are where this path crosses each end's plane: the lumen's centre there.

### Placement (`place_stent`)

- **The two paths.** The stent's axis blends the centerline between the ends with the
  smoothest path between them, at equal fractions of their length.
- **The smoothest path:**
  - G0: a line.
  - G1 / G2: a cubic / quintic Hermite spline along the ends' normals (G2 also matches the
    vessel's curvature there).
  - Its two tangent lengths minimise *length × ∫κ² ds*. This measure has no preferred scale,
    and a circular arc does best.
  - So on a uniformly curved stretch with the ends square to it, G1 reproduces the curve
    itself, and only G0 (ends free to angle) straightens it.
- **Past the sections.** The paths continue along the vessel and along the smooth path's end
  direction (for G2, its bend fades out over two radii).
- **No kinks.** The axis is eased to bend no tighter than the stent's diameter (its radius
  × curvature at most 0.5). Where the vessel's course jogs, as through an eccentric
  narrowing, a stent spreads the bend; a tube bent tighter than its radius would fold
  through itself.
- **Centring.** The stent keeps its length along its own axis. A straighter axis is shorter
  between the ends, so a straightened stent reaches further past each.
- **Return past each end.** The vessel returns from the stent's end onto its own centerline
  along the least-bending path that leaves the stent along its direction and meets the
  centerline at the end of the end blend. `return_bend` reports how sharply it turns (radius ×
  curvature): from 0.4 the wall starts to crease on the inside of the turn, and above 0.7 the
  tool warns.

### Bare stent (`apply_stent`)

1. **Grip.** The stent holds the vessel where its wall is no wider than the stent (30th
   percentile of each slice's radius), letting go by 1.6 × the stent's radius, smoothed along
   the vessel. Part of a stent floating in a wider lumen (an "elephant trunk") moves nothing.
2. **Carry.** Each slice of gripped vessel is carried from the centerline onto the stent's
   axis (and past the ends onto the return path). It turns to face along the new path, so
   the vessel straightens with the stent without shearing. Past each end the carry and the
   turn fade out over the end blend, to nothing at its end.
   - A slice carries only the stented vessel's own wall: wall within three radii of its
     centerline (the vessel's or the stent's, whichever is wider) and joined, through such
     wall, to the wall around the stent. Wall that only passes near, such as the vessel
     turning back alongside further on or another vessel, stays where it is. Side branches
     follow with distance along the surface, fading out before three radii.
   - Where the centerline turns tighter than the wall's distance from it (it jogs through an
     eccentric narrowing, or bends sharply), wall a few millimetres off it can be nearer one
     slice or another from one vertex to the next, and the two would be carried apart: a
     step in the wall. So where the carry would more than double (or halve) an edge, a zone
     around it takes moves interpolated smoothly from the zone's rim (a harmonic fill),
     widened until no edge there is torn. The step becomes a smooth change a few
     millimetres wide; the rest of the carry is untouched.
3. **Remesh the carry.** Triangles stretched or squeezed by more than 10 % by the carry,
   plus two rings around them, are remeshed to the region's mean edge length.
4. **Join the stent's tube.** The new lumen is the old one joined with the stent's tube (an
   exact mesh union), so the vessel takes the stent's own surface where the stent opens it:
   - The tube is lofted from rings square to the stent's axis, about one edge length apart.
     In each direction across, a ring lies *stiffness*'s share of the way from the native wall
     to the stent's radius, never beyond it: at 100 % a round tube, at 0 % the native lumen,
     and in between the native shape easing into the round stent (shape-keeping). The native
     outline is the straightened wall seen from the axis, smoothed a little around the ring
     (±7°) and along the stent (a quarter of its radius) against the mesh's roughness, but
     never beyond the wall, so at 0 % nothing opens.
   - Where the wall lies about at a ring (within half a percent of the radius, or twice the
     sag of the wall's own facets), the ring keeps just inside it there, so the two surfaces
     never run along one another (a union cannot join them). A ring opening the lumen by less
     than that keeps just inside the wall altogether.
   - Where the wall is wider than a ring, or there is none (a side branch's opening), the ring
     lies inside the lumen and drops out of the union.
   - Past each end the rings ease over *end blend* to a round ring just inside the nearest
     wall, and the tube is closed there.
   - Zero-area and microscopic triangles near the stent are fixed first.
   - The mesh's open ends are capped for the union and opened again after; the tube must
     not reach them.
   - Only the part the union changed is replaced: elsewhere vertices and triangles keep their
     ids. The new triangles and two rings around them are remeshed.
   - Wall inside the tube gives way to the tube's surface however it was folded or nearly
     closed, and wall outside it (a wider vessel, side branches) stays as it was.
5. **Push (fallback).** Where the union cannot be made, wall inside the stent's tube is pushed
   out radially instead, and the tool says so. *Stiffness* sets how far:
   ρ → ρ + stiffness × (max(ρ, R) − ρ), with a 2 % soft corner where contact starts, fading
   out over *end blend* past each end about the vessel's own centre. At full stiffness the
   wall keeps its order away from the axis within a band half a percent of the radius wide
   rather than all landing on the radius, where a wall doubling back in a slice would land
   on itself. The covered stent pushes the same way before it builds its tube.

### Deformed wall (*Wall: Deform*)

The vessel is straightened with the stent (the grip and carry above, not remeshed yet, so the
wall keeps its vertices), then:

1. **The stent's lumen** is measured on the straightened vessel: the same rings as the tube's
   below (*stiffness*'s share of the way from the native wall to the stent's radius, in each
   direction), about one edge length apart along the stent.
2. **Contact.** Wall of the stented vessel inside that lumen, between the stent's ends, is
   held on it: moved radially out from the stent's axis onto it (layers keep their order
   within a band of half a percent of the radius, as in the push). Past each end, over its
   *End blend*, wall inside the end's ring is held part of the way out, its share easing from
   all of it at the end to none at the end of the blend (`1 − smootherstep`, as the joined
   tube eases), measured about the path the vessel returns along.
   - A push that would crush or fold the wall is not made: one that leaves a triangle under
     30 % of its area, turns it past 80°, or past 60° while shrinking it (a shelf of wall
     running across the axis, e.g. where a vessel straightened hard turns at the stent's end,
     would land on itself). That wall follows elastically.
3. **Elastic follow-on.** The rest of the wall within five spreads of the held wall, along the
   surface, and not past the end blend, moves as a thin plate on an elastic foundation: its
   displacement minimises the bending energy (∫ |Δu|², the cotangent bi-Laplacian) plus
   `4 / spread⁴` × ∫ |u|² (the tissue around the vessel holding it back). In one dimension that
   is a beam on an elastic foundation, `u = e^(−x/spread)(A cos(x/spread) + B sin(x/spread))`.
   Where the stent stops touching the wall (wider than the stent: a flat sinus's wings, a
   bulge, a branch's mouth) the push has eased to nothing, but the pushed wall meets the rest
   at an angle; the plate rounds that edge off, the wall beyond dipping slightly inside its
   old place before it settles, as a cylindrical shell does (a 4 mm vessel bulging to 6 mm
   beside a 5 mm stent: a 15° crease without, none with a 1.5 mm spread, the bulge's wall up
   to 0.1 mm in). Wall this leaves inside the stent (or short of its share past the ends) is
   held there too (up to four rounds).
4. **No fold.** If any triangle would turn over, the deformation is not used: the tube is
   joined instead, and the tool says why.
5. **Remesh** where the wall was stretched or squeezed by the carry or the deformation (by
   over 10 %), keeping creases of 25° or more as they are.
6. **Wall left inside the stent** (where a push was held back) by two percent of its radius or
   more is joined with the stent's tube, built from the same lumen about the stent's own axis
   and stopping at its ends. Usually there is none.

The wall keeps its vertices except where it was remeshed or joined. Speed: about as fast as
joining the tube (a sparse solve over the moved wall instead of a union).

### Strut texture

The stent's struts lie on the unrolled stent: `s` along its axis, `φ` around it in its
rotation-minimising frame (`mm_edit::stent_struts`).

- **Laser-cut rings**: rings of zigzag struts with *crowns* peaks around, each *ring length*
  long (adjusted so whole rings fill the stent), *ring gap* apart, joined by straight bridges
  from a crown of one ring to the facing crown of the next (neighbouring rings are turned
  half a cell) at every *bridge every*th crown, staggered from ring to ring: 1 closed cells,
  more open cells.
- **Braided**: *wires* wires winding each way as helices at the braid angle to the axis (at the
  stent's nominal diameter). Where two cross, the one on top stands on the other: twice a
  wire's thickness off the wall.
- Distances are measured on the deployed surface: along the axis in millimetres, around it as
  ρ Δφ at the local radius. So a stent held narrower than its nominal diameter keeps its
  number of cells around, each narrower, as a crimped stent's do.

On the shaped lumen:

1. **Where.** Wall within a strut's thickness outside the stent's lumen (struts let go of it by
   two thicknesses), within the stent and a strut's reach past its ends, not past the end
   blend. Wall farther out is a lumen wider than the stent, where the struts float
   (malapposed). A lumen's surface cannot show a strut off the wall, so those are left out;
   the readout gives the share of the struts' length lying on the wall (sampled every 0.2 mm,
   by a ray from the axis).
2. **Refined.** Edges longer than 1.3 × the wanted length at their midpoint are split, longest
   first, until none is: a third of a strut's width on and beside the struts, growing by half
   the distance beyond, up to the wall's own edge. Then that part is remeshed to those sizes.
   (At most 6 million triangles more: a finer texture needs wider struts or a coarser edge.)
3. **Raised.** Each vertex moves in towards the axis by the struts' height there:
   - bare: (1 − *Embedded*) × thickness, the strut's cross-section a rectangle with rounded
     edges (full height over its middle half, half height at its edge);
   - covered, struts inside the fabric: their whole thickness;
   - covered, struts outside the fabric: the fabric draped over each strut in a low ridge (its
     thickness high, back on the wall within three thicknesses of the strut's edge).

Speed and size for an 8 mm × 40 mm stent on a 0.35 mm wall: about 1 s and 280 000 more
triangles for laser-cut rings (0.15 mm struts), 2–3 s and 550 000 for a 12 × 2 wire braid.

### Covered stent

After the grip, carry and push:

- The vessel is cut across at both ends of the stent.
- Everything joined to the inside of the cuts is removed: the stented wall, and any aneurysm
  or side branch opening along it. Their open ends are counted as sealed off.
- The stent's tube is built in its place from the same rings as the bare stent's, measured on
  the straightened vessel before the push. Wider wall is narrowed to the stent, narrower wall
  is open as far as Stiffness allows, keeping its shape in between.
- A graft whose end lands in a lumen far wider than itself is flared to the wall there over a
  short distance, which can fold; with crossings, the tool says which end and suggests
  shortening the stent or moving that end (see Future work: landing zones).
- The tube flares into each cut over half a radius and is blended and remeshed into the
  vessel.
- Both ends of a covered stent must lie inside the vessel. The covered stretch must not be
  joined to the rest of the vessel another way round (a loop in the vessel tree).

## Limits

- **Geometric, not mechanical.** Straightness and Stiffness are proxies for bending and
  radial stiffness. There are no contact forces or deployment simulation. The deformed wall is
  a linear elastic model (a thin plate on an elastic foundation, one *spread* for the whole
  wall), not a hyperelastic, layered wall with tissue properties.
- **Deformed wall, straightened hard.** The straightening (the carry) can leave a crease where
  the vessel turns back at the stent's ends; deformed, the wall keeps it (the remesh can make
  it sharper), where a joined tube's flare covers it. Lower the straightness, or join the tube.
- **Struts are a heightfield** on the lumen: no undercut beneath a round wire, crowns are sharp
  corners rather than loops, and struts floating off the wall are left out. Not modelled:
  braided-stent foreshortening (the braid angle is the nominal one), strut tissue prolapse,
  flow diverters' fine meshes (they need edges far below what a lumen mesh can carry).
- **Nothing past the end blend changes:** no vertex moves and no triangle is rebuilt there,
  by the carry, the push, the tube's union, the covered stent's cut and join, or the remesh.
  A stent straightened across a bend therefore needs an end blend long enough for the vessel
  to turn back onto its course; with a short one the wall creases there (the tool warns).
- **Overlapping shells.** Pieces of the mesh that overlap the vessel without being joined to
  it (vessels merged without a union) are not treated as its wall.
- **Speed.** About 1 s per preview on an 800 000-triangle vessel (the union takes half).
  Straightening the whole vessel or covering takes longer; struts add 1–3 s and several
  hundred thousand triangles.

## What the tests check

- **`mm-edit` (`tests/stent_tests.rs`, `tests/cut_tests.rs`):**
  - centring and overhangs, in either order of ends;
  - a narrowing opened to a round lumen of the stent's radius (half way at 50 % stiffness);
    nothing moves at 0 % stiffness and 0 % straightness, and nothing past the end blend;
  - the G1 / G2 smoothest path on an arc is the arc, and G0 the chord;
  - straightening moves a bent vessel onto the stent with its rings kept round;
  - a stent end floating in a wide lumen leaves it alone;
  - a covered stent lines a dilated stretch and seals off a side branch;
  - a bare stent keeps a side branch open;
  - no self-crossings, valid, consistently oriented meshes;
  - a narrowing entered by a lip that leans back opens with no crossings;
  - a vessel whose course jogs gets a stent axis bending no tighter than its diameter;
  - at 50 % an elliptical narrowing opens half way each way across and stays elliptical;
    at 100 % it is round;
  - a carry torn into a step is evened out (no edge more than doubles), the rest unchanged;
  - outside the end blend, vertices keep their ids and positions;
  - a stent straightened across a bend changes nothing past the end blend (no vertex moved,
    no neighbourhood rebuilt), with the stretch itself straightened and opened;
  - a hairpin whose returning leg runs beside the stented stretch, every vertex marked as the
    vessel's own: the returning leg stays exactly as it was;
  - local cross-sections: a point inside a lumen, and the widest point inside a crescent;
  - deformed wall: a 5 mm stent in a 4 mm vessel is round at its radius along the stent,
    eases out past each end as the end blend sets (a shorter blend returns sooner), changes
    nothing past the end blend and keeps every vertex; with no end blend and spread 0 nothing
    past the stent's ends moves; remeshed, still open; a narrowing opened fully and half way
    at half stiffness; a bulge beside the stent creased without a spread, rounded with one;
  - struts: laser-cut rings (deformed and joined) stand their unembedded thickness off the
    wall, all on the wall, none past the stent; braided crossings twice as high; a covered
    stent's fabric draped over struts outside it;
  - the strut pattern (`stent_struts`): rings fill the stent with bridges ending on crowns,
    distances and heights (half height at a strut's edge), wrapping around, narrower stents
    keeping their cells around;
  - `struts_timing` (ignored): time and triangles for an 8 mm × 40 mm stent.
- **App (`tools/stent.rs`):**
  - a bent, eccentrically narrowed vessel, traced from its first end: bare (deformed and
    joined), straightened and covered stents, centred, opened, no crossings, sharpest crease
    under 30° (straightened with a longer end blend; deformed and straightened hard, under
    80°: the carry's crease, no fold), nothing changed past the end blend; with too short an end blend
    for the straightening, still nothing past it changes, and the tool says to lengthen it;
  - Measure's vessel diameters carry the stent's ends.
  - a trace that passes outside an eccentric narrowing is moved to the lumen's centre, stays
    smooth, and is unchanged past the ends;
  - the inscribed-sphere centerline finds an eccentric narrowing's centre and its radius.
- **Ignored tests on local data**, printing counts and timings only:
  - `POLYMIX_STENT_MESH=<file>`: stents along the longest branch;
  - `POLYMIX_STENT_PROJECT=<.polymix>` with `POLYMIX_STENT_ENDS` (and optionally
    `POLYMIX_STENT_AXES`, `POLYMIX_STENT_LENGTH`): a stent between given ends, as
    `mesh_tool_state` reports them.

## Future work

### Covered stents: what the basic model leaves out

- **Landing zones wider than the stent.** Today the fabric flares to the wall. A real graft
  leaves a gap there, and flow can run around its edge (a type I endoleak). Model the fabric
  as a thin wall with the gap open, or report the gap.
- **Fenestrated, branched and chimney grafts.** Keep chosen side branches open through the
  fabric (click the branches to spare).
- **Partial and combined devices:**
  - a covered segment within a bare stent;
  - overlapping and telescoping stents;
  - a stent placed inside an earlier stent.
- **Fabric permeability.** Treat the fabric as a porous zone for CFD instead of a solid wall.
  This also applies to flow diverters.
- **Excluded volume.** The sealed-off sac or branch could be kept as a separate object, for
  thrombosis or volume studies, instead of being deleted.

### Stents in general

- **Braided-stent foreshortening.** A braided stent gets longer when it is held narrower than
  its labelled diameter (as in venous Wallstent-type devices). Use the length–diameter
  relation from manufacturers' tables, applied along the deployed radius.
- **Struts.** Done as a heightfield (laser-cut rings, braids). Still to do: struts floating off
  the wall (malapposed) as their own geometry, rounded crowns, braided foreshortening, tissue
  prolapse between struts, flow diverters as a porous layer.
- **Wall mechanics.** The deformed wall's spread could vary along the vessel (stiff dura,
  compliant granulations), and the stent's opening could come from the balance of its radial
  force and the wall's stiffness rather than the *Stiffness* share.
- **Mechanics.** Deployment by finite elements (crimp, release, contact) to set straightening
  and opening from material properties instead of sliders. Wall stiffness could also vary
  along the vessel: dural sinus walls are stiff, arachnoid granulations compliant.
- **Device catalogue.** Diameter × length options of common venous and arterial stents, and
  oversizing guidance from the end diameters.
- **Non-round lumens.** Dural sinuses are triangular in cross-section. A stent at 100 %
  stiffness rounds them; an ovality allowance could keep some of their shape.
- **Several stents** in one session, and a stent that crosses a bifurcation into one branch.
  Today the path runs through the junction and the other branch's ostium is pushed open.
- **Export** the stent itself (axis and surface) as a separate object for post-processing and
  figures.

[`place_stent`]: ../crates/mm-edit/src/stent.rs
[`apply_stent`]: ../crates/mm-edit/src/stent.rs

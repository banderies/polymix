//! MPR: the three planes as one set that is moved and turned by the scout lines in the views,
//! as in Visage 7. Each view has a frame in its plane's colour, and shows the other two planes
//! as lines in theirs:
//!
//! | On a line | Drag |
//! |---|---|
//! | where the lines cross | moves both planes |
//! | the line | moves its plane |
//! | a dot | turns the two planes about the crossing |
//! | a triangle, near the edge | sets the slab's thickness (dashed lines show it) |
//!
//! Small arrows beside each line point the way its view looks. While a tool has the left
//! button (a brush, a ruler) only the dots and triangles are handles, and the lines leave a gap
//! at the crossing: the lines and the crossing lie where the tool works.
//!
//! Until a plane is turned the views follow the voxel grid ([`ViewState::frames`] `None`), so
//! MPR shows the very slices the 2D views do.

use crate::layers::{Slab, SlabMode};
use crate::oblique::{rotated, Frame};
use crate::slice_view::{contains, grid_frames, on_plane, slide, towards, within, ViewMap, ViewState, PLANES};
use egui::{pos2, Align2, Color32, CursorIcon, FontId, Pos2, Rect, Shape, Stroke, Vec2};
use glam::DVec3;
use mm_volume::load::LoadedVolume;
use mm_volume::slice::{plane_axes, Plane};

/// The planes' colours in MPR, as in Visage: blue axial, green coronal, red sagittal.
pub fn mpr_colour(p: Plane) -> Color32 {
    match p {
        Plane::Axial => Color32::from_rgb(64, 110, 255),
        Plane::Coronal => Color32::from_rgb(0, 214, 60),
        Plane::Sagittal => Color32::from_rgb(236, 48, 48),
    }
}

/// Where the handles are, in points from the view's edge along the line.
const SLAB_AT: f32 = 34.0;
const ARROW_AT: f32 = 58.0;
const TURN_AT: f32 = 84.0;
/// A triangle's height, half its width, and its tip's distance from the line of a thin slice.
const TRIANGLE: Vec2 = Vec2::new(6.0, 8.0);
const TIP: f32 = 1.0;
/// How near the pointer has to be to a handle, a line and the crossing.
const NEAR_HANDLE: f32 = 9.0;
const NEAR_LINE: f32 = 4.0;
pub const NEAR_CENTRE: f32 = 10.0;
/// The gap at the crossing while a tool has the left button.
const GAP: f32 = 16.0;
/// A press has to move this far to be a drag of a handle rather than a click.
const STARTS_AT: f32 = 2.0;
/// The thickest slab the triangles set (mm), as the slab's field allows.
const MAX_SLAB_MM: f64 = 200.0;

/// What of the scout lines is under the pointer (the plane as an index into [`PLANES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Centre,
    Line(usize),
    Turn(usize),
    Slab(usize),
}

/// Another plane's line in a view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scout {
    /// The plane whose line it is (index into [`PLANES`]).
    pub other: usize,
    /// Where the lines cross.
    pub centre: Pos2,
    /// Along the line, and the way the other view looks (across the line), on the screen.
    pub dir: Vec2,
    pub look: Vec2,
    /// The line's ends at the view's edges.
    pub ends: [Pos2; 2],
    /// Half the slab's thickness on the screen (0: a thin slice).
    pub half: f32,
    /// How much farther from each end its handles are than usual ([`Self::keep_clear`]).
    pub clear: [f32; 2],
}

impl Scout {
    /// Have the handles at an end stand past `text`, where one of them would cross it.
    pub fn keep_clear(&mut self, text: Rect) {
        let text = text.expand(3.0);
        for (k, sign) in [(0, 1.0), (1, -1.0)] {
            let (end, way) = (self.ends[k], self.dir * sign);
            // (The dot, the arrow and the triangles, each as large as it is drawn.)
            let handles = [(TURN_AT, 0.0, 5.0), (ARROW_AT, -10.0, 9.0), (SLAB_AT, self.half + TIP + TRIANGLE.y * 0.5, TRIANGLE.x), (SLAB_AT, -self.half - TIP - TRIANGLE.y * 0.5, TRIANGLE.x)];
            let crosses = |more: f32| handles.iter().any(|&(at, off, size)| text.expand(size).contains(end + way * (at + more) + self.look * off));
            self.clear[k] = (0..100).map(|n| n as f32 * 4.0).find(|&more| !crosses(more)).unwrap_or(0.0);
        }
    }

    /// The points `at` points from each end, where the handles have room (`at` shrinks when the
    /// crossing is near that end).
    fn at(&self, at: f32) -> impl Iterator<Item = Pos2> + '_ {
        let inside = (self.centre - self.ends[0]).dot(self.dir) > 0.0 && (self.ends[1] - self.centre).dot(self.dir) > 0.0;
        self.ends.into_iter().zip([1.0, -1.0]).zip(self.clear).filter_map(move |((end, sign), clear)| {
            let room = if inside { end.distance(self.centre) } else { self.ends[0].distance(self.ends[1]) * 0.5 };
            let scale = |clear: f32| ((room - clear - NEAR_CENTRE - NEAR_HANDLE) / TURN_AT).min(1.0);
            // (Where there is no room past what they are to keep clear of, they cross it.)
            let clear = if scale(clear) > 0.45 { clear } else { 0.0 };
            let scale = scale(clear);
            (scale > 0.45).then(|| end + self.dir * (sign * (clear + at * scale)))
        })
    }

    /// The triangles: the line's point each belongs to and its side of the line.
    fn triangles(&self) -> impl Iterator<Item = (Pos2, Vec2)> + '_ {
        self.at(SLAB_AT).flat_map(|p| [(p, self.look), (p, -self.look)])
    }

    /// The middle of the triangle at `p` on side `n`.
    fn triangle_middle(&self, (p, n): (Pos2, Vec2)) -> Pos2 {
        p + n * (self.half + TIP + TRIANGLE.y * 0.5)
    }
}

/// The lines of the other two planes in the view `map` shows; none for a plane parallel to it.
pub(crate) fn scouts(map: &ViewMap, vol: &LoadedVolume, state: &ViewState) -> Vec<Scout> {
    let index = plane_index(map.plane);
    let frames = state.frames.unwrap_or_else(|| grid_frames(vol));
    let view = frames[index];
    // Along the grid the lines run through the voxels the views show.
    let cursor = if map.oblique.is_some() { state.cursor } else { state.cursor.round() };
    let centre = map.project(cursor).0;
    let flat = |v: DVec3| Vec2::new(v.dot(view[0]) as f32, v.dot(view[1]) as f32);
    let ppm = map.points_per_mm(vol.geometry.spacing);
    (0..3)
        .filter(|&k| k != index)
        .filter_map(|k| {
            let (dir, look) = (flat(view[2].cross(frames[k][2])), flat(frames[k][0].cross(frames[k][1])));
            if dir.length() < 1e-6 || look.length() < 1e-6 {
                return None;
            }
            let (dir, look) = (dir.normalized(), look.normalized());
            let ends = clip(map.rect, centre, dir)?;
            Some(Scout { other: k, centre, dir, look, ends, half: (slab_mm(map, vol, state, k) * 0.5) as f32 * ppm, clear: [0.0; 2] })
        })
        .collect()
}

/// How thick the slab of view `k` is (mm; 0 for a thin slice): whole slices along the grid.
fn slab_mm(map: &ViewMap, vol: &LoadedVolume, state: &ViewState, k: usize) -> f64 {
    if state.slab.mode == SlabMode::Off {
        return 0.0;
    }
    if map.oblique.is_some() {
        return state.slab.mm;
    }
    grid_slab_mm(vol, state.slab.mm, k)
}

/// How thick a slab of `mm` along the grid is in view `k`: whole slices.
pub(crate) fn grid_slab_mm(vol: &LoadedVolume, mm: f64, k: usize) -> f64 {
    let spacing = vol.geometry.spacing[plane_axes(&vol.geometry, PLANES[k]).slice];
    (2 * Slab { mode: SlabMode::Max, mm }.half(spacing) + 1) as f64 * spacing
}

fn plane_index(p: Plane) -> usize {
    PLANES.iter().position(|x| *x == p).unwrap_or(0)
}

/// The stretch of the line through `c` along `dir` within `rect`.
fn clip(rect: Rect, c: Pos2, dir: Vec2) -> Option<[Pos2; 2]> {
    let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
    for (p, d, lo, hi) in [(c.x, dir.x, rect.left(), rect.right()), (c.y, dir.y, rect.top(), rect.bottom())] {
        if d.abs() < 1e-6 {
            if p < lo || p > hi {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo - p) / d, (hi - p) / d);
        (t0, t1) = (t0.max(a.min(b)), t1.min(a.max(b)));
    }
    (t0 < t1).then(|| [c + dir * t0, c + dir * t1])
}

/// What is under `p`: with `busy` (a tool has the left button) only the dots and triangles.
pub(crate) fn hit(scouts: &[Scout], p: Pos2, busy: bool) -> Option<Part> {
    let near = |q: Pos2, r: f32| q.distance(p) <= r;
    for s in scouts {
        if s.at(TURN_AT).any(|q| near(q, NEAR_HANDLE)) {
            return Some(Part::Turn(s.other));
        }
    }
    for s in scouts {
        if s.triangles().any(|t| near(s.triangle_middle(t), NEAR_HANDLE)) {
            return Some(Part::Slab(s.other));
        }
    }
    if busy {
        return None;
    }
    if scouts.first().is_some_and(|s| near(s.centre, NEAR_CENTRE)) {
        return Some(Part::Centre);
    }
    let off = |s: &Scout| (p - s.centre).dot(s.look).abs();
    scouts.iter().filter(|s| off(s) <= NEAR_LINE).min_by(|a, b| off(a).total_cmp(&off(b))).map(|s| Part::Line(s.other))
}

/// A drag of a handle: everything is worked out from where it started, so nothing drifts.
#[derive(Clone, Debug)]
pub(crate) struct Grab {
    pub part: Part,
    press: Pos2,
    map: ViewMap,
    look: Vec2,
    centre: Pos2,
    cursor: DVec3,
    frames: [Frame; 3],
    /// What the drag changes, as it was.
    before: (DVec3, Option<[Frame; 3]>, Slab),
    /// The slab's thickness (0: thin) and how a thick one combines its slices.
    slab: (f64, SlabMode),
    /// It has moved far enough to be a drag.
    pub moved: bool,
    /// How far the planes have been turned (degrees, as seen on the screen).
    turned: f64,
}

impl Grab {
    pub fn new(part: Part, press: Pos2, map: ViewMap, scouts: &[Scout], vol: &LoadedVolume, state: &ViewState) -> Self {
        let of = match part {
            Part::Line(k) | Part::Turn(k) | Part::Slab(k) => scouts.iter().find(|s| s.other == k),
            Part::Centre => scouts.first(),
        };
        let mode = if state.slab.mode == SlabMode::Off { SlabMode::Max } else { state.slab.mode };
        let mm = if let Part::Slab(k) = part { slab_mm(&map, vol, state, k) } else { 0.0 };
        Self {
            part,
            press,
            map,
            look: of.map_or(Vec2::ZERO, |s| s.look),
            centre: of.map_or(press, |s| s.centre),
            cursor: state.cursor,
            frames: state.frames.unwrap_or_else(|| grid_frames(vol)),
            before: (state.cursor, state.frames, state.slab),
            slab: (mm, mode),
            moved: false,
            turned: 0.0,
        }
    }

    /// The drag has moved the crosshair (a line's, or the middle's).
    pub fn moves_planes(&self) -> bool {
        self.moved && matches!(self.part, Part::Line(_) | Part::Centre)
    }

    /// The view as it was when the drag started.
    pub fn map(&self) -> &ViewMap {
        &self.map
    }

    /// Everything back to where the drag started.
    pub fn undo(&self, state: &mut ViewState) {
        (state.cursor, state.frames, state.slab) = self.before;
    }

    /// The pointer is at `p` now: move, turn or thicken the planes in `state`.
    pub fn drag(&mut self, p: Pos2, vol: &LoadedVolume, state: &mut ViewState) {
        self.moved |= p.distance(self.press) > STARTS_AT;
        if !self.moved {
            return;
        }
        let g = &vol.geometry;
        let voxels = self.map.voxel_at(p) - self.map.voxel_at(self.press);
        let moved = g.world(self.map.voxel_at(p)) - g.world(self.map.voxel_at(self.press));
        // (Beside another image the crosshair may lie outside this one: it is not pulled in.)
        let inside = contains(vol, self.cursor);
        match self.part {
            Part::Centre if !inside => state.cursor = self.cursor_at(moved, vol),
            Part::Centre => {
                let to = self.cursor_at(moved, vol);
                state.cursor = self.map.oblique.map_or_else(|| within(vol, to), |g| on_plane(vol, self.cursor, g.frame[2], to));
            }
            // Along the grid a line is a slice: only which one changes (a sheared grid's normals
            // run across its axes).
            Part::Line(k) if self.before.1.is_none() => {
                let a = plane_axes(g, PLANES[k]).slice;
                let mut to = self.cursor;
                to[a] = (to[a] + voxels[a]).clamp(0.0, vol.dims[a] as f64 - 1.0);
                state.cursor = to;
            }
            Part::Line(k) if !inside => {
                let n = self.frames[k][2];
                state.cursor = g.matrix().inverse().transform_point3(slide(vol, g.world(self.cursor), n, moved.dot(n)));
            }
            Part::Line(k) => {
                let n = self.frames[k][2];
                state.cursor = towards(vol, self.cursor, self.cursor_at(n * moved.dot(n), vol));
            }
            Part::Turn(_) => {
                let index = plane_index(self.map.plane);
                let turn = (p - self.centre).angle() - (self.press - self.centre).angle();
                let turn = turn.sin().atan2(turn.cos());
                self.turned = -turn.to_degrees() as f64;
                state.frames = Some(turned(self.frames, index, turn as f64));
            }
            Part::Slab(_) => {
                let off = |q: Pos2| (q - self.centre).dot(self.look).abs();
                let mm = self.slab.0 + 2.0 * ((off(p) - off(self.press)) / self.map.points_per_mm(g.spacing).max(1e-6)) as f64;
                let thinnest = g.spacing.iter().copied().fold(f64::INFINITY, f64::min);
                if mm < thinnest * 1.5 {
                    state.slab.mode = SlabMode::Off;
                } else {
                    state.slab.mode = self.slab.1;
                    state.slab.mm = ((mm * 10.0).round() * 0.1).min(MAX_SLAB_MM);
                }
            }
        }
    }

    /// The point `by` (RAS mm) from where the cursor was when the drag started.
    fn cursor_at(&self, by: DVec3, vol: &LoadedVolume) -> DVec3 {
        vol.geometry.matrix().inverse().transform_point3(vol.geometry.world(self.cursor) + by)
    }

    /// What the drag has set, in words.
    fn readout(&self, state: &ViewState) -> Option<String> {
        match self.part {
            _ if !self.moved => None,
            Part::Turn(_) => Some(format!("{:+.1}°", self.turned)),
            Part::Slab(_) if state.slab.mode == SlabMode::Off => Some("Thin".into()),
            Part::Slab(_) => Some(format!("{} {:.1} mm", state.slab.mode.label(), state.slab.mm)),
            _ => None,
        }
    }
}

/// The frames with the two planes other than `index` turned about its normal by `angle`
/// (radians, clockwise on that view's screen): their lines there follow the pointer.
pub fn turned(mut frames: [Frame; 3], index: usize, angle: f64) -> [Frame; 3] {
    let [right, down, normal] = frames[index];
    // Clockwise on the screen is right → down, about right × down: the normal, or against it.
    let angle = angle * right.cross(down).dot(normal).signum();
    for (_, f) in frames.iter_mut().enumerate().filter(|(j, _)| *j != index) {
        *f = rotated(*f, normal, angle);
    }
    frames
}

/// Draw the view's frame, the lines and their handles; `hot`: what is under the pointer or
/// being dragged. (No `handles`: only the lines and the slabs' faces.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint(ui: &egui::Ui, map: &ViewMap, scouts: &[Scout], state: &ViewState, busy: bool, handles: bool, hot: Option<Part>, grab: Option<&Grab>, pointer: Option<Pos2>) {
    let painter = ui.painter_at(map.rect);
    for s in scouts {
        let colour = mpr_colour(PLANES[s.other]);
        let on = |part: Part| hot == Some(part) || (hot == Some(Part::Centre) && matches!(part, Part::Line(_)));
        let stroke = Stroke::new(if on(Part::Line(s.other)) { 2.0 } else { 1.0 }, colour);
        if busy {
            // A gap where the tool works.
            for (end, sign) in s.ends.into_iter().zip([-1.0, 1.0]) {
                let from = s.centre + s.dir * (sign * GAP);
                if (end - from).dot(s.dir) * sign > 0.0 {
                    painter.line_segment([from, end], stroke);
                }
            }
        } else {
            painter.line_segment(s.ends, stroke);
        }
        // The slab's faces.
        if s.half > 0.5 {
            for n in [s.look, -s.look] {
                painter.extend(Shape::dashed_line(&s.ends.map(|e| e + n * s.half), Stroke::new(1.0, colour), 5.0, 6.0));
            }
        }
        if !handles {
            continue;
        }
        // Which way the other view looks: towards its line.
        let faint = Stroke::new(1.0, colour.gamma_multiply(0.6));
        for p in s.at(ARROW_AT) {
            let (tail, tip) = (p - s.look * 18.0, p - s.look * 2.0);
            painter.line_segment([tail, tip], faint);
            for side in [s.dir, -s.dir] {
                painter.line_segment([tip, tip - s.look * 5.0 + side * 4.0], faint);
            }
        }
        for p in s.at(TURN_AT) {
            painter.circle_filled(p, if on(Part::Turn(s.other)) { 5.0 } else { 3.0 }, colour);
        }
        let wide = Stroke::new(if on(Part::Slab(s.other)) { 2.0 } else { 1.0 }, colour);
        for (p, n) in s.triangles() {
            let tip = p + n * (s.half + TIP);
            let base = tip + n * TRIANGLE.y;
            painter.add(Shape::closed_line(vec![tip, base + s.dir * TRIANGLE.x, base - s.dir * TRIANGLE.x], wide));
        }
    }
    painter.rect_stroke(map.rect, 0.0, Stroke::new(1.5, mpr_colour(map.plane)), egui::StrokeKind::Inside);
    let (Some(part), Some(p)) = (hot, pointer) else { return };
    cursor(ui, &painter, scouts, part, p);
    if let Some(text) = grab.and_then(|g| g.readout(state)) {
        let galley = painter.layout_no_wrap(text, FontId::proportional(13.0), Color32::WHITE);
        let at = Align2::LEFT_BOTTOM.anchor_size(p + Vec2::new(16.0, -10.0), galley.size());
        painter.rect_filled(at.expand(3.0), 3.0, Color32::from_black_alpha(190));
        painter.galley(at.min, galley, Color32::WHITE);
    }
}

/// The pointer's shape over a handle.
fn cursor(ui: &egui::Ui, painter: &egui::Painter, scouts: &[Scout], part: Part, p: Pos2) {
    let across = |k: usize| {
        // The double arrow nearest to the way the line moves (across itself).
        let n = scouts.iter().find(|s| s.other == k).map_or(Vec2::Y, |s| s.look);
        let eighth = (n.angle().to_degrees().rem_euclid(180.0) / 45.0).round() as i32 % 4;
        [CursorIcon::ResizeHorizontal, CursorIcon::ResizeNwSe, CursorIcon::ResizeVertical, CursorIcon::ResizeNeSw][eighth as usize]
    };
    ui.ctx().set_cursor_icon(match part {
        Part::Centre => CursorIcon::Move,
        Part::Line(k) | Part::Slab(k) => across(k),
        // (Drawn below, in the view only.)
        Part::Turn(_) if painter.clip_rect().contains(p) => CursorIcon::None,
        Part::Turn(_) => CursorIcon::Grabbing,
    });
    if let Part::Turn(_) = part {
        // A round arrow (no system pointer has one).
        let at = |deg: f32, r: f32| pos2(p.x + r * deg.to_radians().cos(), p.y + r * deg.to_radians().sin());
        let arc: Vec<Pos2> = (0..=24).map(|i| at(-160.0 + i as f32 * 10.5, 9.0)).collect();
        let head = vec![at(-160.0, 5.0), at(-160.0, 13.0), at(-198.0, 9.5)];
        painter.add(Shape::line(arc.clone(), Stroke::new(4.0, Color32::BLACK)));
        painter.add(Shape::line(arc, Stroke::new(1.8, Color32::WHITE)));
        painter.add(Shape::convex_polygon(head, Color32::WHITE, Stroke::new(1.0, Color32::BLACK)));
    }
}

/// How far (degrees) a view's plane is turned from the voxel grid's.
pub(crate) fn obliquity(vol: &LoadedVolume, frame: &Frame, index: usize) -> f64 {
    let g = grid_frames(vol)[index];
    // The frame's turn as a whole (a plane turned within itself is turned too).
    let trace: f64 = (0..3).map(|a| frame[a].dot(g[a])).sum();
    ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oblique::standard_frame;
    use crate::{SliceOptions, SliceView};
    use mm_volume::geometry::Geometry;

    /// Layouts of the same patient: RAS, DICOM axial (LPS) and a sagittal acquisition.
    fn vols() -> Vec<LoadedVolume> {
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        [[x, y, z], [-x, -y, z], [-y, -z, x]]
            .map(|axes| {
                let g = Geometry::from_axes([40, 40, 40, 1], [1.0; 3], axes, (axes[0] + axes[1] + axes[2]) * -19.5);
                LoadedVolume::from_values("t", [40; 3], (0..64_000).map(|n| (n % 97) as f32).collect(), g)
            })
            .into()
    }

    /// The three views side by side, each 300 × 300 points, driven by pointer events.
    struct Rig {
        ctx: egui::Context,
        vol: LoadedVolume,
        state: ViewState,
        views: [SliceView; 3],
        opts: SliceOptions,
        clicks: usize,
        tool_drags: usize,
        at: Pos2,
    }

    impl Rig {
        fn new(vol: LoadedVolume) -> Self {
            let state = ViewState { mpr: true, cursor: DVec3::new(22.0, 17.0, 20.0), ..ViewState::new(&vol) };
            let mut rig = Self { ctx: egui::Context::default(), vol, state, views: PLANES.map(SliceView::new), opts: SliceOptions::default(), clicks: 0, tool_drags: 0, at: Pos2::ZERO };
            rig.frame(vec![]);
            rig.frame(vec![]);
            rig
        }

        fn rect(k: usize) -> Rect {
            Rect::from_min_size(pos2(k as f32 * 300.0, 0.0), Vec2::splat(300.0))
        }

        fn frame(&mut self, events: Vec<egui::Event>) {
            let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 300.0))), events, ..Default::default() };
            let ctx = self.ctx.clone();
            let _ = ctx.run_ui(raw, |ui| {
                for k in 0..3 {
                    let r = ui.scope_builder(egui::UiBuilder::new().max_rect(Self::rect(k)), |ui| self.views[k].ui(ui, &self.vol, &mut self.state, None, &self.opts)).inner;
                    self.clicks += usize::from(r.clicked_voxel.is_some());
                    self.tool_drags += usize::from(r.left_drag_voxel.is_some());
                }
            });
        }

        fn button(p: Pos2, pressed: bool) -> egui::Event {
            egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
        }

        fn press(&mut self, p: Pos2) {
            self.frame(vec![egui::Event::PointerMoved(p)]);
            self.frame(vec![Self::button(p, true)]);
            self.at = p;
        }

        fn drag_to(&mut self, p: Pos2) {
            for s in 1..=5 {
                self.frame(vec![egui::Event::PointerMoved(self.at.lerp(p, s as f32 / 5.0))]);
            }
            self.at = p;
        }

        fn release(&mut self) {
            self.frame(vec![Self::button(self.at, false)]);
            self.frame(vec![]);
        }

        fn drag(&mut self, a: Pos2, b: Pos2) {
            self.press(a);
            self.drag_to(b);
            self.release();
        }

        fn map(&self, k: usize) -> ViewMap {
            self.views[k].map_now(&self.vol, &self.state, Self::rect(k))
        }

        fn scout(&self, k: usize, other: usize) -> Scout {
            *scouts(&self.map(k), &self.vol, &self.state).iter().find(|s| s.other == other).expect("a line")
        }

        fn world(&self) -> DVec3 {
            self.vol.geometry.world(self.state.cursor)
        }
    }

    /// A line that comes in over the view's title: its dots and triangles stand past it, where they
    /// are drawn and where they are taken hold of alike.
    #[test]
    fn handles_stand_clear_of_the_title() {
        let title = Rect::from_min_max(pos2(8.0, 6.0), pos2(150.0, 22.0));
        let line = |centre: Pos2, dir: Vec2, half: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(500.0, 300.0));
            Scout { other: 1, centre, dir, look: dir.rot90(), ends: clip(rect, centre, dir).unwrap(), half, clear: [0.0; 2] }
        };
        let handles = |s: &Scout| s.at(TURN_AT).chain(s.at(ARROW_AT)).chain(s.triangles().map(|t| s.triangle_middle(t))).collect::<Vec<_>>();
        for (centre, dir, half) in [(pos2(250.0, 15.0), Vec2::X, 0.0), (pos2(250.0, 20.0), Vec2::new(1.0, 0.04).normalized(), 0.0), (pos2(200.0, 100.0), Vec2::new(1.0, 0.55).normalized(), 0.0), (pos2(250.0, 45.0), Vec2::X, 26.0)] {
            let mut s = line(centre, dir, half);
            let was = handles(&s);
            assert!(was.iter().any(|p| title.expand(8.0).contains(*p)), "one is over it");
            s.keep_clear(title);
            let now = handles(&s);
            assert_eq!(now.len(), was.len());
            assert!(!now.iter().any(|p| title.contains(*p)), "{centre} {dir}: {now:?}");
            assert_eq!(s.clear[1], 0.0, "the other end's stay");
        }
        // One that comes nowhere near it is as it was; nor is there a way past it in a small view.
        let mut s = line(pos2(250.0, 150.0), Vec2::X, 0.0);
        s.keep_clear(title);
        assert_eq!(s.clear, [0.0; 2]);
        let mut s = line(pos2(180.0, 15.0), Vec2::X, 0.0);
        let was = handles(&s);
        s.keep_clear(title);
        assert_eq!(handles(&s), was);
        // In a view itself: the dot is where it is drawn.
        let mut r = Rig::new(vols().remove(0));
        r.state.cursor.y = 38.0;
        r.frame(vec![]);
        r.frame(vec![]);
        let map = r.map(0);
        let s = *r.views[0].scouts(&map, &r.vol, &r.state).iter().find(|s| s.other == 2).unwrap();
        assert!(s.clear.iter().any(|c| *c > 20.0), "{:?}", s.clear);
        for dot in s.at(TURN_AT) {
            r.state.frames = None;
            r.frame(vec![]);
            r.drag(dot, dot + Vec2::new(0.0, 12.0));
            assert!(r.state.frames.is_some(), "turned by it");
        }
    }

    #[test]
    fn frames_along_the_grid_are_the_views() {
        for vol in vols() {
            let frames = grid_frames(&vol);
            for (k, p) in PLANES.into_iter().enumerate() {
                for (a, b) in frames[k].iter().zip(standard_frame(p)) {
                    assert!(a.abs_diff_eq(b, 1e-12), "{p:?}: {a} {b}");
                }
            }
        }
        // A tilted gantry: at right angles all the same.
        let g = Geometry::from_axes([9, 9, 9, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::new(0.0, 0.3, 1.0).normalize()], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [9; 3], vec![0.0; 729], g);
        for f in grid_frames(&vol) {
            assert!(f[0].dot(f[1]).abs() < 1e-12 && f[0].dot(f[2]).abs() < 1e-12 && f[1].dot(f[2]).abs() < 1e-12);
        }
    }

    #[test]
    fn dragging_a_line_moves_its_plane_alone() {
        for vol in vols() {
            let mut r = Rig::new(vol);
            for k in 0..3 {
                for other in (0..3).filter(|&o| o != k) {
                    let s = r.scout(k, other);
                    let before = r.world();
                    // Grabbed where nothing else is.
                    let all = scouts(&r.map(k), &r.vol, &r.state);
                    let p = (0..100).map(|n| s.centre.lerp(s.ends[1], n as f32 / 100.0)).find(|&p| hit(&all, p, false) == Some(Part::Line(other))).unwrap();
                    let ppm = r.map(k).points_per_mm(r.vol.geometry.spacing);
                    r.drag(p, p + s.look * (3.0 * ppm) + s.dir * 11.0);
                    let by = r.world() - before;
                    let normal = grid_frames(&r.vol)[other][2];
                    assert!((by.dot(normal).abs() - 3.0).abs() < 1e-3 && (by - normal * by.dot(normal)).length() < 1e-3, "view {k}, line {other}: {by}");
                    assert!((r.scout(k, other).centre - s.centre - s.look * (3.0 * ppm)).length() < 0.01, "the line is under the pointer");
                    assert!(r.state.frames.is_none(), "nothing turned: the slices are the grid's");
                }
            }
        }
    }

    #[test]
    fn dragging_the_crossing_moves_both_planes() {
        let mut r = Rig::new(vols().remove(1));
        let c = r.scout(2, 0).centre;
        let z = r.state.cursor;
        r.drag(c + Vec2::new(3.0, -2.0), c + Vec2::new(-27.0, 43.0));
        let moved = r.scout(2, 0).centre - c;
        assert!((moved - Vec2::new(-30.0, 45.0)).length() < 8.0, "on whole voxels: {moved}");
        assert_ne!(r.state.cursor, z);
        assert_eq!(r.clicks, 0, "a drag of the crossing is no click");
    }

    /// How far the cursor has left the plane of view `k` through `from` (mm).
    fn off_plane(r: &Rig, k: usize, from: DVec3) -> f64 {
        (r.world() - from).dot(r.state.frames.unwrap()[k][2]).abs()
    }

    #[test]
    fn outside_the_volume_a_turned_plane_stays_where_it_is() {
        for k in 0..3 {
            let mut r = Rig::new(vols().remove(1));
            // (Turned in the next view, so that view `k` cuts the volume askew.)
            r.state.frames = Some(turned(turned(grid_frames(&r.vol), (k + 1) % 3, 0.6), (k + 2) % 3, 0.4));
            r.frame(vec![]);
            let (from, c) = (r.world(), r.scout(k, (k + 1) % 3).centre);
            for way in [Vec2::new(130.0, 125.0), Vec2::new(-128.0, 60.0), Vec2::new(20.0, -135.0)] {
                r.drag(c, Rig::rect(k).center() + way);
                assert!(off_plane(&r, k, from) < 1e-6, "the crossing, view {k}, {way}: {}", off_plane(&r, k, from));
                let v = r.state.cursor;
                assert!((0..3).all(|a| (0.0..=39.0).contains(&v[a])), "in the volume: {v}");
                r.state.cursor = DVec3::new(22.0, 17.0, 20.0);
                r.frame(vec![]);
            }
            r.opts.crosshair = false;
            let p = Rig::rect(k).center() + Vec2::new(128.0, 122.0);
            r.press(p);
            r.release();
            assert!(r.clicks > 0 && off_plane(&r, k, from) < 1e-6, "a click, view {k}");
        }
    }

    #[test]
    fn on_the_outermost_slices_clicks_and_drags_reach_where_they_point() {
        // Spacings and origins as scanners give them: positions go through RAS and back with
        // rounding errors.
        let at = |n: usize, k: f64| (0.31 + k * 0.173 + n as f64 * 0.0917) % 1.0;
        for n in 0..40 {
            let dims = [30, 26, if n % 4 == 0 { 1 } else { 18 }];
            let g = Geometry::from_axes([dims[0], dims[1], dims[2], 1], [0.4883 + at(n, 1.0) * 0.1, 0.5127, 1.2503], [DVec3::NEG_X, DVec3::NEG_Y, DVec3::Z], DVec3::new(-117.3 * at(n, 2.0), 88.71 * at(n, 3.0), -431.9 * at(n, 4.0)));
            let vol = LoadedVolume::from_values("t", dims, vec![0.0; dims.iter().product()], g);
            let end = dims[2] as f64 - 1.0;
            for z in [0.0, end] {
                let from = DVec3::new(12.0, 9.0, z);
                // The axial view keeps its plane.
                let frames = turned(grid_frames(&vol), 0, 0.2 + at(n, 5.0));
                let grid = crate::oblique::ObliqueGrid::new(&vol, frames[0], from);
                for k in 0..10 {
                    let to = DVec3::new(29.0 * at(k, 6.0), 25.0 * at(k, 7.0), z);
                    let (u, v, _) = grid.pixel(grid.to_world.transform_point3(to));
                    let back = grid.to_voxel.transform_point3(grid.world(u, v));
                    for got in [on_plane(&vol, from, frames[0][2], back), towards(&vol, from, back)] {
                        assert!(got.distance(to) < 1e-6, "{got} for {to} in {dims:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_point_outside_goes_to_the_nearest_on_the_plane() {
        let vol = vols().remove(0);
        let from = DVec3::new(22.0, 17.0, 20.0);
        let mut far = 0.0f64;
        for (n, normal) in [DVec3::new(0.3, 0.2, 1.0), DVec3::new(1.0, -0.4, 0.1), DVec3::new(0.02, 0.0, 1.0), DVec3::Y].into_iter().enumerate() {
            let normal = normal.normalize();
            let side = normal.any_orthonormal_vector();
            let up = normal.cross(side);
            for k in 0..24 {
                let turn = k as f64 * 0.27 + n as f64;
                let to = from + (side * turn.cos() + up * turn.sin()) * (k as f64 * 3.0);
                let got = on_plane(&vol, from, normal, to);
                assert!((got - from).dot(normal).abs() < 1e-6 && within(&vol, got) == got, "{to} -> {got}");
                // No worse than going straight there.
                assert!(got.distance(to) <= towards(&vol, from, to).distance(to) + 1e-6);
                far = far.max(got.distance(from));
            }
        }
        assert!(far > 15.0);
    }

    #[test]
    fn going_between_two_sections_of_a_vessel_does_not_walk_the_views_away() {
        let mut r = Rig::new(vols().remove(1));
        let sections = [(DVec3::new(20.0, 20.0, 4.0), DVec3::Z), (DVec3::new(28.0, 20.0, 34.0), DVec3::new(1.0, 0.0, 1.0))];
        let mut seen: Vec<Vec<ViewMap>> = Vec::new();
        for n in 0..12 {
            let (cursor, tangent) = sections[n % 2];
            r.state.cursor = cursor;
            r.state.frames = Some(crate::oblique::along_vessel(tangent).0);
            r.frame(vec![]);
            r.frame(vec![]);
            seen.push((0..3).map(|k| r.map(k)).collect());
        }
        assert_eq!(seen[2], seen[10]);
        assert_eq!(seen[3], seen[11]);
    }

    #[test]
    fn a_second_button_gives_the_drag_up() {
        let mut r = Rig::new(vols().remove(1));
        let s = r.scout(0, 1);
        let dot = s.at(TURN_AT).next().unwrap();
        r.press(dot);
        r.drag_to(dot + Vec2::new(30.0, 30.0));
        assert!(r.state.frames.is_some());
        let right = |pressed| egui::Event::PointerButton { pos: dot, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() };
        r.frame(vec![right(true)]);
        assert!(r.state.frames.is_none(), "as before the drag");
        r.drag_to(dot + Vec2::new(-30.0, 10.0));
        assert!(r.state.frames.is_none() && r.state.cursor == DVec3::new(22.0, 17.0, 20.0));
        r.frame(vec![right(false)]);
        r.release();
    }

    #[test]
    fn on_a_sheared_grid_a_line_moves_its_slice_alone() {
        let g = Geometry::from_axes([40, 40, 40, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::new(0.0, 0.4, 1.0).normalize()], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [40; 3], vec![0.0; 64_000], g);
        for (k, other) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)] {
            let mut r = Rig::new(vol.clone());
            let s = r.scout(k, other);
            let all = scouts(&r.map(k), &r.vol, &r.state);
            let p = (0..100).map(|n| s.centre.lerp(s.ends[1], n as f32 / 100.0)).find(|&p| hit(&all, p, false) == Some(Part::Line(other))).unwrap();
            let before = r.state.cursor;
            r.drag(p, p + s.look * 25.0 + s.dir * 9.0);
            let (by, a) = (r.state.cursor - before, plane_axes(&r.vol.geometry, PLANES[other]).slice);
            assert!(by[a].abs() > 1.0 && (0..3).all(|b| b == a || by[b] == 0.0), "view {k}, line {other}: {by}");
        }
    }

    #[test]
    fn fitting_in_mpr_leaves_the_2d_zoom_alone() {
        let mut r = Rig::new(vols().remove(0));
        r.state.to_2d();
        r.frame(vec![]);
        r.views[0].nav.zoom = 2.5;
        r.state.mpr = true;
        r.frame(vec![]);
        r.views[0].fit();
        r.frame(vec![]);
        assert_eq!(r.views[0].nav.zoom, 1.0);
        r.state.to_2d();
        r.frame(vec![]);
        assert_eq!(r.views[0].nav.zoom, 2.5);
    }

    #[test]
    fn a_view_keeps_its_plane_while_the_other_two_turn() {
        for vol in vols() {
            let mut r = Rig::new(vol);
            r.state.cursor = DVec3::new(22.3, 17.4, 19.8);
            let before: Vec<ViewMap> = (0..3).map(|k| r.map(k)).collect();
            r.state.frames = Some(turned(grid_frames(&r.vol), 1, 0.5));
            for k in 0..3 {
                let now = r.map(k);
                assert_eq!((now.same_plane(&before[k]), before[k].same_plane(&now)), (k == 1, k == 1), "view {k}");
                assert!(!now.same_positions(&before[k]));
            }
            // A point there is the same point of the volume, up to the part of a slice between.
            let v = before[1].unflat((7.0, 31.0));
            let w = r.map(1).unflat(r.map(1).flat(v));
            assert!(v.distance(w) <= 0.5, "{v} {w}");
            r.state.cursor[before[1].axes.slice] += 1.0;
            assert!(!r.map(1).same_plane(&before[1]), "the next slice");
        }
    }

    #[test]
    fn dragging_a_dot_turns_the_other_two_planes_with_the_pointer() {
        for vol in vols() {
            for k in 0..3 {
                for other in (0..3).filter(|&o| o != k) {
                    let mut r = Rig::new(vol.clone());
                    let s = r.scout(k, other);
                    let dot = s.at(TURN_AT).next().unwrap();
                    let arm = dot - s.centre;
                    // 25° clockwise on the screen.
                    let (sin, cos) = 25f32.to_radians().sin_cos();
                    r.drag(dot, s.centre + Vec2::new(arm.x * cos - arm.y * sin, arm.x * sin + arm.y * cos));
                    let t = r.scout(k, other);
                    let line = (t.dir.angle() - s.dir.angle()).to_degrees().rem_euclid(180.0);
                    assert!((line - 25.0).abs() < 0.2, "view {k}, line {other}: the line turned {line}°");
                    assert!((t.centre - s.centre).length() < 4.0, "about the crossing (to half a voxel)");
                    let (f, g) = (r.state.frames.unwrap(), grid_frames(&r.vol));
                    assert!(f[k].iter().zip(&g[k]).all(|(a, b)| a.abs_diff_eq(*b, 1e-12)), "the view turned in stays");
                    for j in (0..3).filter(|&j| j != k) {
                        assert!((obliquity(&r.vol, &f[j], j) - 25.0).abs() < 0.2, "view {j}");
                        assert!(f[j][2].dot(f[k][2]).abs() < 1e-9, "at right angles");
                    }
                }
            }
        }
    }

    #[test]
    fn the_crosshair_stays_put_on_the_screen_while_planes_turn_and_2d_puts_everything_back() {
        let mut r = Rig::new(vols().remove(1));
        // 2D, zoomed and panned as someone left it.
        r.state.to_2d();
        r.frame(vec![]);
        for v in &mut r.views {
            (v.nav.zoom, v.nav.pan) = (1.7, Vec2::new(12.0, -9.0));
        }
        r.frame(vec![]);
        let maps: Vec<ViewMap> = (0..3).map(|k| r.map(k)).collect();
        let stock = r.state.clone();
        // MPR alone changes nothing drawn from the image.
        r.state.mpr = true;
        r.frame(vec![]);
        assert_eq!((0..3).map(|k| r.map(k)).collect::<Vec<_>>(), maps);
        let crossings: Vec<Pos2> = (0..3).map(|k| r.map(k).project(r.state.cursor).0).collect();
        for (index, angle) in [(0, 0.5), (1, -0.8), (2, 0.3), (0, 1.1)] {
            r.state.frames = Some(turned(r.state.frames.unwrap_or_else(|| grid_frames(&r.vol)), index, angle));
            r.frame(vec![]);
            for k in 0..3 {
                let at = r.map(k).project(r.state.cursor).0;
                assert!(at.distance(crossings[k]) < 0.05, "view {k}: {at} {}", crossings[k]);
                assert!((r.map(k).points_per_mm(r.vol.geometry.spacing) - maps[k].points_per_mm(r.vol.geometry.spacing)).abs() < 1e-3, "the same scale");
            }
        }
        r.views[1].nav.zoom = 4.0;
        r.views[2].nav.pan = Vec2::new(-80.0, 3.0);
        r.state.slab = Slab { mode: SlabMode::Max, mm: 12.0 };
        r.frame(vec![]);
        r.state.to_2d();
        r.frame(vec![]);
        assert_eq!((0..3).map(|k| r.map(k)).collect::<Vec<_>>(), maps, "the views as they were");
        assert_eq!((r.state.mpr, r.state.frames, r.state.slab.mode), (stock.mpr, stock.frames, stock.slab.mode));
    }

    #[test]
    fn triangles_set_the_slab() {
        let mut r = Rig::new(vols().remove(1));
        let s = r.scout(0, 2);
        let ppm = r.map(0).points_per_mm(r.vol.geometry.spacing);
        for (n, t) in [s.triangles().next().unwrap(), s.triangles().last().unwrap()].into_iter().enumerate() {
            r.state.slab.mode = SlabMode::Off;
            r.frame(vec![]);
            let p = s.triangle_middle(t);
            r.drag(p, p + t.1 * (4.0 * ppm));
            assert_eq!(r.state.slab.mode, SlabMode::Max, "triangle {n}");
            assert!((r.state.slab.mm - 8.0).abs() < 0.11, "both faces move: {}", r.state.slab.mm);
        }
        // From a slab: its triangles are on its faces, and it keeps how it combines slices.
        r.state.slab = Slab { mode: SlabMode::Mean, mm: 9.0 };
        r.frame(vec![]);
        let s = r.scout(0, 2);
        assert!((s.half - 4.5 * ppm).abs() < 0.01);
        let t = s.triangles().next().unwrap();
        let p = s.triangle_middle(t);
        r.drag(p, p - t.1 * (2.0 * ppm));
        assert!(r.state.slab.mode == SlabMode::Mean && (r.state.slab.mm - 5.0).abs() < 0.11, "{:?}", r.state.slab);
        // Closed: thin again.
        let t = r.scout(0, 2).triangles().next().unwrap();
        let p = r.scout(0, 2).triangle_middle(t);
        r.drag(p, p - t.1 * (3.0 * ppm));
        assert_eq!(r.state.slab.mode, SlabMode::Off);
    }

    #[test]
    fn a_tool_keeps_the_left_button_but_for_the_dots_and_triangles() {
        let mut r = Rig::new(vols().remove(1));
        r.opts.left_drag_scrolls = false;
        let s = r.scout(0, 1);
        let cursor = r.state.cursor;
        // Across the crossing and along a line: the tool's.
        r.drag(s.centre, s.centre + s.dir * 40.0);
        assert!(r.tool_drags > 0 && r.state.cursor == cursor);
        // From a dot: MPR's, and none of it the tool's.
        r.tool_drags = 0;
        let dot = s.at(TURN_AT).next().unwrap();
        r.drag(dot, dot + s.look * 30.0);
        assert!(r.tool_drags == 0 && r.state.frames.is_some());
    }

    #[test]
    fn a_press_that_does_not_move_is_a_click() {
        let mut r = Rig::new(vols().remove(1));
        let s = r.scout(0, 1);
        r.press(s.centre + s.dir * 50.0);
        r.release();
        assert_eq!(r.clicks, 1);
        assert!(r.state.frames.is_none());
        // Without MPR there is nothing to grab.
        r.state.to_2d();
        r.frame(vec![]);
        let before = r.state.cursor;
        r.drag(s.centre + s.look * 1.0, s.centre + s.dir * 30.0 + s.look * 1.0);
        assert!(r.state.frames.is_none() && (r.state.cursor - before).abs().min_element() == 0.0);
    }
}

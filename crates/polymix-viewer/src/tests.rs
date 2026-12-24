use super::*;
use mm_volume::geometry::Geometry;
use mm_volume::load::LoadedVolume;
use mm_volume::model::{Field, Format, Kind, Volume, Voxels};
use std::sync::Arc;

/// A grid along the patient's axes (x to the right, …), its first voxel at `at`.
pub fn grid(dims: [usize; 3], mm: [f64; 3], at: DVec3) -> Geometry {
    Geometry::from_axes([dims[0], dims[1], dims[2], 1], mm, [DVec3::X, DVec3::Y, DVec3::Z], at)
}

fn volume_on(name: &str, frame: Option<&str>, geometry: Geometry, fields: Vec<Field>) -> Volume {
    Volume {
        format: Format::Dicom,
        kind: Kind::Image,
        name: name.into(),
        files: vec![format!("/{name}").into()],
        bytes: 0,
        geometry: Some(geometry),
        data_type: None,
        fields,
        warnings: Vec::new(),
        voxels: Voxels::Unsupported("test".into()),
        window: None,
        photometric: None,
        patient: None,
        frame_time_ms: None,
        frame_of_reference: frame.map(str::to_string),
    }
}

/// 40 mm across, `x` mm to the right of the others.
pub fn volume(name: &str, frame: Option<&str>, x: f64) -> Volume {
    volume_on(name, frame, grid([40, 40, 40], [1.0; 3], DVec3::new(x, 0.0, 0.0)), Vec::new())
}

pub fn image(name: &str, modality: &str, description: &str) -> ImageRef {
    let v = volume_on(name, None, grid([40, 40, 40], [1.0; 3], DVec3::ZERO), vec![Field::new("Series", "Modality", modality), Field::new("Series", "Description", description)]);
    ImageRef { label: v.name.clone(), volume: Arc::new(v), save_dir: None, from: None }
}

/// A viewer, its context, and frames drawn with events.
struct Rig {
    ctx: egui::Context,
    v: ViewerWorkspace,
    time: f64,
    modifiers: Modifiers,
    /// Images no window shows are let go, and these have no files to be read from again.
    read: Vec<(ImageRef, LoadedVolume)>,
}

impl Rig {
    fn new(rows: usize, columns: usize) -> Self {
        let ctx = egui::Context::default();
        let mut v = ViewerWorkspace::new(&ctx, None);
        v.set_grid(rows, columns);
        Self { ctx, v, time: 0.0, modifiers: Modifiers::NONE, read: Vec::new() }
    }

    fn frame(&mut self, mut events: Vec<egui::Event>) {
        events.insert(0, egui::Event::ModifiersChanged(self.modifiers));
        self.time += 1.0;
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1600.0, 900.0))), events, time: Some(self.time), ..Default::default() };
        let v = &mut self.v;
        let _ = self.ctx.run_ui(input, |ui| v.draw(ui));
    }

    /// An image with a blob in it, read, as the browser gives it.
    fn scan(&mut self, name: &str, frame: Option<&str>, g: Geometry) -> ImageRef {
        let d = [g.dims[0], g.dims[1], g.dims[2]];
        let values = (0..d[0] * d[1] * d[2]).map(|i| ((i % 17) * (i / d[0] % 13)) as f32).collect();
        let image = ImageRef { volume: Arc::new(volume_on(name, frame, g.clone(), vec![Field::new("Series", "Modality", "MR")])), label: name.into(), save_dir: None, from: None };
        self.read.push((image.clone(), LoadedVolume::from_values(name, d, values, g)));
        image
    }

    fn read_again(&mut self) {
        for (i, v) in &self.read {
            if self.v.images.get(&i.key()).is_some_and(|o| o.loaded.is_none()) {
                self.v.images.add_read(i.clone(), v.clone());
            }
        }
    }

    fn at(&self, n: usize) -> DVec3 {
        self.v.windows[n].at(&self.v.images, &self.v.space).expect("shown")
    }

    fn cursor(&self, n: usize) -> DVec3 {
        self.v.windows[n].state.as_ref().unwrap().cursor
    }

    /// Points per millimetre on the screen.
    fn ppm(&mut self, n: usize) -> f32 {
        let (v, _) = self.v.windows[n].placed_image(&self.v.images, &self.v.space).unwrap();
        let w = &mut self.v.windows[n];
        w.view.sight(&v, w.state.as_ref().unwrap(), w.rect).ppm
    }

    fn middle(&self, n: usize) -> Pos2 {
        self.v.windows[n].rect.center()
    }

    fn wheel(&mut self, n: usize, lines: f32) {
        let p = self.middle(n);
        let sideways = self.modifiers.shift && cfg!(target_os = "macos");
        let delta = if sideways { egui::vec2(lines, 0.0) } else { egui::vec2(0.0, lines) };
        self.frame(vec![egui::Event::PointerMoved(p)]);
        self.frame(vec![egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta, modifiers: self.modifiers, phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel }]);
        self.frame(vec![]);
    }

    fn button(&mut self, p: Pos2, pressed: bool) {
        let modifiers = self.modifiers;
        self.frame(vec![egui::Event::PointerMoved(p), egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers }]);
    }

    fn click(&mut self, p: Pos2) {
        self.frame(vec![egui::Event::PointerMoved(p)]);
        self.button(p, true);
        self.button(p, false);
        self.frame(vec![]);
    }

    fn drag(&mut self, from: Pos2, to: Pos2) {
        self.frame(vec![egui::Event::PointerMoved(from)]);
        self.button(from, true);
        for k in 1..=4 {
            self.frame(vec![egui::Event::PointerMoved(from + (to - from) * (k as f32 / 4.0))]);
        }
        self.button(to, false);
        self.frame(vec![]);
    }

    fn key(&mut self, key: Key) {
        let modifiers = self.modifiers;
        for pressed in [true, false] {
            self.frame(vec![egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers }]);
        }
    }

    /// A scan dragged from the study browser is let go at `p`.
    fn drop_at(&mut self, i: &ImageRef, p: Pos2) {
        self.frame(vec![egui::Event::PointerMoved(p)]);
        self.button(p + egui::vec2(0.0, -8000.0), true);
        egui::DragAndDrop::set_payload(&self.ctx, i.clone());
        self.frame(vec![egui::Event::PointerMoved(p)]);
        self.button(p, false);
        self.read_again();
        self.frame(vec![]);
        self.frame(vec![]);
    }
}

fn close(a: DVec3, b: DVec3) -> bool {
    (a - b).length() < 1e-6
}

/// Two studies in four windows: the current one axial (3 mm slices) and sagittal, the prior one
/// axial (5 mm) in another frame of reference, and a coronal series.
fn four() -> (Rig, [ImageRef; 4]) {
    let mut r = Rig::new(2, 2);
    let sagittal = Geometry::from_axes([90, 90, 30, 1], [1.0, 1.0, 3.0], [DVec3::Y, DVec3::Z, DVec3::X], DVec3::ZERO);
    let a = r.scan("now axial", Some("A"), grid([90, 90, 30], [1.0, 1.0, 3.0], DVec3::ZERO));
    let b = r.scan("now sagittal", Some("A"), sagittal);
    let c = r.scan("prior axial", Some("B"), grid([90, 90, 18], [1.0, 1.0, 5.0], DVec3::ZERO));
    let d = r.scan("prior axial 2", Some("B"), grid([90, 90, 90], [1.0; 3], DVec3::ZERO));
    for (n, i) in [&a, &b, &c, &d].into_iter().enumerate() {
        r.v.show(n, i.clone());
    }
    r.read_again();
    r.frame(vec![]);
    r.frame(vec![]);
    (r, [a, b, c, d])
}

#[test]
fn windows_open_in_the_plane_of_the_header_and_scroll_together() {
    let (mut r, _) = four();
    assert_eq!([0, 1, 2, 3].map(|n| r.v.windows[n].plane), [Plane::Axial, Plane::Sagittal, Plane::Axial, Plane::Axial]);
    let (z, x) = (r.at(0).z, r.cursor(1).z);
    r.wheel(0, 2.0);
    assert_eq!(r.at(0).z, z + 6.0);
    assert!(close(r.at(2), r.at(0)) && close(r.at(3), r.at(0)), "{} {} {}", r.at(0), r.at(2), r.at(3));
    // The sagittal one stays on its slice; its crosshair moves.
    assert_eq!(r.cursor(1).z, x);
    assert!((r.at(1).z - r.at(0).z).abs() < 1e-6);
    // By the slices of whichever is scrolled.
    r.wheel(2, 1.0);
    assert!((r.at(2).z / 5.0).fract().abs() < 1e-6 && close(r.at(0), r.at(2)));
    // Past the end of one and back: nothing is lost.
    let start = r.at(0);
    r.wheel(3, 60.0);
    assert_eq!(r.at(3).z, 89.0);
    r.wheel(3, start.z as f32 - 89.0);
    assert!(close(r.at(0), start), "{} {start}", r.at(0));
}

#[test]
fn a_click_brings_every_window_there() {
    let (mut r, _) = four();
    r.click(r.middle(1) + egui::vec2(40.0, 60.0));
    let p = r.at(1);
    for n in [0, 2, 3] {
        assert!(close(r.at(n), p), "{n}: {} {p}", r.at(n));
    }
    assert_eq!(r.v.active, 1);
}

#[test]
fn a_window_moved_alone_keeps_its_distance_and_can_be_placed_so() {
    let (mut r, [a, b, c, d]) = four();
    let start = r.at(0);
    r.modifiers = Modifiers::SHIFT;
    r.wheel(2, 2.0);
    r.modifiers = Modifiers::NONE;
    assert!(close(r.at(0), start), "the others stay");
    let apart = r.v.windows[2].apart.z;
    assert!((8.0..=12.5).contains(&apart), "{apart}");
    r.wheel(0, 1.0);
    assert!((r.at(2).z - r.at(0).z - apart).abs() < 1e-6);
    assert!(r.v.lies(2).unwrap().0.starts_with("held"));
    // As its placement: its examination goes along, the reference and its study stay.
    let point = r.at(0);
    r.v.active = 0;
    r.v.place_as_held(2);
    r.frame(vec![]);
    let z = |i: &ImageRef| r.v.space.pose(&i.key()).w_axis.z;
    assert_eq!((z(&a), z(&b)), (0.0, 0.0));
    assert!((z(&c) + apart).abs() < 1e-9 && z(&c) == z(&d));
    assert_eq!(r.v.windows[2].apart, DVec3::ZERO);
    for n in [0, 2, 3] {
        assert!(close(r.at(n), point));
    }
    assert_eq!(r.v.lies(2).unwrap(), ("registered".to_string(), false));
    // ⌘Z.
    r.v.space.undo();
    r.frame(vec![]);
    assert_eq!(r.v.space.pose(&d.key()), DMat4::IDENTITY);
}

#[test]
fn l_unlinks_a_window_and_brings_it_back() {
    let (mut r, _) = four();
    r.click(r.middle(2));
    r.key(Key::L);
    assert!(!r.v.windows[2].linked);
    let held = r.at(2);
    r.wheel(0, 3.0);
    assert!(close(r.at(2), held));
    r.wheel(2, 2.0);
    assert!(!close(r.at(0), r.at(2)));
    r.key(Key::L);
    assert!(r.v.windows[2].linked && close(r.at(2), r.at(0)));
}

#[test]
fn an_image_dropped_in_a_window_replaces_or_is_laid_over() {
    let (mut r, [a, b, c, d]) = four();
    // In the middle: instead of what was there.
    r.drop_at(&d, r.middle(0));
    assert_eq!((r.v.windows[0].image.clone(), r.v.windows[0].over.clone(), r.v.active), (Some(d.key()), None, 0));
    r.drop_at(&a, r.middle(0));
    // On the name: over it, half and half; nothing else changes.
    let (was, corner) = (r.at(1), r.v.windows[0].rect.left_top() + egui::vec2(30.0, 34.0));
    r.drop_at(&c, corner);
    let w = &r.v.windows[0];
    assert_eq!((w.image.clone(), w.over.clone()), (Some(a.key()), Some(c.key())));
    assert_eq!(w.state.as_ref().unwrap().fusion.as_ref().unwrap().opacity, 0.5);
    assert!(close(r.at(1), was));
    assert_eq!(r.v.windows[1].image, Some(b.key()));
    // The base is what it is registered to.
    assert_eq!(r.v.register.pair, Some((c.key(), a.key())));
    // The slider: right shows the overlay.
    let s = r.v.windows[0].rect;
    r.key(Key::T);
    assert_eq!(r.v.windows[0].state.as_ref().unwrap().fusion.as_ref().unwrap().opacity, 1.0, "{s:?}");
}

#[test]
fn an_overlay_moved_by_hand_leaves_the_base_and_its_windows_alone() {
    let (mut r, [a, b, c, d]) = four();
    r.drop_at(&c, r.v.windows[0].rect.left_top() + egui::vec2(30.0, 34.0));
    r.v.register.moving = true;
    r.frame(vec![]);
    let (before, p) = ([r.at(0), r.at(1)], r.middle(0));
    let mm = r.ppm(0) as f64;
    r.drag(p, p + egui::vec2(40.0, 24.0));
    let t = |r: &Rig, i: &ImageRef| r.v.space.pose(&i.key()).w_axis.truncate();
    // The screen's right is the patient's left, its bottom the back.
    let by = DVec3::new(-40.0 / mm, -24.0 / mm, 0.0);
    assert!((t(&r, &c) - by).length() < 0.6, "{} {by}", t(&r, &c));
    assert_eq!((t(&r, &a), t(&r, &b), t(&r, &d)), (DVec3::ZERO, DVec3::ZERO, t(&r, &c)));
    assert!(close(r.at(0), before[0]) && close(r.at(1), before[1]));
    // The window that shows the prior on its own is at the same place of the patient again.
    assert!(close(r.at(3), r.at(0)));
    // One step to undo for the whole drag.
    assert!(r.v.space.undo() && !r.v.space.can_undo());
    // The base registered to the overlay instead: the picture still follows the pointer, and now
    // the overlay's scans are what stays.
    r.v.register.pair = Some((a.key(), c.key()));
    r.v.register.chosen = true;
    r.v.register.moving = true;
    r.drag(p, p + egui::vec2(40.0, 24.0));
    assert!((r.v.space.between(&c.key(), &a.key()).w_axis.truncate() - by).length() < 0.6);
    assert_eq!((t(&r, &c), t(&r, &d)), (DVec3::ZERO, DVec3::ZERO));
}

#[test]
fn names_dragged_to_another_window_change_places() {
    let (mut r, [a, _, _, d]) = four();
    let from = r.v.windows[0].rect.left_top() + egui::vec2(20.0, 32.0);
    r.drag(from, r.middle(3));
    assert_eq!((r.v.windows[0].image.clone(), r.v.windows[3].image.clone()), (Some(d.key()), Some(a.key())));
}

#[test]
fn zoom_is_shared_by_windows_of_one_plane_in_millimetres() {
    let (mut r, _) = four();
    let ppm = |r: &mut Rig, n: usize| r.ppm(n);
    let sagittal = ppm(&mut r, 1);
    let p = r.middle(0) + egui::vec2(20.0, 0.0);
    r.frame(vec![egui::Event::PointerMoved(p)]);
    r.frame(vec![egui::Event::Zoom(2.0)]);
    r.frame(vec![]);
    let z = ppm(&mut r, 0);
    assert!((ppm(&mut r, 2) - z).abs() < 1e-3 * z && (ppm(&mut r, 3) - z).abs() < 1e-3 * z);
    assert_eq!(ppm(&mut r, 1), sagittal);
    r.key(Key::F);
    assert_eq!(r.v.windows[2].view.nav.zoom, 1.0);
}

#[test]
fn a_smaller_grid_keeps_the_images_of_the_larger_one() {
    let (mut r, [.., d]) = four();
    r.key(Key::Num2);
    assert_eq!((r.v.rows, r.v.columns, r.v.marks().shown.len()), (1, 2, 2));
    r.key(Key::Num4);
    assert_eq!(r.v.windows[3].image, Some(d.key()));
    r.click(r.middle(3));
    r.key(Key::Num1);
    assert!(r.v.maximised && r.v.active == 3);
    r.key(Key::Num4);
    assert!(!r.v.maximised);
    r.key(Key::C);
    assert_eq!(r.v.windows[3].plane, Plane::Coronal);
    r.frame(vec![]);
    assert!(close(r.at(3), r.at(0)));
}

#[test]
fn a_transform_saved_is_read_back() {
    let (mut r, [a, _, c, _]) = four();
    let pose = DMat4::from_rotation_z(0.1) * DMat4::from_translation(DVec3::new(3.0, -2.0, 7.0));
    r.v.place(&c.key(), &a.key(), pose, space::How::ByHand, false, true);
    let path = std::env::temp_dir().join(format!("polymix-viewer-{}.tfm", std::process::id()));
    r.v.save_transform(&path, &c.key(), &a.key());
    r.v.space.reset(&c.key());
    r.v.load_transform(&path, &c.key(), &a.key());
    let _ = std::fs::remove_file(&path);
    let back = r.v.space.between(&c.key(), &a.key());
    assert!(back.abs_diff_eq(pose, 1e-9), "{back}");
}

#[test]
fn the_plane_of_another_window_is_a_line_where_it_cuts_this_one() {
    let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(100.0, 50.0));
    // Zero at x = 25.
    let [a, b] = zero_line(r, -1.0, 3.0, -1.0).unwrap();
    assert!((a.x - 25.0).abs() < 1e-3 && (b.x - 25.0).abs() < 1e-3 && a.y != b.y);
    assert!(zero_line(r, 1.0, 3.0, 2.0).is_none());
}

#[test]
fn the_windows_stay_put_when_another_than_the_overlays_is_used() {
    let (mut r, [a, _, c, _]) = four();
    r.drop_at(&c, r.v.windows[0].rect.left_top() + egui::vec2(30.0, 34.0));
    let rects = |r: &Rig| [0, 1, 2, 3].map(|n| r.v.windows[n].rect);
    let before = rects(&r);
    r.click(r.middle(3));
    r.frame(vec![]);
    assert_eq!((r.v.active, rects(&r)), (3, before));
    assert_eq!(r.v.register.pair, Some((c.key(), a.key())));
}

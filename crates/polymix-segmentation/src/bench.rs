//! For tests: the tab's toolbar and views drawn frame by frame, with the mouse and the keys.

use crate::SegmentationWorkspace;
use egui::{vec2, Event, Modifiers, PointerButton, Pos2, Rect};
use glam::DVec3;

pub(crate) const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2 { x: 1100.0, y: 860.0 } };

pub(crate) struct Bench {
    pub ctx: egui::Context,
    pub ws: SegmentationWorkspace,
    /// The texts of the last frame, and where they stood.
    pub texts: Vec<(String, Rect)>,
    pub modifiers: Modifiers,
    /// The lines and outlines of the last frame: the colour and where they start and end.
    pub lines: Vec<(egui::Color32, [Pos2; 2])>,
}

impl Bench {
    pub fn new(ws: SegmentationWorkspace) -> Self {
        let mut b = Self { ctx: egui::Context::default(), ws, texts: Vec::new(), lines: Vec::new(), modifiers: Modifiers::NONE };
        b.settle();
        b
    }

    pub fn frame(&mut self, mut events: Vec<Event>) {
        events.insert(0, Event::ModifiersChanged(self.modifiers));
        let time = self.ctx.input(|i| i.time) + 0.12;
        let input = egui::RawInput { time: Some(time), screen_rect: Some(SCREEN), events, ..Default::default() };
        let (ctx, ws) = (self.ctx.clone(), &mut self.ws);
        let out = ctx.run_ui(input, |ui| {
            ws.place_other();
            ws.keys(ui.ctx());
            ws.note_open_menus(ui.ctx());
            // (In a strip of its own, as in the tab: it must not widen the views.)
            let (bar, views) = SCREEN.split_top_bottom_at_y(40.0);
            ws.toolbar(&mut ui.new_child(egui::UiBuilder::new().max_rect(bar).id_salt("bar")));
            ws.read_back();
            ws.views_ui(&mut ui.new_child(egui::UiBuilder::new().max_rect(views).id_salt("views")), None);
        });
        self.texts.clear();
        self.lines.clear();
        out.shapes.iter().for_each(|s| texts(&s.shape, &mut self.texts));
        out.shapes.iter().for_each(|s| lines(&s.shape, &mut self.lines));
    }

    /// Two frames without the mouse, for what is laid out by the one before; a click after them
    /// is not the second of a double click.
    pub fn settle(&mut self) {
        for _ in 0..4 {
            self.frame(Vec::new());
        }
    }

    fn press(&self, pos: Pos2, button: PointerButton, pressed: bool) -> Event {
        Event::PointerButton { pos, button, pressed, modifiers: self.modifiers }
    }

    pub fn drag(&mut self, button: PointerButton, a: Pos2, b: Pos2) {
        for e in [Event::PointerMoved(a), self.press(a, button, true), Event::PointerMoved(a.lerp(b, 0.5)), Event::PointerMoved(b), self.press(b, button, false)] {
            self.frame(vec![e]);
        }
        self.settle();
    }

    pub fn click(&mut self, p: Pos2) {
        for e in [Event::PointerMoved(p), self.press(p, PointerButton::Primary, true), self.press(p, PointerButton::Primary, false)] {
            self.frame(vec![e]);
        }
        self.settle();
    }

    pub fn double_click(&mut self, p: Pos2) {
        for e in [Event::PointerMoved(p), self.press(p, PointerButton::Primary, true), self.press(p, PointerButton::Primary, false), self.press(p, PointerButton::Primary, true), self.press(p, PointerButton::Primary, false)] {
            self.frame(vec![e]);
        }
        self.settle();
    }

    pub fn key(&mut self, key: egui::Key) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: self.modifiers }]);
        }
        self.settle();
    }

    pub fn shows(&self, text: &str) -> bool {
        self.texts.iter().any(|t| t.0.contains(text))
    }

    /// Where the text that starts with `text` stands.
    pub fn find(&self, text: &str) -> Pos2 {
        self.texts.iter().find(|t| t.0.starts_with(text)).unwrap_or_else(|| panic!("no “{text}” in {:?}", self.texts.iter().map(|t| &t.0).collect::<Vec<_>>())).1.center()
    }

    pub fn click_on(&mut self, text: &str) {
        let at = self.find(text);
        self.click(at);
    }

    /// The voxel coordinates under `p` in a slice view.
    pub fn under(&mut self, p: Pos2) -> DVec3 {
        self.frame(vec![Event::PointerMoved(p)]);
        self.ws.hover.expect("over an image").1
    }

    /// Where voxel `v` stands in the axial view (of a volume along the patient's axes, not
    /// turned).
    pub fn axial(&mut self, v: DVec3) -> Pos2 {
        let c = self.ws.rects[0].center();
        let (a, b) = (self.under(c), self.under(c + vec2(20.0, 20.0)));
        c + vec2(((v.x - a.x) / (b.x - a.x)) as f32, ((v.y - a.y) / (b.y - a.y)) as f32) * 20.0
    }
}

fn texts(s: &egui::Shape, out: &mut Vec<(String, Rect)>) {
    match s {
        egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
        egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
        _ => {}
    }
}

pub(crate) fn lines(s: &egui::Shape, out: &mut Vec<(egui::Color32, [Pos2; 2])>) {
    match s {
        egui::Shape::LineSegment { points, stroke } => out.push((stroke.color, *points)),
        egui::Shape::Vec(v) => v.iter().for_each(|s| lines(s, out)),
        _ => {}
    }
}

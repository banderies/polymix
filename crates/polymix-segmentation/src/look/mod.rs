//! Prototype looks of the Segmentation tab, to compare side by side (branch
//! `segmentation-ux`): the current one and three redesigns, switched in the strip above the
//! toolbar. All of them drive the same tools and settings; only where things stand and how
//! they look differ.
//!
//! The rules the redesigns share:
//! - Three text sizes: titles (15), controls and labels (13), hints and captions (11).
//! - Every colour has one job. The accent: what is active, and the one main button of a step.
//!   A hue per kind of tool ([`tool_hue`]). Green: done. Amber: a warning. A segment's own
//!   colour: that segment. None of them is the only cue (icons, text or shape say it too).
//! - Groups are surfaces (cards on the panel), not rules between lines of the same text.
//! - At most two levels of disclosure: a tab or a fold, never one in the other's fold.

mod icons;
mod panels;

use crate::effects::{Effect, Group};
use egui::{Color32, FontId, Rect, Response, RichText, Sense, Stroke, TextStyle, Ui};

/// How the Segmentation tab is laid out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    /// As it was: one panel, every section in a column.
    #[default]
    Current,
    /// A: the same column, as cards with titles, tools in a grid.
    Sections,
    /// B: the segments, then a tab per stage of the work.
    Stages,
    /// C: a rail of tools, the tool's settings, the views, and the segments and results on the
    /// right.
    Workbench,
}

impl Look {
    pub const ALL: [Look; 4] = [Look::Current, Look::Sections, Look::Stages, Look::Workbench];

    pub fn label(self) -> &'static str {
        match self {
            Look::Current => "Current",
            Look::Sections => "A · Sections",
            Look::Stages => "B · Stages",
            Look::Workbench => "C · Workbench",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Look::Current => "The panel as it is today",
            Look::Sections => "The same single panel, as cards with clear titles and the tools in a grid: least to relearn",
            Look::Stages => "Segments always in view, then a tab per stage: Segment, Align, Analyze, Mesh & files",
            Look::Workbench => "Tools in a rail on the left with their settings beside it; segments and results on the right. For wide screens",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Look::Current => "current",
            Look::Sections => "sections",
            Look::Stages => "stages",
            Look::Workbench => "workbench",
        }
    }

    pub fn from_key(k: &str) -> Option<Self> {
        Look::ALL.into_iter().find(|l| l.key() == k)
    }

    fn id() -> egui::Id {
        egui::Id::NULL.with("segmentation.look")
    }

    /// The look in use, for widgets drawn deep in the panel ([`Look::Current`] unless set).
    pub fn of(ui: &Ui) -> Self {
        ui.data(|d| d.get_temp(Self::id())).unwrap_or_default()
    }

    pub fn set(self, ctx: &egui::Context) {
        ctx.data_mut(|d| d.insert_temp(Self::id(), self));
    }
}

/// The stages of the work: B's tabs, and those under C's segments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Segment,
    Align,
    Analyze,
    Export,
}

impl Stage {
    pub const ALL: [Stage; 4] = [Stage::Segment, Stage::Align, Stage::Analyze, Stage::Export];

    pub fn label(self) -> &'static str {
        match self {
            Stage::Segment => "Segment",
            Stage::Align => "Align",
            Stage::Analyze => "Analyze",
            Stage::Export => "Mesh & files",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Stage::Segment => "Make and edit segments",
            Stage::Align => "Two scans: open a second scan and place it on this one",
            Stage::Analyze => "Statistics, centerline, comparison and measurements",
            Stage::Export => "Make meshes; save and load segmentations and projects",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Stage::Segment => "segment",
            Stage::Align => "align",
            Stage::Analyze => "analyze",
            Stage::Export => "export",
        }
    }
}

/// What the looks remember between frames.
#[derive(Default)]
pub struct State {
    pub look: Look,
    pub stage: Stage,
    /// The kind of tool B lists.
    group: Option<Group>,
    /// The tool in use when last looked at: a new one brings its stage and kind forward.
    seen: Option<Effect>,
    /// B's tool search.
    find: String,
    /// The segment selected when last drawn: a new one is scrolled to.
    selected: Option<usize>,
}

impl State {
    pub fn new(look: Look) -> Self {
        Self { look, ..Default::default() }
    }

    /// The tool in use was asked for again (by its key): bring it forward even so.
    pub fn show_tool(&mut self) {
        self.seen = None;
    }

    /// Follow a tool chosen by its key, a script or an agent: show where it is. Returns
    /// whether one was just chosen.
    fn follow(&mut self, effect: Option<Effect>) -> bool {
        let chosen = effect != self.seen && effect.is_some();
        if effect != self.seen {
            self.seen = effect;
            if let Some(e) = effect {
                self.group = Some(e.group());
                // (C has the tool's settings beside the tabs: they stay where they are.)
                if self.look == Look::Stages {
                    self.stage = Stage::Segment;
                }
            }
        }
        chosen
    }
}

// ---------------------------------------------------------------------- colours and type

/// The surfaces and text colours of the redesigns.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    /// The panel's own.
    pub panel: Color32,
    /// A group on the panel.
    pub card: Color32,
    pub line: Color32,
    pub title: Color32,
    pub text: Color32,
    pub hint: Color32,
    /// Fill of what is active and of a main button, and the text on it.
    pub accent: Color32,
    pub on_accent: Color32,
}

pub fn palette(dark: bool) -> Palette {
    let rgb = Color32::from_rgb;
    if dark {
        Palette { panel: rgb(32, 33, 37), card: rgb(45, 46, 52), line: rgb(64, 66, 74), title: rgb(243, 243, 246), text: rgb(214, 215, 220), hint: rgb(164, 167, 176), accent: rgb(180, 90, 20), on_accent: Color32::WHITE }
    } else {
        Palette { panel: rgb(229, 224, 220), card: rgb(247, 244, 241), line: rgb(208, 202, 199), title: rgb(30, 28, 26), text: rgb(56, 54, 52), hint: rgb(98, 95, 91), accent: rgb(240, 160, 90), on_accent: rgb(40, 34, 28) }
    }
}

/// The hue of a kind of tool: its icon and its group's title.
pub fn tool_hue(g: Group, dark: bool) -> Color32 {
    let rgb = Color32::from_rgb;
    match (g, dark) {
        (Group::Image, true) => rgb(120, 172, 245),
        (Group::Hand, true) => rgb(88, 204, 186),
        (Group::Segments, true) => rgb(188, 160, 248),
        (Group::Images, true) => rgb(240, 146, 186),
        (Group::Image, false) => rgb(32, 92, 176),
        (Group::Hand, false) => rgb(0, 106, 96),
        (Group::Segments, false) => rgb(106, 66, 184),
        (Group::Images, false) => rgb(168, 40, 98),
    }
}

/// The groups' names where there is little room.
pub fn short_label(g: Group) -> &'static str {
    match g {
        Group::Image => "From image",
        Group::Hand => "Draw",
        Group::Segments => "Modify",
        Group::Images => "New image",
    }
}

const TITLE: f32 = 15.0;
const BODY: f32 = 13.0;
const HINT: f32 = 11.0;
/// Smallest side of anything clicked (WCAG 2.2, target size).
const TARGET: f32 = 24.0;

/// The type sizes and colours of the redesigns, for everything drawn in `ui` from here on.
pub fn apply_style(ui: &mut Ui) {
    let p = palette(ui.visuals().dark_mode);
    let s = ui.style_mut();
    for (style, size) in [(TextStyle::Small, HINT), (TextStyle::Body, BODY), (TextStyle::Button, BODY), (TextStyle::Heading, TITLE)] {
        s.text_styles.insert(style, FontId::proportional(size));
    }
    s.spacing.interact_size.y = TARGET;
    s.spacing.item_spacing = egui::vec2(6.0, 6.0);
    s.visuals.indent_has_left_vline = false;
    s.visuals.weak_text_color = Some(p.hint);
    s.visuals.widgets.noninteractive.fg_stroke.color = p.text;
    s.visuals.widgets.noninteractive.bg_stroke.color = p.line;
    s.visuals.selection.bg_fill = p.accent;
    s.visuals.selection.stroke.color = p.on_accent;
    if s.visuals.dark_mode {
        // Buttons a step lighter than the cards they lie on.
        s.visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(64, 66, 73);
        s.visuals.widgets.inactive.bg_fill = Color32::from_rgb(78, 80, 88);
        s.visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(80, 82, 91);
    } else {
        // Buttons, slider tracks and tick boxes a step darker than what they lie on.
        s.visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(206, 199, 194);
        s.visuals.widgets.inactive.bg_fill = Color32::from_rgb(150, 144, 139);
        s.visuals.widgets.hovered.bg_fill = Color32::from_rgb(130, 125, 120);
    }
    // (Links are underlined instead, see [`link`]: the accent is for what is active.)
    s.visuals.hyperlink_color = p.text;
}

fn colours(ui: &Ui) -> Palette {
    palette(ui.visuals().dark_mode)
}

fn hue(ui: &Ui, g: Group) -> Color32 {
    tool_hue(g, ui.visuals().dark_mode)
}

// ---------------------------------------------------------------------- widgets

/// Help text: smaller than the controls it explains.
pub fn hint(ui: &mut Ui, text: impl Into<String>) -> Response {
    match Look::of(ui) {
        Look::Current => ui.weak(text.into()),
        _ => ui.label(RichText::new(text).small().weak()),
    }
}

/// A segment's name with its dot. The redesigns colour only the dot: a name in the segment's
/// own colour can be unreadable (yellow on the light theme).
pub fn segment_text(ui: &Ui, name: &str, colour: Color32) -> egui::WidgetText {
    if Look::of(ui) == Look::Current {
        return RichText::new(format!("● {name}")).color(colour).into();
    }
    let font = TextStyle::Button.resolve(ui.style());
    let mut job = egui::text::LayoutJob::default();
    job.append("●", 0.0, egui::TextFormat::simple(font.clone(), colour));
    job.append(name, 5.0, egui::TextFormat::simple(font, colours(ui).text));
    job.into()
}

/// The main button of a step (Apply): the only one filled with the accent.
pub fn primary(ui: &mut Ui, enabled: bool, text: &str) -> Response {
    if Look::of(ui) == Look::Current {
        return ui.add_enabled(enabled, egui::Button::new(text));
    }
    let p = colours(ui);
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        let lighter = p.accent.lerp_to_gamma(Color32::WHITE, 0.12);
        for (v, fill) in [(&mut w.inactive, p.accent), (&mut w.hovered, lighter), (&mut w.active, p.accent)] {
            v.weak_bg_fill = fill;
            v.fg_stroke.color = p.on_accent;
        }
        ui.add_enabled(enabled, egui::Button::new(RichText::new(text).strong().color(p.on_accent)).min_size(egui::vec2(88.0, 28.0)))
    })
    .inner
}

/// A button that stays on. (egui's toggle has no frame while off, and reads as a label.)
pub fn toggle(ui: &mut Ui, on: &mut bool, text: &str) -> Response {
    if Look::of(ui) == Look::Current {
        return ui.toggle_value(on, text);
    }
    let r = ui.add(egui::Button::new(text).selected(*on));
    if r.clicked() {
        *on = !*on;
    }
    r
}

/// A value that goes somewhere when clicked.
pub fn link(ui: &mut Ui, text: String) -> Response {
    match Look::of(ui) {
        Look::Current => ui.link(text),
        _ => ui.link(RichText::new(text).underline()),
    }
}

/// Where the Two scans section is, seen from the sections that follow it.
pub fn two_scans_place(ui: &Ui) -> &'static str {
    match Look::of(ui) {
        Look::Current | Look::Sections => "above",
        Look::Stages | Look::Workbench => "in the Align tab",
    }
}

/// A group of the panel: a surface of its own.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let p = colours(ui);
    egui::Frame::new()
        .fill(p.card)
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(10, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

pub fn title(ui: &mut Ui, text: impl Into<String>) -> Response {
    let c = colours(ui).title;
    ui.label(RichText::new(text).heading().strong().color(c))
}

/// Draw `add` in the rest of `ui` without letting it grow: a wide row is clipped (the panel
/// can be dragged wider) instead of moving the views.
fn pinned<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let rect = ui.available_rect_before_wrap();
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.shrink_clip_rect(rect);
    let r = add(&mut child);
    ui.allocate_rect(rect, Sense::hover());
    r
}

/// A part of the panel that folds: egui's plain header in the current look, a card with a
/// title in the others.
pub fn fold(ui: &mut Ui, id: &str, text: impl Into<String>, open: bool, add: impl FnOnce(&mut Ui)) {
    let (look, text) = (Look::of(ui), text.into());
    if look == Look::Current {
        egui::CollapsingHeader::new(RichText::new(text).strong()).id_salt(id).default_open(open).show(ui, add);
        return;
    }
    // On a stage of its own it is what was asked for: open.
    let open = open || look != Look::Sections;
    card(ui, |ui| {
        let id = egui::Id::NULL.with(("segmentation.fold", id, look.key()));
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, open);
        let (rect, r) = ui.allocate_exact_size(egui::vec2(ui.available_width(), TARGET), Sense::click());
        let r = r.on_hover_cursor(egui::CursorIcon::PointingHand);
        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::DisclosureTriangle, ui.is_enabled(), state.is_open(), &text));
        if r.clicked() {
            state.toggle(ui);
        }
        let p = colours(ui);
        let galley = egui::WidgetText::from(RichText::new(&text).heading().strong().color(p.title)).into_galley(ui, Some(egui::TextWrapMode::Truncate), rect.width() - 22.0, TextStyle::Heading);
        ui.painter().galley(egui::pos2(rect.left(), rect.center().y - galley.size().y * 0.5), galley, p.title);
        let c = egui::pos2(rect.right() - 8.0, rect.center().y);
        let stroke = Stroke::new(1.5, if r.hovered() { p.title } else { p.hint });
        let t = state.openness(ui.ctx());
        let turn = egui::emath::Rot2::from_angle(t * std::f32::consts::FRAC_PI_2);
        let at = |x: f32, y: f32| c + turn * egui::vec2(x, y);
        ui.painter().line(vec![at(-2.0, -4.0), at(2.0, 0.0), at(-2.0, 4.0)], stroke);
        if r.has_focus() {
            ui.painter().rect_stroke(rect, 4.0, Stroke::new(1.5, p.accent), egui::StrokeKind::Outside);
        }
        state.show_body_unindented(ui, |ui| add(ui));
    });
}

/// A tool to choose: its icon in its kind's hue, with its name unless `named` is off (the
/// tooltip then says it).
pub fn tool_button(ui: &mut Ui, e: Effect, selected: bool, size: egui::Vec2, named: bool) -> Response {
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), selected, e.label()));
    let p = colours(ui);
    let painter = ui.painter_at(rect);
    if selected {
        painter.rect_filled(rect, 5.0, p.accent);
    } else if r.hovered() || r.has_focus() {
        painter.rect_filled(rect, 5.0, ui.visuals().widgets.inactive.weak_bg_fill);
    }
    if r.has_focus() {
        painter.rect_stroke(rect, 5.0, Stroke::new(1.5, p.title), egui::StrokeKind::Inside);
    }
    let colour = if selected { p.on_accent } else { hue(ui, e.group()) };
    let at = if named { egui::pos2(rect.left() + 14.0, rect.center().y) } else { rect.center() };
    icons::tool(&painter, Rect::from_center_size(at, egui::Vec2::splat(if named { 16.0 } else { 20.0 })), e, colour);
    if named {
        let c = if selected { p.on_accent } else { p.text };
        let galley = egui::WidgetText::from(RichText::new(e.label()).color(c)).into_galley(ui, Some(egui::TextWrapMode::Truncate), rect.width() - 30.0, TextStyle::Body);
        painter.galley(egui::pos2(rect.left() + 27.0, rect.center().y - galley.size().y * 0.5), galley, c);
    }
    r.on_hover_ui(|ui| {
        ui.set_max_width(260.0);
        ui.label(RichText::new(e.label()).strong());
        ui.label(e.summary());
        if let Some(k) = shortcut(e) {
            ui.weak(format!("Key: {k}"));
        }
    })
}

/// The key that chooses a tool ([`Effect::ALL`]'s order: 1 to 0, then with ⇧).
fn shortcut(e: Effect) -> Option<String> {
    let n = Effect::ALL.iter().position(|x| *x == e)?;
    (n < 20).then(|| format!("{}{}", if n >= 10 { "⇧" } else { "" }, (n + 1) % 10))
}

/// The top of a tool's card: its icon and name, ? and ×.
pub fn tool_header(ui: &mut Ui, e: Effect, show_help: &mut bool, close: &mut bool) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(22.0, TARGET), Sense::hover());
        icons::tool(ui.painter(), Rect::from_center_size(rect.center(), egui::Vec2::splat(18.0)), e, hue(ui, e.group()));
        title(ui, e.label());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let square = egui::vec2(TARGET, TARGET);
            if ui.add(egui::Button::new("×").min_size(square)).on_hover_text("Put the tool away (Esc)").clicked() {
                *close = true;
            }
            if ui.add(egui::Button::selectable(*show_help, "?").min_size(square)).on_hover_text("How it works, and its keys").clicked() {
                *show_help = !*show_help;
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contrast of two colours (WCAG 2.2).
    fn contrast(a: Color32, b: Color32) -> f32 {
        let l = |c: Color32| {
            let v = [c.r(), c.g(), c.b()].map(|x| {
                let x = x as f32 / 255.0;
                if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
            });
            0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
        };
        let (a, b) = (l(a), l(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn text_is_readable_on_every_surface_in_both_themes() {
        for dark in [true, false] {
            let p = palette(dark);
            for surface in [p.panel, p.card] {
                let hues = Group::ALL.map(|g| tool_hue(g, dark));
                for c in [p.title, p.text, p.hint].into_iter().chain(hues) {
                    let x = contrast(c, surface);
                    assert!(x >= 4.5, "{c:?} on {surface:?} (dark: {dark}): {x:.2}");
                }
            }
            let x = contrast(p.on_accent, p.accent);
            assert!(x >= 4.5, "on the accent (dark: {dark}): {x:.2}");
        }
    }

    #[test]
    fn controls_stand_out_from_every_surface_in_both_themes() {
        for (theme, dark) in [(egui::Theme::Dark, true), (egui::Theme::Light, false)] {
            let ctx = egui::Context::default();
            ctx.set_theme(theme);
            let _ = ctx.run_ui(Default::default(), |ui| {
                apply_style(ui);
                assert_eq!(ui.visuals().dark_mode, dark);
                let (p, w) = (palette(dark), &ui.visuals().widgets.inactive);
                for surface in [p.panel, p.card] {
                    // Buttons have their text too; a track or a tick box only its fill.
                    let (button, track) = (contrast(w.weak_bg_fill, surface), contrast(w.bg_fill, surface));
                    assert!(button >= 1.25 && track >= 1.6, "on {surface:?} (dark: {dark}): {button:.2}, {track:.2}");
                }
            });
        }
    }

    #[test]
    fn a_tool_chosen_elsewhere_brings_its_stage_and_kind_forward() {
        let mut s = State::new(Look::Stages);
        s.stage = Stage::Export;
        s.follow(None);
        assert_eq!(s.stage, Stage::Export);
        s.follow(Some(Effect::Paint));
        assert_eq!((s.stage, s.group), (Stage::Segment, Some(Group::Hand)));
        // The same tool still in use: the stage chosen since stays.
        s.stage = Stage::Analyze;
        assert!(!s.follow(Some(Effect::Paint)));
        assert_eq!(s.stage, Stage::Analyze);
        // Asked for again: back to it.
        s.show_tool();
        assert!(s.follow(Some(Effect::Paint)));
        assert_eq!(s.stage, Stage::Segment);
        s.stage = Stage::Analyze;
        // C's tabs are not the tool's: another tool leaves them.
        s.look = Look::Workbench;
        s.follow(Some(Effect::Margin));
        assert_eq!((s.stage, s.group), (Stage::Analyze, Some(Group::Segments)));
    }

    #[test]
    fn every_tool_is_listed_once_and_keys_match_the_keyboard() {
        for e in Effect::ALL {
            assert_eq!(Effect::LISTED.iter().filter(|x| **x == e).count(), 1, "{e:?}");
        }
        assert_eq!(shortcut(Effect::ALL[0]).as_deref(), Some("1"));
        assert_eq!(shortcut(Effect::ALL[9]).as_deref(), Some("0"));
        assert_eq!(shortcut(Effect::ALL[10]).as_deref(), Some("⇧1"));
        assert_eq!(shortcut(Effect::ALL[20]), None);
    }
}

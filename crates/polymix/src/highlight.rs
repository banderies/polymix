//! Agents point at a control (`app_highlight`): a ring closes in on it and blinks, with a
//! caption if the agent gave one, until the user clicks the control or the time is up. It only
//! points: nothing is clicked or changed, and clicks pass through the drawing.

use crate::ui_access::{describe, id_text, parse_id};
use egui::accesskit::{Action, Node, NodeId, Role, TreeUpdate};
use egui::{pos2, vec2, Color32, CornerRadius, Rect, Stroke, StrokeKind};
use polymix_workspace::agent::arg_str;
use serde_json::Value;
use std::collections::HashMap;

/// Longest it stays, however long Polymix is in the background (seconds).
const LONGEST: f64 = 120.0;
/// A control not drawn for this long is gone (its panel closed, another tab shown).
const GONE_AFTER: f64 = 1.0;
/// Blinks per second: well under the three flashes a second that can trigger seizures.
const BLINKS: f64 = 1.25;
/// Longest caption, in characters.
const CAPTION: usize = 200;
const COLOUR: Color32 = Color32::from_rgb(64, 200, 255);

/// The texts Polymix's own controls are written with (`build.rs`), one a line.
const OWN_LABELS: &str = include_str!(concat!(env!("OUT_DIR"), "/ui_labels.txt"));

/// The control being pointed at.
pub struct Highlight {
    node: NodeId,
    id: egui::Id,
    /// Its role and name, once read: egui gives the id to another control when a panel's
    /// layout changes.
    was: Option<(Role, Option<String>)>,
    caption: String,
    /// Seconds left; they run only while the user is in Polymix.
    left: f64,
    started: f64,
    last: f64,
    seen: f64,
}

/// Where a control is on screen, and how much of it shows (0 to 1).
pub struct Place {
    pub shown: Rect,
    pub share: f32,
    /// Another window lies over it.
    pub covered: bool,
}

/// The place of the widget with accessibility id `node`, if it was drawn.
pub fn place(ctx: &egui::Context, node: NodeId) -> Option<Place> {
    place_of(ctx, &ctx.read_response(egui_id(node)?)?)
}

fn egui_id(node: NodeId) -> Option<egui::Id> {
    // SAFETY: not about memory; egui asks for a high-entropy value, and this is one of its own
    // ids, read from its accessibility tree.
    (node.0 != 0).then(|| unsafe { egui::Id::from_high_entropy_bits(node.0) })
}

fn place_of(ctx: &egui::Context, r: &egui::Response) -> Option<Place> {
    let (mut rect, mut shown) = (r.rect, r.rect.intersect(r.interact_rect));
    if let Some(t) = ctx.layer_transform_to_global(r.layer_id) {
        (rect, shown) = (t * rect, t * shown);
    }
    let shown = shown.intersect(ctx.content_rect());
    let area = |r: Rect| r.width().max(0.0) * r.height().max(0.0);
    let covered = shown.is_positive() && ctx.layer_id_at(shown.center()).is_some_and(|l| l != r.layer_id && l.order >= r.layer_id.order);
    (rect.is_finite() && area(rect) > 0.0).then(|| Place { shown, share: if shown.is_positive() { area(shown) / area(rect) } else { 0.0 }, covered })
}

impl Highlight {
    pub fn new(ctx: &egui::Context, node: NodeId, args: &Value) -> Option<Self> {
        let now = ctx.input(|i| i.time);
        // One line of plain text, whatever was sent.
        let text: String = arg_str(args, "message").unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
        let mut caption: String = text.chars().filter(|c| !c.is_control()).take(CAPTION).collect();
        if text.chars().count() > CAPTION {
            caption.push('…');
        }
        Some(Self { node, id: egui_id(node)?, was: None, caption, left: seconds(args), started: now, last: now, seen: now })
    }

    /// The control pointed at, as it was last followed.
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// Whether the frame's tree still has the control under its id. Moved to another id by a
    /// change of layout, it is followed; false once another control has its place.
    pub fn follow(&mut self, tree: &TreeUpdate) -> bool {
        let nodes: HashMap<NodeId, &Node> = tree.nodes.iter().map(|(id, n)| (*id, n)).collect();
        let is = |n: &Node| (n.role(), name(n, &nodes).map(str::to_string));
        let now = nodes.get(&self.node).map(|n| is(n));
        let Some(was) = &self.was else {
            self.was = now;
            return true;
        };
        if now.as_ref() == Some(was) {
            return true;
        }
        let mut same = tree.nodes.iter().filter(|(_, n)| is(n) == *was).map(|(id, _)| *id);
        match (same.next(), same.next()) {
            (Some(node), None) => {
                self.node = node;
                egui_id(node).map(|id| self.id = id).is_some()
            }
            // (Not drawn at all: `show` ends it after a moment.)
            _ => now.is_none(),
        }
    }

    /// Draw it over everything; false once it is over.
    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let (now, focused) = ctx.input(|i| (i.time, i.viewport().focused != Some(false)));
        // (A long gap between frames is not time the user saw it.)
        if focused {
            self.left -= (now - self.last).clamp(0.0, 0.25);
        }
        self.last = now;
        if self.left <= 0.0 || now - self.started > LONGEST {
            return false;
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(33));
        let Some(r) = ctx.read_response(self.id) else { return now - self.seen < GONE_AFTER };
        self.seen = now;
        if r.clicked() || r.drag_started() {
            return false;
        }
        // (Not into a picture of the views.)
        if let Some(p) = place_of(ctx, &r).filter(|p| p.share > 0.0 && !p.covered && !polymix_imaging::snapshot::taking(ctx)) {
            self.paint(ctx, p.shown, now - self.started);
        }
        true
    }

    fn paint(&self, ctx: &egui::Context, on: Rect, t: f64) {
        let painter = ctx.debug_painter();
        let ring = |r: Rect, width: f32, colour: Color32| {
            painter.rect_stroke(r, CornerRadius::same(7), Stroke::new(width, colour), StrokeKind::Middle);
        };
        // Never quite out, so a glance (or a screenshot) at any moment finds it.
        let blink = (0.5 + 0.5 * (t * BLINKS * std::f64::consts::TAU).cos()) as f32;
        let bright = 0.35 + 0.65 * blink;
        let around = on.expand(4.0);
        painter.rect_filled(around, CornerRadius::same(7), COLOUR.gamma_multiply(0.22 * blink));
        ring(around, 5.5, Color32::from_black_alpha(150));
        ring(around, 3.0, COLOUR.gamma_multiply(bright));
        // Closing in from afar, to lead the eye there: at first and every few seconds.
        let k = ((t % 3.2) / 0.7) as f32;
        if k < 1.0 {
            let away = (1.0 - k).powi(2);
            ring(around.expand(140.0 * away), 3.0, COLOUR.gamma_multiply(0.25 + 0.6 * k));
        }
        if self.caption.is_empty() {
            return;
        }
        let screen = ctx.content_rect().shrink(6.0);
        // Said to be the agent's, so that nobody takes it for Polymix's own words.
        let text = format!("Agent: {}", self.caption);
        let galley = painter.layout(text, egui::FontId::proportional(14.0), Color32::WHITE, 300f32.min(screen.width() - 20.0).max(40.0));
        let size = galley.size() + vec2(20.0, 14.0);
        let below = around.bottom() + 12.0 + size.y <= screen.bottom();
        let y = if below { around.bottom() + 12.0 } else { around.top() - 12.0 - size.y };
        let x = (around.center().x - size.x * 0.5).min(screen.right() - size.x).max(screen.left());
        let bubble = Rect::from_min_size(pos2(x, y.min(screen.bottom() - size.y).max(screen.top())), size);
        let tip = pos2(around.center().x.clamp(bubble.left() + 14.0, bubble.right() - 14.0), if below { bubble.top() - 7.0 } else { bubble.bottom() + 7.0 });
        let base = if below { bubble.top() + 1.0 } else { bubble.bottom() - 1.0 };
        let fill = Color32::from_rgb(16, 62, 92);
        painter.rect(bubble, CornerRadius::same(8), fill, Stroke::new(1.5, COLOUR), StrokeKind::Outside);
        painter.add(egui::Shape::convex_polygon(vec![tip, pos2(tip.x + 7.0, base), pos2(tip.x - 7.0, base)], fill, Stroke::NONE));
        painter.galley(bubble.min + vec2(10.0, 7.0), galley, Color32::WHITE);
    }
}

/// How long a call asks for.
pub fn seconds(args: &Value) -> f64 {
    args.get("seconds").and_then(Value::as_f64).filter(|s| s.is_finite()).unwrap_or(10.0).clamp(2.0, 60.0)
}

/// What an `app_highlight` call points at, and its line for the answer.
///
/// `guarded`: the tab may show patient identifiers, so agents may not read it. Then only
/// Polymix's own controls are found, by their whole label ([`is_own`]), and no text from the
/// screen is sent back: whether a name, a date or a file is shown cannot be tried out.
pub fn find(tree: &TreeUpdate, args: &Value, guarded: bool, mask: &dyn Fn(&str) -> String) -> Result<(NodeId, String), String> {
    let nodes: HashMap<NodeId, &Node> = tree.nodes.iter().map(|(id, n)| (*id, n)).collect();
    let line = |id: NodeId, n: &Node| {
        let what = if guarded { None } else { describe(id, n) };
        // (A slider's name is the text beside it.)
        let beside = name(n, &nodes).filter(|_| !guarded && n.label().is_none_or(str::is_empty)).map(|l| format!(" (\"{l}\")")).unwrap_or_default();
        what.unwrap_or_else(|| format!("{} {}", crate::ui_access::role_name(n.role()), id_text(id))) + &beside
    };
    // Whether an agent may name the control where it may not read.
    let own = |n: &Node| is_control(n) && name(n, &nodes).is_some_and(is_own);
    // (Polymix's own words are not masked: a short name, "Hai", may stand in "Crosshair".)
    let masked = |l: &str| if is_own(l) { l.to_string() } else { mask(l) };
    if let Some(s) = arg_str(args, "id") {
        let id = parse_id(s).ok_or("Give the widget's #id from app_ui.")?;
        let n = nodes.get(&id).filter(|n| !guarded || own(n)).ok_or_else(|| format!("No widget {} on screen now: {}.", id_text(id), if guarded { "name it by its whole label" } else { "read app_ui again" }))?;
        return Ok((id, line(id, n)));
    }
    let wanted = arg_str(args, "label").map(str::trim).filter(|s| !s.is_empty()).ok_or("Give the control's `label` as shown, or its `id` from app_ui.")?;
    // The best matches: controls before text; the label itself, then without its ornaments
    // ("Window ▾"), then its beginning, then any part of it.
    let mut best: (u8, Vec<(NodeId, &Node)>) = (u8::MAX, Vec::new());
    for (id, n) in in_order(tree, &nodes) {
        let control = is_control(n);
        if n.role() == Role::TextRun || (guarded && !own(n)) {
            continue;
        }
        let names = [name(n, &nodes), n.value().filter(|_| !guarded)];
        let Some(rank) = names.into_iter().flatten().filter_map(|l| rank(&masked(l), wanted)).min() else { continue };
        if guarded && rank > 1 {
            continue;
        }
        let rank = rank + if control { 0 } else { 4 };
        if rank < best.0 {
            best = (rank, Vec::new());
        }
        if rank == best.0 {
            best.1.push((id, n));
        }
    }
    // A slider and its number share a name: the slider is meant.
    if best.1.iter().any(|(_, n)| n.role() == Role::Slider) {
        let sliders: Vec<Option<&str>> = best.1.iter().filter(|(_, n)| n.role() == Role::Slider).map(|(_, n)| name(n, &nodes)).collect();
        best.1.retain(|(_, n)| n.role() != Role::SpinButton || !sliders.contains(&name(n, &nodes)));
    }
    match &best.1[..] {
        [] if guarded => Err("No control on screen has exactly that label. This tab can show patient identifiers, so agents can point at its controls by their whole label only; with Hide identifiers on (Browser tab toolbar), app_ui lists them and part of a label is enough. The control may also be in another tab, a closed menu or a folded section: point at what opens it first.".into()),
        [] => Err("Nothing on screen has that label. It may be in another tab, a closed menu or a folded section: point at what opens it first (app_ui lists what is shown).".into()),
        [(id, n)] => Ok((*id, line(*id, n))),
        many => {
            let at = |n: &Node| n.bounds().map(|b| format!(" at ({:.0}, {:.0})", (b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5)).unwrap_or_default();
            let list: Vec<String> = many.iter().take(12).map(|(id, n)| format!("{} {}{}", line(*id, n), if line(*id, n).contains(&id_text(*id)) { String::new() } else { id_text(*id) }, at(n))).collect();
            Err(format!("{} widgets match; call again with the `id` of the one meant (positions in window points):\n{}", many.len(), list.join("\n")))
        }
    }
}

fn is_control(n: &Node) -> bool {
    !matches!(n.role(), Role::Label | Role::Paragraph) && [Action::Click, Action::SetValue, Action::Increment].iter().any(|a| n.supports_action(*a))
}

/// A widget's name: its label, or the text beside it that labels it (sliders, combo boxes).
fn name<'a>(n: &'a Node, nodes: &HashMap<NodeId, &'a Node>) -> Option<&'a str> {
    let text = |n: &'a Node| n.label().or(n.value()).map(str::trim).filter(|l| !l.is_empty());
    n.label().map(str::trim).filter(|l| !l.is_empty()).or_else(|| n.labelled_by().iter().find_map(|id| nodes.get(id).and_then(|n| text(n))))
}

/// Whether `label` is one Polymix is written with, not made from the user's data.
fn is_own(label: &str) -> bool {
    static OWN: std::sync::LazyLock<std::collections::HashSet<&str>> = std::sync::LazyLock::new(|| OWN_LABELS.lines().collect());
    OWN.contains(label.trim())
}

/// The widgets as they are listed: a parent before its children, in the order drawn.
fn in_order<'a>(tree: &TreeUpdate, nodes: &HashMap<NodeId, &'a Node>) -> Vec<(NodeId, &'a Node)> {
    let root = tree.tree.as_ref().map(|t| t.root).or_else(|| tree.nodes.first().map(|(id, _)| *id));
    let (mut out, mut stack) = (Vec::new(), Vec::from_iter(root));
    while let Some(id) = stack.pop() {
        let Some(n) = nodes.get(&id) else { continue };
        out.push((id, *n));
        stack.extend(n.children().iter().rev());
    }
    out
}

/// How well `label` fits `wanted` (0 best); none if it does not.
fn rank(label: &str, wanted: &str) -> Option<u8> {
    let bare = |s: &str| {
        let t = s.trim().to_lowercase();
        let b = t.trim_matches(|c: char| !c.is_alphanumeric()).to_string();
        if b.is_empty() { t } else { b }
    };
    let (l, w) = (bare(label), bare(wanted));
    if label.trim() == wanted {
        Some(0)
    } else if l == w {
        Some(1)
    } else if l.starts_with(&w) {
        Some(2)
    } else {
        l.contains(&w).then_some(3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_access::UiAccess;
    use serde_json::json;

    fn asis(s: &str) -> String {
        s.to_string()
    }

    /// Frames of a small window: a bar of buttons, a text, and a long scrolled list.
    struct App {
        ctx: egui::Context,
        access: UiAccess,
        time: f64,
        focused: bool,
        clicks: usize,
        list: bool,
        /// Buttons before the bar's others.
        more: usize,
        /// Private frames, and a window over the bar.
        private: bool,
        over: bool,
        density: f32,
        far: Rect,
        painted: Vec<egui::epaint::ClippedShape>,
    }

    impl App {
        fn new() -> Self {
            let ctx = egui::Context::default();
            let access = UiAccess::new(&ctx);
            ctx.enable_accesskit();
            let mut a = Self { ctx, access, time: 0.0, focused: true, clicks: 0, list: true, more: 0, private: false, over: false, density: 0.4, far: Rect::NOTHING, painted: Vec::new() };
            a.frame(vec![]);
            a.frame(vec![]);
            a
        }

        fn frame(&mut self, events: Vec<egui::Event>) {
            self.time += 0.1;
            let mut raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(500.0, 300.0))), time: Some(self.time), focused: self.focused, events, ..Default::default() };
            raw.viewports.entry(egui::ViewportId::ROOT).or_default().focused = Some(self.focused);
            let ctx = self.ctx.clone();
            let out = ctx.run_ui(raw, |ui| {
                let actions = self.access.take_actions();
                ui.ctx().input_mut(|i| i.events.extend(actions));
                self.access.private(self.private.then(|| "PRIVATE".to_string()));
                if self.over {
                    egui::Window::new("Over").fixed_pos(pos2(0.0, 0.0)).fixed_size(vec2(300.0, 60.0)).show(ui.ctx(), |ui| ui.allocate_space(vec2(300.0, 60.0)));
                }
                ui.horizontal(|ui| {
                    for k in 0..self.more {
                        let _ = ui.button(format!("More {k}"));
                    }
                    self.clicks += usize::from(ui.button("MPR").clicked());
                    for _ in 0..2 {
                        let _ = ui.button("2D ▾");
                    }
                    let _ = ui.button("2D");
                    let _ = ui.button("Smith John");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.button("Nested"));
                });
                ui.label("Holes: 2");
                // Rows as the Browser tab makes them from patients' data, with the masked start.
                for row in ["••• •••  ·  ID •••  ·  F  ·  born 1980-01-01   (2 studies)", "2021-03-04 10:22  ·  CT HEAD   (3 series)", "F", "1980-01-01"] {
                    let _ = ui.button(row);
                }
                ui.add(egui::Slider::new(&mut self.density, 0.0..=1.0).text("Opacity"));
                if self.list {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for k in 0..60 {
                            let r = ui.button(format!("Row {k} end"));
                            if k == 50 {
                                self.far = r.rect;
                            }
                        }
                    });
                }
                self.access.paint(ui.ctx());
            });
            self.painted = out.shapes;
            self.access.tick(&self.ctx, || Some(std::sync::Arc::new(asis)));
        }

        fn tree(&self) -> TreeUpdate {
            self.access.tree().expect("a tree")
        }

        fn point(&mut self, args: Value) {
            let (id, _) = find(&self.tree(), &args, false, &asis).unwrap();
            self.access.point_at(&self.ctx, id, &args);
        }

        /// Whether the last frame shows the ring.
        fn drawn(&self) -> bool {
            self.painted.iter().any(|c| matches!(&c.shape, egui::Shape::Rect(r) if r.stroke.width == 3.0 && r.stroke.color.b() > 0))
        }
    }

    #[test]
    fn labels_find_the_control_meant() {
        let a = App::new();
        let t = a.tree();
        let get = |l: &str| find(&t, &json!({"label": l}), false, &asis);
        assert!(get("MPR").unwrap().1.contains("button \"MPR\""));
        assert!(get(" mpr ").is_ok(), "case and space aside");
        assert!(get("2D").unwrap().1.contains("\"2D\""), "the label itself before 2D ▾");
        let e = get("2d").unwrap_err();
        assert!(e.starts_with("3 widgets match") && e.matches('#').count() == 3 && e.contains(" at ("), "{e}");
        assert!(get("Row 41").unwrap().1.contains("Row 41 end"));
        assert!(get("Holes").unwrap().1.contains("text \"Holes: 2\""), "text too");
        assert!(get("Nothing").unwrap_err().contains("another tab"));
        assert!(find(&t, &json!({}), false, &asis).unwrap_err().contains("label"));
        assert!(find(&t, &json!({"id": "#1"}), false, &asis).unwrap_err().contains("No widget"));
        let (id, _) = get("MPR").unwrap();
        assert_eq!(find(&t, &json!({"id": id_text(id)}), false, &asis).unwrap().0, id);
    }

    #[test]
    fn sliders_are_found_by_the_text_beside_them() {
        let a = App::new();
        for guarded in [false, true] {
            let (id, line) = find(&a.tree(), &json!({"label": "Opacity"}), guarded, &asis).unwrap();
            let t = a.tree();
            assert_eq!(t.nodes.iter().find(|(n, _)| *n == id).unwrap().1.role(), Role::Slider);
            assert_eq!(line.contains("Opacity"), !guarded, "{line}");
        }
    }

    #[test]
    fn the_interface_s_own_labels_are_known_and_no_others() {
        for l in ["MPR", "2D", "Load segmentation…", "Mesh", "Opacity", "Hide identifiers", "Window ▾"] {
            assert!(is_own(l), "{l}");
        }
        for l in ["", "Smith John", "F", "M", "1980-01-01", "born 1980-01-01"] {
            assert!(!is_own(l), "{l}");
        }
        assert!(OWN_LABELS.lines().all(|l| !l.split(|c: char| !c.is_ascii_digit()).any(|d| d.len() >= 4)), "no dates");
    }

    #[test]
    fn it_stays_with_its_control_when_the_layout_changes() {
        let mut a = App::new();
        a.point(json!({"label": "MPR", "seconds": 60}));
        a.frame(vec![]);
        a.more = 1;
        for _ in 0..4 {
            a.frame(vec![]);
        }
        let (id, _) = find(&a.tree(), &json!({"label": "MPR"}), false, &asis).unwrap();
        let at = place(&a.ctx, id).unwrap().shown.expand(4.0);
        let on = |a: &App, at: Rect| a.painted.iter().any(|c| matches!(&c.shape, egui::Shape::Rect(r) if r.stroke.width == 3.0 && r.rect.center().distance(at.center()) < 1.0));
        assert!(a.access.points() && on(&a, at), "on MPR still, not on what has its old id");
        // In a nested row every id changes with what comes before the row.
        a.point(json!({"label": "Nested", "seconds": 60}));
        a.frame(vec![]);
        a.frame(vec![]);
        let old = find(&a.tree(), &json!({"label": "Nested"}), false, &asis).unwrap().0;
        a.more = 0;
        for _ in 0..20 {
            a.frame(vec![]);
        }
        let (id, _) = find(&a.tree(), &json!({"label": "Nested"}), false, &asis).unwrap();
        assert!(id != old && a.tree().nodes.iter().all(|(n, _)| *n != old), "no other control took its id");
        assert!(a.access.points() && a.drawn());
    }

    #[test]
    fn a_name_inside_polymix_s_own_words_hides_no_control() {
        let a = App::new();
        // A patient "Mp": the mask strikes it out wherever it stands.
        let mask = |s: &str| s.replace("MP", "•••").replace("Smith", "•••");
        for guarded in [false, true] {
            assert!(find(&a.tree(), &json!({"label": "MPR"}), guarded, &mask).is_ok(), "guarded: {guarded}");
            assert!(find(&a.tree(), &json!({"label": "Smith John"}), guarded, &mask).is_err());
        }
    }

    #[test]
    fn behind_another_window_it_is_not_drawn() {
        let mut a = App::new();
        a.over = true;
        a.frame(vec![]);
        a.frame(vec![]);
        let (id, _) = find(&a.tree(), &json!({"label": "MPR"}), false, &asis).unwrap();
        assert!(place(&a.ctx, id).unwrap().covered);
        let (call, mut answer) = polymix_mcp::Call::local("app_highlight", json!({"label": "MPR", "seconds": 60}));
        a.access.highlight(call, None, false, &a.ctx);
        for _ in 0..8 {
            a.frame(vec![]);
        }
        assert!(matches!(answer(), Some(polymix_mcp::Reply::Error(e)) if e.contains("behind another window")));
        assert!(a.access.points() && !a.drawn());
        a.over = false;
        for _ in 0..3 {
            a.frame(vec![]);
        }
        assert!(a.drawn(), "once it shows");
    }

    #[test]
    fn calls_are_judged_by_the_frame_they_are_answered_from() {
        use polymix_mcp::{Call, Reply};
        let mut a = App::new();
        // Let in while the tab was free to read; then a tab with identifiers is shown.
        let (find_row, mut row) = Call::local("app_highlight", json!({"label": "born 1980"}));
        let (read, mut widgets) = Call::local("app_ui", json!({}));
        a.access.highlight(find_row, None, false, &a.ctx);
        a.access.read(read, None, &a.ctx);
        a.private = true;
        for _ in 0..8 {
            a.frame(vec![]);
        }
        assert!(matches!(row(), Some(Reply::Error(e)) if e.contains("exactly that label")));
        assert!(matches!(widgets(), Some(Reply::Error(e)) if e == "PRIVATE"));
        // Two calls at once: the first is told that it was replaced.
        let (one, mut first) = Call::local("app_highlight", json!({"label": "MPR"}));
        let (two, mut second) = Call::local("app_highlight", json!({"label": "2D"}));
        a.access.highlight(one, None, true, &a.ctx);
        a.access.highlight(two, None, true, &a.ctx);
        for _ in 0..8 {
            a.frame(vec![]);
        }
        assert!(matches!(first(), Some(Reply::Error(e)) if e.contains("one at a time")));
        assert!(matches!(second(), Some(Reply::Json(_))));
    }

    #[test]
    fn a_tab_with_identifiers_gives_nothing_away() {
        let a = App::new();
        let t = a.tree();
        let mask = |s: &str| s.replace("Smith", "•••");
        let get = |l: &str| find(&t, &json!({"label": l}), true, &mask);
        // The case it is for: a control's own label.
        let (id, line) = get("MPR").unwrap();
        assert_eq!(line, format!("button {}", id_text(id)), "no text from the screen");
        // Rows made from patients' data are not to be tried out, whole or without the masked start.
        for l in ["Smith John", "••• John", "John", "Smith", "S", "Row 4", "Row 4 end", "Row", "Holes: 2", "Holes", "F", "1980-01-01", "ID •••  ·  F  ·  born 1980-01-01   (2 studies)", "••• •••  ·  ID •••  ·  F  ·  born 1980-01-01   (2 studies)", "2021-03-04 10:22  ·  CT HEAD   (3 series)"] {
            let e = get(l).unwrap_err();
            assert!(e.starts_with("No control on screen has exactly that label"), "{l}: {e}");
        }
        assert!(!get("2d").unwrap().1.contains("2D"));
        // Nor by an id.
        let (id, _) = find(&t, &json!({"label": "Smith John"}), false, &asis).unwrap();
        assert!(find(&t, &json!({"id": id_text(id)}), true, &mask).unwrap_err().starts_with("No widget"));
    }

    #[test]
    fn it_scrolls_to_the_control_and_ends_with_its_time() {
        let mut a = App::new();
        let (id, _) = find(&a.tree(), &json!({"label": "Row 50"}), false, &asis).unwrap();
        assert_eq!(place(&a.ctx, id).unwrap().share, 0.0, "out of sight");
        a.point(json!({"label": "Row 50", "seconds": 2}));
        for _ in 0..4 {
            a.frame(vec![]);
        }
        let p = place(&a.ctx, id).unwrap();
        assert!(p.share > 0.95 && a.far.center().y < 300.0, "in sight: {}", p.share);
        assert!(a.access.points() && a.drawn());
        for _ in 0..20 {
            a.frame(vec![]);
        }
        assert!(!a.access.points() && !a.drawn(), "two seconds later");
    }

    #[test]
    fn a_click_on_the_control_goes_through_and_ends_it() {
        let mut a = App::new();
        a.point(json!({"label": "MPR", "message": "This\nturns   MPR on"}));
        a.frame(vec![]);
        assert!(a.access.points());
        let (id, _) = find(&a.tree(), &json!({"label": "MPR"}), false, &asis).unwrap();
        let pos = place(&a.ctx, id).unwrap().shown.center();
        let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        // Elsewhere first: it stays.
        let away = pos2(480.0, 280.0);
        a.frame(vec![egui::Event::PointerMoved(away)]);
        a.frame(vec![egui::Event::PointerButton { pos: away, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() }]);
        a.frame(vec![egui::Event::PointerButton { pos: away, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
        assert!(a.access.points() && a.clicks == 0);
        a.frame(vec![egui::Event::PointerMoved(pos)]);
        a.frame(vec![button(true)]);
        a.frame(vec![button(false)]);
        a.frame(vec![]);
        assert_eq!(a.clicks, 1, "the drawing takes no clicks");
        assert!(!a.access.points());
    }

    #[test]
    fn it_waits_for_the_user_and_leaves_with_the_control() {
        let mut a = App::new();
        a.focused = false;
        a.point(json!({"label": "Row 2 end", "seconds": 2}));
        for _ in 0..60 {
            a.frame(vec![]);
        }
        assert!(a.access.points(), "six seconds in the background do not count");
        for _ in 0..1300 {
            a.frame(vec![]);
        }
        assert!(!a.access.points(), "but not for ever");
        a.focused = true;
        a.point(json!({"label": "Row 2 end", "seconds": 60}));
        a.frame(vec![]);
        a.list = false;
        for _ in 0..15 {
            a.frame(vec![]);
        }
        assert!(!a.access.points(), "its panel closed");
    }

    #[test]
    fn captions_are_one_short_line() {
        let a = App::new();
        let h = Highlight::new(&a.ctx, NodeId(7), &json!({"message": format!("a\n\tb {}", "x".repeat(500)), "seconds": 1e9})).unwrap();
        assert!(h.caption.starts_with("a b x") && h.caption.chars().count() == CAPTION + 1 && h.left == 60.0);
        assert!(Highlight::new(&a.ctx, NodeId(0), &json!({})).is_none());
    }
}

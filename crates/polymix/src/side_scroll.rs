//! The side scroll wheel (an MX Master's thumb wheel, a trackpad's sideways swipe): what
//! turning it over the viewport does, chosen for each modifier key held (Preferences → Side
//! scroll). The main wheel keeps zooming (and sizing the brush with the brush-size key).
//!
//! Wheel events carry no word of which wheel sent them, only a direction: sideways is the side
//! wheel's, up/down the main wheel's. Shift muddles that on macOS, which turns the main wheel
//! sideways while it is held and can hand the side wheel in up/down then, so how Shift comes in
//! is a setting ([`SideScroll::shift_swaps`], [`SideScroll::shift_flips`]), found by turning
//! the side wheel once without and once with Shift ([`Detect`]).

use egui::{Event, Modifiers, MouseWheelUnit, Vec2};

/// What the side wheel does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideAction {
    /// Passed on as a scroll of the main wheel would be.
    Nothing,
    BrushSize,
    BrushStrength,
    Zoom,
    Orbit,
    Pan,
    /// Undo (back) and redo (forward), a step per notch.
    History,
}

impl SideAction {
    pub const ALL: [SideAction; 7] = [SideAction::Nothing, SideAction::BrushSize, SideAction::BrushStrength, SideAction::Zoom, SideAction::Orbit, SideAction::Pan, SideAction::History];

    pub fn label(self) -> &'static str {
        match self {
            SideAction::Nothing => "Nothing",
            SideAction::BrushSize => "Brush size",
            SideAction::BrushStrength => "Brush strength",
            SideAction::Zoom => "Zoom",
            SideAction::Orbit => "Orbit left / right",
            SideAction::Pan => "Pan left / right",
            SideAction::History => "Undo / redo",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            SideAction::Nothing => "The scroll is left to the main wheel's handling (with the brush-size key held, it sizes the brush)",
            SideAction::BrushSize => "Grows or shrinks the Select and Sculpt brush, about 10% a step",
            SideAction::BrushStrength => "Raises or lowers the Sculpt brush strength, 2% a step",
            SideAction::Zoom => "Zooms as a notch of the main wheel does, a notch a step",
            SideAction::Orbit => "Turns the view about its centre, 3° a step",
            SideAction::Pan => "Moves the view sideways, 2% of its height a step",
            SideAction::History => "Forward redoes, back undoes, one change a step",
        }
    }

    fn key(self) -> &'static str {
        match self {
            SideAction::Nothing => "none",
            SideAction::BrushSize => "size",
            SideAction::BrushStrength => "strength",
            SideAction::Zoom => "zoom",
            SideAction::Orbit => "orbit",
            SideAction::Pan => "pan",
            SideAction::History => "history",
        }
    }

    fn from_key(k: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.key() == k)
    }
}

/// The keys a side-wheel action can be held with, in [`SideScroll::actions`] order: none, or
/// one of these alone.
pub const KEYS: [&str; 5] = ["No key", "Shift", "Control", "Option", "Command"];

/// The [`KEYS`] row for the modifiers held; None for several at once.
fn key_row(m: Modifiers) -> Option<usize> {
    match (m.shift, m.ctrl, m.alt, m.mac_cmd) {
        (false, false, false, false) => Some(0),
        (true, false, false, false) => Some(1),
        (false, true, false, false) => Some(2),
        (false, false, true, false) => Some(3),
        (false, false, false, true) => Some(4),
        _ => None,
    }
}

/// A smooth (trackpad-style) scroll this many points is one step; a notch of a wheel is one
/// step whatever it reports, since macOS accelerates notches (as for the brush-size scroll,
/// [`crate::navigation::brush_wheel_delta`]).
const POINTS_PER_STEP: f32 = 25.0;

pub const SPEED_RANGE: std::ops::RangeInclusive<f32> = 0.1..=4.0;

/// The side wheel's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct SideScroll {
    /// What it does with each of [`KEYS`] held.
    pub actions: [SideAction; 5],
    /// Steps are this many times their size.
    pub speed: f32,
    /// Forward and back trade places.
    pub reverse: bool,
    /// With Shift held, the side wheel comes in up/down (and the main wheel sideways).
    pub shift_swaps: bool,
    /// With Shift held, the side wheel comes in turned the other way.
    pub shift_flips: bool,
}

impl Default for SideScroll {
    fn default() -> Self {
        Self {
            actions: [SideAction::BrushSize, SideAction::BrushStrength, SideAction::Nothing, SideAction::Nothing, SideAction::Nothing],
            speed: 1.0,
            reverse: false,
            shift_swaps: cfg!(target_os = "macos"),
            shift_flips: false,
        }
    }
}

/// This frame's wheel input split between the wheels: the main wheel's events (and pinches),
/// handled as before, and the side wheel's steps for each action it does.
#[derive(Debug, Default)]
pub struct Split {
    pub main: Vec<Event>,
    pub side: Vec<(SideAction, f32)>,
}

impl SideScroll {
    /// What the side wheel does with these keys held.
    pub fn action(&self, m: Modifiers) -> SideAction {
        key_row(m).map_or(SideAction::Nothing, |i| self.actions[i])
    }

    /// The side wheel's turn in a wheel event, in steps (forward positive, before
    /// [`Self::speed`]); None when the event is the main wheel's.
    pub fn side_steps(&self, unit: MouseWheelUnit, delta: Vec2, m: Modifiers) -> Option<f32> {
        let swapped = m.shift && self.shift_swaps;
        let (along, across) = if swapped { (delta.y, delta.x) } else { (delta.x, delta.y) };
        if along == 0.0 || along.abs() <= across.abs() {
            return None;
        }
        let steps = match unit {
            MouseWheelUnit::Point => along / POINTS_PER_STEP,
            MouseWheelUnit::Line | MouseWheelUnit::Page => along.signum(),
        };
        // egui's delta is the way the content moves: a turn to the right (forward) comes in
        // negative.
        let flip = self.reverse != (m.shift && self.shift_flips);
        Some(if flip { steps } else { -steps })
    }

    /// What a wheel event does as the side wheel's, and how many steps; None when it is left to
    /// the main wheel (its own, or the side wheel's with nothing to do with these keys).
    pub fn turn(&self, unit: MouseWheelUnit, delta: Vec2, m: Modifiers) -> Option<(SideAction, f32)> {
        let a = self.action(m);
        if a == SideAction::Nothing {
            return None;
        }
        self.side_steps(unit, delta, m).map(|s| (a, s * self.speed))
    }

    pub fn split(&self, events: &[Event]) -> Split {
        let mut split = Split::default();
        for e in events {
            match e {
                Event::MouseWheel { unit, delta, modifiers, .. } => match self.turn(*unit, *delta, *modifiers) {
                    Some((a, s)) => match split.side.iter_mut().find(|(b, _)| *b == a) {
                        Some((_, total)) => *total += s,
                        None => split.side.push((a, s)),
                    },
                    None => split.main.push(e.clone()),
                },
                Event::Zoom(_) => split.main.push(e.clone()),
                _ => {}
            }
        }
        split
    }

    /// How a wheel event came in and what it does, for the settings' readout.
    pub fn describe(&self, unit: MouseWheelUnit, delta: Vec2, m: Modifiers) -> String {
        let dir = if delta.x.abs() > delta.y.abs() { "sideways" } else { "up/down" };
        let kind = if unit == MouseWheelUnit::Point { "smooth" } else { "notch" };
        let keys = match key_row(m) {
            Some(0) => String::new(),
            Some(i) => format!(", {} held", KEYS[i]),
            None => ", several keys held".into(),
        };
        let what = match self.side_steps(unit, delta, m) {
            Some(s) => {
                let way = if s > 0.0 { "forward" } else { "back" };
                match self.action(m) {
                    SideAction::Nothing => format!("side wheel {way}: nothing set, left to the main wheel"),
                    a => format!("side wheel {way}: {}", a.label()),
                }
            }
            None => "main wheel".into(),
        };
        format!("{dir} ({kind}){keys} → {what}")
    }

    pub fn to_pref(&self) -> String {
        let actions: Vec<&str> = self.actions.iter().map(|a| a.key()).collect();
        let b = |v: bool| if v { "1" } else { "0" };
        format!("{} {} {} {} {}", actions.join(" "), self.speed, b(self.reverse), b(self.shift_swaps), b(self.shift_flips))
    }

    pub fn from_pref(s: &str) -> Option<Self> {
        let t: Vec<&str> = s.split_whitespace().collect();
        let [a0, a1, a2, a3, a4, speed, reverse, swaps, flips] = t[..] else { return None };
        let mut actions = [SideAction::Nothing; 5];
        for (slot, k) in actions.iter_mut().zip([a0, a1, a2, a3, a4]) {
            *slot = SideAction::from_key(k)?;
        }
        let speed: f32 = speed.parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0)?;
        let flag = |v: &str| match v {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        };
        Some(Self {
            actions,
            speed: speed.clamp(*SPEED_RANGE.start(), *SPEED_RANGE.end()),
            reverse: flag(reverse)?,
            shift_swaps: flag(swaps)?,
            shift_flips: flag(flips)?,
        })
    }
}

/// Finding how Shift changes the side wheel: it is turned once with no key held, then the same
/// way with Shift held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Detect {
    /// Waiting for a sideways turn with no key held.
    Plain,
    /// Waiting for a turn with Shift held; the sign of the turn without.
    Shifted(f32),
}

impl Detect {
    /// Take a wheel event; the next step, or None once `cfg` has been set.
    pub fn feed(self, cfg: &mut SideScroll, delta: Vec2, m: Modifiers) -> Option<Detect> {
        match (self, key_row(m)) {
            (Detect::Plain, Some(0)) if delta.x.abs() > delta.y.abs() => Some(Detect::Shifted(delta.x.signum())),
            (Detect::Shifted(plain), Some(1)) if delta != Vec2::ZERO => {
                let swapped = delta.y.abs() > delta.x.abs();
                let v = if swapped { delta.y } else { delta.x };
                cfg.shift_swaps = swapped;
                cfg.shift_flips = v.signum() != plain;
                None
            }
            _ => Some(self),
        }
    }

    pub fn prompt(self) -> &'static str {
        match self {
            Detect::Plain => "Turn the side wheel forward, with no key held…",
            Detect::Shifted(_) => "Now hold Shift and turn the side wheel forward again…",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheel(unit: MouseWheelUnit, x: f32, y: f32, modifiers: Modifiers) -> Event {
        Event::MouseWheel { unit, delta: egui::vec2(x, y), modifiers, phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel }
    }

    const NONE: Modifiers = Modifiers::NONE;
    const SHIFT: Modifiers = Modifiers::SHIFT;

    fn cfg(swaps: bool) -> SideScroll {
        SideScroll { shift_swaps: swaps, ..Default::default() }
    }

    #[test]
    fn sideways_is_the_side_wheel_and_up_down_the_main_one() {
        use MouseWheelUnit::{Line, Point};
        let c = cfg(false);
        let s = c.split(&[wheel(Line, -1.0, 0.0, NONE), wheel(Line, -3.0, 0.0, NONE), wheel(Line, 0.0, 1.0, NONE), Event::Zoom(1.1)]);
        assert_eq!(s.side, vec![(SideAction::BrushSize, 2.0)], "a step a notch, however far macOS says it went");
        assert_eq!(s.main.len(), 2, "the up/down notch and the pinch are the main wheel's");
        // Turned the other way; smooth scrolling counts in points.
        assert_eq!(c.split(&[wheel(Line, 2.0, 0.0, NONE)]).side, vec![(SideAction::BrushSize, -1.0)]);
        assert_eq!(c.split(&[wheel(Point, -50.0, 5.0, NONE)]).side, vec![(SideAction::BrushSize, 2.0)]);
        // A mostly up/down swipe is the main wheel's.
        assert!(c.split(&[wheel(Point, -5.0, 20.0, NONE)]).side.is_empty());
    }

    #[test]
    fn each_key_has_its_own_action() {
        let mut c = cfg(false);
        c.actions = [SideAction::BrushSize, SideAction::BrushStrength, SideAction::Zoom, SideAction::Orbit, SideAction::History];
        let at = |m| c.split(&[wheel(MouseWheelUnit::Line, -1.0, 0.0, m)]).side;
        assert_eq!(at(NONE), vec![(SideAction::BrushSize, 1.0)]);
        assert_eq!(at(SHIFT), vec![(SideAction::BrushStrength, 1.0)]);
        assert_eq!(at(Modifiers::CTRL), vec![(SideAction::Zoom, 1.0)]);
        assert_eq!(at(Modifiers::ALT), vec![(SideAction::Orbit, 1.0)]);
        assert_eq!(at(Modifiers::MAC_CMD), vec![(SideAction::History, 1.0)]);
        // Two keys at once have no row: left to the main wheel.
        assert!(at(Modifiers::SHIFT | Modifiers::ALT).is_empty());
        // Nothing set for a key: left to the main wheel too.
        c.actions[2] = SideAction::Nothing;
        let s = c.split(&[wheel(MouseWheelUnit::Line, -1.0, 0.0, Modifiers::CTRL)]);
        assert!(s.side.is_empty());
        assert_eq!(s.main.len(), 1);
    }

    #[test]
    fn with_shift_the_axes_are_read_as_set() {
        use MouseWheelUnit::Line;
        // macOS swapping: the side wheel comes in up/down, the main wheel sideways.
        let c = cfg(true);
        let s = c.split(&[wheel(Line, 0.0, -1.0, SHIFT), wheel(Line, 1.0, 0.0, SHIFT)]);
        assert_eq!(s.side, vec![(SideAction::BrushStrength, 1.0)]);
        assert_eq!(s.main.len(), 1, "the main wheel's sideways notch stays the main wheel's");
        // Without Shift nothing is swapped.
        assert_eq!(c.split(&[wheel(Line, 0.0, -1.0, NONE)]).side, vec![]);
        // Not swapping: sideways is the side wheel's with Shift too.
        let s = cfg(false).split(&[wheel(Line, 0.0, -1.0, SHIFT), wheel(Line, -1.0, 0.0, SHIFT)]);
        assert_eq!(s.side, vec![(SideAction::BrushStrength, 1.0)]);
        assert_eq!(s.main.len(), 1);
        // Turned the other way with Shift.
        let c = SideScroll { shift_flips: true, ..cfg(true) };
        assert_eq!(c.split(&[wheel(Line, 0.0, -1.0, SHIFT)]).side, vec![(SideAction::BrushStrength, -1.0)]);
        assert_eq!(c.split(&[wheel(Line, -1.0, 0.0, NONE)]).side, vec![(SideAction::BrushSize, 1.0)], "only with Shift");
    }

    #[test]
    fn speed_and_reverse() {
        let c = SideScroll { speed: 2.5, reverse: true, ..cfg(false) };
        assert_eq!(c.split(&[wheel(MouseWheelUnit::Line, -1.0, 0.0, NONE)]).side, vec![(SideAction::BrushSize, -2.5)]);
    }

    #[test]
    fn detect_learns_how_shift_comes_in() {
        let run = |turns: &[(Vec2, Modifiers)]| {
            let mut c = SideScroll { shift_swaps: false, shift_flips: true, ..Default::default() };
            let mut d = Some(Detect::Plain);
            for &(delta, m) in turns {
                d = d.and_then(|d| d.feed(&mut c, delta, m));
            }
            (d, c.shift_swaps, c.shift_flips)
        };
        let side = egui::vec2(-1.0, 0.0);
        let up = egui::vec2(0.0, -1.0);
        // Up/down without a key, and anything before the plain sideways turn, are ignored.
        assert_eq!(run(&[(up, NONE), (side, SHIFT)]), (Some(Detect::Plain), false, true));
        assert_eq!(run(&[(side, NONE), (side, NONE)]), (Some(Detect::Shifted(-1.0)), false, true), "waits for Shift");
        assert_eq!(run(&[(side, NONE), (up, SHIFT)]), (None, true, false), "swapped");
        assert_eq!(run(&[(side, NONE), (-up, SHIFT)]), (None, true, true), "swapped and turned round");
        assert_eq!(run(&[(side, NONE), (side, SHIFT)]), (None, false, false), "as it is");
    }

    #[test]
    fn settings_round_trip() {
        let c = SideScroll {
            actions: [SideAction::Pan, SideAction::Nothing, SideAction::History, SideAction::Zoom, SideAction::Orbit],
            speed: 0.5,
            reverse: true,
            shift_swaps: false,
            shift_flips: true,
        };
        assert_eq!(SideScroll::from_pref(&c.to_pref()), Some(c));
        assert_eq!(SideScroll::from_pref(&SideScroll::default().to_pref()), Some(SideScroll::default()));
        assert_eq!(SideScroll::from_pref("size strength none none none 50 0 1 0").map(|c| c.speed), Some(4.0), "kept in range");
        assert_eq!(SideScroll::from_pref("size strength none none none 1 0 1"), None);
        assert_eq!(SideScroll::from_pref("size bogus none none none 1 0 1 0"), None);
        assert_eq!(SideScroll::from_pref("size strength none none none -1 0 1 0"), None);
        assert_eq!(SideScroll::from_pref("garbage"), None);
    }

    #[test]
    fn readout() {
        let c = cfg(true);
        assert_eq!(c.describe(MouseWheelUnit::Line, egui::vec2(-1.0, 0.0), NONE), "sideways (notch) → side wheel forward: Brush size");
        assert_eq!(c.describe(MouseWheelUnit::Line, egui::vec2(0.0, -1.0), SHIFT), "up/down (notch), Shift held → side wheel forward: Brush strength");
        assert_eq!(c.describe(MouseWheelUnit::Point, egui::vec2(3.0, 0.0), SHIFT), "sideways (smooth), Shift held → main wheel");
        assert_eq!(c.describe(MouseWheelUnit::Line, egui::vec2(1.0, 0.0), Modifiers::ALT), "sideways (notch), Option held → side wheel back: nothing set, left to the main wheel");
    }
}

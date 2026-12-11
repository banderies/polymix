//! macOS full screen: when the pointer reaches the top of the screen, macOS slides its menu
//! bar and the window's title bar down over the top of the window, and that strip takes the
//! clicks meant for the window. The workspace tabs lay there, so in full screen they are drawn
//! below a band as tall as those bars, left to them.

/// The heights (points) of the bars macOS slides down in full screen, measured while the
/// window is not full screen (when they are shown).
pub struct TopBars {
    menu_bar: f32,
    title_bar: f32,
}

impl Default for TopBars {
    fn default() -> Self {
        Self { menu_bar: 24.0, title_bar: 28.0 }
    }
}

impl TopBars {
    /// The band to keep clear at the top of the window: none but in full screen on macOS.
    /// Out of full screen, measures the bars.
    pub fn band(&mut self, ctx: &egui::Context) -> f32 {
        if !cfg!(target_os = "macos") {
            return 0.0;
        }
        let (full, inner, outer, monitor) = ctx.input(|i| {
            let v = i.viewport();
            (v.fullscreen.unwrap_or(false), v.inner_rect, v.outer_rect, v.monitor_size)
        });
        if full {
            return self.band_in_full_screen(inner.map(|r| r.size()), monitor);
        }
        if let (Some(i), Some(o)) = (inner, outer) {
            let title_bar = o.height() - i.height();
            if (10.0..80.0).contains(&title_bar) {
                self.title_bar = title_bar;
            }
        }
        if let Some(h) = menu_bar_height() {
            self.menu_bar = h;
        }
        0.0
    }

    /// The title bar slides over the window's top; the menu bar too, unless the window
    /// starts below it already: as wide as the screen but shorter (below a camera notch's
    /// strip, or with the menu bar set never to hide). When the window's size does not tell
    /// (not known, or not yet the screen's), both.
    fn band_in_full_screen(&self, window: Option<egui::Vec2>, screen: Option<egui::Vec2>) -> f32 {
        let below_menu_bar = matches!((window, screen), (Some(w), Some(s)) if (s.x - w.x).abs() < 1.0 && s.y - w.y >= 1.0);
        self.title_bar + if below_menu_bar { 0.0 } else { self.menu_bar }
    }
}

/// The menu bar's height (points), while it is shown.
#[cfg(target_os = "macos")]
fn menu_bar_height() -> Option<f32> {
    use objc2::msg_send;
    use objc2::runtime::{AnyClass, AnyObject};
    let class = AnyClass::get(c"NSApplication")?;
    // SAFETY: plain AppKit getters on the main thread (the shell's UI), on objects AppKit owns.
    unsafe {
        let app: *mut AnyObject = msg_send![class, sharedApplication];
        let menu: *mut AnyObject = msg_send![app.as_ref()?, mainMenu];
        let h: f64 = msg_send![menu.as_ref()?, menuBarHeight];
        (h > 0.0).then_some(h as f32)
    }
}

#[cfg(not(target_os = "macos"))]
fn menu_bar_height() -> Option<f32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_band_is_as_tall_as_the_bars_over_the_window() {
        let bars = TopBars { menu_bar: 24.0, title_bar: 28.0 };
        let v = egui::vec2;
        // The window fills the screen: both bars slide over it.
        assert_eq!(bars.band_in_full_screen(Some(v(1440.0, 900.0)), Some(v(1440.0, 900.0))), 52.0);
        // Below a notch's strip (the menu bar is there, beside the notch): the title bar.
        assert_eq!(bars.band_in_full_screen(Some(v(1512.0, 945.0)), Some(v(1512.0, 982.0))), 28.0);
        // Not the screen's size (yet), or not known: both, to be safe.
        assert_eq!(bars.band_in_full_screen(Some(v(1440.0, 900.0)), Some(v(2560.0, 1440.0))), 52.0);
        assert_eq!(bars.band_in_full_screen(None, None), 52.0);
    }
}

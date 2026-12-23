//! How the image views show values: colour maps, window presets, thick slabs, and a second
//! image over the first (fusion, or a before / after comparison), with the controls the image
//! tabs share.

use egui::Color32;
use glam::DMat4;
use mm_volume::load::LoadedVolume;
use std::sync::Arc;

/// Colours from low to high values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColourMap {
    #[default]
    Grey,
    Hot,
    Rainbow,
    Viridis,
    Red,
    Green,
    Blue,
    Yellow,
}

impl ColourMap {
    pub const ALL: [ColourMap; 8] = [ColourMap::Grey, ColourMap::Hot, ColourMap::Rainbow, ColourMap::Viridis, ColourMap::Red, ColourMap::Green, ColourMap::Blue, ColourMap::Yellow];

    pub fn label(self) -> &'static str {
        match self {
            ColourMap::Grey => "Grey",
            ColourMap::Hot => "Hot",
            ColourMap::Rainbow => "Rainbow",
            ColourMap::Viridis => "Viridis",
            ColourMap::Red => "Red",
            ColourMap::Green => "Green",
            ColourMap::Blue => "Blue",
            ColourMap::Yellow => "Yellow",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            ColourMap::Grey => "grey",
            ColourMap::Hot => "hot",
            ColourMap::Rainbow => "rainbow",
            ColourMap::Viridis => "viridis",
            ColourMap::Red => "red",
            ColourMap::Green => "green",
            ColourMap::Blue => "blue",
            ColourMap::Yellow => "yellow",
        }
    }

    /// The colour at `t` in [0, 1].
    pub fn at(self, t: f32) -> Color32 {
        let t = t.clamp(0.0, 1.0);
        let c = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let hue = |r: f32, g: f32, b: f32| Color32::from_rgb(c(r * t), c(g * t), c(b * t));
        match self {
            ColourMap::Grey => Color32::from_gray(c(t)),
            // Black → red → yellow → white.
            ColourMap::Hot => Color32::from_rgb(c(3.0 * t), c(3.0 * t - 1.0), c(3.0 * t - 2.0)),
            // Blue → cyan → green → yellow → red (hue 240° to 0°).
            ColourMap::Rainbow => {
                let h = (1.0 - t) * 4.0;
                let x = 1.0 - (h % 2.0 - 1.0).abs();
                let (r, g, b) = match h as u32 {
                    0 => (1.0, x, 0.0),
                    1 => (x, 1.0, 0.0),
                    2 => (0.0, 1.0, x),
                    _ => (0.0, x, 1.0),
                };
                Color32::from_rgb(c(r), c(g), c(b))
            }
            // Matplotlib's viridis (CC0) through five of its colours.
            ColourMap::Viridis => {
                const STOPS: [[f32; 3]; 5] = [[68.0, 1.0, 84.0], [59.0, 82.0, 139.0], [33.0, 145.0, 140.0], [94.0, 201.0, 98.0], [253.0, 231.0, 37.0]];
                let x = t * 4.0;
                let (i, f) = ((x as usize).min(3), x - (x as usize).min(3) as f32);
                let m = |k: usize| (STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f).round() as u8;
                Color32::from_rgb(m(0), m(1), m(2))
            }
            ColourMap::Red => hue(1.0, 0.0, 0.0),
            ColourMap::Green => hue(0.0, 1.0, 0.0),
            ColourMap::Blue => hue(0.2, 0.4, 1.0),
            ColourMap::Yellow => hue(1.0, 0.9, 0.0),
        }
    }

    /// The colours of the 256 grey levels.
    pub fn lut(self) -> [Color32; 256] {
        std::array::from_fn(|g| self.at(g as f32 / 255.0))
    }
}

/// Windows (centre, width) radiologists use for CT, in Hounsfield units.
pub const CT_PRESETS: [(&str, f64, f64); 6] = [("CT brain", 40.0, 80.0), ("CT subdural", 75.0, 215.0), ("CT soft tissue", 50.0, 400.0), ("CT angio", 170.0, 600.0), ("CT bone", 400.0, 1800.0), ("CT lung", -600.0, 1500.0)];

/// How a thick slab combines the slices it spans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlabMode {
    #[default]
    Off,
    /// Maximum intensity projection (bright vessels in TOF / CTA).
    Max,
    /// Minimum intensity projection (airways, dark vessels).
    Min,
    Mean,
}

impl SlabMode {
    pub const ALL: [SlabMode; 4] = [SlabMode::Off, SlabMode::Max, SlabMode::Min, SlabMode::Mean];

    pub fn label(self) -> &'static str {
        match self {
            SlabMode::Off => "Thin",
            SlabMode::Max => "MIP",
            SlabMode::Min => "MinIP",
            SlabMode::Mean => "Mean",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            SlabMode::Off => "off",
            SlabMode::Max => "max",
            SlabMode::Min => "min",
            SlabMode::Mean => "mean",
        }
    }
}

/// The slice views show slabs this thick (mm) around the cursor's slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slab {
    pub mode: SlabMode,
    pub mm: f64,
}

impl Default for Slab {
    fn default() -> Self {
        Self { mode: SlabMode::Off, mm: 10.0 }
    }
}

impl Slab {
    /// Slices on each side of the middle one, for voxels `spacing` mm apart along the slices.
    pub fn half(&self, spacing: f64) -> usize {
        if self.mode == SlabMode::Off {
            0
        } else {
            ((self.mm / spacing.max(1e-9) - 1.0) * 0.5).round().max(0.0) as usize
        }
    }
}

/// How the second image is shown with the first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compare {
    /// Over the first, see-through by `opacity` (fusion).
    #[default]
    Blend,
    /// Side by side across a divider: the first on the left, the second on the right.
    Wipe,
    /// One or the other, swapped with a key or button.
    Toggle,
}

impl Compare {
    pub const ALL: [Compare; 3] = [Compare::Blend, Compare::Wipe, Compare::Toggle];

    pub fn label(self) -> &'static str {
        match self {
            Compare::Blend => "Blend",
            Compare::Wipe => "Wipe",
            Compare::Toggle => "Toggle",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Compare::Blend => "blend",
            Compare::Wipe => "wipe",
            Compare::Toggle => "toggle",
        }
    }
}

/// A second image on a grid of its own, placed over the first by an affine map (two scans
/// registered to each other): the views sample it where each of their pixels lies, so moving
/// it costs a slice's worth of samples, not the volume's.
#[derive(Clone, Debug)]
pub struct Placed {
    pub volume: Arc<LoadedVolume>,
    /// The first image's voxel coordinates → the second image's.
    pub to_voxel: DMat4,
}

impl PartialEq for Placed {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.volume, &o.volume) && self.to_voxel == o.to_voxel
    }
}

/// A second image over the first, and how it is shown: on the first one's voxel grid
/// (`values`), or on its own grid, placed (`placed`; `values` is then empty). Where the second
/// image has no value (outside a placed image) the first shows alone.
#[derive(Clone, Debug)]
pub struct Fusion {
    /// As shown (identifiers masked when hidden).
    pub name: String,
    /// Its image's own name, from which `name` is made anew when *Hide identifiers* changes;
    /// empty when not known. Never shown.
    pub source: String,
    /// One per voxel of the first image, in its voxel order (empty when `placed`).
    pub values: Arc<Vec<f32>>,
    /// The number these values are known by ([`mm_volume::load::ImageId`]).
    pub values_id: u64,
    pub range: (f32, f32),
    pub auto_window: (f64, f64),
    pub window: (f64, f64),
    pub colour_map: ColourMap,
    pub opacity: f32,
    pub compare: Compare,
    /// Wipe: where the divider is, as a share of the image's width from the left.
    pub wipe: f32,
    /// Toggle: the second image is the one shown.
    pub showing: bool,
    /// The second image on its own grid, placed over the first.
    pub placed: Option<Placed>,
}

impl PartialEq for Fusion {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.values, &o.values) && self.window == o.window && self.colour_map == o.colour_map && self.opacity == o.opacity && self.compare == o.compare && self.wipe == o.wipe && self.showing == o.showing && self.placed == o.placed
    }
}

/// How a second image is coloured and laid over the first: all that is seen of a [`Fusion`] but
/// where its values come from. (Kept in its place, it keeps no image in memory.)
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FusionLook {
    window: (f64, f64),
    colour_map: ColourMap,
    opacity: f32,
    compare: Compare,
    wipe: f32,
    showing: bool,
}

impl Fusion {
    pub(crate) fn look(&self) -> FusionLook {
        FusionLook { window: self.window, colour_map: self.colour_map, opacity: self.opacity, compare: self.compare, wipe: self.wipe, showing: self.showing }
    }

    /// `values` (on the first image's grid) of the image named `name`, shown over it in
    /// `colour_map` at half opacity.
    pub fn new(name: impl Into<String>, values: Vec<f32>, colour_map: ColourMap) -> Self {
        let (range, auto_window) = value_window(&values);
        Self::from_shared(name, Arc::new(values), range, auto_window, colour_map)
    }

    /// As [`Self::new`], for values already shared (with their range and automatic window,
    /// as `new` finds them).
    pub fn from_shared(name: impl Into<String>, values: Arc<Vec<f32>>, range: (f32, f32), auto_window: (f64, f64), colour_map: ColourMap) -> Self {
        Self { name: name.into(), source: String::new(), values, values_id: mm_volume::load::ImageId::default().number(), range, auto_window, window: auto_window, colour_map, opacity: 0.5, compare: Compare::Blend, wipe: 0.5, showing: false, placed: None }
    }

    /// `volume` on its own grid, placed over the first image by `to_voxel` (the first image's
    /// voxel coordinates → `volume`'s), shown as [`Self::new`] shows an image.
    pub fn placed(name: impl Into<String>, volume: Arc<LoadedVolume>, to_voxel: DMat4, colour_map: ColourMap) -> Self {
        let (range, auto_window) = (volume.range, volume.auto_window);
        Self { placed: Some(Placed { volume, to_voxel }), ..Self::from_shared(name, Arc::new(Vec::new()), range, auto_window, colour_map) }
    }

    /// Its values are on the first image's grid, one per voxel of `vol` (not placed).
    pub fn on_grid_of(&self, vol: &LoadedVolume) -> bool {
        self.placed.is_none() && self.values.len() == vol.values.len()
    }

    /// The image `load` gives (once, here) on `vol`'s voxel grid, as [`Self::new`] shows it.
    /// Images put on the same grid before, under the same `key`, share their values while any
    /// of them is still shown, and are not loaded again. So the key has to tell apart every
    /// load whose values can differ: the source and how it was loaded, and what its files
    /// hold now ([`file_stamps`]), or a series written again in place would show its old
    /// values while they are still shown elsewhere.
    pub fn shared<K, L, E>(name: impl Into<String>, vol: &LoadedVolume, key: K, colour_map: ColourMap, load: impl FnOnce() -> Result<L, E>) -> Result<Self, E>
    where
        K: PartialEq + Send + Sync + 'static,
        L: Into<Arc<LoadedVolume>>,
    {
        let grid = (vol.dims, vol.geometry.matrix().to_cols_array().map(f64::to_bits));
        let found = |fused: &[FusedValues]| fused.iter().find(|f| f.grid == grid && f.key.downcast_ref::<K>() == Some(&key)).and_then(|f| Some((f.values.upgrade()?, f.range, f.auto_window)));
        if let Some((values, range, auto_window)) = found(&fused_values()) {
            return Ok(Self::from_shared(name, values, range, auto_window, colour_map));
        }
        let values = Self::resampled_owned(vol, load()?);
        let (range, auto_window) = value_window(&values);
        let mut fused = fused_values();
        // Another job may have made the same meanwhile: one copy is kept.
        if let Some((values, range, auto_window)) = found(&fused) {
            return Ok(Self::from_shared(name, values, range, auto_window, colour_map));
        }
        let values = Arc::new(values);
        fused.retain(|f| f.values.strong_count() > 0);
        fused.push(FusedValues { grid, key: Box::new(key), values: Arc::downgrade(&values), range, auto_window });
        Ok(Self::from_shared(name, values, range, auto_window, colour_map))
    }

    /// As [`Self::resampled`], taking `other`: when the grids match its values are moved
    /// rather than copied (copied only if `other` is shared elsewhere).
    pub fn resampled_owned(vol: &LoadedVolume, other: impl Into<Arc<LoadedVolume>>) -> Vec<f32> {
        let other = other.into();
        if same_grid(vol, &other) {
            return Arc::try_unwrap(other).map_or_else(|o| o.values.clone(), |o| o.values);
        }
        Self::resampled(vol, &other)
    }

    /// `other` on `vol`'s voxel grid, by position: copied when the grids match, otherwise
    /// sampled (trilinear) where each voxel of `vol` lies in `other` (0 outside it).
    pub fn resampled(vol: &LoadedVolume, other: &LoadedVolume) -> Vec<f32> {
        use rayon::prelude::*;
        if same_grid(vol, other) {
            return other.values.clone();
        }
        let to_other = other.geometry.matrix().inverse() * vol.geometry.matrix();
        let [nx, ny, _] = vol.dims;
        let d = other.dims;
        let get = |i: usize, j: usize, k: usize| other.values[(k * d[1] + j) * d[0] + i];
        (0..vol.voxel_count())
            .into_par_iter()
            .map(|n| {
                let p = to_other.transform_point3(glam::DVec3::new((n % nx) as f64, ((n / nx) % ny) as f64, (n / (nx * ny)) as f64));
                if (0..3).any(|a| p[a] < -0.5 || p[a] > d[a] as f64 - 0.5) {
                    return 0.0;
                }
                let c = [0, 1, 2].map(|a| p[a].clamp(0.0, (d[a] - 1) as f64));
                let i0 = c.map(|x| x.floor() as usize);
                let i1 = [0, 1, 2].map(|a| (i0[a] + 1).min(d[a] - 1));
                let f = [0, 1, 2].map(|a| (c[a] - i0[a] as f64) as f32);
                let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
                let x00 = lerp(get(i0[0], i0[1], i0[2]), get(i1[0], i0[1], i0[2]), f[0]);
                let x10 = lerp(get(i0[0], i1[1], i0[2]), get(i1[0], i1[1], i0[2]), f[0]);
                let x01 = lerp(get(i0[0], i0[1], i1[2]), get(i1[0], i0[1], i1[2]), f[0]);
                let x11 = lerp(get(i0[0], i1[1], i1[2]), get(i1[0], i1[1], i1[2]), f[0]);
                lerp(lerp(x00, x10, f[1]), lerp(x01, x11, f[1]), f[2])
            })
            .collect()
    }
}

/// Each file's length and modification time (`None` for a file that cannot be read), for the
/// keys of [`Fusion::shared`]: writing a file again changes them.
pub fn file_stamps<P: AsRef<std::path::Path>>(files: &[P]) -> Vec<Option<(u64, Option<std::time::SystemTime>)>> {
    files.iter().map(|f| std::fs::metadata(f).ok().map(|m| (m.len(), m.modified().ok()))).collect()
}

/// The second image's voxels lie on the first's (to a tenth of a micrometre).
fn same_grid(vol: &LoadedVolume, other: &LoadedVolume) -> bool {
    vol.dims == other.dims && (vol.geometry.matrix() - other.geometry.matrix()).to_cols_array().iter().all(|x| x.abs() < 1e-4)
}

/// Second images put on a first image's grid ([`Fusion::shared`]), while a view shows them.
struct FusedValues {
    /// The first image's dims and voxel → RAS matrix (as bits).
    grid: ([usize; 3], [u64; 16]),
    /// What tells the second image's loads apart.
    key: Box<dyn std::any::Any + Send + Sync>,
    values: std::sync::Weak<Vec<f32>>,
    range: (f32, f32),
    auto_window: (f64, f64),
}

fn fused_values() -> std::sync::MutexGuard<'static, Vec<FusedValues>> {
    static FUSED: std::sync::Mutex<Vec<FusedValues>> = std::sync::Mutex::new(Vec::new());
    // Nothing is left half-changed by a panic while it is held.
    FUSED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The range of the (finite) values, and a window over their 1st to 99th percentile.
fn value_window(values: &[f32]) -> ((f32, f32), (f64, f64)) {
    let step = (values.len() / 200_000).max(1);
    let mut sample: Vec<f32> = values.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    if sample.is_empty() {
        return ((0.0, 1.0), (0.5, 1.0));
    }
    sample.sort_by(f32::total_cmp);
    let at = |q: f64| sample[((sample.len() - 1) as f64 * q).round() as usize] as f64;
    let (lo, hi) = (at(0.01), at(0.99));
    let range = (sample[0], sample[sample.len() - 1]);
    let w = (hi - lo).max(1e-6);
    (range, ((lo + hi) * 0.5, w))
}

/// How the image views share their area: the three planes and the 3D view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// Axial and 3D above, sagittal and coronal below.
    #[default]
    FourUp,
    /// The 3D view above, the three planes in a row below.
    Conventional,
    /// The three planes side by side (no 3D view).
    Row,
}

impl Layout {
    pub const ALL: [Layout; 3] = [Layout::FourUp, Layout::Conventional, Layout::Row];

    pub fn label(self) -> &'static str {
        match self {
            Layout::FourUp => "Four-up",
            Layout::Conventional => "3D over planes",
            Layout::Row => "Planes in a row",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Layout::FourUp => "four_up",
            Layout::Conventional => "conventional",
            Layout::Row => "row",
        }
    }

    /// Where the axial, 3D, sagittal and coronal views go in `full` (`Rect::NOTHING`: not
    /// shown), `gap` points apart.
    pub fn rects(self, full: egui::Rect, gap: f32) -> [egui::Rect; 4] {
        use egui::{Rect, Vec2};
        let row = |top: f32, h: f32| -> [Rect; 3] {
            let w = ((full.width() - 2.0 * gap) / 3.0).floor();
            std::array::from_fn(|i| Rect::from_min_size(egui::pos2(full.min.x + i as f32 * (w + gap), top), Vec2::new(w, h)))
        };
        match self {
            Layout::FourUp => {
                let size = Vec2::new(((full.width() - gap) * 0.5).floor(), ((full.height() - gap) * 0.5).floor());
                let cell = |col: f32, row: f32| Rect::from_min_size(full.min + Vec2::new(col * (size.x + gap), row * (size.y + gap)), size);
                [cell(0.0, 0.0), cell(1.0, 0.0), cell(0.0, 1.0), cell(1.0, 1.0)]
            }
            Layout::Conventional => {
                let top = ((full.height() - gap) * 0.55).floor();
                let [a, s, c] = row(full.min.y + top + gap, full.height() - top - gap);
                [a, Rect::from_min_size(full.min, Vec2::new(full.width(), top)), s, c]
            }
            Layout::Row => {
                let [a, s, c] = row(full.min.y, full.height());
                [a, Rect::NOTHING, s, c]
            }
        }
    }
}

/// The windows to choose from: automatic, the file's, the full range and the CT presets.
pub fn window_menu(ui: &mut egui::Ui, state: &mut crate::ViewState, vol: &LoadedVolume) {
        if ui.button("Auto").on_hover_text("1st–99th percentile of the volume").clicked() {
            state.window = vol.auto_window;
            ui.close();
        }
        if let Some(fw) = vol.file_window {
            if ui.button("From the file").clicked() {
                state.window = fw;
                ui.close();
            }
        }
        if ui.button("Full range").clicked() {
            let (lo, hi) = (vol.range.0 as f64, vol.range.1 as f64);
            state.window = ((lo + hi) * 0.5, (hi - lo).max(1e-6));
            ui.close();
        }
        ui.separator();
        for (name, c, w) in CT_PRESETS {
            if ui.button(format!("{name}  ({w:.0} / {c:.0})")).clicked() {
                state.window = (c, w);
                ui.close();
            }
        }
}

/// The display controls the image tabs share: window presets, colour map and slab.
pub fn display_controls(ui: &mut egui::Ui, id: &str, state: &mut crate::ViewState, vol: &LoadedVolume) {
    ui.menu_button("Window ▾", |ui| window_menu(ui, state, vol));
    egui::ComboBox::from_id_salt((id, "colour_map")).selected_text(state.colour_map.label()).width(70.0).show_ui(ui, |ui| {
        for m in ColourMap::ALL {
            ui.selectable_value(&mut state.colour_map, m, m.label());
        }
    });
    egui::ComboBox::from_id_salt((id, "slab")).selected_text(state.slab.mode.label()).width(60.0).show_ui(ui, |ui| {
        for m in SlabMode::ALL {
            ui.selectable_value(&mut state.slab.mode, m, m.label());
        }
    })
    .response
    .on_hover_text("Thick slab: the slices around the cursor's combined (MIP follows bright vessels)");
    if state.slab.mode != SlabMode::Off {
        ui.add(egui::DragValue::new(&mut state.slab.mm).range(0.5..=200.0).speed(0.2).suffix(" mm"));
    }
}

/// Oblique planes without MPR's lines: how to turn them, or the button that puts them back.
pub fn oblique_controls(ui: &mut egui::Ui, state: &mut crate::ViewState) {
    if state.frames.is_some() {
        if ui.button("Straighten").on_hover_text("Back to planes along the voxel grid").clicked() {
            state.frames = None;
            state.resliced = false;
        }
    } else {
        ui.weak("⌥ drag: turn planes").on_hover_text("⌥ / Alt + left drag in a view turns the other two planes about it (oblique planes)");
    }
}

/// The controls of a second image shown over the first: how, its window, colour map and
/// opacity; `false` when the user asked to remove it.
pub fn fusion_controls(ui: &mut egui::Ui, id: &str, f: &mut Fusion) -> bool {
    let mut keep = true;
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(&f.name).strong());
        for c in Compare::ALL {
            ui.selectable_value(&mut f.compare, c, c.label());
        }
        match f.compare {
            Compare::Blend => {
                ui.add(egui::Slider::new(&mut f.opacity, 0.0..=1.0).text("opacity"));
            }
            Compare::Wipe => {
                ui.add(egui::Slider::new(&mut f.wipe, 0.0..=1.0).show_value(false).text("divider"));
            }
            Compare::Toggle => {
                let label = if f.showing { "Showing the second (T)" } else { "Showing the first (T)" };
                if ui.button(label).clicked() {
                    f.showing = !f.showing;
                }
            }
        }
        egui::ComboBox::from_id_salt((id, "fusion_map")).selected_text(f.colour_map.label()).width(70.0).show_ui(ui, |ui| {
            for m in ColourMap::ALL {
                ui.selectable_value(&mut f.colour_map, m, m.label());
            }
        });
        let speed = ((f.range.1 - f.range.0) as f64 / 500.0).max(1e-3);
        ui.label("window");
        ui.add(egui::DragValue::new(&mut f.window.1).speed(speed).range(1e-6..=f64::MAX));
        ui.label("level");
        ui.add(egui::DragValue::new(&mut f.window.0).speed(speed));
        if ui.small_button("Auto").clicked() {
            f.window = f.auto_window;
        }
        if ui.small_button("×").on_hover_text("Stop showing the second image").clicked() {
            keep = false;
        }
    });
    keep
}

/// What a slice view says besides its plane: the images shown (top left), and how much of the
/// second (a slider, bottom left).
pub struct Corner<'a> {
    /// The images' names, one below the other, each with how much of it shows (0–1).
    pub names: &'a [(String, f32)],
    /// How much of the second image shows, while one is blended over the first.
    pub fade: Option<&'a mut f32>,
    /// How high the texts at the view's bottom stand ([`crate::SliceView::foot`]): the slider goes
    /// above them.
    pub foot: f32,
    /// The view is drawn for a picture: the slider is not drawn, but its place still takes the
    /// mouse, so that a click meant for it does not go to the view.
    pub pictured: bool,
}

/// Length of the opacity slider at most, how far above the view's bottom it stands at least, and
/// above the texts there.
const FADE_LENGTH: f32 = 110.0;
const FADE_ABOVE: f32 = 26.0;
const FADE_CLEAR: f32 = 4.0;
/// How much room it takes above the texts at the bottom of a view.
pub(crate) const FADE_ROOM: f32 = FADE_ABOVE + 2.0;
/// How far from the view's left edge it and its value go at most.
pub(crate) const FADE_REACH: f32 = 6.0 + FADE_LENGTH + 38.0;

/// Write `text` at `at` with a dark shadow, to be read over any image. Where it stands.
pub(crate) fn shadowed(painter: &egui::Painter, at: egui::Pos2, text: std::sync::Arc<egui::Galley>, colour: Color32) -> egui::Rect {
    for d in [egui::vec2(1.0, 1.0), egui::vec2(-1.0, 1.0), egui::vec2(1.0, -1.0), egui::vec2(-1.0, -1.0), egui::vec2(0.0, 1.5)] {
        painter.galley_with_override_text_color(at + d, text.clone(), Color32::from_black_alpha(200));
    }
    let rect = egui::Rect::from_min_size(at, text.size());
    painter.galley(at, text, colour);
    rect
}

/// Where the names of `corner` go in `view`, and its slider where there is room for one.
type Laid = (Vec<(egui::Pos2, std::sync::Arc<egui::Galley>, Color32)>, Option<egui::Rect>);

fn laid(painter: &egui::Painter, view: egui::Rect, corner: &Corner) -> Laid {
    use egui::{pos2, vec2, FontId, Rect};
    let mut y = view.top() + 25.0;
    let mut names = Vec::new();
    for (name, shows) in corner.names {
        // In the left half: the patient's direction stands in the middle.
        let colour = Color32::from_gray(120).lerp_to_gamma(Color32::from_gray(220), shows.clamp(0.0, 1.0));
        let mut job = egui::text::LayoutJob::simple_singleline(name.clone(), FontId::proportional(12.0), colour);
        job.wrap = egui::text::TextWrapping::truncate_at_width((view.width() * 0.5 - 24.0).max(40.0));
        let galley = painter.layout_job(job);
        let at = pos2(view.left() + 8.0, y);
        y += galley.size().y + 1.0;
        names.push((at, galley, colour));
    }
    // Above the slice's position, clear of the names and of the patient's direction halfway
    // down the left edge; its value stands to the right.
    let length = FADE_LENGTH.min(view.width() - 60.0);
    let rect = Rect::from_min_size(pos2(view.left() + 6.0, view.bottom() - FADE_ABOVE.max(corner.foot + FADE_CLEAR) - 22.0), vec2(length, 22.0));
    let fits = length >= 36.0 && rect.top() >= (y + 4.0).max(view.center().y + 10.0);
    (names, Some(rect).filter(|_| corner.fade.is_some() && fits))
}

/// What [`view_corner`] covers of `view`: each name, and the slider with its value.
pub fn corner_covers(painter: &egui::Painter, view: egui::Rect, corner: &Corner) -> Vec<egui::Rect> {
    let (names, slider) = laid(painter, view, corner);
    // (Also in a picture, which leaves the slider out: the rest stands where it does on the screen.)
    let slider = slider.map(|r| egui::Rect::from_min_max(r.min, r.max + egui::vec2(FADE_REACH - 6.0 - FADE_LENGTH, 0.0)));
    names.iter().map(|(at, g, _)| egui::Rect::from_min_size(*at, g.size())).chain(slider).collect()
}

/// Draw `corner` over the slice view that fills `view` (after it: the slider takes the pointer
/// before the view does). Sliding right shows more of the second image; the wheel slides it, and
/// a double-click sets half and half. Returns whether the fade changed.
pub fn view_corner(ui: &mut egui::Ui, id: &str, view: egui::Rect, corner: Corner) -> bool {
    use egui::{pos2, vec2, Align2, FontId, Rect, Sense, Stroke};
    let painter = ui.painter_at(view);
    let (names, slider) = laid(&painter, view, &corner);
    for (at, galley, colour) in names {
        shadowed(&painter, at, galley, colour);
    }
    let (Some(value), Some(rect)) = (corner.fade, slider) else { return false };
    let response = ui.interact(rect, ui.scope_id().with(("view_fade", id)), Sense::click_and_drag());
    let track = Rect::from_center_size(rect.center(), vec2(rect.width() - 14.0, 4.0));
    if corner.pictured {
        return false;
    }
    let before = *value;
    let left = ui.input(|i| i.pointer.primary_down() && !i.pointer.secondary_down() && !i.pointer.middle_down());
    if let Some(p) = response.interact_pointer_pos().filter(|_| (left && response.is_pointer_button_down_on()) || response.clicked()) {
        *value = ((p.x - track.left()) / track.width()).clamp(0.0, 1.0);
    }
    if response.double_clicked() {
        *value = 0.5;
    }
    if response.hovered() {
        let wheel = ui.input_mut(|i| std::mem::take(&mut i.smooth_scroll_delta));
        if wheel != egui::Vec2::ZERO {
            *value = (*value + (wheel.y - wheel.x) / 500.0).clamp(0.0, 1.0);
        }
    }
    response.widget_info(|| egui::WidgetInfo::slider(ui.is_enabled(), *value as f64, "Opacity"));
    let accent = Color32::from_rgb(255, 230, 120);
    painter.rect_filled(rect, 5.0, Color32::from_black_alpha(130));
    painter.rect_filled(track, 2.0, Color32::from_gray(90));
    let knob = pos2(track.left() + track.width() * *value, track.center().y);
    painter.rect_filled(Rect::from_min_max(track.min, pos2(knob.x, track.bottom())), 2.0, accent.gamma_multiply(0.7));
    // A tick at the middle.
    painter.vline(track.center().x, track.y_range().expand(3.0), Stroke::new(1.0, Color32::from_gray(140)));
    painter.circle(knob, if response.hovered() || response.dragged() { 7.0 } else { 6.0 }, accent, Stroke::new(1.0, Color32::BLACK));
    painter.text(pos2(rect.right() + 5.0, rect.center().y), Align2::LEFT_CENTER, format!("{:.0} %", *value * 100.0), FontId::proportional(11.0), Color32::from_gray(200));
    response.on_hover_text("How much of the second image shows: right, the second alone; left, the first alone · wheel: slide · double-click: half and half · T: one or the other");
    *value != before
}

/// The button that shows or hides everything over the slice views' images.
pub fn info_button(ui: &mut egui::Ui, info: &mut bool) {
    ui.toggle_value(info, "Info").on_hover_text("Everything written and drawn over the slice views: image names, position and window, patient directions, crosshair, measurements and the opacity slider. Space shows or hides it");
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use mm_volume::geometry::Geometry;

    /// The slider over an MPR line takes the left button alone: the line under it stays.
    #[test]
    fn the_corner_slider_moves_nothing_under_it() {
        let g = Geometry::from_axes([60, 60, 60, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [60; 3], vec![1.0; 216_000], g);
        let (ctx, mut state, mut view) = (egui::Context::default(), crate::ViewState::new(&vol), crate::SliceView::new(crate::PLANES[0]));
        state.mpr = true;
        state.cursor.y = 3.2;
        let (names, mut fade, mut map) = ([("a".to_string(), 0.5), ("b".to_string(), 0.5)], 0.5, None);
        let mut frame = |state: &mut crate::ViewState, fade: &mut f32, pictured: bool, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(600.0, 600.0))), events, ..Default::default() };
            let _ = ctx.run_ui(input, |ui| {
                let r = view.ui(ui, &vol, state, None, &crate::SliceOptions::default());
                view_corner(ui, "t", r.map.rect, Corner { names: &names, fade: Some(fade), foot: 0.0, pictured });
                map = Some(r.map);
            });
            map.unwrap()
        };
        frame(&mut state, &mut fade, false, vec![]);
        let map = frame(&mut state, &mut fade, false, vec![]);
        let line = map.project(state.cursor).0.y;
        let slider = map.rect.bottom() - FADE_ABOVE - 11.0;
        assert!((line - slider).abs() < 9.0, "the line crosses the slider: {line}, {slider}");
        let (p, q) = (egui::pos2(map.rect.left() + 40.0, line), egui::pos2(map.rect.left() + 90.0, line - 20.0));
        for button in [egui::PointerButton::Secondary, egui::PointerButton::Primary] {
            let press = |pos, pressed| egui::Event::PointerButton { pos, button, pressed, modifiers: Default::default() };
            let (cursor, before) = (state.cursor, fade);
            for events in [vec![egui::Event::PointerMoved(p)], vec![press(p, true)], vec![egui::Event::PointerMoved(q)], vec![press(q, false)], vec![]] {
                frame(&mut state, &mut fade, false, events);
            }
            assert_eq!((state.cursor, fade != before), (cursor, button == egui::PointerButton::Primary), "{button:?}");
            assert!(fade >= before, "right shows more");
            assert!(state.frames.is_none());
        }
        // While a picture is taken it is not there, and a click on its place does nothing at all.
        let (cursor, before) = (state.cursor, fade);
        let press = |pressed| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(&mut state, &mut fade, true, vec![]);
        for events in [vec![egui::Event::PointerMoved(p)], vec![press(true)], vec![press(false)], vec![]] {
            frame(&mut state, &mut fade, true, events);
        }
        assert_eq!((state.cursor, fade), (cursor, before));
    }

    /// In a narrow view the position takes several lines: the slider stands above them all, and
    /// where it always did while there is one.
    #[test]
    fn the_corner_slider_is_clear_of_the_texts_under_it() {
        fn texts(s: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match s {
                egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.visual_bounding_rect())),
                egui::Shape::Vec(v) => v.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let g = Geometry::from_axes([60, 60, 60, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let vol = LoadedVolume::from_values("t", [60; 3], vec![1.0; 216_000], g);
        for (width, height, lines) in [(180.0, 155.0, 2), (110.0, 200.0, 3), (700.0, 320.0, 1)] {
            let (ctx, mut state, mut view) = (egui::Context::default(), crate::ViewState::new(&vol), crate::SliceView::new(crate::PLANES[0]));
            state.mpr = true;
            state.slab.mode = SlabMode::Max;
            state.fusion = Some(Fusion::new("o", vec![1.0; 216_000], ColourMap::Hot));
            state.frames = Some(crate::mpr::turned(crate::grid_frames(&vol), 0, 0.3));
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, height))), ..Default::default() };
            let mut fade = 0.5;
            let mut bottom = 0.0;
            let out = ctx.run_ui(input, |ui| {
                let r = view.ui(ui, &vol, &mut state, None, &crate::SliceOptions { crosshair: false, ..Default::default() });
                view_corner(ui, "t", r.map.rect, Corner { names: &[], fade: Some(&mut fade), foot: view.foot(), pictured: false });
                bottom = r.map.rect.bottom();
            });
            let mut drawn = Vec::new();
            out.shapes.iter().for_each(|s| texts(&s.shape, &mut drawn));
            // (The patient's direction under the image, here back to front.)
            let direction = drawn.iter().filter(|t| t.0 == "P").map(|t| t.1).max_by(|a, b| a.top().total_cmp(&b.top())).expect("the direction");
            let slider = drawn.iter().find(|t| t.0 == "50 %").expect("the slider's value").1.center().y + 11.0;
            let position: Vec<_> = drawn.iter().filter(|t| t.0.contains("R ") && t.0.contains("MIP")).collect();
            assert!(!position.is_empty() && position.iter().all(|t| t.0.lines().count() == lines && t.1.top() > slider), "{width}: {slider} {position:?}");
            assert_eq!((bottom - slider - FADE_ABOVE).abs() < 0.6, lines == 1, "{width}: {slider}");
            assert!(direction.bottom() < slider - 20.0 || direction.left() > 6.0 + FADE_LENGTH, "{width}: {slider} {direction}");
        }
    }

    #[test]
    fn colour_maps_run_from_dark_to_bright() {
        for m in ColourMap::ALL {
            let lut = m.lut();
            let lum = |c: Color32| c.r() as u32 + c.g() as u32 + c.b() as u32;
            if m != ColourMap::Rainbow {
                assert!(lum(lut[0]) < lum(lut[255]), "{m:?}");
            }
        }
        assert_eq!(ColourMap::Grey.at(0.5), Color32::from_gray(128));
        assert_eq!(ColourMap::Hot.at(1.0), Color32::WHITE);
        assert_eq!(ColourMap::Rainbow.at(0.0), Color32::from_rgb(0, 0, 255));
        assert_eq!(ColourMap::Rainbow.at(1.0), Color32::from_rgb(255, 0, 0));
        assert_eq!(ColourMap::Viridis.at(1.0), Color32::from_rgb(253, 231, 37));
    }

    #[test]
    fn slabs_span_their_thickness() {
        let s = Slab { mode: SlabMode::Max, mm: 10.0 };
        assert_eq!(s.half(1.0), 5);
        assert_eq!(s.half(2.0), 2);
        assert_eq!(Slab { mode: SlabMode::Off, mm: 10.0 }.half(1.0), 0);
    }

    #[test]
    fn a_second_image_is_resampled_by_position() {
        let g = Geometry::from_axes([4, 4, 4, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let a = LoadedVolume::from_values("a", [4, 4, 4], (0..64).map(|n| n as f32).collect(), g.clone());
        // The same grid: the values as they are.
        assert_eq!(Fusion::resampled(&a, &a), a.values);
        // Half the voxels (2 mm), shifted by 1 mm: voxel i of `a` lies at (i − 1) / 2 in `b`.
        let g2 = Geometry::from_axes([2, 2, 2, 1], [2.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::splat(1.0));
        let b = LoadedVolume::from_values("b", [2, 2, 2], vec![0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0], g2);
        let r = Fusion::resampled(&a, &b);
        assert_eq!(r[1], 0.0);
        assert_eq!(r[2], 5.0);
        assert_eq!(r[3], 10.0);
        assert_eq!(r[0], 0.0, "voxel 0 lies half a voxel of b outside it: clamped");
    }

    #[test]
    fn second_images_are_moved_and_shared() {
        let g = Geometry::from_axes([4, 4, 4, 1], [1.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::ZERO);
        let a = LoadedVolume::from_values("a", [4, 4, 4], (0..64).map(|n| n as f32).collect(), g.clone());
        // The same grid: the values moved, as they would have been copied.
        let b = LoadedVolume::from_values("b", [4, 4, 4], (0..64).map(|n| (n * 3 % 17) as f32).collect(), g.clone());
        let (at, copied) = (b.values.as_ptr(), Fusion::resampled(&a, &b));
        let moved = Fusion::resampled_owned(&a, b.clone());
        assert_eq!(moved, copied);
        let moved = Fusion::resampled_owned(&a, b);
        assert_eq!((moved.as_ptr(), &moved), (at, &copied), "not copied");
        // Shared elsewhere: copied.
        let shared = Arc::new(LoadedVolume::from_values("b", [4, 4, 4], copied.clone(), g.clone()));
        assert_eq!(Fusion::resampled_owned(&a, shared.clone()), shared.values);
        // Another grid: sampled as before.
        let g2 = Geometry::from_axes([2, 2, 2, 1], [2.0; 3], [DVec3::X, DVec3::Y, DVec3::Z], DVec3::splat(1.0));
        let c = LoadedVolume::from_values("c", [2, 2, 2], vec![0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0], g2.clone());
        assert_eq!(Fusion::resampled_owned(&a, c.clone()), Fusion::resampled(&a, &c));

        // Shared fused values: loaded once per (grid, key) while shown.
        let loads = std::sync::atomic::AtomicUsize::new(0);
        let load = |v: &LoadedVolume| {
            loads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok::<_, String>(v.clone())
        };
        let key = |n: u32| ("layers::tests::shared", n);
        let first = Fusion::shared("first", &a, key(1), ColourMap::Hot, || load(&c)).unwrap();
        let again = Fusion::shared("again", &a, key(1), ColourMap::Green, || load(&c)).unwrap();
        assert_eq!(loads.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(Arc::ptr_eq(&first.values, &again.values));
        // As Fusion::new makes it.
        let new = Fusion::new("again", Fusion::resampled(&a, &c), ColourMap::Green);
        assert_eq!((&again.name, &*again.values, again.range, again.auto_window, again.window), (&new.name, &*new.values, new.range, new.auto_window, new.window));
        assert_eq!((again.colour_map, again.opacity, again.compare, again.wipe, again.showing), (new.colour_map, new.opacity, new.compare, new.wipe, new.showing));
        // Another key, or another first grid: loaded.
        let other_key = Fusion::shared("k", &a, key(2), ColourMap::Hot, || load(&c)).unwrap();
        let small = LoadedVolume::from_values("s", [2, 2, 2], vec![0.0; 8], g2);
        let other_grid = Fusion::shared("g", &small, key(1), ColourMap::Hot, || load(&c)).unwrap();
        assert_eq!(loads.load(std::sync::atomic::Ordering::Relaxed), 3);
        assert_eq!(*other_grid.values, c.values);
        // A failed load passes its error on.
        assert_eq!(Fusion::shared("e", &a, key(3), ColourMap::Hot, || Err::<LoadedVolume, _>("unreadable".to_string())).err(), Some("unreadable".to_string()));
        // Once nothing shows them, they are loaded again.
        drop((first, again, other_key, other_grid));
        let _later = Fusion::shared("later", &a, key(1), ColourMap::Hot, || load(&c)).unwrap();
        assert_eq!(loads.load(std::sync::atomic::Ordering::Relaxed), 4);
    }

    #[test]
    fn file_stamps_change_when_a_file_is_written_again() {
        let path = std::env::temp_dir().join(format!("polymix-imaging-stamps-{}.raw", std::process::id()));
        std::fs::write(&path, [1u8; 64]).unwrap();
        let (missing, first) = (path.with_extension("missing"), file_stamps(&[&path]));
        assert!(first[0].is_some_and(|(len, _)| len == 64));
        assert_eq!(file_stamps(&[&path]), first);
        std::fs::write(&path, [2u8; 96]).unwrap();
        let again = file_stamps(&[path.clone(), missing]);
        std::fs::remove_file(&path).unwrap();
        assert!(again[0] != first[0] && again[1].is_none());
    }

    #[test]
    fn layouts_place_every_view_inside() {
        let full = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(900.0, 600.0));
        for l in Layout::ALL {
            let r = l.rects(full, 2.0);
            for (k, v) in r.iter().enumerate() {
                if l == Layout::Row && k == 1 {
                    assert!(!v.is_positive());
                    continue;
                }
                assert!(full.contains_rect(*v) && v.width() > 100.0 && v.height() > 100.0, "{l:?} {k} {v:?}");
            }
            // No two views overlap.
            for i in 0..4 {
                for j in i + 1..4 {
                    assert!(!r[i].intersects(r[j]) || !r[i].is_positive() || !r[j].is_positive(), "{l:?}");
                }
            }
        }
    }
}

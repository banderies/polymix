//! The study browser: a window over the Viewer tab with the studies of the patient shown (or of
//! everyone), an image's thumbnail each. Images are dragged from it into the Viewer's windows.
//!
//! It lists the Browser tab's catalog, with its *Show* toggles and *Hide identifiers*.

use crate::thumbs::{Card, Mark};
use crate::{date, date_time, dims_text, kind_label, relative, series_label, VolumeWorkspace, WARN};
use mm_volume::model::{Catalog, Kind, Volume, Voxels};
use polymix_imaging::image_ref::{ImageKey, ImageRef, Marks, StudyRef};
use std::sync::Arc;

/// Side of the picture that follows the pointer while an image is dragged, in points.
const CARRIED: f32 = 90.0;

#[derive(Default)]
pub(crate) struct Navigator {
    search: String,
    /// Every patient's studies, not only those of the patient shown.
    everyone: bool,
    /// The card clicked last: the wheel over it scrolls its slices.
    selected: Option<ImageKey>,
    /// The volume being dragged.
    carried: Option<usize>,
    /// It was drawn since the last tick.
    pub drawn: bool,
}

/// What was chosen in the study browser.
pub enum Pick {
    /// Show this in the active window.
    Show(ImageRef),
    /// Hang these studies: the one chosen, then those before it, newest first.
    Hang(Vec<StudyRef>),
}

/// The images of a study, or of a folder.
struct Group {
    /// Whose it is: a patient of the catalog; `None` for other files.
    patient: Option<usize>,
    date: String,
    time: String,
    description: String,
    /// Volumes, with the names of the series they are.
    images: Vec<(usize, Option<String>)>,
    /// What the search looks in, besides the images' names.
    text: String,
}

/// Something the Viewer can show.
fn viewable(v: &Volume) -> bool {
    v.geometry.is_some() && !matches!(v.voxels, Voxels::Unsupported(_)) && v.kind != Kind::VectorField
}

/// Days since some day long ago of a DICOM date (`YYYYMMDD`).
fn day(d: &str) -> Option<i64> {
    if d.len() != 8 || !d.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = |r: std::ops::Range<usize>| d[r].parse::<i64>().ok();
    let (y, m, day) = (n(0..4)?, n(4..6)?, n(6..8)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return None;
    }
    // The year from March on, whose leap day is its last.
    let (y, m) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    Some(365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + (153 * m + 2) / 5 + day)
}

/// How long before (or after) study date `than` study date `d` is.
fn since(d: &str, than: &str) -> Option<String> {
    let days = day(d)? - day(than)?;
    let (n, side) = (days.abs(), if days < 0 { "before" } else { "after" });
    let plural = |n: i64, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
    let long = match n {
        0 => return Some("same day".into()),
        1..=60 => plural(n, "day"),
        61..=729 => plural((n as f64 / 30.44).round() as i64, "month"),
        _ => format!("{:.1} years", n as f64 / 365.25),
    };
    Some(format!("{long} {side}"))
}

impl VolumeWorkspace {
    fn image_ref(&self, c: &Catalog, k: usize) -> ImageRef {
        let v = &c.volumes[k];
        ImageRef { volume: Arc::new(v.clone()), label: self.privacy.path(&v.name), save_dir: self.derived_dir_for(v), from: None }
    }

    /// The image selected here, as the Viewer takes it.
    pub fn current_image(&self) -> Option<ImageRef> {
        let (c, k, _) = self.current_volume()?;
        viewable(&c.volumes[k]).then(|| self.image_ref(&c, k))
    }

    /// Select an image of the catalog (Volumes shows the one selected here).
    pub fn select_image(&mut self, key: &ImageKey, ctx: &egui::Context) -> bool {
        let Some(k) = self.catalog.as_ref().and_then(|c| c.volumes.iter().position(|v| key.is(v))) else { return false };
        self.selection = crate::Selection::Volume(k);
        self.select_volume(k, ctx);
        true
    }

    /// Every study and folder, a patient's studies newest first.
    fn groups(&self, c: &Catalog) -> Vec<Group> {
        let mut out = Vec::new();
        for (pi, p) in c.patients.iter().enumerate() {
            let mut studies: Vec<_> = p.studies.iter().collect();
            studies.sort_by(|a, b| (&b.date, &b.time).cmp(&(&a.date, &a.time)));
            for s in studies {
                let images = s.series.iter().flat_map(|se| se.volumes.iter().map(move |&k| (k, (se.volumes.len() == 1).then(|| series_label(se).trim_start().to_string())))).collect();
                out.push(Group { patient: Some(pi), date: s.date.clone(), time: s.time.clone(), description: s.description.clone(), images, text: format!("{} {} {}", p.name, p.id, s.description) });
            }
            if !p.other_volumes.is_empty() {
                out.push(Group { patient: Some(pi), date: String::new(), time: String::new(), description: "Other files with this patient's identifiers".into(), images: p.other_volumes.iter().map(|&k| (k, None)).collect(), text: format!("{} {}", p.name, p.id) });
            }
        }
        let mut folders: std::collections::BTreeMap<String, Vec<(usize, Option<String>)>> = Default::default();
        for &k in &c.files {
            let dir = c.volumes[k].files.first().and_then(|f| f.parent()).map(|d| relative(d, &c.roots)).unwrap_or_default();
            folders.entry(dir).or_default().push((k, None));
        }
        out.extend(folders.into_iter().map(|(dir, images)| Group { patient: None, date: String::new(), time: String::new(), description: dir.clone(), images, text: dir }));
        out.iter_mut().for_each(|g| g.images.retain(|i| viewable(&c.volumes[i.0])));
        out.retain(|g| !g.images.is_empty());
        out
    }

    /// Without an image: the patient selected in Browser, or the only one there is.
    fn patient_meant(&self, c: &Catalog) -> Option<usize> {
        match self.selection {
            crate::Selection::Patient(pi) => Some(pi),
            _ => (c.patients.len() == 1).then_some(0),
        }
    }

    fn study(&self, c: &Catalog, g: &Group) -> StudyRef {
        // Of what a study holds, the images: no segmentations, reformats or localizers, unless
        // there is nothing else.
        let of = |all: bool| g.images.iter().map(|i| i.0).filter(|&k| all || matches!(c.volumes[k].kind, Kind::Image | Kind::TimeSeries)).map(|k| self.image_ref(c, k)).collect::<Vec<_>>();
        let images = Some(of(false)).filter(|i| !i.is_empty()).unwrap_or_else(|| of(true));
        StudyRef { date: g.date.clone(), time: g.time.clone(), description: g.description.clone(), images }
    }

    /// Group `at` and those of its patient that are older.
    fn from_group(&self, c: &Catalog, groups: &[Group], at: usize) -> Vec<StudyRef> {
        let g = &groups[at];
        let later = groups[at + 1..].iter().filter(|o| g.patient.is_some() && o.patient == g.patient && !o.date.is_empty() && !g.date.is_empty());
        std::iter::once(g).chain(later).map(|g| self.study(c, g)).collect()
    }

    /// The studies of the patient of `image` (or of the image selected here), newest first; of
    /// an image without a patient, its folder.
    pub fn studies_of(&self, image: Option<&ImageKey>) -> Vec<StudyRef> {
        let Some(c) = self.catalog.clone() else { return Vec::new() };
        let k = image.and_then(|i| c.volumes.iter().position(|v| i.is(v))).or_else(|| self.current_volume().map(|v| v.1));
        let patient = self.patient_meant(&c).filter(|_| k.is_none());
        let groups = self.groups(&c);
        let holds = |g: &Group| k.is_some_and(|k| g.images.iter().any(|i| i.0 == k));
        let Some(home) = groups.iter().position(|g| holds(g) || (patient.is_some() && g.patient == patient)) else { return Vec::new() };
        let first = groups.iter().position(|g| groups[home].patient.is_some() && g.patient == groups[home].patient && !groups[home].date.is_empty()).unwrap_or(home);
        self.from_group(&c, &groups, first)
    }

    /// The study browser. `shown`: the active window's image, whose patient's studies are
    /// listed.
    pub fn navigator_ui(&mut self, ctx: &egui::Context, open: &mut bool, marks: &Marks, shown: Option<&ImageKey>) -> Option<Pick> {
        self.navigator.drawn = true;
        // Out of the way of the windows while an image is dragged from it; its picture follows
        // the pointer.
        if egui::DragAndDrop::has_payload_of_type::<ImageRef>(ctx) {
            if let (Some(k), Some(p)) = (self.navigator.carried, ctx.pointer_latest_pos()) {
                let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("navigator.carried")));
                let at = p + egui::vec2(12.0, 12.0);
                if let Some((texture, mm)) = self.thumbs.picture(k) {
                    let size = mm * (CARRIED / mm.max_elem().max(1e-6));
                    let r = egui::Rect::from_min_size(at, size);
                    painter.image(texture, r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::from_white_alpha(200));
                    painter.rect_stroke(r, 2.0, egui::Stroke::new(1.0, polymix_workspace::style::ACCENT), egui::StrokeKind::Outside);
                }
            }
            return None;
        }
        self.navigator.carried = None;
        let mut pick = None;
        let screen = ctx.content_rect();
        let size = egui::vec2((screen.width() * 0.62).clamp(380.0, 980.0), (screen.height() * 0.62).clamp(280.0, 640.0));
        egui::Window::new("Studies")
            .id(egui::Id::unique("volume.navigator"))
            .open(open)
            .default_size(size)
            .default_pos(egui::pos2(screen.center().x - size.x * 0.5, screen.bottom() - size.y - 60.0))
            .constrain(true)
            .show(ctx, |ui| pick = self.navigator_contents(ui, marks, shown));
        pick
    }

    fn navigator_contents(&mut self, ui: &mut egui::Ui, marks: &Marks, shown: Option<&ImageKey>) -> Option<Pick> {
        let Some(c) = self.catalog.clone() else {
            ui.label(if self.scan.is_some() { "Looking for images…" } else { "No images yet: add a folder in the Browser tab." });
            ui.allocate_space(ui.available_size());
            return None;
        };
        let groups = self.groups(&c);
        let home = |k: usize| groups.iter().find(|g| g.images.iter().any(|i| i.0 == k));
        let shown_k = shown.and_then(|s| c.volumes.iter().position(|v| s.is(v)));
        // Whose studies: of the image in the active window, or of the one selected in Browser.
        let of = shown_k.or_else(|| self.current_volume().map(|v| v.1)).and_then(home).or_else(|| self.patient_meant(&c).and_then(|pi| groups.iter().find(|g| g.patient == Some(pi))));
        let since_date = of.map(|g| g.date.clone()).filter(|d| !d.is_empty());
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.navigator.search).hint_text("Search").desired_width(150.0));
            if of.is_some() {
                ui.selectable_value(&mut self.navigator.everyone, false, "This patient").on_hover_text("The studies of the patient in the active window (of a file without a patient, its folder)");
                ui.selectable_value(&mut self.navigator.everyone, true, "All");
            }
            ui.separator();
            ui.toggle_value(&mut self.show.labels, "Segmentations");
            ui.toggle_value(&mut self.show.other, "Derived & other").on_hover_text("Reformats, projections, maps and localizers");
            ui.separator();
            ui.weak("Drag an image into a window; onto the name there to lay it over").on_hover_text("Double-click: show it in the active window\nWheel over the image clicked last: its slices\nFramed: in the active window · coloured corner: in another window · grey corner: shown before");
        });
        ui.separator();
        let everyone = self.navigator.everyone || of.is_none();
        let q = self.navigator.search.trim().to_lowercase();
        let mut pick = None;
        self.thumbs.begin();
        egui::ScrollArea::vertical().id_salt("volume.navigator_scroll").auto_shrink([false, false]).show(ui, |ui| {
            let mut last = None;
            let mut any = false;
            for (n, g) in groups.iter().enumerate() {
                if !everyone && !of.is_some_and(|o| if o.patient.is_some() { o.patient == g.patient } else { std::ptr::eq(o, g) }) {
                    continue;
                }
                let whole = q.is_empty() || g.text.to_lowercase().contains(&q);
                let images: Vec<&(usize, Option<String>)> = g.images.iter().filter(|(k, name)| self.kind_shown(c.volumes[*k].kind) && (whole || name.as_ref().unwrap_or(&c.volumes[*k].name).to_lowercase().contains(&q))).collect();
                if images.is_empty() {
                    continue;
                }
                any = true;
                if let Some(pi) = g.patient.filter(|_| last != g.patient) {
                    let p = &c.patients[pi];
                    let name = if self.hide_ids { format!("Patient {}", pi + 1) } else { [p.name.clone(), p.sex.clone(), date(&p.birth_date)].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" · ") };
                    ui.label(egui::RichText::new(name).strong().size(14.0));
                }
                last = g.patient;
                let mut title = if g.date.is_empty() { self.privacy.path(&g.description) } else { date_time(&g.date, &g.time) };
                if let Some(s) = since_date.as_ref().filter(|_| of.is_some_and(|o| o.patient == g.patient && !std::ptr::eq(o, g))).and_then(|d| since(&g.date, d)) {
                    title += &format!(" ({s})");
                }
                if !g.date.is_empty() && !g.description.is_empty() {
                    title += &format!("  ·  {}", self.privacy.path(&g.description));
                }
                let current = of.is_some_and(|o| std::ptr::eq(o, g));
                let id = ui.make_persistent_id(("volume.navigator", g.patient, &g.date, &g.time, &g.description));
                let few = !everyone || groups.len() <= 6;
                egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, few || current)
                    .show_header(ui, |ui| {
                        let text = egui::RichText::new(format!("{title}   ({})", images.len()));
                        ui.label(if current { text.strong() } else { text });
                        if ui.small_button("Hang").on_hover_text("Put this study into the windows, the way chosen last in the Hang menu (at first: its series in order)").clicked() {
                            pick = Some(Pick::Hang(self.from_group(&c, &groups, n)));
                        }
                    })
                    .body(|ui| {
                        ui.horizontal_wrapped(|ui| {
                            for (k, name) in images {
                                if let Some(i) = self.navigator_card(ui, &c, *k, name.as_deref(), marks) {
                                    pick = Some(Pick::Show(i));
                                }
                            }
                        });
                    });
            }
            if !any {
                ui.weak(if q.is_empty() { "No images to show here." } else { "Nothing found." });
            }
            self.thumbs.end(ui.ctx());
        });
        pick
    }

    /// An image's card; the image when it was double-clicked.
    fn navigator_card(&mut self, ui: &mut egui::Ui, c: &Arc<Catalog>, k: usize, name: Option<&str>, marks: &Marks) -> Option<ImageRef> {
        let v = &c.volumes[k];
        let key = ImageKey::of(v);
        let mark = if marks.active.contains(&key) {
            Some(Mark::Active)
        } else if marks.shown.contains(&key) {
            Some(Mark::Shown)
        } else {
            marks.seen.contains(&key).then_some(Mark::Seen)
        };
        let name = name.map_or_else(|| self.privacy.path(&v.name), |n| self.privacy.path(n));
        let dims = dims_text(v);
        let line = if v.kind == Kind::Image { dims.clone() } else { format!("{} · {dims}", kind_label(v.kind)) };
        let selected = self.navigator.selected.as_ref() == Some(&key);
        let r = self.thumbs.card(ui, c, k, &Card { title: name.clone(), line, selected, warn: !v.warnings.is_empty(), carried: true, mark });
        crate::file_menu(&r, v.files.first().map(std::path::PathBuf::as_path));
        if r.drag_started_by(egui::PointerButton::Primary) {
            egui::DragAndDrop::set_payload(ui.ctx(), self.image_ref(c, k));
            self.navigator.carried = Some(k);
        }
        if r.clicked() {
            self.navigator.selected = Some(key);
        }
        let double = r.double_clicked();
        r.on_hover_cursor(egui::CursorIcon::Grab).on_hover_ui(|ui| {
            ui.label(egui::RichText::new(&name).strong());
            ui.label(format!("{} · {} · {dims}", kind_label(v.kind), v.format.label()));
            for w in &v.warnings {
                ui.colored_label(WARN, w);
            }
            if let Some(e) = self.thumbs.error(k) {
                ui.colored_label(WARN, self.privacy.path(e));
            }
        });
        double.then(|| self.image_ref(c, k))
    }
}

#[cfg(test)]
mod tests {
    use super::since;

    #[test]
    fn how_long_before_the_study_shown() {
        let s = |a, b| since(a, b).unwrap();
        assert_eq!(s("20240301", "20240301"), "same day");
        assert_eq!(s("20240228", "20240301"), "2 days before");
        assert_eq!(s("20230228", "20230301"), "1 day before");
        assert_eq!(s("20240601", "20240301"), "3 months after");
        assert_eq!(s("20200301", "20240301"), "4.0 years before");
        assert!(since("", "20240301").is_none() && since("20241399", "20240301").is_none());
    }
}

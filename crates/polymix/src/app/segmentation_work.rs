//! The Segmentation tab's work in the project files this workspace keeps: a project saved in
//! either tab, and every autosave, holds the work of both.
//!
//! The workspaces do not know each other; the shell passes between them, each frame: which
//! state Segmentation's work is in ([`MeshWorkspace::segmentation_is_at`]), the work itself
//! when a save waits for it ([`MeshWorkspace::wants_segmentation_work`]), and the work of a
//! project opened here ([`MeshWorkspace::take_work_to_open`]).

use super::*;
use polymix_segmentation::{ProjectRequest, SavedWork};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Default)]
pub(super) struct SegmentationWork {
    /// The state Segmentation's work is in (`None`: it has none).
    now: Option<u64>,
    /// The work as last taken from there.
    kept: Option<SavedWork>,
    /// Save the project here once the work is taken.
    save_to: Option<PathBuf>,
    /// An autosave waits for the work.
    autosave: bool,
    /// The work of a project just opened (`Some(None)`: it has none), not handed on yet.
    to_open: Option<Option<SavedWork>>,
    /// The user's unsaved work of a Segmentation that stopped, while a project opened since is
    /// `to_open`: given back first when it starts again, so that it asks about the project's.
    mine: Option<SavedWork>,
    /// What the project Segmentation asks about holds for it.
    offer: Option<Option<SavedWork>>,
    /// Take Segmentation's work once, though no save waits: another is open there now, and is
    /// what there is should it stop.
    take_once: bool,
    /// Segmentation has stopped, and not started again since.
    stopped: bool,
    /// Segmentation waits for the user to say whether a project just opened replaces unsaved
    /// work there. Until then the project cannot be saved.
    asking: bool,
    /// Show that question: a save was asked for.
    show_question: bool,
    /// What the project being saved holds ([`SavedWork::content`]), and whether that is done.
    saving: Option<(u64, Arc<AtomicBool>)>,
    /// Saving or opening was asked for in Segmentation: how it goes is said there too.
    asked_there: bool,
    /// What to say there (and whether it is an error).
    notes: Vec<(String, bool)>,
    /// Asked for in Segmentation, a project without segmentation work was opened: show it.
    show_mesh: bool,
}

impl SegmentationWork {
    /// There is work to save.
    pub fn any(&self) -> bool {
        match &self.to_open {
            Some(w) => w.is_some() || self.mine.is_some(),
            None => self.now.is_some(),
        }
    }

    /// The state it is in, to tell changes by (work not handed on yet counts as unsaved).
    pub fn state(&self) -> Option<u64> {
        match (&self.mine, &self.to_open) {
            (Some(w), _) => Some(w.version),
            (None, Some(w)) => w.as_ref().map(|w| w.version),
            (None, None) => self.now,
        }
    }

    /// The work as it is now: `None` until it was taken from Segmentation.
    pub fn current(&self) -> Option<Option<SavedWork>> {
        if let Some(w) = &self.to_open {
            return Some(w.clone());
        }
        match self.now {
            None => Some(None),
            Some(v) => self.kept.as_ref().filter(|w| w.version == v).map(|w| Some(w.clone())),
        }
    }

    /// The work for an autosave: the user's own where a project opened may yet replace it (that
    /// project has its own in its file). `None` until it was taken from Segmentation.
    pub fn to_autosave(&self) -> Option<Option<SavedWork>> {
        match &self.mine {
            Some(w) => Some(Some(w.clone().beside_another_project())),
            None if self.asking => self.current().map(|w| w.map(SavedWork::beside_another_project)),
            None => self.current(),
        }
    }

    /// The latest at hand, for a save that cannot wait.
    pub fn latest(&self) -> Option<SavedWork> {
        match (&self.mine, &self.to_open) {
            (Some(w), _) => Some(w.clone().beside_another_project()),
            (None, Some(w)) => w.clone(),
            (None, None) => self.now.and(self.kept.clone()).map(|w| if self.asking { w.beside_another_project() } else { w }),
        }
    }

    /// Why a save must wait for the user, if it must (they are then shown the question).
    pub fn hold_save(&mut self) -> Option<String> {
        self.asking.then(|| {
            self.show_question = true;
            "Not saved yet: first say in the Segmentation tab whether the project opened replaces the unsaved work there".into()
        })
    }

    pub fn waiting(&self) -> bool {
        self.save_to.is_some()
    }

    pub fn wait_to_save(&mut self, path: PathBuf) {
        self.save_to = Some(path);
    }

    pub fn wait_to_autosave(&mut self) {
        self.autosave = true;
    }

    pub fn open(&mut self, work: Option<SavedWork>) {
        self.show_mesh = self.asked_there && work.is_none();
        // With Segmentation stopped the user's unsaved work waits for it here. (Else it is there.)
        if self.stopped {
            let kept = self.kept.take().filter(|w| w.unsaved);
            self.mine = self.mine.take().or(kept);
            self.now = None;
        }
        self.to_open = Some(work);
    }

    /// `work` is being saved: the flag to set once it is.
    pub fn saving(&mut self, work: Option<&SavedWork>) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        self.saving = work.map(|w| (w.content, done.clone()));
        done
    }
}

impl MeshWorkspace {
    /// The state Segmentation's work is in (`None`: it has none).
    pub fn segmentation_is_at(&mut self, version: Option<u64>) {
        let s = &mut self.segmentation;
        s.now = version;
        let started_again = std::mem::take(&mut s.stopped);
        if version.is_none() {
            // Started again after it stopped, it is empty: it gets back its work as last taken.
            // (Otherwise its work was closed, and what was kept of it is no longer wanted.)
            if let Some(mut w) = s.kept.take().filter(|_| started_again) {
                w.unsaved = true;
                s.to_open = Some(Some(w));
            }
        }
    }

    /// Segmentation waits for an answer (see [`SegmentationWork::hold_save`]).
    pub fn segmentation_asks(&mut self, asking: bool) {
        let s = &mut self.segmentation;
        s.take_once |= asking != s.asking;
        s.asking = asking;
        if !asking {
            s.offer = None;
        }
    }

    /// Segmentation asks whether `work`, a project's, replaces the unsaved work there.
    pub fn segmentation_offered(&mut self, work: Option<SavedWork>) {
        self.segmentation.offer = Some(work);
    }

    /// The segmentation of the project opened could not be taken up: saving over that project
    /// would lose it.
    pub fn segmentation_not_opened(&mut self) {
        if self.project_path.take().is_some() {
            self.project_note("The project's segmentation could not be opened. Save asks for a new file, so that it is not lost".into(), true);
        }
    }

    /// A save was held for that answer: show the question.
    pub fn take_show_question(&mut self) -> bool {
        std::mem::take(&mut self.segmentation.show_question)
    }

    /// Segmentation stopped working: its work as last taken is what there is.
    pub fn segmentation_stopped(&mut self) {
        let s = &mut self.segmentation;
        // It stopped with its question open: the project keeps its own work, and the user's
        // waits for a new start, which asks again.
        if std::mem::take(&mut s.asking) {
            if let Some(w) = s.offer.take() {
                (s.mine, s.to_open) = (s.kept.take(), Some(w));
            }
        } else if !s.stopped && s.to_open.is_some() {
            // (Just before it was handed the project's.)
            s.mine = s.kept.take().filter(|w| w.unsaved);
        }
        s.stopped = true;
        s.now = s.kept.as_ref().map(|w| w.version);
    }

    /// A save or autosave waits for Segmentation's work ([`Self::take_segmentation_work`]).
    pub fn wants_segmentation_work(&self) -> bool {
        let s = &self.segmentation;
        s.take_once || (s.save_to.is_some() || s.autosave) && s.current().is_none()
    }

    pub fn take_segmentation_work(&mut self, work: Option<SavedWork>) {
        let s = &mut self.segmentation;
        s.now = work.as_ref().map(|w| w.version);
        (s.kept, s.take_once) = (work, false);
    }

    /// The segmentation work of a project just opened (`Some(None)`: it has none), for
    /// Segmentation to take up; before it, the user's own from before Segmentation stopped.
    pub fn take_work_to_open(&mut self) -> Option<Option<SavedWork>> {
        let s = &mut self.segmentation;
        if let Some(mut w) = s.mine.take() {
            w.unsaved = true;
            return Some(Some(w));
        }
        s.to_open.take()
    }

    /// Segmentation is the tab to show for the project opened: nothing is in the others.
    pub fn is_empty(&self) -> bool {
        let ((mesh, _), (asm, _)) = self.desks();
        mesh.is_empty() && asm.is_empty()
    }

    /// The project opened from Segmentation has work for the Mesh tab only: show that.
    pub fn take_show_mesh(&mut self) -> bool {
        std::mem::take(&mut self.segmentation.show_mesh)
    }

    /// What a project saved since the last call holds of Segmentation's work
    /// ([`SavedWork::content`]).
    pub fn take_work_saved(&mut self) -> Option<u64> {
        let s = &mut self.segmentation;
        let content = s.saving.as_ref().filter(|(_, done)| done.load(Ordering::Acquire))?.0;
        s.saving = None;
        if let Some(w) = s.kept.as_mut().filter(|w| w.content == content) {
            w.unsaved = false;
        }
        Some(content)
    }

    /// Save or open a project as asked for in Segmentation.
    pub fn project_request(&mut self, request: ProjectRequest, ctx: &egui::Context) {
        self.segmentation.asked_there = true;
        match request {
            ProjectRequest::Save => self.save_project(ctx, false),
            ProjectRequest::SaveAs => self.save_project(ctx, true),
            ProjectRequest::SaveTo(path) => match self.save_project_to(path, ctx) {
                Ok(m) => self.project_note(m, false),
                Err(e) => self.project_note(e, true),
            },
            ProjectRequest::Open => self.open_project_dialog(ctx),
        }
    }

    /// Say how saving or opening a project goes: here, and in Segmentation if asked for there.
    pub(super) fn project_note(&mut self, text: String, error: bool) {
        if self.segmentation.asked_there {
            self.segmentation.notes.push((text.clone(), error));
        }
        self.status = text;
    }

    /// What is asked for from now on is asked for here.
    pub(super) fn project_asked_here(&mut self) {
        self.segmentation.asked_there = false;
    }

    pub fn take_project_notes(&mut self) -> Vec<(String, bool)> {
        std::mem::take(&mut self.segmentation.notes)
    }

    /// Go on with a save that waited for Segmentation's work, once that is here, or for the
    /// save before it to end.
    pub(super) fn waiting_save(&mut self, ctx: &egui::Context) {
        if self.save_job.is_some() || self.segmentation.current().is_none() {
            return;
        }
        // (The autosave's own tick follows.)
        self.segmentation.autosave = false;
        if let Some(path) = self.segmentation.save_to.take() {
            if let Err(e) = self.save_project_to(path, ctx) {
                self.project_note(e, true);
            }
        }
    }
}

#[cfg(test)]
impl MeshWorkspace {
    pub fn add_test_cube(&mut self) {
        self.scene.add("cube", mm_core::primitives::cube(10.0, 2));
        self.history.push("Add", &self.scene);
    }

    pub fn save_project_for_test(&mut self, path: PathBuf, ctx: &egui::Context) -> Result<String, String> {
        self.save_project_to(path, ctx)
    }

    pub fn object_count(&self) -> usize {
        self.desks().0 .0.objects.len()
    }

    pub fn waiting_to_save(&self) -> bool {
        self.segmentation.waiting()
    }

    /// ⌘S: whether there is a file to save to without asking for one.
    pub fn save_again_for_test(&mut self, ctx: &egui::Context) -> bool {
        let path = self.project_path.clone();
        path.is_some_and(|p| self.save_project_to(p, ctx).is_ok())
    }

    /// Autosave to `file` every so many `minutes` (0: never), the first time at once.
    pub fn autosave_for_test(&mut self, file: PathBuf, minutes: u32) {
        self.prefs.autosave_minutes = minutes;
        self.autosave = Some(Autosave { marker: file.with_extension("lock"), file, saved_generation: self.edits(), saved_segmentation: None, last_time: -100.0, job: None });
    }

    pub fn undo_for_test(&mut self, ctx: &egui::Context) {
        self.undo(ctx);
    }

    pub fn has_project_file(&self) -> bool {
        self.project_path.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Changes in Segmentation are autosaved too, once its work has been handed over, and what
    /// is recovered is not taken for a saved project.
    #[test]
    fn autosave_holds_segmentation_and_recovery_brings_it_back() {
        let (mut ws, ctx, _) = super::super::command::tests::workspace();
        let dir = std::env::temp_dir().join(format!("polymix-autosave-both-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(format!("autosave.{}", crate::project::EXTENSION));
        ws.prefs.autosave_minutes = 1;
        ws.autosave = Some(Autosave { file: file.clone(), marker: dir.join("session.lock"), saved_generation: ws.edits(), saved_segmentation: None, last_time: 0.0, job: None });
        assert_eq!(ws.autosave_wait(70.0), None);
        // Work in Segmentation alone (empty here: only its state matters).
        let work = |version: u64| {
            let grid = mm_volume::geometry::Geometry::from_axes([2, 2, 2, 1], [1.0; 3], [glam::DVec3::X, glam::DVec3::Y, glam::DVec3::Z], glam::DVec3::ZERO);
            let about = serde_json::json!({"version": 1, "scans": [{"name": "an image", "grid": grid, "segments": []}]}).to_string().into_bytes();
            let mut w = SavedWork::read(&mut |n| Ok(Some(if n.ends_with(".json") { about.clone() } else { vec![0; 8] }))).unwrap().unwrap();
            w.version = version;
            w
        };
        ws.segmentation_is_at(Some(7));
        assert_eq!((ws.autosave_wait(20.0), ws.autosave_wait(70.0)), (Some(40.0), Some(0.0)));
        let frame = |ws: &mut MeshWorkspace, time: f64| {
            let _ = ctx.run_ui(egui::RawInput { time: Some(time), ..Default::default() }, |ui| {
                ws.waiting_save(ui.ctx());
                ws.autosave_tick(ui.ctx());
            });
        };
        frame(&mut ws, 70.0);
        assert!(ws.wants_segmentation_work() && ws.autosave.as_ref().unwrap().job.is_none());
        ws.take_segmentation_work(Some(work(7)));
        let start = std::time::Instant::now();
        while !(ws.autosave_wait(71.0).is_none() && ws.autosave.as_ref().unwrap().job.is_none()) {
            assert!(start.elapsed().as_secs() < 20);
            frame(&mut ws, 71.0);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(!ws.wants_segmentation_work());
        assert!(ws.take_work_saved().is_none(), "an autosave is not the user's save");
        assert!(crate::project::load(&file).unwrap().segmentation.is_some());
        // Another change is due again.
        ws.segmentation_is_at(Some(8));
        assert!(ws.autosave_wait(71.0).is_some());
        // A stop of this workspace writes what it has at hand.
        std::fs::remove_file(&file).unwrap();
        ws.add_test_cube();
        polymix_workspace::Workspace::emergency_save(&mut ws);
        let p = crate::project::load(&file).unwrap();
        assert!(p.objects.len() == 1 && p.segmentation.is_some());
        // Recovered: Save asks for a file, and the segments count as unsaved.
        ws.apply_project((p, Vec::new()), file.clone());
        assert!(!ws.has_project_file());
        assert!(ws.take_work_to_open().flatten().unwrap().unsaved);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! The application shell: the workspace tabs (Browser | Viewer | Volumes | Mesh | Assembly) above
//! independent workspaces. Assembly is shown by the Mesh workspace with a scene, camera and undo
//! of its own and only the assembly tools (posing kit parts by their joints): its parts are
//! copies of Mesh objects sent to it, which take the edits made to those objects' shapes.
//!
//! The shell owns the window-level things every workspace shares: the tab bar and its
//! hotkeys (⌘1 to ⌘5), routing of dropped files and command-line paths, the window title,
//! persistence of the chosen tab, and the test-script runner (`POLYMIX_SCRIPT`). Each
//! workspace is called through its [`Slot`], so a panic inside one stops only that one: its
//! tab shows a crash card with a Restart button while the others keep working.

use crate::agents::{self, AgentAccess};
use crate::app::MeshWorkspace;
use mm_volume::model::Catalog;
use polymix_mcp::{Call, Reply};
use polymix_segmentation::SegmentationWorkspace;
use polymix_viewer::ViewerWorkspace;
use polymix_volume::{Pick, VolumeWorkspace};
use polymix_workspace::guard::{self, CardAction, Slot};
use polymix_workspace::style::{apply_theme, Theme};
use polymix_workspace::agent::{AgentReply, ToolKind};
use polymix_workspace::Workspace;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// Agents' work waits for drawn frames; none for this long means the window is not drawn
/// (eframe draws nothing while it is covered or minimized).
const NOT_DRAWN_AFTER: Duration = Duration::from_millis(750);
/// With "Bring Polymix forward" on: bring the window forward after this long without a frame,
/// and give it this long to be drawn then.
const BRING_FORWARD_AFTER: Duration = Duration::from_millis(250);
const NOT_DRAWN_AFTER_BRINGING: Duration = Duration::from_millis(2000);
/// How long after an agent's change its work in the Mesh workspace counts as the agent's.
const AGENT_WORK: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Volume,
    /// Several scans in a grid of windows.
    Viewer,
    Segmentation,
    Mesh,
    /// The Mesh workspace with the assembly tools.
    Assembly,
}

impl Tab {
    const ALL: [Tab; 5] = [Tab::Volume, Tab::Viewer, Tab::Segmentation, Tab::Mesh, Tab::Assembly];

    fn label(self) -> &'static str {
        match self {
            Tab::Volume => "Browser",
            Tab::Viewer => "Viewer",
            Tab::Segmentation => "Volumes",
            Tab::Mesh => "Mesh",
            Tab::Assembly => "Assembly",
        }
    }

    /// It shows the Mesh workspace (with its own tools or the assembly tools).
    fn is_mesh(self) -> bool {
        matches!(self, Tab::Mesh | Tab::Assembly)
    }

    fn key(self) -> &'static str {
        match self {
            Tab::Volume => "volume",
            Tab::Viewer => "viewer",
            Tab::Segmentation => "segmentation",
            Tab::Mesh => "mesh",
            Tab::Assembly => "assembly",
        }
    }

    fn from_key(k: &str) -> Option<Tab> {
        // (The keys are the names the tabs first had, which settings and scripts keep.)
        match k {
            "browser" => Some(Tab::Volume),
            "volumes" => Some(Tab::Segmentation),
            _ => Tab::ALL.into_iter().find(|t| t.key() == k),
        }
    }

    fn hotkey(self) -> egui::Key {
        match self {
            Tab::Volume => egui::Key::Num1,
            Tab::Viewer => egui::Key::Num2,
            Tab::Segmentation => egui::Key::Num3,
            Tab::Mesh => egui::Key::Num4,
            Tab::Assembly => egui::Key::Num5,
        }
    }
}

pub struct PolymixApp {
    active: Tab,
    volume: Slot<VolumeWorkspace>,
    viewer: Slot<ViewerWorkspace>,
    /// The tab shown last frame.
    was_active: Option<Tab>,
    segmentation: Slot<SegmentationWorkspace>,
    mesh: Slot<MeshWorkspace>,
    /// Paths from the command line, opened on the first frame.
    pending_open: Vec<PathBuf>,
    /// The modifier keys the keyboard holds, and those the 3D mouse's buttons held last frame
    /// (see `spacemouse::with_held_keys`).
    keyboard_modifiers: egui::Modifiers,
    held_modifiers: egui::Modifiers,
    /// Keys 3D mouse buttons pressed last frame, to let go this one.
    keys_down: Vec<egui::Key>,
    script: Option<Script>,
    /// Frames drawn (`frames:` script step).
    frames: u64,
    /// `crash:<workspace>` (test scripts): make that workspace panic on its next frame.
    crash_next: Option<Tab>,
    /// `restart:<workspace>` (test scripts): press its crash card's Restart.
    restart_next: Option<Tab>,
    title: String,
    /// The bars macOS slides over the window's top in full screen (the tabs go below them).
    top_bars: crate::full_screen::TopBars,
    /// LLM clients reading (and, if allowed, changing) the session over MCP (see [`agents`]).
    agents: AgentAccess,
    /// Agents reading and working the panels (AccessKit).
    ui_access: crate::ui_access::UiAccess,
    /// `app_wait` calls, answered when every workspace is idle or their time is up.
    waits: Vec<Wait>,
    /// Screenshots asked for: the callback takes the call when the frame is drawn, or the
    /// watchdog when no frame comes.
    shots: Vec<Arc<Mutex<Option<Call>>>>,
    /// Since when agents' work has waited for a frame (cleared by every drawn frame).
    want_frame: Option<Instant>,
    /// The window was brought forward for the current wait.
    brought_forward: bool,
    /// Until when work in the Mesh workspace is an agent's (after its last change).
    agent_work_until: Option<Instant>,
    /// What Volumes' overlay choices were listed for.
    overlay_key: Option<OverlayKey>,
    /// The catalog (by address) and *Hide identifiers* that Volumes' images are named by.
    named_by: Option<(Weak<Catalog>, bool)>,
}

/// The catalog, volume and *Hide identifiers* setting Volumes' overlay choices were
/// listed for. The catalog is held weakly: that keeps its address from going to a newer
/// catalog while it is remembered, without keeping a replaced catalog's contents alive.
struct OverlayKey {
    catalog: Weak<Catalog>,
    volume: usize,
    hide: bool,
}

impl OverlayKey {
    fn new(catalog: &Arc<Catalog>, volume: usize, hide: bool) -> Self {
        Self { catalog: Arc::downgrade(catalog), volume, hide }
    }

    fn is(&self, catalog: &Arc<Catalog>, volume: usize, hide: bool) -> bool {
        std::ptr::eq(self.catalog.as_ptr(), Arc::as_ptr(catalog)) && self.volume == volume && self.hide == hide
    }
}

struct Wait {
    call: Call,
    start: Instant,
    until: Instant,
    /// Frames in a row with every workspace idle.
    quiet: u32,
}

/// The shell's part of a test script: waits, key presses, screenshots, tab switches.
/// Every other step goes to the shown workspace.
struct Script {
    steps: VecDeque<String>,
    wait: u32,
    awaiting_shot: Option<Arc<AtomicBool>>,
    /// Key presses (`key:S`) for the next frame's input.
    keys: Vec<egui::Key>,
    /// Raw mouse events (`pointer:`), one frame's worth per frame.
    pointer: VecDeque<Vec<egui::Event>>,
    /// `idle:<seconds>`: no repaints forced until then (input time), as when nobody runs a
    /// script — whatever still needs frames must ask for them itself.
    idle_until: Option<f64>,
}

impl PolymixApp {
    pub fn new(cc: &eframe::CreationContext<'_>, files: Vec<PathBuf>) -> Self {
        guard::install_panic_hook();
        let ctx = &cc.egui_ctx;
        #[cfg(target_os = "macos")]
        crate::macos_open::set_context(ctx);
        let storage = cc.storage;
        let scripted = polymix_workspace::scripted();
        // The theme is app-wide: apply it here so every workspace starts with it, even if the
        // Mesh workspace (whose preferences set it) fails to start.
        let theme = storage.filter(|_| !scripted).and_then(|s| s.get_string("theme")).and_then(|k| Theme::from_key(&k)).unwrap_or(Theme::Dark);
        apply_theme(ctx, theme);
        let mut active = storage.filter(|_| !scripted).and_then(|s| s.get_string("shell.tab")).and_then(|k| Tab::from_key(&k)).unwrap_or(Tab::Mesh);
        let script = std::env::var("POLYMIX_SCRIPT").ok().map(|s| Script {
            steps: s.split(';').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
            wait: 0,
            awaiting_shot: None,
            keys: Vec::new(),
            pointer: VecDeque::new(),
            idle_until: None,
        });
        // Workspaces that fail to start are shown stopped, like a crash later on.
        let volume = slot("Browser", || VolumeWorkspace::new(ctx, storage));
        let viewer = slot("Viewer", || ViewerWorkspace::new(ctx, storage));
        let segmentation = slot("Volumes", || SegmentationWorkspace::new(ctx, storage));
        let mesh = slot("Mesh", || MeshWorkspace::new(ctx, cc.wgpu_render_state.as_ref(), storage));
        // A recovery prompt (or similar) must be seen: show that workspace first.
        if mesh.live().is_some_and(|w| w.needs_attention()) {
            active = Tab::Mesh;
        } else if volume.live().is_some_and(|w| w.needs_attention()) {
            active = Tab::Volume;
        }
        // Every workspace's agent tools are listed, even those of a workspace that failed to start.
        let mut agents = AgentAccess::new(storage, agents::all_tools());
        agents.start_if_enabled(ctx);
        let ui_access = crate::ui_access::UiAccess::new(ctx);
        Self { active, volume, viewer, was_active: None, segmentation, mesh, pending_open: files, script, frames: 0, crash_next: None, restart_next: None, title: String::new(), top_bars: Default::default(), agents, ui_access, waits: Vec::new(), shots: Vec::new(), want_frame: None, brought_forward: false, agent_work_until: None, overlay_key: None, named_by: None, keyboard_modifiers: egui::Modifiers::NONE, held_modifiers: egui::Modifiers::NONE, keys_down: Vec::new() }
    }

    /// Open paths in the workspaces that take them (meshes and projects → Mesh, images and
    /// folders → Browser), showing the workspace that got them.
    fn open_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        let (mut mesh, mut volume) = (Vec::new(), Vec::new());
        for p in paths {
            if self.mesh.live().is_some_and(|w| w.accepts(&p)) {
                mesh.push(p);
            } else if self.volume.live().is_some_and(|w| w.accepts(&p)) {
                volume.push(p);
            } else {
                log::warn!("no workspace opens {}", p.display());
            }
        }
        if !mesh.is_empty() {
            // Meshes and projects open in the Mesh tab (projects bring the Assembly tab's parts
            // too).
            self.active = Tab::Mesh;
            self.sync_mesh_mode(ctx);
            self.mesh.call(|w| w.open(mesh, ctx));
        }
        if !volume.is_empty() {
            self.volume.call(|w| w.open(volume, ctx));
            self.active = Tab::Volume;
        }
    }

    /// Tell the Mesh workspace whether it is shown as the Assembly tab (its tools follow).
    fn sync_mesh_mode(&mut self, ctx: &egui::Context) {
        if self.active.is_mesh() {
            let on = self.active == Tab::Assembly;
            self.mesh.call(|w| w.set_assembly_mode(on, ctx));
        }
    }

    fn crashed(&self, tab: Tab) -> bool {
        match tab {
            Tab::Volume => matches!(self.volume, Slot::Crashed(_)),
            Tab::Viewer => matches!(self.viewer, Slot::Crashed(_)),
            Tab::Segmentation => matches!(self.segmentation, Slot::Crashed(_)),
            Tab::Mesh | Tab::Assembly => matches!(self.mesh, Slot::Crashed(_)),
        }
    }

    fn tab_bar(&mut self, ui: &mut egui::Ui) {
        let band = self.top_bars.band(ui.ctx());
        egui::Panel::top("workspace_tabs").show(ui, |ui| {
            if band > 0.0 {
                // Full screen (macOS): left to the menu bar and title bar macOS slides down
                // here, which take the clicks; the window's title shows meanwhile.
                let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), band), egui::Sense::hover());
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, &self.title, egui::FontId::proportional(12.0), ui.visuals().weak_text_color());
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for tab in Tab::ALL {
                    let mut text = egui::RichText::new(tab.label()).size(13.0);
                    if self.active == tab {
                        text = text.strong();
                    }
                    let label = if self.crashed(tab) { egui::RichText::new(format!("⚠ {}", tab.label())).size(13.0).color(egui::Color32::from_rgb(240, 150, 80)) } else { text };
                    let r = ui.selectable_label(self.active == tab, label).on_hover_text(format!("{} workspace (⌘{})", tab.label(), Tab::ALL.iter().position(|t| *t == tab).unwrap() + 1));
                    if r.clicked() {
                        self.active = tab;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.agents.indicator(ui));
            });
        });
    }

    /// Show the active workspace, or its crash card.
    fn workspace_ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let crash = self.crash_next == Some(self.active);
        if crash {
            self.crash_next = None;
        }
        let restart = self.restart_next.take() == Some(self.active);
        match self.active {
            Tab::Volume => match &self.volume {
                Slot::Live(_) => {
                    self.volume.call(|w| {
                        if crash {
                            panic!("crash test requested by the script");
                        }
                        w.ui(ui, frame)
                    });
                }
                Slot::Crashed(report) => {
                    if guard::crash_card(ui, report, "Restart opens an empty Browser workspace; your folders are scanned again.") == CardAction::Restart || restart {
                        self.volume = slot("Browser", || VolumeWorkspace::new(&ctx, frame.storage()));
                    }
                }
            },
            Tab::Viewer => match &self.viewer {
                Slot::Live(_) => {
                    self.viewer.call(|w| {
                        if crash {
                            panic!("crash test requested by the script");
                        }
                        w.ui(ui, frame)
                    });
                    self.study_browser(&ctx);
                }
                Slot::Crashed(report) => {
                    if guard::crash_card(ui, report, "Restart opens an empty Viewer; placements not saved as a transform are lost.") == CardAction::Restart || restart {
                        self.viewer = slot("Viewer", || ViewerWorkspace::new(&ctx, frame.storage()));
                    }
                }
            },
            Tab::Mesh | Tab::Assembly => match &self.mesh {
                Slot::Live(_) => {
                    let assembly = self.active == Tab::Assembly;
                    self.mesh.call(|w| {
                        if crash {
                            panic!("crash test requested by the script");
                        }
                        w.set_assembly_mode(assembly, &ctx);
                        w.ui(ui, frame)
                    });
                }
                Slot::Crashed(report) => {
                    if guard::crash_card(ui, report, "Restart opens a fresh Mesh workspace and offers to recover the last autosave.") == CardAction::Restart || restart {
                        self.mesh = slot("Mesh", || MeshWorkspace::new(&ctx, frame.wgpu_render_state(), frame.storage()));
                    }
                }
            },
            Tab::Segmentation => match &self.segmentation {
                Slot::Live(_) => {
                    self.segmentation.call(|w| {
                        if crash {
                            panic!("crash test requested by the script");
                        }
                        w.ui(ui, frame)
                    });
                }
                Slot::Crashed(report) => {
                    if guard::crash_card(ui, report, "Restart opens Volumes again with its work as last saved or autosaved, if it was, or else empty with the volume selected in Browser.") == CardAction::Restart || restart {
                        self.segmentation = slot("Volumes", || SegmentationWorkspace::new(&ctx, frame.storage()));
                    }
                }
            },
        }
    }

    /// The study browser over the Viewer tab: the Browser workspace's, for the Viewer.
    fn study_browser(&mut self, ctx: &egui::Context) {
        let Some((marks, shown)) = self.viewer.live().filter(|w| w.navigator).map(|w| (w.marks(), w.active_image())) else { return };
        let mut open = true;
        let pick = self.volume.call(|w| w.navigator_ui(ctx, &mut open, &marks, shown.as_ref())).flatten();
        self.viewer.call(|w| {
            w.navigator &= open;
            match pick {
                Some(Pick::Show(image)) => w.show_active(image),
                Some(Pick::Hang(studies)) => w.hang(studies),
                None => {}
            }
        });
    }

    /// What the Viewer asks of the other workspaces, and what it is told of them.
    fn serve_viewer(&mut self, ctx: &egui::Context) {
        let entered = self.active == Tab::Viewer && self.was_active != Some(Tab::Viewer);
        self.was_active = Some(self.active);
        if self.active != Tab::Viewer {
            return;
        }
        // Opened empty, it shows the image selected in Browser, and the studies to choose from.
        if entered && self.viewer.live().is_some_and(|w| w.is_empty()) {
            let image = self.volume.call(|w| w.current_image()).flatten();
            self.viewer.call(|w| {
                w.navigator = true;
                if let Some(image) = image {
                    w.show_active(image);
                }
            });
        }
        if let Some(of) = self.viewer.live().and_then(|w| w.wants_studies()) {
            let studies = self.volume.call(|w| w.studies_of(of.as_ref())).unwrap_or_default();
            self.viewer.call(|w| w.hang(studies));
        }
        let pair = self.segmentation.call(|w| w.placed_pair()).flatten();
        self.viewer.call(|w| w.set_volumes_pair(pair));
        if let Some(asked) = self.viewer.call(|w| w.take_to_volumes()).flatten() {
            // Volumes shows the image selected in Browser.
            self.volume.call(|w| w.select_image(&asked.first.key(), ctx));
            if let Some((second, pose)) = &asked.second {
                self.segmentation.call(|w| w.open_pair(&asked.first, second, *pose));
            }
            self.active = Tab::Segmentation;
        }
    }

    fn update_title(&mut self, ctx: &egui::Context) {
        let title = match self.active {
            Tab::Volume => self.volume.live().map(|w| w.title()),
            Tab::Viewer => self.viewer.live().map(|w| w.title()),
            Tab::Segmentation => self.segmentation.live().map(|w| w.title()),
            Tab::Mesh | Tab::Assembly => self.mesh.live().map(|w| w.title()),
        }
        .unwrap_or_else(|| format!("Polymix — {} (stopped)", self.active.label()));
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    /// Answer the calls agents made since the last frame. Answers are quick here: work that
    /// takes longer was left by the workspaces to run on the server's worker threads.
    fn serve_agents(&mut self, ctx: &egui::Context) {
        let Some(server) = self.agents.server() else { return };
        let calls: Vec<Call> = std::iter::from_fn(|| server.try_recv()).take(32).collect();
        if calls.len() == 32 {
            ctx.request_repaint();
        }
        for call in calls {
            self.answer_agent(call, ctx);
        }
    }

    fn answer_agent(&mut self, call: Call, ctx: &egui::Context) {
        if let Some(why) = self.agents.refusal(&call.tool) {
            return call.answer(Reply::Error(why));
        }
        // Changes happen in front of the user: show the workspace being changed.
        if self.agents.kind(&call.tool) != ToolKind::Read {
            if let Some(tab) = call.tool.split('_').next().and_then(Tab::from_key) {
                // mesh_* tools work on the scene of the tab shown, Mesh or Assembly: stay there.
                if !(tab == Tab::Mesh && self.active == Tab::Assembly) {
                    self.active = tab;
                    self.sync_mesh_mode(ctx);
                }
            }
            self.agent_work_until = Some(Instant::now() + AGENT_WORK);
        }
        // Patients' names can turn up in any text (object names come from file names).
        let mask = self.volume.live().map(|w| w.agent_mask());
        let reply = match call.tool.as_str() {
            "app_status" => agents::masked(Ok(self.agent_status(ctx)), mask.as_ref()),
            "app_log" => agents::masked(Ok(agents::log(&call.args)), mask.as_ref()),
            "app_screenshot" => return self.agent_screenshot(call, ctx),
            "app_wait" => {
                let now = Instant::now();
                let seconds = polymix_workspace::agent::arg_usize(&call.args, "seconds", 10, 1, 25) as u64;
                self.waits.push(Wait { call, start: now, until: now + Duration::from_secs(seconds), quiet: 0 });
                ctx.request_repaint();
                return;
            }
            "app_highlight" => {
                // Pointing is allowed in every tab. Where agents may not read the panels, they
                // name the control and read nothing back (needs the mask, to keep names out).
                let guarded = self.identifiers_hidden().is_err();
                if guarded && mask.is_none() {
                    return call.answer(Reply::Error("The Browser workspace has stopped, so patient identifiers cannot be masked: nothing can be pointed at in this tab.".into()));
                }
                self.ui_access.highlight(call, mask, guarded, ctx);
                return;
            }
            "app_ui" | "app_ui_action" => {
                if let Err(e) = self.identifiers_hidden() {
                    return call.answer(Reply::Error(e));
                }
                if call.tool == "app_ui" {
                    self.ui_access.read(call, mask, ctx);
                } else {
                    // The change comes from the shown workspace's panels.
                    match self.active {
                        Tab::Volume => self.volume.call(|w| w.agent_acting()),
                        Tab::Viewer => self.viewer.call(|w| w.agent_acting()),
                        Tab::Segmentation => self.segmentation.call(|w| w.agent_acting()),
                        Tab::Mesh | Tab::Assembly => self.mesh.call(|w| w.agent_acting()),
                    };
                    self.ui_access.act(call, ctx);
                }
                return;
            }
            "app_show" => match polymix_workspace::agent::arg_str(&call.args, "workspace").and_then(Tab::from_key) {
                Some(tab) => {
                    self.active = tab;
                    self.sync_mesh_mode(ctx);
                    Reply::Json(json!({"shown": tab.key()}))
                }
                None => Reply::Error("workspace must be volume, viewer, segmentation, mesh or assembly".into()),
            },
            tool => {
                let (name, r) = match tool.split('_').next().unwrap_or("") {
                    "volume" => ("Browser", self.volume.call(|w| agents::workspace_call(w, tool, &call.args, ctx))),
                    "segmentation" => ("Volumes", self.segmentation.call(|w| agents::workspace_call(w, tool, &call.args, ctx))),
                    "mesh" => ("Mesh", self.mesh.call(|w| agents::workspace_call(w, tool, &call.args, ctx))),
                    _ => ("", Some(AgentReply::error(format!("unknown tool {tool}")))),
                };
                match r {
                    Some(r) => agents::reply(r, mask),
                    None => Reply::Error(format!("The {name} workspace has stopped after an internal error (see app_status); the user can restart it from its tab.")),
                }
            }
        };
        call.answer(reply);
    }

    fn agent_status(&self, ctx: &egui::Context) -> Value {
        fn state<W: Workspace>(s: &Slot<W>) -> Value {
            match s {
                Slot::Live(w) => json!({"running": true, "busy": !w.script_idle()}),
                Slot::Crashed(r) => json!({"running": false, "stopped_by": polymix_workspace::guard::scrub_paths(&r.message), "at": r.location}),
            }
        }
        let r = ctx.content_rect();
        json!({
            "app": "Polymix",
            "version": env!("CARGO_PKG_VERSION"),
            "workspace_shown": self.active.key(),
            "workspaces": {"volume": state(&self.volume), "viewer": state(&self.viewer), "segmentation": state(&self.segmentation), "mesh": state(&self.mesh), "assembly": "the Assembly tab: a scene of its own (parts sent from Mesh objects with mesh_edit send_to_assembly; they take the edits made to those objects' shapes, but are posed on their own) with the assembly tools (the Assemble tool); while it is shown, mesh_* tools work on its scene"},
            "window": {"width": r.width().round(), "height": r.height().round(), "pixels_per_point": ctx.pixels_per_point()},
            "identifiers_hidden_in_volume": self.volume.live().is_some_and(|w| w.hides_identifiers()),
        })
    }

    /// Whether agents may see the shown tab as it looks (screenshots, panel reads): the image
    /// tabs show patient identifiers unless *Hide identifiers* is on.
    fn identifiers_hidden(&self) -> Result<(), String> {
        let hiding = self.volume.live().is_some_and(|w| w.hides_identifiers());
        if matches!(self.active, Tab::Volume | Tab::Viewer | Tab::Segmentation) && !hiding {
            return Err(format!("The {} tab can show patient identifiers: agents see it only with Hide identifiers on (Browser tab toolbar). The Mesh tab is always allowed.", self.active.label()));
        }
        Ok(())
    }

    /// Answer `app_wait` calls: when every workspace has been idle for a few frames, or at
    /// their deadline.
    fn finish_waits(&mut self, ctx: &egui::Context) {
        if self.waits.is_empty() {
            return;
        }
        let now = Instant::now();
        let idle = self.all_idle();
        let mask = self.volume.live().map(|w| w.agent_mask());
        for mut w in std::mem::take(&mut self.waits) {
            w.quiet = if idle { w.quiet + 1 } else { 0 };
            if w.quiet >= 3 || now >= w.until {
                let v = json!({"idle": w.quiet >= 3, "waited_s": polymix_workspace::agent::round((now - w.start).as_secs_f64(), 2), "status": self.agent_status(ctx)});
                w.call.answer(agents::masked(Ok(v), mask.as_ref()));
            } else {
                self.waits.push(w);
            }
        }
        if !self.waits.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
    }

    fn all_idle(&self) -> bool {
        self.volume.live().is_none_or(|w| w.script_idle()) && self.viewer.live().is_none_or(|w| w.script_idle()) && self.segmentation.live().is_none_or(|w| w.script_idle()) && self.mesh.live().is_none_or(|w| w.script_idle())
    }

    /// Ask for a screenshot of the next frame; the callback hands it to the server to encode.
    fn agent_screenshot(&mut self, call: Call, ctx: &egui::Context) {
        if let Err(e) = self.identifiers_hidden() {
            return call.answer(Reply::Error(e));
        }
        let max = polymix_workspace::agent::arg_usize(&call.args, "max_size", 1568, 256, 4096);
        let slot = Arc::new(Mutex::new(Some(call)));
        self.shots.push(slot.clone());
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
            if let Some(call) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                call.answer(Reply::Later(Box::new(move || agents::png(&img, max))));
            }
        })));
        ctx.request_repaint();
    }

    /// Agents' requests that need the window drawn (screenshots, panels, and the agent's work
    /// in the Mesh workspace: tool previews, clicks, files opening) get it drawn, or are told
    /// why it is not: eframe draws nothing while the window is covered or minimized. With
    /// "Bring Polymix forward" on, the window first comes to the front, keyboard focus staying
    /// where it is.
    fn watch_drawing(&mut self, ctx: &egui::Context) {
        self.shots.retain(|s| s.lock().unwrap_or_else(|e| e.into_inner()).is_some());
        let agent_work = self.agent_work_until.is_some_and(|t| Instant::now() < t) || !self.waits.is_empty();
        let mesh_busy = self.mesh.live().is_some_and(|w| !w.script_idle());
        if self.shots.is_empty() && !self.ui_access.is_waiting() && !(agent_work && mesh_busy) {
            self.want_frame = None;
            self.brought_forward = false;
            return;
        }
        let waited = self.want_frame.get_or_insert_with(Instant::now).elapsed();
        ctx.request_repaint_after(Duration::from_millis(100));
        let bring = self.agents.brings_forward();
        if bring && !self.brought_forward && waited > BRING_FORWARD_AFTER {
            agents::bring_to_front();
            self.brought_forward = true;
        }
        if waited < if bring { NOT_DRAWN_AFTER_BRINGING } else { NOT_DRAWN_AFTER } {
            return;
        }
        log::info!("agent work waits for frames, and the window is not drawn");
        for slot in self.shots.drain(..) {
            if let Some(call) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                call.answer(Reply::Error(agents::not_drawn("take a screenshot")));
            }
        }
        self.ui_access.fail_waiting(&agents::not_drawn("read or work its panels"));
        if !self.all_idle() {
            let mask = self.volume.live().map(|w| w.agent_mask());
            for w in std::mem::take(&mut self.waits) {
                let v = json!({"idle": false, "drawn": false, "note": agents::not_drawn("finish tool previews, clicks or opening files"), "status": self.agent_status(ctx)});
                w.call.answer(agents::masked(Ok(v), mask.as_ref()));
            }
        }
        // Start over: the next request gets its own chance.
        self.want_frame = None;
        self.brought_forward = false;
    }

    /// Whether the shown workspace has finished the script steps handed to it.
    fn active_idle(&self) -> bool {
        match self.active {
            Tab::Volume => self.volume.live().is_none_or(|w| w.script_idle()),
            Tab::Viewer => self.viewer.live().is_none_or(|w| w.script_idle()),
            Tab::Segmentation => self.segmentation.live().is_none_or(|w| w.script_idle()),
            Tab::Mesh | Tab::Assembly => self.mesh.live().is_none_or(|w| w.script_idle()),
        }
    }

    fn run_script(&mut self, ctx: &egui::Context) {
        let idle = self.active_idle();
        let frames = self.frames;
        let Some(script) = &mut self.script else { return };
        if let Some(until) = script.idle_until {
            let now = ctx.input(|i| i.time);
            if now < until {
                ctx.request_repaint_after(std::time::Duration::from_secs_f64(until - now));
                return;
            }
            script.idle_until = None;
        }
        ctx.request_repaint();
        // Wait for an in-flight screenshot to be written.
        if let Some(done) = &script.awaiting_shot {
            if !done.load(Ordering::SeqCst) {
                return;
            }
            script.awaiting_shot = None;
        }
        if script.wait > 0 {
            script.wait -= 1;
            return;
        }
        if !script.pointer.is_empty() {
            return;
        }
        if !idle {
            return;
        }
        let Some(step) = script.steps.pop_front() else {
            self.script = None;
            return;
        };
        let (cmd, arg) = step.split_once(':').unwrap_or((step.as_str(), ""));
        match cmd {
            "wait" => script.wait = arg.parse().unwrap_or(1),
            "idle" => script.idle_until = Some(ctx.input(|i| i.time) + arg.parse::<f64>().unwrap_or(1.0)),
            // frames:<label> — how many frames have been drawn so far.
            "frames" => println!("[shell] {arg} frames={frames} fullscreen={}", ctx.input(|i| i.viewport().fullscreen.unwrap_or(false))),
            "key" => {
                if let Some(k) = egui::Key::from_name(arg) {
                    script.keys.push(k);
                }
                script.wait = 1;
            }
            "shot" => {
                let done = Arc::new(AtomicBool::new(false));
                script.awaiting_shot = Some(done.clone());
                let path = PathBuf::from(arg);
                let ctx2 = ctx.clone();
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
                    if let Err(e) = polymix_imaging::snapshot::save_png(&path, &img) {
                        log::error!("screenshot failed: {e}");
                    }
                    done.store(true, Ordering::SeqCst);
                    ctx2.request_repaint();
                })));
            }
            "quit" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            // window:minimize / window:restore — e.g. to test what happens while it is not drawn;
            // window:fullscreen / window:windowed — full screen (macOS: its own space);
            // window:1100x760 — that size (points).
            "window" => ctx.send_viewport_cmd(match arg {
                a if a.split_once('x').is_some_and(|(w, h)| w.parse::<f32>().is_ok() && h.parse::<f32>().is_ok()) => {
                    let (w, h) = a.split_once('x').unwrap_or_default();
                    egui::ViewportCommand::InnerSize(egui::vec2(w.parse().unwrap_or(1440.0), h.parse().unwrap_or(900.0)))
                }
                "fullscreen" | "windowed" => egui::ViewportCommand::Fullscreen(arg == "fullscreen"),
                _ => egui::ViewportCommand::Minimized(arg == "minimize"),
            }),
            // ws:volume — show a workspace.
            "ws" => {
                if let Some(t) = Tab::from_key(arg) {
                    self.active = t;
                }
                script.wait = 2;
            }
            // crash:volume / restart:volume — test the crash guard.
            "crash" => {
                self.crash_next = Tab::from_key(arg);
                script.wait = 2;
            }
            "restart" => {
                self.restart_next = Tab::from_key(arg);
                script.wait = 2;
            }
            // pointer:left+right,x0,y0,x1,y1[,steps] — press the buttons at (x0, y0) (window
            // points), move to (x1, y1) in `steps` frames, release: real mouse input for any
            // workspace. Buttons: left, right, middle, joined with `+`; `,hold` at the end keeps
            // them down until `pointer:release,x,y`.
            // wheel:x,y,lines — the mouse wheel at (x, y) (window points), one notch per line
            // (positive = up).
            "wheel" => {
                let n: Vec<f32> = arg.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if let [x, y, lines] = n[..] {
                    let at = egui::pos2(x, y);
                    let notch = egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: egui::vec2(0.0, lines.signum()), modifiers: Default::default(), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel };
                    script.pointer = std::iter::once(vec![egui::Event::PointerMoved(at)]).chain((0..lines.abs() as usize).map(|_| vec![notch.clone()])).collect();
                }
            }
            "pointer" => match pointer_frames(arg) {
                Some(frames) => script.pointer = frames,
                None => log::warn!("bad pointer step {step}"),
            },
            _ => {
                let taken = match self.active {
                    Tab::Volume => self.volume.call(|w| w.script_push(step.clone())),
                    Tab::Viewer => self.viewer.call(|w| w.script_push(step.clone())),
                    Tab::Segmentation => self.segmentation.call(|w| w.script_push(step.clone())),
                    Tab::Mesh | Tab::Assembly => self.mesh.call(|w| w.script_push(step.clone())),
                };
                if taken.is_none() {
                    log::warn!("script step {step} dropped: the {} workspace is not running", self.active.label());
                }
            }
        }
    }
}

/// Start a workspace under the crash guard.
fn slot<W: Workspace>(name: &'static str, make: impl FnOnce() -> W) -> Slot<W> {
    match guard::run_guarded(name, make) {
        Ok(w) => Slot::Live(w),
        Err(report) => Slot::Crashed(report),
    }
}

impl eframe::App for PolymixApp {
    /// Background work for every workspace, every frame (also while the window is hidden).
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let active = self.active;
        // Volumes shows the volume selected in Browser (read only while it is shown, so
        // browsing there loads nothing).
        let shown = if active == Tab::Segmentation { self.volume.call(|w| w.current_volume()).flatten() } else { None };
        if let Some((catalog, k, label)) = &shown {
            let save_dir = self.volume.call(|w| w.derived_dir_for(&catalog.volumes[*k])).flatten();
            self.segmentation.call(|w| w.show_volume(&catalog.volumes[*k], label, save_dir, ctx));
        }
        // *Hide identifiers* names the images open in Volumes too, whatever is selected here.
        let by = self.volume.live().map(|w| (w.catalog().map_or_else(Weak::new, Arc::downgrade), w.hides_identifiers()));
        let same = matches!((&by, &self.named_by), (Some(a), Some(b)) if a.0.ptr_eq(&b.0) && a.1 == b.1);
        if self.segmentation.call(|w| w.takes_names()) == Some(true) || !same {
            if let (Some(volume), Slot::Live(w)) = (self.volume.live(), &mut self.segmentation) {
                w.name_images(&|name| volume.shown_name(name));
            }
            if let (Some(volume), Slot::Live(w)) = (self.volume.live(), &mut self.viewer) {
                w.name_images(&|name| volume.shown_name(name));
            }
            self.named_by = by;
        }
        // The texts typed at measurements there may hold names as well.
        if let (Some(volume), Slot::Live(w)) = (self.volume.live(), &mut self.segmentation) {
            w.set_name_mask(volume.shown_mask(), volume.hides_identifiers());
        }
        // Images that can be shown over the one in Volumes (its Overlay menu): listed
        // again when asked, when another is shown, when the catalog changes, or when *Hide
        // identifiers* changes how they are labelled.
        let asked = self.segmentation.call(|w| w.wants_overlay_choices()) == Some(true);
        if active == Tab::Segmentation || asked {
            // Showing it in Volumes changed nothing in Browser: no need to ask again.
            let current = if active == Tab::Segmentation { shown } else { self.volume.call(|w| w.current_volume()).flatten() };
            let hide = self.volume.live().is_some_and(|w| w.hides_identifiers());
            let same = match (&current, &self.overlay_key) {
                (Some((c, k, _)), Some(key)) => key.is(c, *k, hide),
                (None, None) => true,
                _ => false,
            };
            if asked || !same {
                self.overlay_key = current.as_ref().map(|(c, k, _)| OverlayKey::new(c, *k, hide));
                let choices = current.and_then(|(c, k, _)| self.volume.call(|w| w.overlay_choices(&c.volumes[k]))).unwrap_or_default();
                self.segmentation.call(|w| w.set_overlay_choices(choices));
            }
        }
        // Images that can be opened as Volumes' second scan (its Two scans menu): every
        // image, the same patient's first, listed when asked.
        if self.segmentation.call(|w| w.wants_scan_choices()) == Some(true) {
            let current = self.volume.call(|w| w.current_volume()).flatten().map(|(_, k, _)| k);
            let choices = self.volume.call(|w| w.scan_choices(current)).unwrap_or_default();
            self.segmentation.call(|w| w.set_scan_choices(choices));
        }
        // The Volumes tab's image, for the image slices in Mesh.
        if active.is_mesh() {
            let source = self.segmentation.call(|w| w.view_for_mesh()).flatten().map(|i| crate::app::slices::SliceSource { volume: i.volume, name: i.name, cursor: i.cursor, window: i.window, placed: i.placed });
            self.mesh.call(|w| w.set_image_source(source));
        }
        // Meshes sent from Mesh become segments in Volumes, which is shown.
        if let Some(meshes) = self.mesh.call(|w| w.take_for_segmentation()).filter(|m| !m.is_empty()) {
            self.segmentation.call(|w| {
                for (name, mesh) in meshes {
                    w.import_mesh(name, mesh, ctx);
                }
            });
            self.active = Tab::Segmentation;
        }
        // Scan 2's placement read from Mesh's meshes goes to Volumes' Two scans, which is
        // shown.
        if let Some((scans, pose)) = self.mesh.call(|w| w.take_placement_for_segmentation()).flatten() {
            self.segmentation.call(|w| w.take_mesh_placement(&scans, pose));
            self.active = Tab::Segmentation;
        }
        self.serve_viewer(ctx);
        // Images saved in Volumes (Mask volume) are listed in Browser.
        if let Some(paths) = self.segmentation.call(|w| w.take_volumes()).filter(|p| !p.is_empty()) {
            self.volume.call(|w| w.add_derived(paths, false, ctx));
        }
        // Meshes made in Volumes go to Mesh, which is shown.
        if let Some((meshes, by_agent)) = self.segmentation.call(|w| w.take_meshes()).filter(|(m, _)| !m.is_empty()) {
            self.mesh.call(|w| w.add_meshes(meshes, by_agent));
            self.active = Tab::Mesh;
        }
        // Sent between Mesh and Assembly (or files opened while Assembly was shown): the tab
        // they went to is shown.
        if let Some(assembly) = self.mesh.call(|w| w.take_show_tab()).flatten() {
            self.active = if assembly { Tab::Assembly } else { Tab::Mesh };
            self.sync_mesh_mode(ctx);
        }
        self.volume.call(|w| w.tick(ctx, active == Tab::Volume));
        self.viewer.call(|w| w.tick(ctx, active == Tab::Viewer));
        self.segmentation.call(|w| w.tick(ctx, active == Tab::Segmentation));
        let volume = &mut self.volume;
        if let Some(tab) = pass_project_work(&mut self.segmentation, &mut self.mesh, &mut || volume.call(|w| w.current_volume()).flatten(), ctx) {
            self.active = tab;
            self.sync_mesh_mode(ctx);
        }
        self.mesh.call(|w| w.tick(ctx, active.is_mesh()));
        // Agents' calls see the tab as it is now, even when no frame is drawn.
        self.sync_mesh_mode(ctx);
        self.serve_agents(ctx);
        self.finish_waits(ctx);
        let volume = &self.volume;
        self.ui_access.tick(ctx, || volume.live().map(|w| w.agent_mask()));
        self.watch_drawing(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.frames += 1;
        // Drawn: whatever waited for a frame gets it now.
        self.want_frame = None;
        self.brought_forward = false;
        // Agents' panel actions, for the widgets about to be drawn.
        let actions = self.ui_access.take_actions();
        if !actions.is_empty() {
            ctx.input_mut(|i| i.events.extend(actions));
        }
        let mut open: Vec<PathBuf> = std::mem::take(&mut self.pending_open);
        #[cfg(target_os = "macos")]
        open.extend(crate::macos_open::take());
        open.extend(ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect::<Vec<_>>()));
        if !open.is_empty() {
            self.open_paths(open, &ctx);
        }
        for tab in Tab::ALL {
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, tab.hotkey())) {
                self.active = tab;
            }
        }
        self.ui_access.private(self.identifiers_hidden().err());
        self.tab_bar(ui);
        self.ui_access.private(self.identifiers_hidden().err());
        self.workspace_ui(ui, frame);
        self.ui_access.private(self.identifiers_hidden().err());
        self.agents.window(&ctx);
        self.ui_access.paint(&ctx);
        polymix_imaging::snapshot::without_tooltips(&ctx);
        self.update_title(&ctx);
        self.run_script(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        if polymix_workspace::scripted() {
            return;
        }
        storage.set_string("shell.tab", self.active.key().to_string());
        self.agents.save(storage);
        self.volume.call(|w| w.save(storage));
        self.viewer.call(|w| w.save(storage));
        self.segmentation.call(|w| w.save(storage));
        self.mesh.call(|w| w.save(storage));
    }

    fn on_exit(&mut self) {
        self.agents.on_exit();
        self.volume.call(|w| w.on_exit());
        self.viewer.call(|w| w.on_exit());
        self.segmentation.call(|w| w.on_exit());
        self.mesh.call(|w| w.on_exit());
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        // The 3D mouse goes to Polymix while its window has the focus, and back to the app
        // in use when it loses it. eframe runs this hook even while the window is covered.
        crate::spacemouse::set_focused(raw_input.focused);
        // 3D mouse buttons held as modifier keys (Preferences → 3D mouse → Buttons), in every
        // tab. Out of focus none counts as held: the driver would not report one let go.
        if !raw_input.focused {
            crate::spacemouse::release_buttons();
        }
        let held = crate::spacemouse::held_modifiers();
        crate::spacemouse::with_held_keys(&mut raw_input.events, &mut self.keyboard_modifiers, held, self.held_modifiers);
        self.held_modifiers = held;
        // Keys 3D mouse buttons press: down this frame, up the next.
        crate::spacemouse::key_events(&mut raw_input.events, &mut self.keys_down, crate::spacemouse::take_keys(), self.keyboard_modifiers | held);
        if !self.keys_down.is_empty() {
            ctx.request_repaint();
        }
        // Only the Mesh and Assembly tabs act on button presses: elsewhere they are not kept
        // for later.
        if !self.active.is_mesh() {
            crate::spacemouse::drop_presses();
        }
        if let Some(script) = &mut self.script {
            for key in script.keys.drain(..) {
                for pressed in [true, false] {
                    raw_input.events.push(egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() });
                }
            }
            if let Some(events) = script.pointer.pop_front() {
                raw_input.events.extend(events);
            }
        }
    }
}

/// Project files hold the work of Volumes beside Mesh's and Assembly's: pass it to the Mesh
/// workspace, which writes and reads them, and an opened project's back. `selected`: the image
/// selected in Browser. Gives the tab to show, when another is to be.
fn pass_project_work(segmentation: &mut Slot<SegmentationWorkspace>, mesh: &mut Slot<MeshWorkspace>, selected: &mut dyn FnMut() -> Option<(Arc<Catalog>, usize, String)>, ctx: &egui::Context) -> Option<Tab> {
    let mut show = None;
    // (First: what a save just done holds is not unsaved when a project is opened below.)
    if let Some(content) = mesh.call(|w| w.take_work_saved()).flatten() {
        segmentation.call(|w| w.work_saved(content));
    }
    // Asked for in Volumes.
    if let Some(r) = segmentation.call(|w| w.take_project_request()).flatten() {
        if mesh.call(|w| w.project_request(r, ctx)).is_none() {
            segmentation.call(|w| w.project_note("The Mesh workspace, which keeps project files, has stopped: restart it in its tab".into(), true));
        }
    }
    // A project was opened: its segmentation is taken up, and shown if there is nothing else in
    // it. (With Volumes stopped it stays with the project.)
    if segmentation.live().is_some() {
        while let Some(work) = mesh.call(|w| w.take_work_to_open()).flatten() {
            let selected = selected();
            let asks = segmentation.call(|w| w.open_work(work.clone(), selected.as_ref().map(|(c, k, _)| &c.volumes[*k]), ctx)) == Some(true);
            if asks || (work.is_some() && mesh.call(|w| w.is_empty()) == Some(true)) {
                show = Some(Tab::Segmentation);
            } else if mesh.call(|w| w.take_show_mesh()) == Some(true) {
                show = Some(Tab::Mesh);
            }
            // Should Volumes stop before the next save, this is its work, or the project's.
            if asks {
                mesh.call(|w| w.segmentation_offered(work));
            } else if work.is_some() {
                mesh.call(|w| w.take_segmentation_work(work));
            }
        }
    }
    if segmentation.call(|w| w.take_not_opened()) == Some(true) {
        mesh.call(|w| w.segmentation_not_opened());
    }
    if let Some(asking) = segmentation.call(|w| w.asking()) {
        mesh.call(|w| w.segmentation_asks(asking));
        if asking && mesh.call(|w| w.take_show_question()) == Some(true) {
            show = Some(Tab::Segmentation);
        }
    }
    // What there is to save, and the work itself when a save waits for it.
    match segmentation.call(|w| w.work_version()) {
        Some(v) => {
            mesh.call(|w| w.segmentation_is_at(v));
            if mesh.call(|w| w.wants_segmentation_work()) == Some(true) {
                if let Some(work) = segmentation.call(|w| w.work()) {
                    mesh.call(|w| w.take_segmentation_work(work));
                }
            }
        }
        None => {
            mesh.call(|w| w.segmentation_stopped());
        }
    }
    for (text, error) in mesh.call(|w| w.take_project_notes()).unwrap_or_default() {
        segmentation.call(|w| w.project_note(text, error));
    }
    show
}

/// The frames of a `pointer:` script step: move to the start, press the buttons one frame
/// apart (as hands do), move to the end, release, and one quiet frame. With `hold` last the
/// buttons stay down (for a screenshot mid-drag) until a `pointer:release,x,y,x,y` step.
fn pointer_frames(arg: &str) -> Option<VecDeque<Vec<egui::Event>>> {
    let mut parts: Vec<&str> = arg.split(',').map(str::trim).collect();
    let hold = parts.last() == Some(&"hold");
    if hold {
        parts.pop();
    }
    if parts.first() == Some(&"release") {
        let n: Vec<f32> = parts[1..].iter().map(|x| x.parse().ok()).collect::<Option<_>>()?;
        let pos = egui::pos2(*n.first()?, *n.get(1)?);
        let up = [egui::PointerButton::Primary, egui::PointerButton::Secondary, egui::PointerButton::Middle].map(|button| egui::Event::PointerButton { pos, button, pressed: false, modifiers: Default::default() });
        return Some(VecDeque::from([up.to_vec(), Vec::new()]));
    }
    let buttons: Vec<egui::PointerButton> = parts.first()?.split('+').map(|b| match b {
        "left" => Some(egui::PointerButton::Primary),
        "right" => Some(egui::PointerButton::Secondary),
        "middle" => Some(egui::PointerButton::Middle),
        _ => None,
    }).collect::<Option<_>>()?;
    let n: Vec<f32> = parts[1..].iter().map(|x| x.parse().ok()).collect::<Option<_>>()?;
    let (a, b) = (egui::pos2(*n.first()?, *n.get(1)?), egui::pos2(*n.get(2)?, *n.get(3)?));
    let steps = n.get(4).map_or(10, |s| *s as usize);
    let button = |button, pos, pressed| egui::Event::PointerButton { pos, button, pressed, modifiers: Default::default() };
    let mut frames = VecDeque::new();
    frames.push_back(vec![egui::Event::PointerMoved(a)]);
    for &bt in &buttons {
        frames.push_back(vec![button(bt, a, true)]);
    }
    for s in 1..=steps {
        frames.push_back(vec![egui::Event::PointerMoved(a.lerp(b, s as f32 / steps as f32))]);
    }
    if !hold {
        frames.push_back(buttons.iter().map(|&bt| button(bt, b, false)).collect());
    }
    frames.push_back(Vec::new());
    Some(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_key_tells_catalogs_volumes_and_masking_apart() {
        let a = Arc::new(Catalog::default());
        let key = OverlayKey::new(&a, 3, false);
        assert!(key.is(&a, 3, false));
        assert!(!key.is(&a, 4, false));
        assert!(!key.is(&a, 3, true), "Hide identifiers relabels the choices");
        // A rescan: equal contents, another catalog.
        assert!(!key.is(&Arc::new(Catalog::default()), 3, false));
        // Catalogs made after the remembered one is dropped never take its address.
        drop(a);
        let later: Vec<Arc<Catalog>> = (0..64).map(|_| Arc::new(Catalog::default())).collect();
        assert!(later.iter().all(|c| !key.is(c, 3, false)));
    }

    /// Both workspaces without a window, with the project work passed between them.
    struct Both {
        segmentation: Slot<SegmentationWorkspace>,
        mesh: Slot<MeshWorkspace>,
        ctx: egui::Context,
        shown: Option<Tab>,
    }

    impl Both {
        fn new() -> Self {
            let (mesh, ctx, _) = crate::app::test_workspace();
            Self { segmentation: Slot::Live(SegmentationWorkspace::new(&ctx, None)), mesh: Slot::Live(mesh), ctx, shown: None }
        }

        /// Frames until both are idle.
        fn settle(&mut self) {
            let ctx = self.ctx.clone();
            let mut quiet = 0;
            for _ in 0..8000 {
                self.segmentation.call(|w| w.tick(&ctx, true));
                self.shown = pass_project_work(&mut self.segmentation, &mut self.mesh, &mut || None, &ctx).or(self.shown);
                self.mesh.call(|w| w.tick(&ctx, false));
                let idle = self.segmentation.live().is_none_or(|w| w.script_idle()) && self.mesh.live().is_none_or(|w| w.script_idle());
                quiet = if idle { quiet + 1 } else { 0 };
                if quiet > 3 {
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            panic!("still busy");
        }

        fn segment(&mut self, image: &mm_volume::model::Volume, name: &str) {
            let ctx = self.ctx.clone();
            self.segmentation.call(|w| w.show_volume(image, "an image", None, &ctx));
            self.settle();
            for step in [format!("seg.add:{name}"), "seg.effect:threshold".into(), "seg.apply".into()] {
                self.segmentation.call(|w| w.script_push(step));
            }
            self.settle();
        }

        /// The segments' names and sizes.
        fn segments(&mut self) -> Vec<(String, u64)> {
            let ctx = self.ctx.clone();
            let Some(AgentReply::Now(Ok(s))) = self.segmentation.call(|w| w.agent_call("segmentation_state", &json!({}), &ctx)) else { return Vec::new() };
            s["segmentation"]["segments"].as_array().into_iter().flatten().map(|s| (s["name"].as_str().unwrap().to_string(), s["voxels"].as_u64().unwrap_or(0))).collect()
        }

        fn ask(&mut self, step: String) {
            self.segmentation.call(|w| w.script_push(step));
            self.settle();
        }

        fn open(&mut self, path: &std::path::Path) {
            let ctx = self.ctx.clone();
            self.mesh.call(|w| w.open(vec![path.to_path_buf()], &ctx));
            self.settle();
        }

        fn objects(&self) -> usize {
            self.mesh.live().map_or(0, |w| w.object_count())
        }
    }

    /// An image file: a bright ball.
    fn image(dir: &std::path::Path) -> mm_volume::model::Volume {
        std::fs::create_dir_all(dir).unwrap();
        let g = mm_volume::geometry::Geometry::from_axes([24, 24, 24, 1], [1.0; 3], [glam::DVec3::X, glam::DVec3::Y, glam::DVec3::Z], glam::DVec3::ZERO);
        let at = |n: usize| glam::DVec3::new((n % 24) as f64, (n / 24 % 24) as f64, (n / 576) as f64);
        let values: Vec<f32> = (0..24 * 24 * 24).map(|n| if at(n).distance(glam::DVec3::splat(12.0)) < 6.0 { 300.0 } else { 10.0 }).collect();
        let path = dir.join("ball.nii");
        mm_volume::write::nifti(&path, mm_volume::write::Data::F32(&values), [24; 3], &g, "", mm_volume::write::Intent::None).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let mm_volume::scan::Found::Volume(v) = mm_volume::scan::classify(&path, size) else { panic!("an image") };
        *v
    }

    #[test]
    fn a_project_saved_in_either_tab_holds_the_work_of_both() {
        let dir = std::env::temp_dir().join(format!("polymix-both-{}", std::process::id()));
        let img = image(&dir);
        let mut a = Both::new();
        a.segment(&img, "sinus");
        let segments = a.segments();
        assert!(segments.len() == 1 && segments[0].1 > 100, "{segments:?}");
        // Segments alone, saved from Volumes: no mesh is needed.
        let alone = dir.join("alone.polymix");
        a.ask(format!("seg.save_project:{}", alone.display()));
        let p = crate::project::load(&alone).unwrap();
        assert!(p.objects.is_empty() && p.segmentation.is_some());
        // With objects in Mesh, from either tab.
        a.mesh.call(|w| w.add_test_cube());
        let (from_seg, from_mesh) = (dir.join("seg.polymix"), dir.join("mesh.polymix"));
        a.ask(format!("seg.save_project:{}", from_seg.display()));
        a.ask("seg.add:another".into());
        let ctx = a.ctx.clone();
        a.mesh.call(|w| w.save_project_for_test(from_mesh.clone(), &ctx)).unwrap().unwrap();
        assert!(!a.mesh.live().unwrap().script_idle(), "a save under way is not idle");
        a.settle();
        for (path, n) in [(&from_seg, 1), (&from_mesh, 2)] {
            let mut b = Both::new();
            b.open(path);
            assert_eq!((b.objects(), b.segments().len()), (1, n), "{}", path.display());
            assert_eq!(b.segments()[0], segments[0]);
            assert_eq!(b.shown, None, "Mesh has objects: it stays shown");
        }
        // Nothing but segments: Volumes is shown.
        let mut b = Both::new();
        b.open(&alone);
        assert_eq!((b.shown, b.segments()), (Some(Tab::Segmentation), segments.clone()));
        // Saved, they are replaced by another project's without asking.
        b.open(&from_mesh);
        assert_eq!(b.segments().len(), 2);
        // Volumes stopped: a save has its work as last taken, not none.
        b.ask(format!("seg.save_project:{}", dir.join("again.polymix").display()));
        b.segmentation.call(|_| panic!("crash test"));
        let after = dir.join("after.polymix");
        b.mesh.call(|w| w.save_project_for_test(after.clone(), &ctx)).unwrap().unwrap();
        b.settle();
        assert!(crate::project::load(&after).unwrap().segmentation.is_some());
        // Started again, it has that work back, and a save still holds it.
        b.segmentation = Slot::Live(SegmentationWorkspace::new(&ctx, None));
        b.settle();
        assert_eq!(b.segments().len(), 2);
        b.mesh.call(|w| w.save_project_for_test(after.clone(), &ctx)).unwrap().unwrap();
        b.settle();
        assert!(crate::project::load(&after).unwrap().segmentation.is_some());
        // So it is when it stops before anything was saved.
        let mut c = Both::new();
        c.open(&from_mesh);
        c.segmentation.call(|_| panic!("crash test"));
        c.mesh.call(|w| w.save_project_for_test(after.clone(), &ctx)).unwrap().unwrap();
        c.settle();
        assert!(crate::project::load(&after).unwrap().segmentation.is_some());
        // Nothing anywhere: nothing is written.
        let mut none = Both::new();
        let path = dir.join("none.polymix");
        none.ask(format!("seg.save_project:{}", path.display()));
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_project_does_not_get_the_segments_of_the_one_before_nor_lose_the_users() {
        let dir = std::env::temp_dir().join(format!("polymix-both-ask-{}", std::process::id()));
        let img = image(&dir);
        let file = |n: &str| dir.join(format!("{n}.polymix"));
        let save = |b: &mut Both, path: &std::path::Path| {
            let ctx = b.ctx.clone();
            let r = b.mesh.call(|w| w.save_project_for_test(path.to_path_buf(), &ctx)).unwrap();
            b.settle();
            r
        };
        let held = |path: &std::path::Path| {
            let mut b = Both::new();
            b.open(path);
            b.segments().into_iter().map(|s| s.0).collect::<Vec<_>>()
        };
        let mut a = Both::new();
        a.mesh.call(|w| w.add_test_cube());
        save(&mut a, &file("meshes")).unwrap();
        a.segment(&img, "theirs");
        save(&mut a, &file("both")).unwrap();
        // What is in the last project is closed with it.
        a.open(&file("meshes"));
        assert!(a.segments().is_empty() && a.shown.is_none());
        save(&mut a, &file("meshes")).unwrap();
        assert!(held(&file("meshes")).is_empty());
        // The user's unsaved segments are asked about, in the tab they are in, whatever is
        // opened and however often; until then the project cannot be saved.
        for (project, before) in [("both", vec!["theirs"]), ("meshes", vec![])] {
            for (answer, after) in [("mine", vec!["mine"]), ("project", before.clone())] {
                let mut b = Both::new();
                b.segment(&img, "mine");
                b.open(&file(project));
                b.open(&file(project));
                assert_eq!((b.shown.take(), b.segments()[0].0.as_str()), (Some(Tab::Segmentation), "mine"));
                assert!(save(&mut b, &file("asked")).is_err() && !file("asked").exists());
                assert_eq!(b.shown, Some(Tab::Segmentation), "the question is shown again");
                b.ask(format!("seg.answer:{answer}"));
                save(&mut b, &file("answered")).unwrap();
                assert_eq!(held(&file("answered")), after, "{project}, {answer}");
            }
        }
        assert_eq!(held(&file("both")), ["theirs"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A second save while the first is written waits for it: the later state is what stays.
    #[test]
    fn saves_close_together_end_in_order() {
        let dir = std::env::temp_dir().join(format!("polymix-both-order-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, other) = (dir.join("a.polymix"), dir.join("b.polymix"));
        let mut a = Both::new();
        let ctx = a.ctx.clone();
        a.mesh.call(|w| w.save_project_for_test(other.clone(), &ctx)).unwrap().unwrap_err();
        a.mesh.call(|w| w.add_test_cube());
        a.mesh.call(|w| w.save_project_for_test(other.clone(), &ctx)).unwrap().unwrap();
        a.settle();
        a.mesh.call(|w| w.add_test_cube());
        a.mesh.call(|w| w.save_project_for_test(path.clone(), &ctx)).unwrap().unwrap();
        a.mesh.call(|w| w.add_test_cube());
        a.mesh.call(|w| w.save_project_for_test(path.clone(), &ctx)).unwrap().unwrap();
        assert!(a.mesh.live().unwrap().waiting_to_save());
        // Another project opened meanwhile comes after the save.
        a.open(&other);
        assert_eq!((crate::project::load(&path).unwrap().objects.len(), a.objects()), (3, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_project_whose_segmentation_cannot_be_read_still_opens_and_is_not_saved_over() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("polymix-both-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.polymix");
        let mut a = Both::new();
        a.mesh.call(|w| w.add_test_cube());
        let ctx = a.ctx.clone();
        a.mesh.call(|w| w.save_project_for_test(good.clone(), &ctx)).unwrap().unwrap();
        a.settle();
        let bad = dir.join("bad.polymix");
        std::fs::copy(&good, &bad).unwrap();
        let mut zip = zip::ZipWriter::new_append(std::fs::OpenOptions::new().read(true).write(true).open(&bad).unwrap()).unwrap();
        zip.start_file("segmentation/work.json", zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(b"{\"version\": 99}").unwrap();
        zip.finish().unwrap();
        let mut b = Both::new();
        b.open(&bad);
        assert_eq!(b.objects(), 1);
        assert!(!b.mesh.live().unwrap().has_project_file(), "Save asks for another file");
        b.open(&good);
        assert!(b.mesh.live().unwrap().has_project_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Files and steps for the tests below. "theirs" is the segment of a project with one cube,
    /// "mine" the user's, in no file.
    struct Desk {
        dir: PathBuf,
        img: mm_volume::model::Volume,
        both: PathBuf,
        meshes: PathBuf,
    }

    impl Desk {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("polymix-desk-{name}-{}", std::process::id()));
            let img = image(&dir);
            let (both, meshes) = (dir.join("both.polymix"), dir.join("meshes.polymix"));
            let mut a = Both::new();
            a.mesh.call(|w| w.add_test_cube());
            a.save_to(&meshes);
            a.segment(&img, "theirs");
            a.save_to(&both);
            Self { dir, img, both, meshes }
        }

        /// The objects and segments in a file.
        fn held(&self, path: &std::path::Path) -> (usize, Vec<String>) {
            let mut b = Both::new();
            b.open(path);
            (b.objects(), b.names())
        }
    }

    impl Drop for Desk {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    impl Both {
        fn save_to(&mut self, path: &std::path::Path) {
            let ctx = self.ctx.clone();
            self.mesh.call(|w| w.save_project_for_test(path.to_path_buf(), &ctx)).unwrap().unwrap();
            self.settle();
        }

        fn save_again(&mut self) -> bool {
            let ctx = self.ctx.clone();
            let saved = self.mesh.call(|w| w.save_again_for_test(&ctx)).unwrap();
            self.settle();
            saved
        }

        fn names(&mut self) -> Vec<String> {
            self.segments().into_iter().map(|s| s.0).collect()
        }

        fn asks(&self) -> bool {
            self.segmentation.live().unwrap().asking()
        }

        fn stop_segmentation(&mut self) {
            self.segmentation.call(|_| panic!("crash test"));
            self.settle();
        }

        fn restart_segmentation(&mut self) {
            self.segmentation = Slot::Live(SegmentationWorkspace::new(&self.ctx, None));
            self.settle();
        }
    }

    #[test]
    fn segmentation_stopping_at_a_projects_question_costs_neither_the_project_nor_the_user() {
        let d = Desk::new("question");
        for (project, theirs) in [(&d.both, vec!["theirs"]), (&d.meshes, vec![])] {
            // Before it was answered.
            let mut b = Both::new();
            b.segment(&d.img, "mine");
            b.open(project);
            assert!(b.asks());
            b.stop_segmentation();
            assert!(b.save_again());
            assert_eq!(d.held(project), (1, theirs.iter().map(|s| s.to_string()).collect()));
            // Started again: the user's work, and the question.
            b.restart_segmentation();
            assert_eq!((b.names(), b.asks()), (vec!["mine".to_string()], true));
            b.ask("seg.answer:project".into());
            assert_eq!(b.names(), theirs);
            // After it was.
            b.stop_segmentation();
            assert!(b.save_again());
            assert_eq!(d.held(project).1, theirs);
        }
        // Opened while it has stopped, a project comes after the user's work too.
        for project in [&d.both, &d.meshes] {
            let mut b = Both::new();
            b.segment(&d.img, "mine");
            b.save_to(&d.dir.join("first.polymix"));
            b.ask("seg.add:mine too".into());
            let ctx = b.ctx.clone();
            // (An autosave takes the work.)
            b.mesh.call(|w| w.autosave_for_test(d.dir.join("auto.polymix"), 1));
            for _ in 0..3 {
                let _ = ctx.run_ui(Default::default(), |_| {});
                b.settle();
            }
            b.stop_segmentation();
            b.open(project);
            b.restart_segmentation();
            assert_eq!((b.names(), b.asks()), (vec!["mine".to_string(), "mine too".into()], true));
        }
    }

    #[test]
    fn undoing_the_opening_of_a_project_lets_go_of_its_file() {
        let d = Desk::new("undo");
        let mut b = Both::new();
        b.mesh.call(|w| w.add_test_cube());
        b.mesh.call(|w| w.add_test_cube());
        b.save_to(&d.dir.join("two.polymix"));
        b.open(&d.both);
        let ctx = b.ctx.clone();
        b.mesh.call(|w| w.undo_for_test(&ctx));
        assert_eq!(b.objects(), 2);
        assert!(!b.save_again(), "Save asks for a file");
        assert_eq!(d.held(&d.both), (1, vec!["theirs".into()]));
    }

    #[test]
    fn work_recovered_with_the_mesh_tab_does_not_replace_what_is_open_unasked() {
        let d = Desk::new("recovered");
        for (auto, asks) in [(&d.meshes, false), (&d.both, true)] {
            let mut b = Both::new();
            b.segment(&d.img, "mine");
            b.ask(format!("seg.save:{}", d.dir.join("mine.seg.nrrd").display()));
            b.mesh.call(|_| panic!("crash test"));
            let (mut mesh, _, _) = crate::app::test_workspace();
            mesh.autosave_for_test(auto.clone(), 0);
            b.mesh = Slot::Live(mesh);
            b.settle();
            b.open(auto);
            assert_eq!((b.objects(), b.names(), b.asks()), (1, vec!["mine".to_string()], asks));
        }
    }

    #[test]
    fn work_just_saved_is_not_asked_about() {
        let d = Desk::new("saved");
        let mut b = Both::new();
        let ctx = b.ctx.clone();
        b.segment(&d.img, "mine");
        // A project opened while the save is still being written.
        b.mesh.call(|w| w.save_project_for_test(d.dir.join("s.polymix"), &ctx)).unwrap().unwrap();
        b.open(&d.both);
        assert_eq!((b.asks(), b.names()), (false, vec!["theirs".to_string()]));
        assert_eq!(d.held(&d.dir.join("s.polymix")).1, ["mine"]);
    }
}

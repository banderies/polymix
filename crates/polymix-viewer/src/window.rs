//! One window of the grid, and the images the windows show.

use crate::link::{self, Went};
use crate::space::Space;
use glam::{DMat4, DVec3};
use mm_volume::load::{shared, LoadedVolume};
use mm_volume::slice::Plane;
use polymix_imaging::image_ref::{ImageKey, ImageRef};
use polymix_imaging::{ColourMap, Fusion, SliceView, ViewState};
use polymix_workspace::jobs::{with_progress, Job};
use std::sync::Arc;

/// Largest image shown (voxels, 4 bytes each), as in Volumes.
const MAX_VOXELS: usize = 400_000_000;
/// Images read at the same time.
const JOBS: usize = 2;

/// An image that some window shows.
pub struct Open {
    pub image: ImageRef,
    pub key: ImageKey,
    pub loaded: Option<Arc<LoadedVolume>>,
    loading: Option<Job<Arc<LoadedVolume>>>,
    pub error: Option<String>,
}

/// The images shown, each read once however many windows show it.
#[derive(Default)]
pub struct Images(Vec<Open>);

impl Images {
    pub fn get(&self, k: &ImageKey) -> Option<&Open> {
        self.0.iter().find(|o| o.key == *k)
    }

    pub fn volume(&self, k: &ImageKey) -> Option<Arc<LoadedVolume>> {
        self.get(k)?.loaded.clone()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Open> {
        self.0.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Open> {
        self.0.iter_mut()
    }

    pub fn add(&mut self, image: ImageRef) -> ImageKey {
        let key = image.key();
        if self.get(&key).is_none() {
            self.0.push(Open { image: ImageRef { from: None, ..image }, key: key.clone(), loaded: None, loading: None, error: None });
        }
        key
    }

    /// An image read already (tests have no files).
    #[cfg(test)]
    pub fn add_read(&mut self, image: ImageRef, v: LoadedVolume) {
        let key = self.add(image);
        self.0.iter_mut().filter(|o| o.key == key).for_each(|o| o.loaded = Some(Arc::new(v.clone())));
    }

    pub fn keep(&mut self, used: &dyn Fn(&ImageKey) -> bool) {
        self.0.retain(|o| used(&o.key));
    }

    /// Take in what was read, and read what waits (those `first` says before the others).
    pub fn tick(&mut self, ctx: &egui::Context, first: &dyn Fn(&ImageKey) -> bool) {
        for o in &mut self.0 {
            match o.loading.as_ref().and_then(|j| j.poll()) {
                Some(Ok(v)) => (o.loaded, o.loading) = (Some(v), None),
                Some(Err(e)) => (o.error, o.loading) = (Some(format!("{e:#}")), None),
                None => {}
            }
        }
        while self.0.iter().filter(|o| o.loading.is_some()).count() < JOBS {
            let waits = |o: &&mut Open| o.loaded.is_none() && o.loading.is_none() && o.error.is_none();
            let Some(o) = self.0.iter_mut().filter(waits).min_by_key(|o| !first(&o.key)) else { break };
            let v = o.image.volume.clone();
            o.loading = Some(Job::spawn("Loading image", ctx.clone(), move |progress| with_progress(progress, 0.0, 1.0, |p| shared(&v, 0, MAX_VOXELS, p))));
        }
    }

    pub fn busy(&self) -> bool {
        self.0.iter().any(|o| o.loaded.is_none() && o.error.is_none())
    }

    /// How far image `k` is read, while it is.
    pub fn progress(&self, k: &ImageKey) -> Option<f32> {
        let o = self.get(k)?;
        (o.loaded.is_none() && o.error.is_none()).then(|| o.loading.as_ref().map_or(0.0, |j| j.progress()))
    }

    pub fn bytes(&self) -> usize {
        self.0.iter().filter_map(|o| o.loaded.as_ref()).map(|v| v.values.len() * 4).sum()
    }
}

pub struct Window {
    pub image: Option<ImageKey>,
    /// The image laid over it.
    pub over: Option<ImageKey>,
    pub plane: Plane,
    pub view: SliceView,
    /// Once its image is read.
    pub state: Option<ViewState>,
    pub linked: bool,
    /// How far from the shared point it is held (room, mm).
    pub apart: DVec3,
    /// Where its image lay when its cursor was last worked out.
    placed: Option<DMat4>,
    /// Where it was drawn last.
    pub rect: egui::Rect,
    /// Wheel not yet turned into whole slices (⇧ held).
    pub rest: f32,
    /// To be looked at as the others are, once it can be.
    pub join_sight: bool,
}

impl Default for Window {
    fn default() -> Self {
        Self { image: None, over: None, plane: Plane::Axial, view: SliceView::new(Plane::Axial), state: None, linked: true, apart: DVec3::ZERO, placed: None, rect: egui::Rect::NOTHING, rest: 0.0, join_sight: false }
    }
}

impl Window {
    pub fn show(&mut self, image: ImageKey, plane: Plane) {
        // (Linked again: a new image is wanted where the others are.)
        *self = Self { image: Some(image), rect: self.rect, join_sight: true, ..Self::default() };
        self.turn_to(plane);
    }

    pub fn empty(&mut self) {
        *self = Self { rect: self.rect, ..Self::default() };
    }

    pub fn turn_to(&mut self, plane: Plane) {
        if self.view.plane != plane {
            self.view = SliceView::new(plane);
        }
        (self.plane, self.join_sight) = (plane, true);
    }

    pub fn shows(&self, k: &ImageKey) -> bool {
        self.image.as_ref() == Some(k) || self.over.as_ref() == Some(k)
    }

    pub fn uncover(&mut self) {
        self.over = None;
        if let Some(s) = &mut self.state {
            s.fusion = None;
        }
    }

    /// Its image, where that lies, once it is read.
    pub fn placed_image(&self, images: &Images, space: &Space) -> Option<(Arc<LoadedVolume>, DMat4)> {
        let k = self.image.as_ref()?;
        Some((images.volume(k)?, space.pose(k)))
    }

    /// Before it is drawn: its state, once its image is read; its cursor, if that lies elsewhere
    /// now; and the image over it, as the two lie. `point`: what linked windows share (set by the
    /// first image that is read).
    pub fn prepare(&mut self, images: &Images, space: &Space, point: &mut Option<DVec3>) {
        let Some((vol, pose)) = self.placed_image(images, space) else { return };
        let state = self.state.get_or_insert_with(|| ViewState::new(&vol));
        if self.placed != Some(pose) {
            let p = *point.get_or_insert_with(|| link::to_room(&vol, pose).transform_point3(state.cursor));
            if self.linked {
                state.cursor = link::follow(&vol, pose, self.plane, state.cursor, p + self.apart, Went::Clicked);
            }
            self.placed = Some(pose);
        }
        let Some(k) = &self.over else { return };
        let Some((open, second)) = images.get(k).and_then(|o| Some((o, o.loaded.clone()?))) else { return };
        let to_voxel = link::to_room(&second, space.pose(k)).inverse() * link::to_room(&vol, pose);
        let f = state.fusion.get_or_insert_with(|| Fusion::placed(open.image.label.clone(), second, to_voxel, ColourMap::Grey));
        if let Some(p) = &mut f.placed {
            p.to_voxel = to_voxel;
        }
        if f.name != open.image.label {
            f.name = open.image.label.clone();
        }
    }

    /// Go where the shared point went.
    pub fn go(&mut self, images: &Images, space: &Space, point: DVec3, went: Went) {
        let Some((vol, pose)) = self.placed_image(images, space) else { return };
        if let Some(s) = self.state.as_mut().filter(|_| self.linked) {
            s.cursor = link::follow(&vol, pose, self.plane, s.cursor, point + self.apart, went);
        }
    }

    /// The point of the room its crosshair is at.
    pub fn at(&self, images: &Images, space: &Space) -> Option<DVec3> {
        let (vol, pose) = self.placed_image(images, space)?;
        Some(link::to_room(&vol, pose).transform_point3(self.state.as_ref()?.cursor))
    }

    /// The plane it shows: a point of it and its normal (room).
    pub fn slice(&self, images: &Images, space: &Space) -> Option<(DVec3, DVec3)> {
        let (vol, pose) = self.placed_image(images, space)?;
        Some((link::to_room(&vol, pose).transform_point3(self.state.as_ref()?.cursor.round()), link::normal(&vol, pose, self.plane)))
    }
}

//! An image of the Browser's catalog as it is handed to another workspace: dragged from the
//! study browser into a window, or hung there with the rest of its study.

use mm_volume::model::Volume;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// An image to show, and what is said of it. While it is dragged it is egui's drag payload.
#[derive(Clone, Debug)]
pub struct ImageRef {
    pub volume: Arc<Volume>,
    /// Its name, masked as *Hide identifiers* is set.
    pub label: String,
    /// Where images and transforms made from it are saved.
    pub save_dir: Option<PathBuf>,
    /// The window it is dragged out of (the two then change places).
    pub from: Option<usize>,
}

impl ImageRef {
    /// What tells one image of the catalog from another, also after a rescan.
    pub fn key(&self) -> ImageKey {
        ImageKey::of(&self.volume)
    }
}

/// An image, by its first file and its name (a file or series can hold several).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImageKey(PathBuf, String);

impl ImageKey {
    pub fn of(v: &Volume) -> Self {
        Self(v.files.first().cloned().unwrap_or_default(), v.name.clone())
    }

    pub fn file(&self) -> &Path {
        &self.0
    }

    pub fn is(&self, v: &Volume) -> bool {
        self.1 == v.name && v.files.first().map_or(self.0.as_os_str().is_empty(), |f| *f == self.0)
    }
}

/// What the study browser marks: the images in the windows, and those shown before.
#[derive(Clone, Debug, Default)]
pub struct Marks {
    /// In the active window.
    pub active: Vec<ImageKey>,
    pub shown: Vec<ImageKey>,
    pub seen: HashSet<ImageKey>,
}

/// A study to hang: its images in the order of their series.
#[derive(Clone, Debug, Default)]
pub struct StudyRef {
    /// `YYYYMMDD` and `HHMMSS`, as DICOM writes them (empty: not known).
    pub date: String,
    pub time: String,
    pub description: String,
    pub images: Vec<ImageRef>,
}

/// A header field of `v` ("Series", "Modality"), or nothing.
pub fn header<'a>(v: &'a Volume, group: &str, name: &str) -> &'a str {
    v.fields.iter().find(|f| f.group == group && f.name == name).map_or("", |f| f.value.as_str())
}

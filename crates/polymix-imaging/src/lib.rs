//! Image views shared by the Browser and Volumes workspaces: the mouse controls every
//! image view uses ([`nav`]), one plane of a volume ([`slice_view`]), the 3D view
//! ([`render3d`]), the histogram shown while the window / level is dragged ([`histogram`]),
//! colour maps, slabs, a second image over the first and layouts ([`layers`]), and rulers,
//! angles and regions measured in the slice views ([`measure`]), and planes turned away from
//! the voxel grid ([`oblique`]), moved and turned by lines in the views ([`mpr`]), and an image
//! read along a vessel ([`strip`]). Pictures of the views are taken by [`snapshot`].

pub mod crop3d;
pub mod histogram;
pub mod image_ref;
pub mod layers;
pub mod measure;
pub mod mpr;
pub mod nav;
pub mod oblique;
pub mod pick3d;
pub mod planes3d;
pub mod profile;
pub mod slice_view;
pub mod snapshot;
pub mod render3d;
pub mod strip;

pub use layers::{ColourMap, Compare, Fusion, Layout, Slab, SlabMode};
pub use measure::{MeasureTool, Measurement, Measurements};
pub use nav::{drag_window, DragPhase, Nav, NavEvents, ToolDrag};
pub use crop3d::{Crop3d, CropBox, Cut};
pub use pick3d::{Hit, Picked};
pub use render3d::{Mode3d, Over, VolumeView3d};
pub use slice_view::{plane_colour, LabelOverlay, SliceOptions, SliceResponse, OtherGrid, Sight, SliceView, ViewMap, ViewState, PLANES, grid_frames, step_beside, step_slices, take_wheel};
pub use strip::{StripGrid, StripImage, StripMap, StripResponse, StripView, Track, VesselGeom};

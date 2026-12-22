//! Image preparation for Polymix (no GUI): image → image operations done before segmenting.
//! Images are `LoadedVolume`s; see [`image`] for the conventions every operation follows.

mod fft;
pub mod denoise;
pub mod filter;
pub mod grid;
pub mod image;
pub mod intensity;
pub mod n4;
pub mod pc;
pub mod register;
pub mod register_images;
pub mod register_segments;
pub mod resample;
pub mod slab;
pub mod time;
pub mod vessel;

pub use image::{no_progress, Progress};
pub use n4::{auto_mask, n4, N4Output, N4Params};
pub use register::{affine_from_params, params_of_affine, read_itk_transform, register, write_itk_transform, Metric, Motion, RegisterParams, Registration};
pub use register_images::{ImageFit, ImagePair, ImageParams, Measure, Rival};
pub use register_segments::{register_segments, surface_fit, ScanSegment, SegmentParams, SegmentRegistration, SurfaceFit};
pub use resample::{resample_onto, resample_to_spacing, Interpolation, Transform};

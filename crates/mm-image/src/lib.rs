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
pub mod resample;
pub mod slab;
pub mod time;
pub mod vessel;

pub use image::{no_progress, Progress};
pub use n4::{auto_mask, n4, N4Output, N4Params};
pub use register::{read_itk_transform, register, write_itk_transform, Metric, Motion, RegisterParams, Registration};
pub use resample::{resample_onto, resample_to_spacing, Interpolation, Transform};

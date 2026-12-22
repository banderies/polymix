//! Modeling edits for Polymix (the Meshmixer "Edit" menu):
//!
//! * [`cut`] — plane cut (keep above / below / slice) with flat or remeshed caps, and the
//!   *local* plane cut that trims a single vessel branch, plus intersection-curve previews.
//! * [`vessel`] — estimate a vessel's local axis/cross-section from a click
//!   ([`vessel::suggest_cut_plane`]).
//! * [`flow`] — flow extensions: extrude a boundary loop straight out (optionally blending
//!   to a circular cross-section) and cap it.
//! * [`cap`] — planar capping of boundary loops, including nested loops (polygons with holes).
//! * [`extrude`] — extrude / offset a face selection, naive whole-surface offset.
//! * [`region`] — discard / separate / duplicate / flip a face selection.
//! * [`boolean`] — exact mesh booleans (union / difference / intersection).
//! * [`mod@mirror`], [`mod@bridge`] (bridge spans, join loops), [`mod@loft`] (tube between two
//!   openings with G0 / G1 ends), [`smooth`] (smooth boundary),
//!   [`transform`] (affine transforms, drop to ground, principal-axis alignment).
//! * [`pad`] — a flat-topped pad standing off a surface (for a contact microphone).
//! * [`stand`] — a base under an object and legs holding it up (to display a printed model).
//! * [`mate`] — mating features for posing kit parts (balls, sockets, pins, holes, flat faces
//!   recognized from a click) and the move that seats one part's feature on another's.
//! * [`stent`] — virtual stenting: place a bare or covered stent between two vessel
//!   cross-sections and reshape the vessel around it.
//!
//! Every operation edits an [`mm_core::Mesh`] in place and keeps a manifold,
//! consistently oriented input manifold and consistently oriented.

mod triangulate;
mod util;

pub mod boolean;
pub mod brush_alpha;
pub mod bridge;
pub mod cap;
pub mod complex;
pub mod cut;
pub mod extrude;
pub mod face_groups;
pub mod fit;
pub mod flow;
pub mod hair;
pub mod label;
pub mod loft;
pub mod mate;
pub mod mirror;
pub mod part;
pub mod region;
pub mod register_curves;
pub mod smooth;
pub mod soft;
pub mod stamp;
pub mod pad;
pub mod pairs;
pub mod stand;
pub mod stencil;
pub mod thicken;
pub mod stent;
pub mod stent_struts;
pub mod target;
pub mod transform;
pub mod tube;
pub mod uv;
pub mod uv_edit;
pub mod uv_project;
pub mod vessel;

pub use brush_alpha::{AlphaImage, AlphaMap, DabFrame, Pattern, ScreenMap, ScreenStencil, Spacer};
pub use boolean::{mesh_boolean, BooleanOp, BooleanResult};
pub use bridge::{bridge, join_loops, BridgeParams, BridgeResult};
pub use cap::{cap_planar_loops, CapResult};
pub use complex::{
    complex_cells, convex_decomposition, filter_complex, generate_complex, generate_complex_cells, CellFilter, ComplexCell, ComplexInfo, ConvexParams, FilterGroups,
    FilterResult,
};
pub use cut::{
    local_intersection_curves, local_plane_cut, local_plane_cut_with, nearest_intersection_curve, plane_cut, plane_intersection_curves, CutFill,
    IntersectionCurve, KeepSide, LocalCutResult, PlaneCutParams, PlaneCutResult, Side,
};
pub use face_groups::{generate_face_groups, FaceGroupMode};
pub use fit::{convex_hull, fit_cylinder, fit_primitive, CylinderFit, FitResult, PrimitiveFrame, PrimitiveType};
pub use extrude::{
    extract_solid, extrude_selection, offset_selection, offset_selection_exact, offset_selection_with, offset_surface, ExtrudeDirection, ExtrudeParams, ExtrudeResult,
};
pub use hair::{hair_curves, hair_mesh, HairParams};
pub use loft::{loft, loft_guided, AxisGuide, EndContinuity, EndDirection, LoftEnd, LoftParams, LoftShape};
pub use flow::{extrude_boundary_loop, Barb, ExtensionLength, FlowExtensionParams, FlowExtensionResult, Length};
pub use mirror::{mirror, mirror_with_tolerance, MirrorResult};
pub use part::{builtin_parts, drop_open_part, place_part, DropResult, Part, PartKind, Placement};
pub use region::{discard, duplicate, flip_normals, separate};
pub use register_curves::{doubts as curve_doubts, no_doubts as no_curve_doubts, register_curves, CurveFit, CurveParams};
pub use smooth::smooth_boundary;
pub use soft::{soft_deform, soft_region, warp, Continuity, SoftKind, SoftRegion};
pub use stamp::{stamp_polygon, StampFrame, StampResult, Stencil};
pub use label::{apply_label, label_loops, label_mesh, plan_label, LabelParams, LabelPlan, LabelPose, LabelRelief};
pub use pad::{pad_mesh, plan_pad, PadParams, PadPlan, PadRect};
pub use stand::{base_mesh, default_foot, join_stand, leg_mesh, plan_leg, BaseFrame, BaseParams, BaseShape, LegParams, LegPlan};
pub use stencil::{icon_stencils, shape_stencils, stamp_loops, text_stencil, validate_loops, LoopsStampResult, StencilShape};
pub use stent::{apply_stent, place_stent, StentParams, StentPlacement, StentReport, StentSection, StentWall, StrutReport, VesselPath};
pub use stent_struts::{StentTexture, StrutPattern};
pub use thicken::{thicken, Opening, ThickenParams, ThickenResult, ThickenSide};
pub use target::{attract_to_target, icp_align, project_to_target, AttractParams, IcpParams, IcpResult};
pub use tube::{add_tube, tube_mesh, tube_path, TubeEnd, TubeParams, TubePath};
pub use uv::{unwrap, Packing, UnwrapElements, UnwrapParams, UnwrapType, UvLayout};
pub use uv_edit::{uv_islands, UvIslands};
pub use uv_project::{project_uvs, Projection, ProjectionAxis, SetUvParams};
pub use transform::{align_to_principal_axes, center_on_origin, drop_to_ground, transform_mesh};
pub use vessel::{estimate_vessel_cross_section, suggest_cut_plane, VesselCrossSection};

use mm_core::MeshError;

/// Errors reported by edit operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum EditError {
    /// No (live) triangles were selected.
    #[error("the selection is empty")]
    EmptySelection,
    /// The given vertices do not form a boundary loop / span.
    #[error("invalid boundary loop: {0}")]
    InvalidLoop(String),
    /// A parameter is out of range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// The plane misses the mesh.
    #[error("the plane does not intersect the mesh")]
    NoIntersection,
    /// A local cut curve that does not split the surface (e.g. around a handle).
    #[error("the chosen cut curve does not separate the surface into two pieces")]
    CurveDoesNotSeparate,
    /// A low-level mesh edit failed.
    #[error("mesh operation failed: {0}")]
    Mesh(#[from] MeshError),
    /// Any other failure.
    #[error("{0}")]
    Failed(String),
}

/// Result type of edit operations.
pub type EditResult<T> = Result<T, EditError>;

#[cfg(test)]
mod tests;

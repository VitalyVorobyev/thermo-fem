//! Reference elements, quadrature rules and the mapping to physical space.
//!
//! Node order is VTK's. Theory and the choice of rules: book chapter "Elements and quadrature".

mod geometry;
pub mod quadrature;
mod shape;

pub(crate) use geometry::check_everywhere;
pub use geometry::{GeometryError, SurfaceMap, VolumeMap, map_surface, map_volume};
pub(crate) use shape::TET_EDGES;
pub use shape::{ReferenceElement, TET4_FACES, TET10_FACES, Tet4, Tet10, Tri3, Tri6};

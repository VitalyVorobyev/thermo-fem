//! File formats for `thermo-fem`: meshes, problem definitions and results.

mod msh;

pub use msh::{Location, MshError, parse_msh, read_msh};

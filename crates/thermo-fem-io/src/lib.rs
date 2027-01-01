//! File formats for `thermo-fem`: meshes, problem definitions and results.

mod mechanical;
mod msh;
mod nodal;
mod problem;
mod report;
mod vtu;

pub use mechanical::MechanicalLoads;
pub use msh::{Location, MshError, parse_msh, read_msh};
pub use nodal::{NodalError, NodalRecord, NodalWriter, format_nodal, nodal_rows, parse_nodal, read_nodal};
pub use problem::{Course, LoadCase, Problem, ProblemError, Transient, parse_problem, read_problem};
pub use report::{Deformation, OutputReport, Report};
pub use vtu::{Field, FieldValues, VtuError, write_collection, write_vtu};

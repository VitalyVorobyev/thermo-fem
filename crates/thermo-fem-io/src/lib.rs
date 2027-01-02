//! File formats for [`thermo_fem`]: meshes, problem definitions and results.
//!
//! - [`read_msh`] reads meshes of Gmsh.
//! - [`read_problem`] reads a problem file, whose format is described there. [`Problem::read_mesh`] reads the mesh that belongs to it.
//! - [`write_vtu`] and [`write_collection`] write results for ParaView, [`NodalWriter`] and [`read_nodal`] handle [nodal results as CSV](NodalRecord), and [`Report`] is the summary that the
//!   command-line program writes.
//!
//! The [book](https://vitalyvorobyev.github.io/thermo-fem/embedding.html) has complete examples.

mod description;
mod mechanical;
mod msh;
mod nodal;
mod problem;
mod property;
mod report;
mod vtu;

pub use mechanical::MechanicalLoads;
pub use msh::{Location, MshError, parse_msh, parse_msh_data, read_msh, read_msh_data};
pub use nodal::{NodalError, NodalRecord, NodalWriter, format_nodal, nodal_rows, parse_nodal, read_nodal};
pub use problem::{Course, LoadCase, Problem, ProblemError, Transient, parse_problem, read_problem};
pub use report::{Deformation, OutputReport, Report};
pub use vtu::{Field, FieldValues, VtuError, write_collection, write_vtu};

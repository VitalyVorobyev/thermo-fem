//! Benchmarks and cross-checks for `thermo-fem`.
//!
//! Case inputs live in `cases/`, committed reference data in `reference/`.

pub mod elastic_ties;
pub mod elasticity;
pub mod exact;
pub mod meshes;
pub mod quadrature;
pub mod ties;

/// The code in the README compiles.
#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
mod readme {}

use std::path::{Path, PathBuf};

use thermo_fem_io::{NodalError, NodalRecord};

/// Path of a committed reference file.
pub fn reference_path(case: &str, file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("reference").join(case).join(file)
}

/// Reads the committed `nodal.csv` of a case. Steady results use the solver's step time.
///
/// # Errors
/// If the file is missing or damaged.
pub fn read_nodal(case: &str) -> Result<Vec<NodalRecord>, NodalError> {
    thermo_fem_io::read_nodal(reference_path(case, "nodal.csv"))
}

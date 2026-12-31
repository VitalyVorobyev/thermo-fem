//! Finite element solver for heat conduction and one-way coupled linear
//! thermo-elasticity on tetrahedral meshes.
//!
//! All quantities are in SI units and temperatures are absolute (kelvin).

pub mod assembly;
pub mod element;
pub mod material;
pub mod mesh;

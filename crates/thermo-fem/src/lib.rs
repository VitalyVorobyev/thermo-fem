//! Finite element solver for heat conduction and one-way coupled linear
//! thermo-elasticity on tetrahedral meshes.
//!
//! All quantities are in SI units and temperatures are absolute (kelvin).

pub mod assembly;
pub mod constraint;
pub mod elastic;
pub mod element;
mod integrate;
pub mod linsolve;
pub mod material;
pub mod mesh;
pub mod recover;
pub mod surface;
pub mod thermal;

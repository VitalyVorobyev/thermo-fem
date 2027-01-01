//! Finite element solver for heat conduction and one-way coupled linear
//! thermo-elasticity on tetrahedral meshes.
//!
//! All quantities are in SI units and temperatures are absolute (kelvin).
//!
//! Most programs need only [`mesh`], [`material`], [`thermal`], [`elastic`], [`recover`] and [`surface`], and a solver from [`linsolve`]. The
//! modules [`assembly`] and [`element`] and the traits in [`linsolve`] are for solvers and evaluations of your own. They change more often between versions.

pub mod assembly;
mod constraint;
pub mod elastic;
pub mod element;
mod integrate;
pub mod linsolve;
pub mod material;
pub mod mesh;
pub mod recover;
pub mod surface;
pub mod thermal;

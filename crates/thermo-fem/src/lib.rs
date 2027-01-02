//! Finite element solver for heat conduction and one-way coupled linear
//! thermo-elasticity on tetrahedral meshes.
//!
//! All quantities are in SI units and temperatures are absolute (kelvin). Meshes are made elsewhere: the crate `thermo-fem-io` reads those of Gmsh, and
//! problem files. The [book](https://vitalyvorobyev.github.io/thermo-fem/) has a guide for embedding the library, the theory and the verification.
//!
//! # Example
//! A block of a single element stands on a base at 20 °C, and 50 W/m² enter through one side:
//!
//! ```
//! use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Support};
//! use thermo_fem::linsolve::SparseCholesky;
//! use thermo_fem::material::{Conductivity, Elasticity, Expansion};
//! use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
//! use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mesh = Mesh::new(MeshData {
//!     nodes: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], // m
//!     node_tags: vec![1, 2, 3, 4],
//!     elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
//!     element_tags: vec![1],
//!     regions: vec![("block".into(), vec![0])],
//!     surfaces: vec![
//!         ("base".into(), Triangles::Tri3(vec![[0, 1, 2]])),
//!         ("side".into(), Triangles::Tri3(vec![[0, 1, 3]])),
//!     ],
//!     node_sets: vec![],
//! })?;
//!
//! // First the temperature.
//! let model = ConductionModel {
//!     conductivities: [("block".into(), Conductivity::isotropic(167.0)?)].into(), // W/(m K)
//!     prescribed: ["base".into()].into(),
//!     ..Default::default()
//! };
//! let conduction = SteadyConduction::new(&mesh, &model, &SparseCholesky)?;
//! let temperature = conduction.solve(&ThermalLoads {
//!     temperatures: [("base".into(), Value::Uniform(293.15))].into(), // K
//!     fluxes: [("side".into(), Value::Uniform(50.0))].into(),         // W/m²
//!     ..Default::default()
//! })?;
//! // All heat leaves through the base: 50 W/m² on 50 cm².
//! assert!((temperature.heat.prescribed["base"] + 0.25).abs() < 1e-12);
//!
//! // Then the deformation that it causes.
//! let model = ElasticModel {
//!     elasticities: [("block".into(), Elasticity::isotropic(69e9, 0.33)?)].into(), // Pa
//!     expansions: [("block".into(), Expansion::isotropic(23.6e-6)?)].into(),       // 1/K
//!     stress_free_temperatures: [("block".into(), 293.15)].into(),
//!     supports: [("base".into(), Support::fixed())].into(),
//!     ..Default::default()
//! };
//! let elastic = Elastostatics::new(&mesh, &model, &SparseCholesky)?;
//! let displacement =
//!     elastic.solve(&ElasticLoads { temperature: Some(&temperature.values), ..Default::default() })?;
//! assert!(displacement.values[3][2] > 0.0); // the top rises
//! # Ok(())
//! # }
//! ```
//!
//! # Modules
//! Most programs need only [`mesh`], [`material`], [`thermal`], [`elastic`], [`recover`] and [`surface`], and a solver from [`linsolve`]. [`enclosure`] describes surfaces that radiate to each other. The
//! modules [`assembly`] and [`element`] and the traits in [`linsolve`] are for solvers and evaluations of your own. They change more often between versions.

pub mod assembly;
mod constraint;
pub mod elastic;
pub mod element;
pub mod enclosure;
mod integrate;
pub mod linsolve;
pub mod material;
pub mod mesh;
pub mod recover;
pub mod surface;
mod table;
pub mod thermal;

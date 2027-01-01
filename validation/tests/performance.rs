//! Size of the factor of large problems, which decides about their memory and time (book chapter "Linear solvers").

#![allow(clippy::print_stdout, reason = "measured sizes, shown with --nocapture")]

use std::sync::atomic::{AtomicUsize, Ordering};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{ElasticModel, Elastostatics};
use thermo_fem::linsolve::{Analysis, LinearSolver, SolveError, SparseCholesky, Structure};
use thermo_fem::mesh::Mesh;
use thermo_fem_io::read_msh;
use validation::elasticity::{IDENTITY, Material, along, named};
use validation::meshes::{Degree, block};
use validation::reference_path;

/// Analyses a matrix but does not factorize it.
#[derive(Default)]
struct Predict {
    unknowns: AtomicUsize,
    bytes: AtomicUsize,
}

impl LinearSolver for Predict {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        let bytes = SparseCholesky.analyse(matrix, structure)?.factor_bytes();
        self.unknowns.store(matrix.size(), Ordering::Relaxed);
        self.bytes.store(bytes, Ordering::Relaxed);
        Err(SolveError::OutOfMemory { bytes })
    }
}

/// Predicted number of unknowns and bytes of the factor for elasticity in all regions with one surface held.
fn predicted(mesh: &Mesh, held: &'static str) -> (usize, usize) {
    let steel = || Material::isotropic(200e9, 0.3).elasticity();
    let model = ElasticModel {
        elasticities: mesh.regions().iter().map(|region| (region.name().to_owned(), steel())).collect(),
        supports: named([(held, along(&IDENTITY))]),
        ..Default::default()
    };
    let solver = Predict::default();
    assert!(Elastostatics::new(mesh, &model, &solver).is_err(), "nothing is factorized");
    (solver.unknowns.into_inner(), solver.bytes.into_inner())
}

/// The limits are 5 % above the sizes measured when the order of elimination was chosen, so that a worse order is noticed. For the cube and the plate, a prototype of
/// nested dissection with faer reached 2.5 GB and 1.8 GB (214 000 unknowns), and minimum degree needs 4.6 GB for the cube. For the bar, minimum degree is better.
#[test]
fn factors_of_blocks_are_small() {
    for (cells, size) in [([20, 20, 20], 2.29e9), ([42, 42, 5], 1.47e9), ([2, 2, 200], 28.8e6)] {
        for distortion in [0.0, 0.1] {
            let length = cells.map(|n| 0.01 * n as f64);
            let mesh = Mesh::new(block(Degree::Quadratic, length, cells, distortion)).expect("valid mesh");
            let (unknowns, bytes) = predicted(&mesh, "z0");
            println!(
                "{cells:?} cells, distortion {distortion}: {unknowns} unknowns, {:.1} MB",
                bytes as f64 * 1e-6
            );
            assert!(bytes as f64 <= 1.05 * size, "{cells:?} cells: {bytes} bytes");
        }
    }
}

/// Without smooth separators, factors on unstructured meshes are 18 % larger on average, which regular meshes do not show.
#[test]
fn factors_on_unstructured_meshes_are_small() {
    for (case, held, size) in [("radiating_module", "sky", 31.0e6), ("pressed_module", "cold", 30.4e6)] {
        let mesh = read_msh(reference_path(case, "mesh.msh")).expect("mesh");
        let (unknowns, bytes) = predicted(&mesh, held);
        println!("{case}: {unknowns} unknowns, {:.2} MB", bytes as f64 * 1e-6);
        assert!(bytes as f64 <= 1.05 * size, "{case}: {bytes} bytes");
    }
}

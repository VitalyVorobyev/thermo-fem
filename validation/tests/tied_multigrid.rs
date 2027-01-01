//! Iterations of multigrid on parts whose meshes do not match, compared with the same body in one piece.

#![allow(clippy::print_stdout, reason = "measured iterations, shown with --nocapture")]

use std::collections::BTreeMap;
use std::sync::Mutex;

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Support};
use thermo_fem::linsolve::{
    Analysis, Factorization, LinearSolver, Multigrid, Solution, SolveError, SparseCholesky, Structure,
};
use thermo_fem::material::{Conductivity, Elasticity};
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use validation::meshes::{Degree, distorted_grid};
use validation::ties::{Affine, DISTORTION, cuboid, join, stacked, tie};

const SIDE: f64 = 0.02;

/// Multigrid that notes the iterations of the last solution.
struct Counting;

static ITERATIONS: Mutex<usize> = Mutex::new(0);

struct CountingAnalysis(Box<dyn Analysis>);

struct CountingFactorization(Box<dyn Factorization>);

impl LinearSolver for Counting {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        Ok(Box::new(CountingAnalysis(Multigrid::default().analyse(matrix, structure)?)))
    }
}

impl Analysis for CountingAnalysis {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn factor_bytes(&self) -> usize {
        self.0.factor_bytes()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        Ok(Box::new(CountingFactorization(self.0.factorize(matrix)?)))
    }
}

impl Factorization for CountingFactorization {
    fn matrix(&self) -> &SymmetricMatrix {
        self.0.matrix()
    }

    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
        let solution = self.0.solve(load)?;
        *ITERATIONS.lock().expect("no panic") = solution.iterations;
        Ok(solution)
    }

    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        self.0.solve_correction(load)
    }
}

/// Cube of 20 mm with the regions `lower` and `upper`, which share their nodes.
fn in_one_piece(degree: Degree, cells: usize) -> Mesh {
    let planes: Vec<f64> = (0..=cells).map(|i| SIDE * i as f64 / cells as f64).collect();
    let mut data = distorted_grid(degree, [&planes, &planes, &planes], DISTORTION, &[0.5 * SIDE]);
    let is_lower = |data: &MeshData, element: usize| {
        let corners: &[usize] = match &data.elements {
            Elements::Tet4(all) => &all[element],
            Elements::Tet10(all) => &all[element][..4],
        };
        corners.iter().map(|&node| data.nodes[node][2]).sum::<f64>() < 2.0 * SIDE
    };
    let all: Vec<usize> = data.regions.iter().flat_map(|(_, elements)| elements.clone()).collect();
    let (lower, upper) = all.into_iter().partition(|&element| is_lower(&data, element));
    data.regions = vec![("lower".into(), lower), ("upper".into(), upper)];
    data.surfaces.retain(|(name, _)| ["z0", "x1"].contains(&name.as_str()));
    for (name, _) in &mut data.surfaces {
        *name = if name == "z0" { "lower_z0".into() } else { "upper_x1".into() };
    }
    Mesh::new(data).expect("valid mesh")
}

/// Iterations for the heat flux and the pressure on the surface `upper_x1`. Both solutions are compared with those of the direct solver.
fn iterations(mesh: &Mesh) -> [usize; 2] {
    let both = |value: &dyn Fn() -> Conductivity| {
        BTreeMap::from([("lower".to_owned(), value()), ("upper".to_owned(), value())])
    };
    let model = ConductionModel {
        conductivities: both(&|| Conductivity::isotropic(10.0).expect("positive")),
        prescribed: ["lower_z0".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: [("lower_z0".to_owned(), Value::Uniform(300.0))].into(),
        fluxes: [("upper_x1".to_owned(), Value::Uniform(1e4))].into(),
        ..Default::default()
    };
    let solve = |solver: &dyn LinearSolver| {
        SteadyConduction::new(mesh, &model, solver).expect("valid model").solve(&loads).expect("valid loads")
    };
    let found = solve(&Counting).values;
    let heat = *ITERATIONS.lock().expect("no panic");
    let exact = solve(&SparseCholesky).values;
    let size = exact.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
    assert!(found.iter().zip(&exact).all(|(a, b)| (a - b).abs() <= 1e-9 * size), "temperature");

    let elasticity = || Elasticity::isotropic(70e9, 0.3).expect("valid");
    let model = ElasticModel {
        elasticities: [("lower".to_owned(), elasticity()), ("upper".to_owned(), elasticity())].into(),
        supports: [("lower_z0".to_owned(), Support::fixed())].into(),
        ..Default::default()
    };
    let loads = ElasticLoads {
        pressures: [("upper_x1".to_owned(), Value::Uniform(1e6))].into(),
        ..Default::default()
    };
    let solve = |solver: &dyn LinearSolver| {
        Elastostatics::new(mesh, &model, solver).expect("valid model").solve(&loads).expect("valid loads")
    };
    let found = solve(&Counting).values;
    let elastic = *ITERATIONS.lock().expect("no panic");
    let exact = solve(&SparseCholesky).values;
    let size = exact.iter().flatten().fold(0.0_f64, |size, value| size.max(value.abs()));
    let same = found.iter().flatten().zip(exact.iter().flatten()).all(|(a, b)| (a - b).abs() <= 1e-9 * size);
    assert!(same, "displacement");
    [heat, elastic]
}

/// On tied meshes, multigrid takes at most 1.5 times the iterations of a mesh in one piece whose cells are as small as the smaller ones. One test for all, because the count is shared.
#[test]
fn ties_do_not_slow_multigrid_down() {
    for (degree, fine, coarse) in [(Degree::Linear, 18, 12), (Degree::Quadratic, 10, 6)] {
        let limit = iterations(&in_one_piece(degree, fine));
        println!("{degree:?}, {fine} cells in one piece: {limit:?} iterations");
        for [lower, upper] in [[fine, fine], [fine, coarse], [coarse, fine]] {
            let cells = [lower, upper].map(|n| [n, n, n / 2]);
            for (dependent, independent) in [("lower_z1", "upper_z0"), ("upper_z0", "lower_z1")] {
                let data = stacked(degree, [SIDE; 2], [0.5 * SIDE; 2], cells, &Affine::IDENTITY);
                let mesh = Mesh::with_ties(data, &[tie("tie", dependent, independent)]).expect("valid");
                let found = iterations(&mesh);
                println!("{degree:?}, {lower} below {upper}, {dependent} depends: {found:?} iterations");
                let is_few = found.iter().zip(limit).all(|(&found, limit)| 2 * found <= 3 * limit);
                assert!(is_few, "{degree:?}, {lower} below {upper}: {found:?}, in one piece {limit:?}");
            }
        }
    }

    // A chip that ends inside faces of the plate. Some edges of a coarse plate then keep an unknown of their own.
    let limit = iterations(&in_one_piece(Degree::Quadratic, 10));
    for (n, m) in [(10, 6), (8, 8), (12, 5)] {
        let plate = cuboid(Degree::Quadratic, "lower", [0.0, 0.0, -0.01], [SIDE, SIDE, 0.0], [n, n, n / 2]);
        let chip =
            cuboid(Degree::Quadratic, "upper", [0.0027, 0.0031, 0.0], [0.0151, 0.0157, 0.006], [m, m, 3]);
        let data = join([plate, chip]);
        for (dependent, independent) in [("lower_z1", "upper_z0"), ("upper_z0", "lower_z1")] {
            let mesh = Mesh::with_ties(data.clone(), &[tie("tie", dependent, independent)]).expect("valid");
            let found = iterations(&mesh);
            println!("Plate with {n} cells, chip with {m}, {dependent} depends: {found:?} iterations");
            let is_few = found.iter().zip(limit).all(|(&found, limit)| 2 * found <= 3 * limit);
            assert!(is_few, "{n}, {m}, {dependent} depends: {found:?}, in one piece {limit:?}");
        }
    }
}

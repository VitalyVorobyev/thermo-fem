//! Iterations of multigrid on parts whose meshes do not match, compared with the same body in one piece.

#![allow(clippy::print_stdout, reason = "measured iterations, shown with --nocapture")]

use std::cell::Cell;

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Support};
use thermo_fem::linsolve::{
    Analysis, Factorization, LinearSolver, Multigrid, Solution, SolveError, SparseCholesky, Structure,
};
use thermo_fem::material::{Conductivity, Elasticity};
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use validation::meshes::{Degree, add_faces, distorted_grid, divide};
use validation::ties::{Affine, DISTORTION, cuboid, join, moved, stacked, tie, without};

const SIDE: f64 = 0.02;

/// Both parts of one material.
const EQUAL: [f64; 2] = [1.0, 1.0];

/// Multigrid that notes the iterations of the last solution.
struct Counting;

// Every test runs in a thread of its own, and the solver notes the count in the thread that calls it.
thread_local! {
    static ITERATIONS: Cell<usize> = const { Cell::new(0) };
}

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
        ITERATIONS.set(solution.iterations);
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

/// Iterations for conductivity and stiffness multiplied by the factors of both regions, with the heat flux and the pressure on the surface `upper_x1`. Both solutions are compared with those of the direct solver.
fn iterations(mesh: &Mesh, [lower, upper]: [f64; 2]) -> [usize; 2] {
    let model = ConductionModel {
        conductivities: [("lower", lower), ("upper", upper)]
            .map(|(name, factor)| {
                (name.to_owned(), Conductivity::isotropic(10.0 * factor).expect("positive"))
            })
            .into(),
        prescribed: ["lower_z0".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: [("lower_z0".to_owned(), Value::Uniform(300.0))].into(),
        fluxes: [("upper_x1".to_owned(), Value::Uniform(1e4 * upper.min(lower)))].into(),
        ..Default::default()
    };
    let solve = |solver: &dyn LinearSolver| {
        SteadyConduction::new(mesh, &model, solver).expect("valid model").solve(&loads).expect("valid loads")
    };
    let found = solve(&Counting).values;
    let heat = ITERATIONS.get();
    let exact = solve(&SparseCholesky).values;
    let size = exact.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
    assert!(found.iter().zip(&exact).all(|(a, b)| (a - b).abs() <= 1e-9 * size), "temperature");

    let elasticity = |factor: f64| Elasticity::isotropic(70e9 * factor, 0.3).expect("valid");
    let model = ElasticModel {
        elasticities: [("lower".to_owned(), elasticity(lower)), ("upper".to_owned(), elasticity(upper))]
            .into(),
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
    let elastic = ITERATIONS.get();
    let exact = solve(&SparseCholesky).values;
    let size = exact.iter().flatten().fold(0.0_f64, |size, value| size.max(value.abs()));
    let same = found.iter().flatten().zip(exact.iter().flatten()).all(|(a, b)| (a - b).abs() <= 1e-9 * size);
    assert!(same, "displacement");
    [heat, elastic]
}

/// On tied meshes, multigrid takes at most 1.5 times the iterations of a mesh in one piece whose cells are as small as the smaller ones.
#[test]
fn ties_do_not_slow_multigrid_down() {
    for (degree, fine, coarse) in [(Degree::Linear, 18, 12), (Degree::Quadratic, 10, 6)] {
        let limit = iterations(&in_one_piece(degree, fine), EQUAL);
        println!("{degree:?}, {fine} cells in one piece: {limit:?} iterations");
        for [lower, upper] in [[fine, fine], [fine, coarse], [coarse, fine]] {
            let cells = [lower, upper].map(|n| [n, n, n / 2]);
            for (dependent, independent) in [("lower_z1", "upper_z0"), ("upper_z0", "lower_z1")] {
                let data = stacked(degree, [SIDE; 2], [0.5 * SIDE; 2], cells, &Affine::IDENTITY);
                let mesh = Mesh::with_ties(data, &[tie("tie", dependent, independent)]).expect("valid");
                let found = iterations(&mesh, EQUAL);
                println!("{degree:?}, {lower} below {upper}, {dependent} depends: {found:?} iterations");
                let is_few = found.iter().zip(limit).all(|(&found, limit)| 2 * found <= 3 * limit);
                assert!(is_few, "{degree:?}, {lower} below {upper}: {found:?}, in one piece {limit:?}");
            }
        }
    }

    // A chip that ends inside faces of the plate. Some edges of a coarse plate then keep an unknown of their own.
    let limit = iterations(&in_one_piece(Degree::Quadratic, 10), EQUAL);
    for (n, m) in [(10, 6), (8, 8), (12, 5)] {
        let plate = cuboid(Degree::Quadratic, "lower", [0.0, 0.0, -0.01], [SIDE, SIDE, 0.0], [n, n, n / 2]);
        let chip =
            cuboid(Degree::Quadratic, "upper", [0.0027, 0.0031, 0.0], [0.0151, 0.0157, 0.006], [m, m, 3]);
        let data = join([plate, chip]);
        for (dependent, independent) in [("lower_z1", "upper_z0"), ("upper_z0", "lower_z1")] {
            let mesh = Mesh::with_ties(data.clone(), &[tie("tie", dependent, independent)]).expect("valid");
            let found = iterations(&mesh, EQUAL);
            println!("Plate with {n} cells, chip with {m}, {dependent} depends: {found:?} iterations");
            let is_few = found.iter().zip(limit).all(|(&found, limit)| 2 * found <= 3 * limit);
            assert!(is_few, "{n}, {m}, {dependent} depends: {found:?}, in one piece {limit:?}");
        }
    }
}

/// Chip between the corners `low` and `high` on the plate, in one piece, with at least `cells` along 20 mm.
fn chip_in_one_piece(degree: Degree, cells: usize, [low, high]: [Vector2; 2]) -> Mesh {
    let even = |from: f64, to: f64| {
        let n = ((to - from) * cells as f64 / SIDE - 1e-9).ceil() as usize;
        (1..=n).map(move |i| from + (to - from) * i as f64 / n as f64)
    };
    let across = |d: usize| -> Vec<f64> {
        let ends = [0.0, low[d], high[d], SIDE];
        let inner = ends.windows(2).flat_map(|ends| even(ends[0], ends[1]));
        std::iter::once(0.0).chain(inner).collect()
    };
    let up: Vec<_> = std::iter::once(-0.01).chain(even(-0.01, 0.0)).chain(even(0.0, 0.01)).collect();
    // Only planes across the first axis stay flat.
    let data = distorted_grid(degree, [&up, &across(0), &across(1)], DISTORTION, &[0.0]);
    let data = moved(data, |[z, x, y]| [x, y, z]);
    let is_beside = |[x, y, z]: [f64; 3]| {
        z > 0.0
            && ([x, y].iter().zip(low).any(|(v, low)| *v < low)
                || [x, y].iter().zip(high).any(|(v, high)| *v > high))
    };
    let mut data = divide(without(&data, is_beside), ["lower", "upper"], "contact", |x| x[2] > 0.0);
    data.surfaces.clear();
    // Nodes at the sides of the chip are shifted by up to 0.15 cells.
    add_faces(&mut data, "lower_z0", |x| x[2] == -0.01);
    add_faces(&mut data, "upper_x1", |x| (x[0] - high[0]).abs() < 0.2 * SIDE / cells as f64 && x[2] >= 0.0);
    Mesh::new(data).expect("valid mesh")
}

/// The same for parts of very different stiffness, such as a metal on a soft adhesive, if the stiffer side depends. It then joins all nodes opposite firmly to each other. The factors belong to the lower and the upper part. The chips cover the plate entirely,
/// or end inside faces, far from the edge of the plate or at a small distance. This is harder than equal materials, and may take twice the iterations of the same body in one piece.
fn check_contrast(degree: Degree, factors: [f64; 2], chips: &[[Vector2; 2]], cells: &[[usize; 2]]) {
    for (&[low, high], &[n, m]) in chips.iter().flat_map(|chip| cells.iter().map(move |cells| (chip, cells)))
    {
        // As in the other tests, cells in one piece are as small as the smaller ones.
        let finest = n.max((m as f64 * SIDE / (high[0] - low[0])).round() as usize);
        let limit = iterations(&chip_in_one_piece(degree, finest, [low, high]), factors);
        let plate = cuboid(degree, "lower", [0.0, 0.0, -0.01], [SIDE, SIDE, 0.0], [n, n, n / 2]);
        let chip = cuboid(degree, "upper", [low[0], low[1], 0.0], [high[0], high[1], 0.01], [m, m, m / 2]);
        let data = join([plate, chip]);
        let surfaces = [("lower_z1", "upper_z0"), ("upper_z0", "lower_z1")];
        let (dependent, independent) = surfaces[usize::from(factors[1] > factors[0])];
        let mesh = Mesh::with_ties(data, &[tie("tie", dependent, independent)]).expect("valid");
        let found = iterations(&mesh, factors);
        let case = format!("{degree:?}, factors {factors:?}, {low:?}, {n} below {m}, {dependent} depends");
        println!("{case}: {found:?} iterations, in one piece {limit:?}");
        let is_few = found.iter().zip(limit).all(|(&found, limit)| found <= 2 * limit);
        assert!(is_few, "{case}: {found:?}, in one piece {limit:?}");
    }
}

type Vector2 = [f64; 2];

const WHOLE: [Vector2; 2] = [[0.0; 2], [SIDE; 2]];
const INSIDE: [Vector2; 2] = [[0.0027, 0.0031], [0.0151, 0.0157]];
const NEAR_THE_EDGE: [Vector2; 2] = [[0.0008, 0.0009], [0.0191, 0.0193]];

/// See [`check_contrast`].
#[test]
fn stiff_dependent_sides_do_not_slow_multigrid_down() {
    check_contrast(Degree::Linear, [1.0, 1e-4], &[INSIDE], &[[10, 16]]);
    check_contrast(Degree::Quadratic, [1.0, 1e-4], &[NEAR_THE_EDGE], &[[5, 8]]);
}

/// See [`check_contrast`].
#[test]
#[ignore = "slow: 36 meshes"]
fn stiff_dependent_sides_do_not_slow_multigrid_down_on_many_meshes() {
    for factors in [[1.0, 1e-4], [1e-4, 1.0]] {
        let chips = [WHOLE, INSIDE, NEAR_THE_EDGE];
        check_contrast(Degree::Linear, factors, &chips, &[[10, 16], [16, 10], [16, 16]]);
        check_contrast(Degree::Quadratic, factors, &chips, &[[5, 8], [8, 5], [8, 8]]);
    }
}

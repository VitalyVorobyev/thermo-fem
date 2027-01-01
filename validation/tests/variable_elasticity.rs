//! Elasticity and thermal expansion that depend on temperature, against exact solutions.
//!
//! An expansion table holds secant coefficients from its own reference temperature `T_ref`. With the stress-free temperature `T₀`, the thermal strain is
//! `α(T) (T - T_ref) - α(T₀) (T₀ - T_ref)`.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use thermo_fem::elastic::{
    Displacement, ElasticError, ElasticLoads, ElasticModel, Elastostatics, Formulation, Support, VectorValue,
};
use thermo_fem::linsolve::{ConjugateGradients, LinearSolver, SparseCholesky};
use thermo_fem::material::{Elasticity, Expansion};
use thermo_fem::mesh::{Elements, Mesh};
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, Vector, along, apply, assert_balanced, assert_force,
    block_with_corners, corner_supports, displacement_error, dot, materials, named, scaled, stress_points,
    sum, tensor, voigt,
};
use validation::exact::{STRESS, free_expansion, linear, on_corners, patch_gradient};
use validation::meshes::{Degree, block, distorted_grid, divide};
use validation::quadrature::l2_error;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const FACES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];
type Stresses = Vec<[[f64; 6]; 4]>;

/// Young's modulus in Pa and Poisson's ratio at 200, 300 and 400 K, linear in between.
const CONSTANTS: [(f64, f64, f64); 3] = [(200.0, 200e9, 0.28), (300.0, 180e9, 0.32), (400.0, 120e9, 0.36)];

fn elasticity() -> Elasticity {
    let entries = CONSTANTS.map(|(t, e, nu)| (t, Elasticity::isotropic(e, nu).expect("valid constants")));
    Elasticity::table(entries).expect("ascending temperatures")
}

/// Table of secant coefficients from the temperature `reference`.
fn expansion<const N: usize>(reference: f64, points: [(f64, f64); N]) -> Expansion {
    let entries = points.map(|(t, a)| (t, Expansion::isotropic(a).expect("finite")));
    Expansion::table(reference, entries).expect("ascending temperatures")
}

fn solve(
    mesh: &Mesh,
    model: &ElasticModel,
    loads: &ElasticLoads<'_>,
    temperature: &[f64],
    scale: f64,
    case: &str,
) -> (Displacement, Stresses) {
    let problem = Elastostatics::new(mesh, model, &SparseCholesky).expect("valid model");
    let loads = ElasticLoads { temperature: Some(temperature), ..loads.clone() };
    let found = problem.solve(&loads).unwrap_or_else(|error| panic!("{case}: {error}"));
    let stresses = problem.stresses(&found, Some(temperature)).expect("values for every node");
    assert_balanced(&found, scale, case);
    (found, stresses)
}

/// Largest difference of the stress components from `exact` at the stress points. Linear elements have the stress of their mean temperature, that at the centroid.
fn stress_error(mesh: &Mesh, degree: Degree, found: &Stresses, exact: impl Fn(Vector) -> Tensor) -> f64 {
    let mut error = 0.0_f64;
    for (found, points) in found.iter().zip(stress_points(mesh)) {
        let centroid = scaled(0.25, sum(points));
        for (found, point) in found.iter().zip(points) {
            let exact = voigt(exact(if degree == Degree::Linear { centroid } else { point }));
            error = found.iter().zip(exact).fold(error, |max, (a, b)| max.max((a - b).abs()));
        }
    }
    error
}

/// Young's modulus and Poisson's ratio of [`CONSTANTS`] at a temperature.
fn constants_at(t: f64) -> [f64; 2] {
    let pair = CONSTANTS.windows(2).find(|pair| t <= pair[1].0).expect("inside the table");
    let share = (t - pair[0].0) / (pair[1].0 - pair[0].0);
    [pair[0].1 + share * (pair[1].1 - pair[0].1), pair[0].2 + share * (pair[1].2 - pair[0].2)]
}

/// Bars at a uniform temperature, free and held between two walls. The material is described by its *instantaneous* coefficient
/// `a(T) = 12e-6 + 1.5e-8 (T - 293.15)` in 1/K, and the exact strain from 350 K is its integral:
///
/// ```text
/// ε = ∫ a dT = 12e-6 (T - 350) + 0.75e-8 ((T - 293.15)² - 56.85²) :   -1.210 275e-3 at 250 K,  -6.238 875e-4 at 300 K,  3.923 325e-4 at 380 K.
/// ```
///
/// The secant coefficient from `T_ref` is the mean of `a` between `T_ref` and T, here `12e-6 + 1.5e-8 ((T + T_ref) / 2 - 293.15)`. The tables from 293.15 K and from
/// 200 K differ, but describe the same material, and must give the same strain. Errors of a wrong implementation at 250 K are
/// -58 % without the term of the stress-free temperature, -3.5 % with `α(T) (T - T₀)`, 5.8 % with the reference temperature of the other table, and
/// -0.4 % if the table is taken for instantaneous coefficients.
///
/// The free bar has the strain ε in all directions. Between walls, `σ_x = -E(T) ε`, and the lateral strain is `(1 + ν(T)) ε`. At 250 K this is 229.952 25 MPa with
/// E = 190 GPa and ν = 0.30. If the elasticity matrix were interpolated instead of E and ν, it would be 230.307 MPa. At 300 K, a point of the
/// table, both agree: 112.299 75 MPa.
#[test]
fn bars_expand_by_the_integral_of_the_instantaneous_coefficient() {
    const ORIGIN: f64 = 293.15;
    const START: f64 = 350.0;
    let area = SIZE[1] * SIZE[2];
    let [x, y, z] = IDENTITY;
    let walls = [("x0", x), ("x1", x), ("y0", y), ("z0", z)].map(|(name, d)| (name, along(&[d])));
    let corners: Vec<(&str, Support)> =
        corner_supports().into_iter().map(|(name, directions)| (name, along(&directions))).collect();
    for (temperature, strain, stress) in [
        (250.0, -1.210_275e-3, 229.952_25e6),
        (300.0, -6.238_875e-4, 112.299_75e6),
        (380.0, 3.923_325e-4, -51.787_89e6),
    ] {
        let integral = 12e-6 * (temperature - START)
            + 0.75e-8 * ((temperature - ORIGIN).powi(2) - (START - ORIGIN).powi(2));
        assert!((integral / strain - 1.0_f64).abs() < 1e-12, "{integral} instead of {strain}");
        let [young, poisson] = constants_at(temperature);
        assert!((young * strain / stress + 1.0).abs() < 1e-12, "{} instead of {stress} Pa", -young * strain);
        for reference in [ORIGIN, 200.0] {
            let secant = |t: f64| 12e-6 + 1.5e-8 * (0.5 * (t + reference) - ORIGIN);
            let expansion = || expansion(reference, [150.0, 320.0, 450.0].map(|t| (t, secant(t))));
            for degree in DEGREES {
                let mesh = Mesh::new(block_with_corners(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
                let nodes = vec![temperature; mesh.nodes().len()];
                let lateral = (1.0 + poisson) * strain;
                for (name, supports, strains, axial) in [
                    ("free", corners.clone(), [strain; 3], 0.0),
                    ("held", walls.to_vec(), [0.0, lateral, lateral], stress),
                ] {
                    let case = format!("{degree:?}, {name}, {temperature} K, table from {reference} K");
                    let model = ElasticModel {
                        elasticities: named([("body", elasticity())]),
                        expansions: named([("body", expansion())]),
                        stress_free_temperatures: named([("body", START)]),
                        supports: named(supports),
                        ..Default::default()
                    };
                    let scale = stress.abs();
                    let (found, stresses) =
                        solve(&mesh, &model, &ElasticLoads::default(), &nodes, scale * area, &case);
                    let exact = |x: Vector| [strains[0] * x[0], strains[1] * x[1], strains[2] * x[2]];
                    let moved = displacement_error(&mesh, &found.values, &exact);
                    let exact = tensor(|i, j| if i == 0 && j == 0 { axial } else { 0.0 });
                    let error = stress_error(&mesh, degree, &stresses, |_| exact) / scale;
                    println!("{case}: displacement {moved:.1e}, stress {error:.1e}");
                    assert!(moved <= SOLVER_PRECISION, "{case}: displacement {moved:e}");
                    assert!(error <= SOLVER_PRECISION, "{case}: stress {error:e}");
                    if name == "held" {
                        for (wall, sign) in [("x0", -1.0), ("x1", 1.0)] {
                            let expected = [sign * axial * area, 0.0, 0.0];
                            let force = found.forces.supports[wall];
                            assert_force(force, expected, scale * area, &format!("{case}: {wall}"));
                        }
                    }
                }
            }
        }
    }
}

/// A free block with a linear temperature from 265 to 318 K and a constant expansion coefficient, whose elasticity comes from a table with a bend at 300 K.
/// The thermal strain `α (T - T₀)` is linear in space and therefore compatible, so no stress remains, whatever the modulus. This fails if the
/// stiffness and the thermal load take the elasticity from different temperatures, such as the mean of an element and that of a point.
///
/// With a constant coefficient, the reference temperature of the table must not matter: 77 K is far from everything else here.
#[test]
fn free_block_with_a_gradient_stays_free_of_stress() {
    const START: f64 = 330.0;
    const COEFFICIENT: f64 = 23e-6;
    let slope = [200.0, -300.0, 150.0];
    let temperature = |x: Vector| 289.0 + dot(slope, x);
    let strain = tensor(|i, j| if i == j { COEFFICIENT } else { 0.0 });
    let exact = on_corners(|x| free_expansion(strain, 289.0 - START, slope, x), SIZE);
    let mesh = Mesh::new(block_with_corners(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let nodes: Vec<_> = mesh.nodes().iter().map(|&x| temperature(x)).collect();
    let scale = 200e9 * COEFFICIENT * 40.0;
    for (reference, formulation) in [
        (START, Formulation::Standard),
        (77.0, Formulation::Standard),
        (77.0, Formulation::NearlyIncompressible),
    ] {
        let case = format!("free block, {formulation:?}, reference temperature {reference} K");
        let model = ElasticModel {
            elasticities: named([("body", elasticity())]),
            expansions: named([(
                "body",
                expansion(reference, [(50.0, COEFFICIENT), (300.0, COEFFICIENT), (400.0, COEFFICIENT)]),
            )]),
            formulations: named([("body", formulation)]),
            stress_free_temperatures: named([("body", START)]),
            supports: named(
                corner_supports().into_iter().map(|(name, directions)| (name, along(&directions))),
            ),
            ..Default::default()
        };
        let force = scale * SIZE[0] * SIZE[1];
        let (found, stresses) = solve(&mesh, &model, &ElasticLoads::default(), &nodes, force, &case);
        let moved = displacement_error(&mesh, &found.values, &exact);
        let stress = stress_error(&mesh, Degree::Quadratic, &stresses, |_| [[0.0; 3]; 3]) / scale;
        println!("{case}: displacement {moved:.1e}, stress {stress:.1e} E α ΔT");
        assert!(moved <= SOLVER_PRECISION, "{case}: displacement {moved:e}");
        assert!(stress <= SOLVER_PRECISION, "{case}: stress {stress:e}");
    }
}

/// Uniform strain while the modulus varies inside every element. With `T = 310 + g·x` and stiffnesses in proportion to `s(T) = 1 - 0.6 (T - 260) / 120`,
///
/// ```text
/// σ = s(T(x)) σ₀ ,   b = -div σ = 0.005 σ₀ g ,   u = u₀ + G x ,   t = σ n .
/// ```
///
/// Nothing expands. The stiffness times a uniform strain has degree 1 in space in linear and 2 in quadratic elements, so the usual rules with 1 and 4 points
/// are exact. This fails if the modulus is that of the mean temperature of each element: a separate program then has a displacement error
/// of 3e-3 in quadratic elements. Poisson's ratios do not change, so it does not matter which constants are interpolated.
#[test]
fn modulus_varies_inside_the_elements() {
    let slope = [200.0, -300.0, 150.0];
    let temperature = |x: Vector| 310.0 + dot(slope, x);
    let factor = |t: f64| 1.0 - 0.6 * (t - 260.0) / 120.0;
    for (name, material) in materials() {
        let softer = |factor: f64| {
            let mut softer: Material = material;
            softer.constants.young = material.constants.young.map(|e| factor * e);
            softer.constants.shear = material.constants.shear.map(|g| factor * g);
            softer.elasticity()
        };
        let table = Elasticity::table([(260.0, softer(1.0)), (380.0, softer(0.4))]);
        let gradient = patch_gradient(&material);
        let stress = |x: Vector| STRESS.map(|row| scaled(factor(temperature(x)), row));
        let normal = |face: usize| scaled([-1.0, 1.0][face % 2], IDENTITY[face / 2]);
        let tractions: [_; 6] = std::array::from_fn(|i| move |x: Vector| apply(stress(x), normal(i)));
        let exact = |x: Vector| linear(gradient, x);
        let mut model = ElasticModel {
            elasticities: named([("body", table.expect("ascending temperatures"))]),
            expansions: named([("body", Expansion::isotropic(0.0).expect("finite"))]),
            stress_free_temperatures: named([("body", 300.0)]),
            supports: named([("x0", Support::fixed())]),
            ..Default::default()
        };
        let loads = ElasticLoads {
            displacements: named([("x0", VectorValue::Function(&exact))]),
            tractions: (1..6).map(|i| (FACES[i].to_owned(), VectorValue::Function(&tractions[i]))).collect(),
            body_forces: named([("body", VectorValue::Uniform(scaled(0.005, apply(STRESS, slope))))]),
            ..Default::default()
        };
        // Largest component of the stress.
        let scale = 30e6;
        let area = SIZE[1] * SIZE[2];
        for (degree, formulation) in [
            (Degree::Linear, Formulation::Standard),
            (Degree::Quadratic, Formulation::Standard),
            (Degree::Quadratic, Formulation::NearlyIncompressible),
        ] {
            let case = format!("{name}, {degree:?}, {formulation:?}");
            model.formulations = named([("body", formulation)]);
            let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
            let nodes: Vec<_> = mesh.nodes().iter().map(|&x| temperature(x)).collect();
            let (found, stresses) = solve(&mesh, &model, &loads, &nodes, scale * area, &case);
            let moved = displacement_error(&mesh, &found.values, &exact);
            let error = stress_error(&mesh, degree, &stresses, stress) / scale;
            println!("{case}: displacement {moved:.1e}, stress {error:.1e}");
            assert!(moved <= SOLVER_PRECISION, "{case}: displacement {moved:e}");
            assert!(error <= SOLVER_PRECISION, "{case}: stress {error:e}");
            // The traction is linear, so its resultant belongs to the centre of the face.
            let centre = [0.0, 0.5 * SIZE[1], 0.5 * SIZE[2]];
            let expected = scaled(area, apply(stress(centre), normal(0)));
            assert_force(found.forces.supports["x0"], expected, scale * area, &format!("{case}: x0"));
        }
    }
}

/// Bar of 0.1 m between rigid walls, in a channel that it can only slide along, with 280 K at one end and 380 K at the other one. All tables are in use: E falls from 200 to
/// 80 GPa with ν = 0.3, `α = 1e-5 + 4e-8 (T - 200)` is the secant coefficient from 200 K, and the bar is free of stress at 300 K.
///
/// The bar moves only along x. With `M = m E`, `m = (1 - ν) / ((1 + ν) (1 - 2 ν))`, `r = (1 + ν) / (1 - ν)` and the thermal strain `ε = 1e-5 t + 4e-8 t² - 1.4e-3`, where
/// `t = T - 200 = 80 + 1000 x`, equilibrium makes `σ_x` uniform:
///
/// ```text
/// u' = σ / (m E(x)) + r ε(x) ,   u(0) = u(L) = 0
/// ⇒  σ = -m r ∫ε dx / ∫dx/E = -199.499 998 898 937 MPa ,   ∫dx/E = L ln(E₁/E₂) / (E₁ - E₂) ,
///    u(L/2) = -34.825 545 8 µm .
/// ```
///
/// The modulus at the mean temperature would give -213.3 MPa, and that at the stress-free temperature -268.1 MPa. The force at the wall converges with twice the
/// order of the strain: a separate program has relative errors of 7e-5 (linear elements) and 5e-9 (quadratic) with 32 cells.
#[test]
fn bar_between_walls_with_a_gradient_converges() {
    const LENGTH: f64 = 0.1;
    const SIDE: f64 = 0.0125;
    const POISSON: f64 = 0.3;
    const AXIAL: f64 = -199.499_998_898_937e6;
    const MIDDLE: f64 = -3.482_554_580_951_05e-5;
    let young = |x: f64| 200e9 - 1.2e12 * x;
    let stiffness = (1.0 - POISSON) / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON));
    let ratio = (1.0 + POISSON) / (1.0 - POISSON);
    // ∫ε dt from 0.
    let integral = |t: f64| 0.5e-5 * t * t + 4e-8 / 3.0 * t * t * t - 1.4e-3 * t;
    let expanded = |x: f64| (integral(80.0 + 1000.0 * x) - integral(80.0)) / 1000.0;
    // ∫dx/E from 0.
    let softness = |x: f64| (young(0.0) / young(x)).ln() / 1.2e12;
    let stress = -stiffness * ratio * expanded(LENGTH) / softness(LENGTH);
    assert!((stress / AXIAL - 1.0).abs() < 1e-12, "{stress} Pa");
    let exact = |x: Vector| [stress / stiffness * softness(x[0]) + ratio * expanded(x[0]), 0.0, 0.0];
    assert!((exact([0.5 * LENGTH, 0.0, 0.0])[0] / MIDDLE - 1.0).abs() < 1e-12);

    let isotropic = |e: f64| Elasticity::isotropic(e, POISSON).expect("valid constants");
    let [x, y, z] = IDENTITY;
    let model = ElasticModel {
        elasticities: named([(
            "body",
            Elasticity::table([(270.0, isotropic(212e9)), (390.0, isotropic(68e9))])
                .expect("ascending temperatures"),
        )]),
        expansions: named([("body", expansion(200.0, [(250.0, 1.2e-5), (400.0, 1.8e-5)]))]),
        stress_free_temperatures: named([("body", 300.0)]),
        supports: named(std::array::from_fn::<_, 6, _>(|i| (FACES[i], along(&[[x, y, z][i / 2]])))),
        ..Default::default()
    };
    for (degree, order, limit) in [(Degree::Linear, 2.0, 3e-4), (Degree::Quadratic, 3.0, 1e-7)] {
        let results = [8, 16, 32].map(|n: usize| {
            let case = format!("{degree:?}, {n} cells");
            // Nodes move only across the bar. Otherwise the order on affordable meshes scatters by 0.15 with the distortion.
            let [along_x, across] = [(LENGTH, n), (SIDE, n / 8)]
                .map(|(l, n)| (0..=n).map(|i| l * i as f64 / n as f64).collect::<Vec<_>>());
            let data = distorted_grid(degree, [&along_x, &across, &across], 0.15, &along_x);
            let mesh = Mesh::new(data).expect("valid mesh");
            let nodes: Vec<_> = mesh.nodes().iter().map(|x| 280.0 + 1000.0 * x[0]).collect();
            let force = AXIAL.abs() * SIDE * SIDE;
            let (found, _) = solve(&mesh, &model, &ElasticLoads::default(), &nodes, force, &case);
            let squares = (0..3).map(|d| {
                let component: Vec<_> = found.values.iter().map(|u| u[d]).collect();
                l2_error(&mesh, &component, |x| exact(x)[d]).powi(2)
            });
            let error = (squares.sum::<f64>() / (LENGTH * SIDE * SIDE)).sqrt() / MIDDLE.abs();
            [error, found.forces.supports["x1"][0] / (AXIAL * SIDE * SIDE) - 1.0]
        });
        let orders = [0, 1].map(|i| (results[i][0] / results[i + 1][0]).log2());
        println!("{degree:?}: errors and forces {results:?}, orders {orders:?}");
        assert!((orders[1] - order).abs() < 0.15, "{degree:?}: orders {orders:?}");
        assert!(results[2][1].abs() <= limit, "{degree:?}: force {:e}", results[2][1]);
    }
}

/// Two parts share their displacement at a joint, but the temperature jumps there, so each has the properties of its own temperature. Strain and temperature are uniform in each part, and the
/// displacement is linear: `u = G₁ x` up to the joint at `x = s`, and `u = G₁ x + (x - s) a` behind it. The joint carries the load `(σ₁ - σ₂) n` with `n` along x, where
/// `σ = λ tr(ε) I + 2 G ε` with `ε` without the thermal strain.
#[test]
fn both_sides_of_a_joint_have_their_own_temperature() {
    const JUMP: Vector = [5e-4, -3e-4, 2e-4];
    const START: [f64; 2] = [350.0, 260.0];
    let middle = 0.5 * SIZE[0];
    let first: Tensor = [[1e-3, 2e-4, -3e-4], [4e-4, -7e-4, 1e-4], [2e-4, -5e-4, 6e-4]];
    let second = tensor(|i, j| first[i][j] + if j == 0 { JUMP[i] } else { 0.0 });
    let displacement = |x: Vector| sum([apply(first, x), scaled((x[0] - middle).max(0.0), JUMP)]);
    let parts = ["left", "right"];
    for (degree, formulation) in [
        (Degree::Linear, Formulation::Standard),
        (Degree::Quadratic, Formulation::Standard),
        (Degree::Quadratic, Formulation::NearlyIncompressible),
    ] {
        let data = divide(block(degree, SIZE, [4, 2, 2], 0.0), parts, "joint", |x| x[0] > middle);
        let mesh = Mesh::new(data).and_then(|mesh| mesh.split(&["joint"])).expect("valid mesh");
        let model = ElasticModel {
            elasticities: named(parts.map(|part| (part, elasticity()))),
            expansions: named(parts.map(|part| (part, expansion(293.15, [(200.0, 1e-5), (400.0, 2e-5)])))),
            stress_free_temperatures: named([("left", START[0]), ("right", START[1])]),
            formulations: named(parts.map(|part| (part, formulation))),
            supports: named(FACES.map(|face| (face, Support::fixed()))),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for temperatures in [[390.0, 230.0], [210.0, 380.0]] {
            let stresses: [Tensor; 2] = std::array::from_fn(|part| {
                let secant = |t: f64| 1e-5 + 1e-5 * (t - 200.0) / 200.0;
                let strain = |t: f64| secant(t) * (t - 293.15);
                let thermal = strain(temperatures[part]) - strain(START[part]);
                let g = [first, second][part];
                let elastic = tensor(|i, j| 0.5 * (g[i][j] + g[j][i]) - if i == j { thermal } else { 0.0 });
                let trace = elastic[0][0] + elastic[1][1] + elastic[2][2];
                let [young, poisson] = constants_at(temperatures[part]);
                let shear = young / (2.0 * (1.0 + poisson));
                let lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
                tensor(|i, j| 2.0 * shear * elastic[i][j] + if i == j { lame * trace } else { 0.0 })
            });
            let mut nodes = vec![0.0; mesh.nodes().len()];
            for (element, &region) in mesh.element_regions().iter().enumerate() {
                let part = usize::from(mesh.regions()[region].name() == "right");
                mesh.elements().nodes(element).iter().for_each(|&node| nodes[node] = temperatures[part]);
            }
            let traction = std::array::from_fn(|i| stresses[0][i][0] - stresses[1][i][0]);
            let loads = ElasticLoads {
                displacements: named(FACES.map(|face| (face, VectorValue::Function(&displacement)))),
                tractions: named([("joint", VectorValue::Uniform(traction))]),
                temperature: Some(&nodes),
                ..Default::default()
            };
            let found = problem.solve(&loads).expect("valid loads");
            let error = displacement_error(&mesh, &found.values, &displacement);
            let found = problem.stresses(&found, Some(&nodes)).expect("values for every node");
            let (stress, scale) = validation::elasticity::stress_error(&mesh, &found, &|x| {
                stresses[usize::from(x[0] > middle)]
            });
            println!(
                "{degree:?}, {formulation:?}, {temperatures:?} K: displacement {error:.1e}, stress {:.1e}",
                stress / scale
            );
            assert!(
                error < SOLVER_PRECISION && stress < SOLVER_PRECISION * scale,
                "{error:e}, {stress:e} Pa"
            );
        }
    }
}

/// Each table has its own range. The temperature or the stress-free temperature outside the table of the expansion, and the temperature outside that of the elasticity, are errors.
/// The reference temperature of an expansion table may lie outside of it, as at 77 K above.
#[test]
fn temperatures_outside_the_tables_are_errors() {
    let mesh = Mesh::new(block_with_corners(Degree::Quadratic, SIZE, [2; 3], 0.15)).expect("valid mesh");
    let solve = |temperature: f64, start: f64| {
        let model = ElasticModel {
            elasticities: named([("body", elasticity())]),
            expansions: named([("body", expansion(77.0, [(250.0, 1e-5), (450.0, 2e-5)]))]),
            stress_free_temperatures: named([("body", start)]),
            supports: named(
                corner_supports().into_iter().map(|(name, directions)| (name, along(&directions))),
            ),
            ..Default::default()
        };
        let nodes = vec![temperature; mesh.nodes().len()];
        let loads = ElasticLoads { temperature: Some(&nodes), ..Default::default() };
        // The stress-free temperature may be checked with the model or with the load.
        Elastostatics::new(&mesh, &model, &SparseCholesky)?.solve(&loads)
    };
    // 430 K is inside the table of the expansion only, 220 K inside that of the elasticity only.
    for (temperature, start) in [(430.0, 300.0), (220.0, 300.0), (350.0, 240.0)] {
        let error = solve(temperature, start).expect_err("outside a table");
        assert!(
            matches!(error, ElasticError::OutsideTable { .. }),
            "{temperature} K from {start} K: {error}"
        );
    }
    // Two parts, of which only the second has a table.
    let data = divide(block(Degree::Quadratic, SIZE, [2; 3], 0.0), ["left", "right"], "joint", |x| {
        x[0] > 0.5 * SIZE[0]
    });
    let parts = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([
            ("left", Elasticity::isotropic(1e9, 0.3).expect("valid")),
            ("right", elasticity()),
        ]),
        expansions: named(["left", "right"].map(|part| (part, Expansion::isotropic(1e-5).expect("finite")))),
        stress_free_temperatures: named([("left", 300.0), ("right", 300.0)]),
        supports: named([("x0", Support::fixed())]),
        ..Default::default()
    };
    let nodes = vec![430.0; parts.nodes().len()];
    let error = Elastostatics::new(&parts, &model, &SparseCholesky)
        .expect("valid model")
        .solve(&ElasticLoads { temperature: Some(&nodes), ..Default::default() })
        .expect_err("outside a table");
    let ElasticError::OutsideTable { quantity, property, region, temperature, range } = error else {
        panic!("{error}")
    };
    assert_eq!((quantity, property, &region[..]), ("temperature", "elasticity", "right"));
    assert_eq!((temperature, range), (430.0, [200.0, 400.0]));
    // At the ends of the tables.
    for (temperature, start) in [(400.0, 250.0), (250.0, 400.0)] {
        if let Err(error) = solve(temperature, start) {
            panic!("{temperature} K from {start} K: {error}");
        }
    }
}

/// The nearly incompressible element is integrated at 14 points, but its stresses are evaluated at the four points of the standard element. The temperature has its maximum of 900 K at one of
/// these, and is below 898 K, where the table ends, at all nodes and all of the 14 points.
#[test]
fn points_of_the_stress_must_lie_in_the_table() {
    let mesh = Mesh::new(block_with_corners(Degree::Quadratic, [0.1; 3], [1; 3], 0.0)).expect("valid mesh");
    let Elements::Tet10(elements) = mesh.elements() else { panic!("quadratic elements") };
    // Barycentric coordinates 0.585 and 0.138 of the rule with four points.
    let side = (5.0 - 5_f64.sqrt()) / 20.0;
    let corners = elements[0].map(|node| mesh.nodes()[node]);
    let hottest: [f64; 3] = std::array::from_fn(|i| {
        (1.0 - 3.0 * side) * corners[0][i] + side * (corners[1][i] + corners[2][i] + corners[3][i])
    });
    let distance = |x: [f64; 3]| x.iter().zip(hottest).map(|(x, h)| (x - h).powi(2)).sum::<f64>();
    let temperature: Vec<f64> = mesh.nodes().iter().map(|&x| 900.0 - 2e4 * distance(x)).collect();
    assert!(temperature.iter().all(|t| *t < 890.0));
    let cases = [(898.0, false), (901.0, true)];
    let formulations = [Formulation::Standard, Formulation::NearlyIncompressible];
    for ((end, is_inside), formulation) in cases.into_iter().flat_map(|case| formulations.map(|f| (case, f)))
    {
        let model = ElasticModel {
            elasticities: named([("body", Elasticity::isotropic(1e6, 0.499).expect("valid"))]),
            expansions: named([("body", expansion(300.0, [(300.0, 1e-5), (end, 1e-5)]))]),
            stress_free_temperatures: named([("body", 300.0)]),
            formulations: named([("body", formulation)]),
            supports: named([("x0", along(&IDENTITY))]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let result = problem.solve(&ElasticLoads { temperature: Some(&temperature), ..Default::default() });
        match result {
            Ok(_) => assert!(is_inside, "{end} K"),
            Err(ElasticError::OutsideTable { temperature, .. }) => {
                assert!(!is_inside && (temperature - 900.0).abs() < 1e-9, "{end} K: {temperature} K");
            }
            Err(error) => panic!("{end} K: {error}"),
        }
    }
}

/// One problem solves load cases with different temperatures, in any order, and each has the matrix of its own temperature: between walls, `σ_x = -E(T) α (T - T₀)` with
/// E = 180 GPa at 300 K and 138 GPa at 370 K.
#[test]
fn every_load_case_has_its_own_elasticity() {
    const COEFFICIENT: f64 = 1e-5;
    let [x, y, z] = IDENTITY;
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([("body", elasticity())]),
        expansions: named([("body", Expansion::isotropic(COEFFICIENT).expect("finite"))]),
        stress_free_temperatures: named([("body", 323.0)]),
        supports: named([("x0", x), ("x1", x), ("y0", y), ("z0", z)].map(|(name, d)| (name, along(&[d])))),
        ..Default::default()
    };
    let solvers: [&dyn LinearSolver; 2] = [&SparseCholesky, &ConjugateGradients::default()];
    for solver in solvers {
        let problem = Elastostatics::new(&mesh, &model, solver).expect("valid model");
        for temperature in [300.0, 370.0, 300.0] {
            let nodes = vec![temperature; mesh.nodes().len()];
            let loads = ElasticLoads { temperature: Some(&nodes), ..Default::default() };
            let found = problem.solve(&loads).expect("solvable");
            let [young, _] = constants_at(temperature);
            let stress = -young * COEFFICIENT * (temperature - 323.0);
            let case = format!("{}, {temperature} K", problem.solver_name());
            let expected = [stress * SIZE[1] * SIZE[2], 0.0, 0.0];
            assert_force(found.forces.supports["x1"], expected, expected[0].abs(), &case);
        }
        // Without a temperature, there is no elasticity to take.
        let missing = Some(ElasticError::MissingTemperature("body".into()));
        assert_eq!(problem.solve(&ElasticLoads::default()).err(), missing);
        let nodes = vec![300.0; mesh.nodes().len()];
        let loads = ElasticLoads { temperature: Some(&nodes), ..Default::default() };
        let found = problem.solve(&loads).expect("solvable");
        assert_eq!(problem.stresses(&found, None).err(), missing);
    }
}

/// Tables with equal entries give the same as constants, for isotropic and orthotropic materials, standard and nearly incompressible elements.
#[test]
fn equal_entries_are_constants() {
    let mesh = Mesh::new(block_with_corners(Degree::Quadratic, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
    let nodes: Vec<_> = mesh.nodes().iter().map(|&[x, y, _]| 300.0 + 400.0 * x + 9000.0 * y * y).collect();
    for (name, material) in materials() {
        for formulation in [Formulation::Standard, Formulation::NearlyIncompressible] {
            let constant = (material.elasticity(), Expansion::isotropic(2e-5).expect("finite"));
            let tables = (
                Elasticity::table([250.0, 310.0, 500.0].map(|t| (t, constant.0.clone()))).expect("ascending"),
                Expansion::table(293.15, [250.0, 310.0, 500.0].map(|t| (t, constant.1.clone())))
                    .expect("ascending"),
            );
            let [a, b] = [constant, tables].map(|(elasticity, expansion)| {
                let model = ElasticModel {
                    elasticities: named([("body", elasticity)]),
                    expansions: named([("body", expansion)]),
                    stress_free_temperatures: named([("body", 320.0)]),
                    supports: named([("x0", Support::fixed())]),
                    formulations: named([("body", formulation)]),
                    ..Default::default()
                };
                let case = format!("{name}, {formulation:?}");
                solve(&mesh, &model, &ElasticLoads::default(), &nodes, 1e6, &case)
            });
            let size = a.0.values.as_flattened().iter().fold(0.0_f64, |max, u| max.max(u.abs()));
            for (a, b) in a.0.values.as_flattened().iter().zip(b.0.values.as_flattened()) {
                assert!((a - b).abs() <= SOLVER_PRECISION * size, "{name}, {formulation:?}: {a} and {b} m");
            }
            let all = |stresses: &Stresses| stresses.as_flattened().as_flattened().to_vec();
            let size = all(&a.1).iter().fold(0.0_f64, |max, s| max.max(s.abs()));
            for (a, b) in all(&a.1).iter().zip(all(&b.1)) {
                assert!((a - b).abs() <= SOLVER_PRECISION * size, "{name}, {formulation:?}: {a} and {b} Pa");
            }
        }
    }
}

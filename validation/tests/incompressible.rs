//! Nearly incompressible elements against exact solutions, separate programs and consequences of their definition (book chapter "Nearly
//! incompressible materials").
//!
//! G is the shear modulus and K the bulk modulus. Pressure is the negative mean of the three normal stresses.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::f64::consts::PI;

use thermo_fem::elastic::{
    Displacement, ElasticLoads, ElasticModel, Elastostatics, Formulation, Support, VectorValue,
};
use thermo_fem::element::quadrature::TET_4;
use thermo_fem::element::{Tet10, map_volume};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Elasticity, EngineeringConstants, Expansion, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, Vector, along, apply, assert_balanced,
    assert_balanced_within, assert_force_within, block_with_corners, body_axes, corner_supports,
    corner_values, cross, difference, displacement_error, dot, from_voigt, largest, manufactured,
    material_axes, materials, named, scaled, stress_points, sum, symmetric, tensor, turned, voigt,
};
use validation::exact::{
    CURVATURE, CYLINDER_EXPANSION, CYLINDER_RADII, CYLINDER_YOUNG,
    Condition::{self, Fixed, Pressure, Traction},
    Exact, FACES, Parts, STRESS, STRESS_FREE, assert_solution, cylinder, cylinder_scale, free_expansion,
    linear, normal, on_corners, patch_gradient, patch_test, quadratic, quadratic_stress, solve_block,
    stress_l2_error,
};
use validation::meshes::{
    Degree, add_faces, add_part, ball, block, distorted_grid, divide, hollow_cylinder, mapped, octahedron,
};
use validation::quadrature::{l2_error, tetrahedron};

use Formulation::{NearlyIncompressible, Standard};

type Stresses = Vec<[[f64; 6]; 4]>;

const X: Vector = [1.0, 0.0, 0.0];
const Y: Vector = [0.0, 1.0, 0.0];
const Z: Vector = [0.0, 0.0, 1.0];
/// Young's modulus in Pa, where its value does not matter.
const YOUNG: f64 = 1e9;
const ONLY: Parts<'static> = &[("body", NearlyIncompressible)];

/// Negative mean of the normal stresses.
fn pressure(stress: &[f64; 6]) -> f64 {
    -(stress[0] + stress[1] + stress[2]) / 3.0
}

fn bulk_modulus(young: f64, poisson: f64) -> f64 {
    young / (3.0 * (1.0 - 2.0 * poisson))
}

/// Precision of results if the ratio of K and G is about `ratio`. Rounding errors of the displacement, about 1e-14 of it in tests of ordinary materials, become errors of the
/// volume change, and the pressure is K times that. Ordinary materials get [`SOLVER_PRECISION`].
fn precision_for(ratio: f64) -> f64 {
    SOLVER_PRECISION.max(1e-12 * ratio)
}

fn quadratic_block(size: Vector, cells: [usize; 3]) -> MeshData {
    block(Degree::Quadratic, size, cells, 0.15)
}

/// Puts about half of the elements into each of the regions `soft` and `hard`, without any order, so that elements have from none to four neighbours of the other region.
fn scattered(mesh: MeshData) -> MeshData {
    divide(mesh, ["soft", "hard"], "between", |x| (1e4 * (x[0] + 1.7 * x[1] + 2.9 * x[2])).sin() > 0.0)
}

// Consistency.

/// Nearly incompressible along arbitrary axes. Without volume change under any stress, the rows of the compliance would sum to zero:
/// `1/E_i = a_ij + a_ik` with `a_ij = ν_ij / E_i`. Here `a_12, a_13, a_23 = 1, 2, 3` in 1/(12 GPa), and all ν are smaller by the factor `1 - share`.
fn nearly_incompressible_orthotropic(share: f64) -> Material {
    let unit = 12e9;
    let mut material = Material::orthotropic(material_axes());
    material.constants = EngineeringConstants {
        young: [unit / 3.0, unit / 4.0, unit / 5.0],
        poisson: [3.0 / 4.0, 2.0 / 3.0, 1.0 / 3.0].map(|v| v * (1.0 - share)),
        shear: [1.1e9, 0.8e9, 1.5e9],
    };
    material
}

/// Second derivatives like [`CURVATURE`], of which only the part `share` changes the volume. Its gradient `∂(div u)/∂x_j = Σ_k H_k[k][j]` is reduced
/// by changing `∂²u_j / ∂x_j²`. Then the pressure of a nearly incompressible material is of the size of the other stresses.
fn curvature(share: f64) -> [Tensor; 3] {
    let mut curvature = CURVATURE;
    for j in 0..3 {
        let slope: f64 = (0..3).map(|k| CURVATURE[k][k][j]).sum();
        curvature[j][j][j] -= (1.0 - share) * slope;
    }
    curvature
}

/// Uniform and linear strains belong to all quadratic elements, whatever the formulation: the bubbles vanish, and the volume change equals its projection. This needs exact
/// integrals of the products of a linear stress with the strain of every bubble, also in standard elements next to others, and the loads on the bubbles.
///
/// The displacement prescribed on the supports is a function, the tractions are linear, and the volume force is uniform. The sum of all forces
/// and every resultant are known.
#[test]
fn patch_tests_are_exact_for_all_formulations() {
    let whole = || block_with_corners(Degree::Quadratic, SIZE, [3, 2, 2], 0.15);
    let meshes: [(&str, MeshData, Parts<'_>); 3] = [
        ("one region", whole(), ONLY),
        (
            "two halves",
            divide(whole(), ["left", "right"], "between", |x| x[0] > 0.5 * SIZE[0]),
            &[("left", Standard), ("right", NearlyIncompressible)],
        ),
        ("scattered", scattered(whole()), &[("soft", NearlyIncompressible), ("hard", Standard)]),
    ];
    let materials = [
        ("compressible", Material::isotropic(YOUNG, 0.3), 1.0),
        ("nearly incompressible", Material::isotropic(YOUNG, 0.4999), 2e-4),
        ("orthotropic", Material::orthotropic(material_axes()), 1.0),
        ("nearly incompressible orthotropic", nearly_incompressible_orthotropic(2e-4), 2e-4),
    ];
    for (mesh_name, data, parts) in meshes {
        let mesh = Mesh::new(data).expect("valid mesh");
        for (name, material, share) in &materials {
            let gradient = patch_gradient(material);
            let uniform = Exact {
                displacement: &|x| linear(gradient, x),
                stress: &|_| STRESS,
                body_force: VectorValue::Uniform([0.0; 3]),
            };
            let case = format!("{mesh_name}, {name}");
            let precision = precision_for(1.0 / share);
            patch_test(&format!("{case}, uniform"), &mesh, parts, material, &uniform, precision);
            let curvature = curvature(*share);
            let bent = Exact {
                displacement: &|x| quadratic(gradient, curvature, x),
                stress: &|x| quadratic_stress(material, gradient, curvature, x),
                body_force: VectorValue::Uniform(material.body_force(curvature)),
            };
            patch_test(&format!("{case}, linear"), &mesh, parts, material, &bent, precision);
        }
    }
}

/// A rigid motion `u = t + ω × x` causes no stress, whether it is given at the nodes or by a support that moves, also in curved elements. Errors are relative to
/// `K |u| / h`, the stress that a rounding error of the displacement causes in an element of size h.
#[test]
fn rigid_motions_cause_no_stress() {
    const POISSON: f64 = 0.4999;
    let mut round = ball(Degree::Quadratic, 1);
    add_part(&mut round, "sphere", "x0", |x| x.iter().all(|&v| v > 0.0));
    round.regions[0].0 = "body".into();
    for (name, data, size) in [("straight", quadratic_block(SIZE, [3, 2, 2]), 0.03), ("curved", round, 0.5)] {
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ElasticModel {
            elasticities: named([("body", Material::isotropic(YOUNG, POISSON).elasticity())]),
            supports: named([("x0", Support::fixed())]),
            formulations: named([("body", NearlyIncompressible)]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for i in 0..6 {
            let axis = scaled(1e-3, IDENTITY[i % 3]);
            let motion =
                move |x: Vector| if i < 3 { axis } else { cross(axis, difference(x, [0.03, -0.02, 0.05])) };
            let values: Vec<_> = mesh.nodes().iter().map(|&x| motion(x)).collect();
            let scale = bulk_modulus(YOUNG, POISSON) * largest(values.iter().copied()) / size;
            let given = Displacement { values, ..Default::default() };
            let loads = ElasticLoads {
                displacements: named([("x0", VectorValue::Function(&motion))]),
                ..Default::default()
            };
            let solved = problem.solve(&loads).expect("valid loads");
            let error = displacement_error(&mesh, &solved.values, &motion);
            assert!(error <= SOLVER_PRECISION, "{name}, motion {i}: displacement error {error:e}");
            for (case, displacement) in [("given", &given), ("solved", &solved)] {
                let stresses = problem.stresses(displacement, None).expect("a value per node");
                let largest = stresses.iter().flatten().flatten().fold(0.0, |max: f64, s| max.max(s.abs()));
                assert!(largest <= 1e-12 * scale, "{name}, motion {i}, {case}: {:e}", largest / scale);
            }
            assert_balanced(&solved, scale * size * size, name);
        }
    }
}

/// The definition of the element, on strongly curved elements and for any elasticity: the stress is that of a strain whose deviator is the one of the displacement, and whose
/// volume change e is linear in the reference coordinates with
///
/// ```text
/// ∫ L_i (e - div u) dV = 0   for the four barycentric coordinates L_i .
/// ```
///
/// For displacements of the nodes alone, `div u` times the determinant of the mapping is a polynomial, and the integrals are exact with a rule of degree 5. Weights of the reference element
/// instead of the real volume would give another projection.
#[test]
fn volume_change_is_projected_over_the_real_volume() {
    let mut data = ball(Degree::Quadratic, 0);
    data.regions[0].0 = "body".into();
    let mesh = Mesh::new(data).expect("valid mesh");
    let Elements::Tet10(elements) = mesh.elements() else { unreachable!("quadratic elements") };
    let values: Vec<Vector> =
        mesh.nodes().iter().map(|&x| manufactured::displacement(scaled(0.1, x))).collect();
    let (rule, size) = (tetrahedron(5), largest(values.iter().copied()));
    for (name, material) in materials() {
        let model = ElasticModel {
            elasticities: named([("body", material.elasticity())]),
            formulations: named([("body", NearlyIncompressible)]),
            supports: named([("sphere", Support::fixed())]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let given = Displacement { values: values.clone(), ..Default::default() };
        let stresses = problem.stresses(&given, None).expect("a value per node");
        for (nodes, stresses) in elements.iter().zip(stresses) {
            let x = nodes.map(|n| mesh.nodes()[n]);
            let gradient = |xi: [f64; 3]| {
                let map = map_volume::<Tet10, 10>(&x, xi).expect("valid element");
                let part =
                    |i: usize, j: usize| (0..10).map(|a| values[nodes[a]][i] * map.gradients[a][j]).sum();
                (symmetric(tensor(part)), map.determinant)
            };
            let trace = |t: Tensor| t[0][0] + t[1][1] + t[2][2];
            let strains = stresses.map(|stress| material.strain(from_voigt(stress)));
            for (strain, point) in strains.iter().zip(TET_4.points) {
                let exact = gradient(point.xi).0;
                let shift = (trace(*strain) - trace(exact)) / 3.0;
                let error = tensor(|i, j| strain[i][j] - exact[i][j] - if i == j { shift } else { 0.0 });
                assert!(largest(error) <= 1e-12 * size, "{name}: deviator of the strain, error {error:?}");
            }
            let changes = corner_values(&strains.map(|strain| [trace(strain), 0.0, 0.0, 0.0, 0.0, 0.0]));
            let (mut moments, mut differences) = ([0.0; 4], 0.0_f64);
            for point in &rule {
                let [a, b, c] = point.xi;
                let barycentric = [1.0 - a - b - c, a, b, c];
                let (strain, determinant) = gradient(point.xi);
                let change: f64 = barycentric.iter().zip(&changes).map(|(l, v)| l * v[0]).sum();
                let difference = (change - trace(strain)) * determinant * point.weight;
                differences += difference.abs();
                moments.iter_mut().zip(barycentric).for_each(|(sum, l)| *sum += l * difference);
            }
            println!("{name}: moments {moments:?}, absolute differences {differences:.1e}");
            assert!(differences > 1e-3 * size, "the volume change is not linear itself");
            assert!(moments.iter().all(|m| m.abs() <= 1e-12 * size), "{name}: {moments:?}");
        }
    }
}

// Stability of the pressure.

/// Eigenvalues of a symmetric matrix in ascending order, by Jacobi's rotations.
fn eigenvalues(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let n = a.len();
    for _ in 0..30 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0.0 {
                    continue;
                }
                let angle = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
                let (sin, cos) = angle.sin_cos();
                for row in &mut a {
                    (row[p], row[q]) = (cos * row[p] - sin * row[q], sin * row[p] + cos * row[q]);
                }
                for k in 0..n {
                    (a[p][k], a[q][k]) = (cos * a[p][k] - sin * a[q][k], sin * a[p][k] + cos * a[q][k]);
                }
            }
        }
    }
    let mut values: Vec<_> = (0..n).map(|i| a[i][i]).collect();
    values.sort_by(f64::total_cmp);
    values
}

/// Spectrum of the standard elements below: eleven zeros and these values with their multiplicities.
const STANDARD_SPECTRUM: [(f64, usize); 8] = [
    (0.0, 11),
    (0.09160941131045, 3),
    (0.1578947368421, 5),
    (0.1875, 3),
    (0.3, 3),
    (0.4285714285714, 3),
    (0.5454545454545, 1),
    (0.5711812863639687, 3),
];
/// Spectra of the nearly incompressible elements below, with exact integrals and with the rule of 14 points and degree 5. Only the product of a cell bubble with itself has a
/// higher degree, 6; the rule overestimates it by 6.9 %.
const STABLE_SPECTRUM: [(f64, f64, usize); 14] = [
    (0.0, 0.0, 1),
    (0.1893890667340632, 0.1881863268101431, 3),
    (0.1915662338186185, 0.1909470013443555, 2),
    (0.2313416262840004, 0.2151472916636692, 1),
    (0.2732511312668892, 0.2623527317346756, 3),
    (0.2813862050047242, 0.2666311301355795, 2),
    (0.3718009448970231, 0.3700230738090096, 3),
    (0.3775829097734196, 0.3708740508633475, 3),
    (0.4605892905850763, 0.4587679619920942, 3),
    (0.4853463673029003, 0.483465200879198, 3),
    (0.5250575595974786, 0.5232390685364081, 3),
    (0.5620840784460518, 0.5550788888449045, 1),
    (0.6348781141173311, 0.6332721490926049, 1),
    (0.6403941930452162, 0.6393889143989272, 3),
];

/// Every element pressure that is linear in each element must be controlled by the displacement, on a mesh where the piecewise constant pressure
/// `sgn(x) sgn(y) sgn(z)` has no effect on quadratic displacements: the octahedron divided at its centre (Diening, Storn and Tscherpel 2021, proposition in
/// the section on the P2-P0 element).
///
/// The surface is held, and the temperature is linear in each element, independent of its neighbours, so that the free volume change `θ` is an arbitrary such
/// function. With the load `∫ K θ div v`, the pressure p solves
///
/// ```text
/// p = K (θ - Π div u),   ∫ 2 G dev ε(u) : dev ε(v) dV = ∫ p div v dV ,
/// ```
///
/// so that `θ = (1/K + S/G) p`, with the operator `S = B A⁻¹ Bᵀ` of the pressure for G = 1. An eigenvalue s of S is the square of the inf-sup constant of its eigenvector, and turns θ
/// into `p = θ / (1/K + s/G)`: bounded by `G θ / s` for any K, but growing with K where s = 0. Only the uniform pressure may do that here, because the volume of the body is fixed.
///
/// The functions that are 1 at one of the 32 stress points and 0 at the others are orthogonal, because the rule of these points is exact for products of linear functions. All elements
/// have the same volume, so the matrix of the pressures at the points is symmetric and has the eigenvalues of the operator.
///
/// The spectra come from a separate program (Python, dense matrices, Gauss-Legendre rules), which also reproduces the proposition: for constant pressures on
/// quadratic displacements, two eigenvalues vanish. Standard quadratic elements with straight edges correspond to the unstable pair of quadratic displacement and discontinuous linear
/// pressure, which has ten spurious pressures here. A rule of degree 5 or more puts the values of the stable elements between those given.
#[test]
fn every_pressure_is_controlled_on_the_octahedron() {
    const SHEAR: f64 = 1e6;
    const EXPANSION: f64 = 1e-4;
    const HEATING: f64 = 50.0;
    let mesh = Mesh::new(octahedron()).expect("valid mesh").split(&["inside"]).expect("internal surface");
    assert_eq!(mesh.nodes().len(), 80, "every element has its own nodes");
    let regions: [String; 8] = std::array::from_fn(|e| format!("t{e}"));
    for formulation in [Standard, NearlyIncompressible] {
        for ratio in [10.0, 1e6_f64] {
            let bulk = ratio * SHEAR;
            let young = 9.0 * bulk * SHEAR / (3.0 * bulk + SHEAR);
            let of_all = |value: f64| regions.iter().map(|name| (name.clone(), value)).collect();
            let elasticity = Elasticity::from_bulk_modulus(young, bulk).expect("valid");
            let expansion = Expansion::isotropic(EXPANSION).expect("finite");
            let model = ElasticModel {
                elasticities: regions.iter().map(|name| (name.clone(), elasticity)).collect(),
                expansions: regions.iter().map(|name| (name.clone(), expansion)).collect(),
                stress_free_temperatures: of_all(STRESS_FREE),
                formulations: regions.iter().map(|name| (name.clone(), formulation)).collect(),
                supports: named([("sphere", Support::fixed())]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let mut response = vec![vec![0.0; 32]; 32];
            for column in 0..32 {
                let mut peak = [[0.0; 6]; 4];
                peak[column % 4][0] = HEATING;
                let corners = corner_values(&peak).map(|v| v[0]);
                let middle = |a: usize, b: usize| 0.5 * (corners[a] + corners[b]);
                let values = [
                    corners[0],
                    corners[1],
                    corners[2],
                    corners[3],
                    middle(0, 1),
                    middle(1, 2),
                    middle(0, 2),
                    middle(0, 3),
                    middle(1, 3),
                    middle(2, 3),
                ];
                let mut temperature = vec![STRESS_FREE; mesh.nodes().len()];
                for (&node, value) in mesh.elements().nodes(column / 4).iter().zip(values) {
                    temperature[node] += value;
                }
                let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
                let found = problem.solve(&loads).expect("valid loads");
                let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
                for (row, stress) in stresses.iter().flatten().enumerate() {
                    response[row][column] = pressure(stress) / (3.0 * EXPANSION * HEATING * SHEAR);
                }
            }
            let size = response.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
            for i in 0..32 {
                for j in 0..i {
                    let difference = (response[i][j] - response[j][i]).abs() / size;
                    assert!(difference <= SOLVER_PRECISION, "the response is symmetric: {difference:e}");
                }
            }
            // From p / (G θ) = 1 / (G/K + s), largest first.
            let mut found: Vec<_> =
                eigenvalues(response).into_iter().map(|p| 1.0 / p - 1.0 / ratio).collect();
            found.sort_by(f64::total_cmp);
            println!("{formulation:?}, K = {ratio:e} G: {:.4?}", found);
            let expected: Vec<(f64, f64)> = match formulation {
                Standard => STANDARD_SPECTRUM
                    .iter()
                    .flat_map(|&(s, count)| std::iter::repeat_n((s, s), count))
                    .collect(),
                NearlyIncompressible => STABLE_SPECTRUM
                    .iter()
                    .flat_map(|&(exact, rule, count)| std::iter::repeat_n((rule, exact), count))
                    .collect(),
            };
            assert_eq!(expected.len(), 32);
            for (found, (low, high)) in found.into_iter().zip(expected) {
                // The largest pressures are K/G, and an error δ of p changes s by `s² δ`.
                let limit = SOLVER_PRECISION * ratio;
                assert!(
                    found >= low - limit && found <= high + limit,
                    "{formulation:?}, K = {ratio:e} G: {found} is not between {low} and {high}"
                );
            }
        }
    }
}

// Smooth solutions.

/// Smooth field that hardly changes the volume: `u = v + (1 - 2 ν) w`. In the component v_k of the isochoric part, a product of sines, the factor that depends
/// on x_k is missing, so that `div v = 0`. The other part w is the product of three sines. The pressure
/// `p = -K div u = -E/3 div w` is then the same for every ν.
///
/// All derivatives are those of the [manufactured] fields, and stress and volume force follow from Hooke's law of the material.
#[derive(Debug, Clone, Copy)]
struct Flow(Material);

impl Flow {
    fn derivative(&self, x: Vector, k: usize, derivatives: &[usize]) -> f64 {
        let share = 1.0 - 2.0 * self.0.constants.poisson[0];
        manufactured::isochoric(x, k, derivatives) + share * manufactured::derivative(x, k, derivatives)
    }

    fn displacement(&self, x: Vector) -> Vector {
        std::array::from_fn(|k| self.derivative(x, k, &[]))
    }

    fn stress(&self, x: Vector) -> Tensor {
        self.0.stress(symmetric(tensor(|k, l| self.derivative(x, k, &[l]))))
    }

    fn body_force(&self, x: Vector) -> Vector {
        self.0.body_force(std::array::from_fn(|k| tensor(|l, j| self.derivative(x, k, &[l, j]))))
    }
}

/// Root mean squares over the stress points in Pa: errors of the stress and of the pressure, and the exact stress. The square of a stress is the sum over all nine components.
fn stress_errors(mesh: &Mesh, stresses: &Stresses, exact: impl Fn(Vector) -> Tensor) -> [f64; 3] {
    let square = |t: Tensor| t.into_iter().flatten().map(|s| s * s).sum::<f64>();
    let (mut squares, mut count) = ([0.0; 3], 0.0);
    for (stress, x) in stresses.iter().flatten().zip(stress_points(mesh).into_iter().flatten()) {
        let (found, exact) = (from_voigt(*stress), exact(x));
        let difference = tensor(|i, j| found[i][j] - exact[i][j]);
        let mean = (difference[0][0] + difference[1][1] + difference[2][2]) / 3.0;
        squares = [squares[0] + square(difference), squares[1] + mean * mean, squares[2] + square(exact)];
        count += 1.0;
    }
    squares.map(|sum| (sum / count).sqrt())
}

/// `(∫ |u_h - u|² dV / V)^½`, where u_h is the quadratic field of the nodal values.
fn l2_displacement(mesh: &Mesh, found: &[Vector], exact: impl Fn(Vector) -> Vector) -> f64 {
    let squares = (0..3).map(|d| {
        let component: Vec<_> = found.iter().map(|u| u[d]).collect();
        l2_error(mesh, &component, |x| exact(x)[d]).powi(2)
    });
    let volume: f64 = mesh.regions().iter().map(|region| mesh.volume(region)).sum();
    (squares.sum::<f64>() / volume).sqrt()
}

fn orders(errors: &[f64], cells: &[usize]) -> Vec<f64> {
    (1..errors.len())
        .map(|i| (errors[i - 1] / errors[i]).ln() / (cells[i] as f64 / cells[i - 1] as f64).ln())
        .collect()
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

/// Solves for a [`Flow`] with the given faces in a block of `n` cells per direction. Returns the relative errors of displacement, stress and pressure.
fn flow_errors(
    size: Vector,
    n: usize,
    poisson: f64,
    formulation: Formulation,
    conditions: &[Condition; 6],
) -> [f64; 3] {
    let flow = Flow(Material::isotropic(YOUNG, poisson));
    let mesh = Mesh::new(quadratic_block(size, [n; 3])).expect("valid mesh");
    let (stress, body_force) = (|x: Vector| flow.stress(x), |x: Vector| flow.body_force(x));
    let exact = Exact {
        displacement: &|x| flow.displacement(x),
        stress: &stress,
        body_force: VectorValue::Function(&body_force),
    };
    let (found, stresses) = solve_block(&mesh, &[("body", formulation)], &flow.0, conditions, &[], &exact);
    let [_, error, scale] = stress_errors(&mesh, &stresses, stress);
    let ratio = bulk_modulus(1.0, poisson) * 3.0;
    assert_balanced_within(precision_for(ratio), &found, scale * size[0] * size[1], "flow");
    [
        l2_displacement(&mesh, &found.values, |x| flow.displacement(x)) / manufactured::size(),
        stress_l2_error(&mesh, &stresses, &stress),
        error / scale,
    ]
}

/// The pressure in blocks of one and eight cells of six elements, as large as about a quarter of the wave of the solution and then smaller by factors of two.
///
/// With a finite K, the part of the pressure that belongs to the eigenvalue s is smaller by the factor `1 / (1 + G/(s K))`, see
/// [`every_pressure_is_controlled_on_the_octahedron`]. So results for ν = 0.4999 and 0.499999 may differ by some `G/(s K)`, 2e-3 for
/// s = 0.1. Spurious pressures have s = 0 and grow with K instead, which the standard elements show.
/// The pressure is interpolated linearly, so that its error shrinks with the square of the size.
#[test]
fn pressure_is_accurate_in_coarse_meshes() {
    let conditions = [Fixed, Traction, Fixed, Pressure, Traction, Fixed];
    for cells in [1, 2] {
        let run = |poisson: f64, formulation: Formulation| {
            [1.0, 0.5, 0.25, 0.125].map(|factor| {
                flow_errors(SIZE.map(|l| factor * l), cells, poisson, formulation, &conditions)[2]
            })
        };
        let all = [0.3, 0.49, 0.4999, 0.499999].map(|poisson| {
            let errors = run(poisson, NearlyIncompressible);
            let order = (errors[2] / errors[3]).log2();
            println!("{cells} cells, ν = {poisson}: errors {}, order {order:.3}", short(&errors));
            assert!((order - 2.0).abs() < 0.15, "{cells} cells, ν = {poisson}: order {order}");
            errors
        });
        for (a, b) in all[2].iter().zip(all[3]) {
            assert!(
                (a / b - 1.0).abs() < 1e-2,
                "{cells} cells: error {a} for ν = 0.4999 and {b} for 0.499999"
            );
        }
        println!("{cells} cells, standard: {}", short(&run(0.499999, Standard)));
    }
}

fn assert_flow_orders(cells: &[usize]) {
    let conditions = [Fixed, Fixed, Fixed, Pressure, Traction, Fixed];
    for poisson in [0.3, 0.4999] {
        let errors: Vec<_> =
            cells.iter().map(|&n| flow_errors(SIZE, n, poisson, NearlyIncompressible, &conditions)).collect();
        for (i, (quantity, order)) in
            [("displacement", 3.0), ("stress", 2.0), ("pressure", 2.0)].into_iter().enumerate()
        {
            let errors: Vec<_> = errors.iter().map(|e| e[i]).collect();
            let orders = orders(&errors, cells);
            println!("ν = {poisson}, {quantity}: errors {}, orders {orders:.3?}", short(&errors));
            assert!((orders[orders.len() - 1] - order).abs() < 0.15, "{quantity}: orders {orders:?}");
        }
    }
}

#[test]
fn elements_converge_for_smooth_solutions() {
    assert_flow_orders(&[3, 6]);
}

#[test]
#[ignore = "slow: 3000 elements with bubbles, twice"]
fn orders_hold_under_further_refinement() {
    assert_flow_orders(&[4, 8]);
}

// Hollow cylinders under pressure.

/// Part of a hollow cylinder with the constants A in Pa and B in N of its solution.
#[derive(Debug, Clone, Copy)]
struct Ring {
    radii: [f64; 2],
    young: f64,
    poisson: f64,
    a: f64,
    b: f64,
}

impl Ring {
    fn new(radii: [f64; 2], young: f64, poisson: f64) -> Self {
        Self { radii, young, poisson, a: 0.0, b: 0.0 }
    }

    fn compliance(&self) -> f64 {
        (1.0 + self.poisson) / self.young
    }

    fn radial(&self, r: f64) -> [f64; 2] {
        let u = self.compliance() * ((1.0 - 2.0 * self.poisson) * self.a * r + self.b / r);
        [u, self.a - self.b / (r * r)]
    }

    fn displacement(&self, x: Vector) -> Vector {
        let r = x[0].hypot(x[1]);
        let [u, _] = self.radial(r);
        [u * x[0] / r, u * x[1] / r, 0.0]
    }

    fn stress(&self, x: Vector) -> Tensor {
        let r = x[0].hypot(x[1]);
        let axes = [[x[0] / r, -x[1] / r, 0.0], [x[1] / r, x[0] / r, 0.0], Z];
        let normal = [self.radial(r)[1], self.a + self.b / (r * r), 2.0 * self.poisson * self.a];
        turned(axes, tensor(|i, j| if i == j { normal[i] } else { 0.0 }))
    }
}

/// Concentric rings with the inner pressure `p` and nothing outside, without axial strain. In each ring (Lamé)
///
/// ```text
/// u_r = (1 + ν)/E ((1 - 2 ν) A r + B / r),   σ_r = A - B / r²,   σ_θ = A + B / r²,   σ_z = ν (σ_r + σ_θ) = 2 ν A ,
/// ```
///
/// which is in equilibrium, `σ_r' + (σ_r - σ_θ) / r = 0`. The pressure `-2 (1 + ν) A / 3` is uniform in each ring. From u_r and σ_r at the inner radius r of a ring follow
/// `A = (E u_r / ((1 + ν) r) + σ_r) / (2 - 2 ν)` and `B = r² (A - σ_r)`, and from them the values at the next ring. The displacement
/// of the inner surface follows from `σ_r = 0` at the last radius.
fn under_pressure(mut rings: Vec<Ring>, p: f64) -> Vec<Ring> {
    let through = |rings: &mut Vec<Ring>, mut u: f64, mut stress: f64| {
        for ring in rings {
            let [r, outer] = ring.radii;
            ring.a = (u / (ring.compliance() * r) + stress) / (2.0 - 2.0 * ring.poisson);
            ring.b = r * r * (ring.a - stress);
            [u, stress] = ring.radial(outer);
        }
        stress
    };
    let unit = rings[0].radii[0] * 1e-3;
    let by_pressure = through(&mut rings, 0.0, -p);
    let by_displacement = through(&mut rings, unit, 0.0);
    through(&mut rings, -by_pressure / by_displacement * unit, -p);
    rings
}

/// Solves a sector of 22.5 degrees of the rings with `cells` along the radius of each ring, `around` the axis and one along it. An oblique support holds one of its sides. Ring i belongs to the region `steel` or, if it is odd, to `rubber`.
/// Returns the relative errors of the displacement (L2), and of stress and pressure at the stress points relative to the inner pressure.
fn ring_errors(
    rings: &[Ring],
    cells: &[usize],
    around: usize,
    formulation: Formulation,
    split: bool,
) -> [f64; 3] {
    const PRESSURE: f64 = 1e6;
    let mut planes = vec![rings[0].radii[0]];
    for (ring, &n) in rings.iter().zip(cells) {
        let [a, b] = ring.radii;
        planes.extend((1..=n).map(|i| if i == n { b } else { a + (b - a) * i as f64 / n as f64 }));
    }
    const ANGLE: f64 = PI / 8.0;
    let angles: Vec<_> = (0..=around).map(|i| ANGLE * i as f64 / around as f64).collect();
    let height = ANGLE * rings[0].radii[0] / around as f64;
    let names = ["inner", "outer", "start", "end", "bottom", "top"];
    let mesh = mapped(Degree::Quadratic, [&planes, &angles, &[0.0, height]], names, |[r, angle, z]| {
        [r * angle.cos(), r * angle.sin(), z]
    });
    let ring_at = |x: Vector| {
        let r = x[0].hypot(x[1]);
        rings.iter().rposition(|ring| r > ring.radii[0]).unwrap_or(0)
    };
    let mut mesh = mesh;
    let mut parts = vec![("steel", 0)];
    if rings.len() == 1 {
        mesh.regions[0].0 = "steel".into();
    } else {
        mesh = divide(mesh, ["steel", "rubber"], "bond", |x| ring_at(x) % 2 == 1);
        parts.push(("rubber", 1));
    }
    let mut mesh = Mesh::new(mesh).expect("valid mesh");
    if split {
        mesh = mesh.split(&["bond"]).expect("internal surface");
    }
    let last = parts.len() - 1;
    let model =
        ElasticModel {
            elasticities: named(parts.iter().map(|&(name, i)| {
                (name, Material::isotropic(rings[i].young, rings[i].poisson).elasticity())
            })),
            formulations: named([(parts[last].0, formulation)]),
            supports: named(
                [("start", Y), ("end", [-ANGLE.sin(), ANGLE.cos(), 0.0]), ("bottom", Z), ("top", Z)]
                    .map(|(name, d)| (name, along(&[d]))),
            ),
            ..Default::default()
        };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let loads =
        ElasticLoads { pressures: named([("inner", Value::Uniform(PRESSURE))]), ..Default::default() };
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found, None).expect("a value per node");
    assert_balanced_within(1e-9, &found, PRESSURE * height * rings[0].radii[0], "rings");

    let exact = under_pressure(rings.to_vec(), PRESSURE);
    let displacement = |x: Vector| exact[ring_at(x)].displacement(x);
    let scale = largest(mesh.nodes().iter().map(|&x| displacement(x)));
    // Regions differ in the stress, so the ring of an element decides, not that of the point.
    let (mut errors, mut count) = ([0.0; 2], 0.0);
    for (e, (stresses, points)) in stresses.iter().zip(stress_points(&mesh)).enumerate() {
        let ring =
            exact[ring_at(scaled(0.25, sum(mesh.elements().nodes(e)[..4].iter().map(|&n| mesh.nodes()[n]))))];
        for (stress, x) in stresses.iter().zip(points) {
            let exact = ring.stress(x);
            let difference = tensor(|i, j| from_voigt(*stress)[i][j] - exact[i][j]);
            errors[0] += difference.into_iter().flatten().map(|d| d * d).sum::<f64>();
            errors[1] += (pressure(stress) - 2.0 * (1.0 + ring.poisson) * ring.a / -3.0).powi(2);
            count += 1.0;
        }
    }
    let [stress, mean] = errors.map(|e| (e / count).sqrt() / PRESSURE);
    [l2_displacement(&mesh, &found.values, displacement) / scale, stress, mean]
}

/// Errors of the cylinder `b = 2 a` with `n` cells through its wall. `p/n²` and `0.048/n³` are limits for all ν:
///
/// - The hoop stress varies most at the inner surface, where its second derivative is `6 B / a⁴ = 8 p / a²` with `B = p a² b² / (b² - a²)`. Linear interpolation over a cell of
///   height `h = a/n` is wrong there by `h²/8` times that, `p/n²`.
/// - The displacement is mainly `(1 + ν) B / (E r)`. Quadratic interpolation over the cell is wrong by `h³ / (72 √3)` times the third derivative, `6/a⁴` of the same factor. This is
///   `0.048/n³` of the largest displacement.
///
/// The orders are 3 for the displacement and 2 for its gradient and the pressure (Crouzeix and Raviart 1973, equations (4.34) and (4.35) and theorem 6, for this element and
/// bodies with flat faces). Curved elements approach order 2 slowly from below.
fn cylinder_errors(cells: &[usize], poisson: f64, formulation: Formulation) -> Vec<[f64; 3]> {
    let cylinder = [Ring::new([0.05, 0.1], YOUNG, poisson)];
    let errors: Vec<_> =
        cells.iter().map(|&n| ring_errors(&cylinder, &[n], n.div_ceil(4), formulation, false)).collect();
    for (i, quantity) in ["displacement", "stress", "pressure"].into_iter().enumerate() {
        let errors: Vec<_> = errors.iter().map(|e| e[i]).collect();
        println!(
            "{formulation:?}, ν = {poisson}, {quantity}: {}, {:.3?}",
            short(&errors),
            orders(&errors, cells)
        );
    }
    errors
}

fn is_accurate(n: usize, [displacement, stress, pressure]: [f64; 3]) -> bool {
    let n = n as f64;
    displacement <= 0.048 / n.powi(3) && stress <= 1.0 / (n * n) && pressure <= 1.0 / (n * n)
}

#[test]
fn thick_cylinder_is_accurate_for_all_poisson_ratios() {
    let cells = [8, 16];
    for poisson in [0.3, 0.49, 0.499, 0.4999] {
        for (n, errors) in cells.into_iter().zip(cylinder_errors(&cells, poisson, NearlyIncompressible)) {
            assert!(is_accurate(n, errors), "ν = {poisson}, {n} cells: {errors:?}");
        }
    }
    let locked = cylinder_errors(&cells, 0.4999, Standard)[1];
    assert!(locked[1] > 1.0 / 256.0, "standard elements exceed the limit: {locked:?}");
}

#[test]
#[ignore = "slow: up to 6000 elements with bubbles"]
fn thick_cylinder_converges_for_all_poisson_ratios() {
    let cells = [32, 64];
    for poisson in [0.3, 0.49, 0.499, 0.4999] {
        let errors = cylinder_errors(&cells, poisson, NearlyIncompressible);
        assert!(is_accurate(64, errors[1]), "ν = {poisson}: {errors:?}");
        // The displacement converges faster than in general, because it depends only on the radius.
        for (i, order) in [3.0, 2.0, 2.0].into_iter().enumerate() {
            let found = (errors[0][i] / errors[1][i]).log2();
            assert!(found > order - 0.15, "ν = {poisson}: order {found} instead of {order}");
        }
    }
    cylinder_errors(&cells, 0.4999, Standard);
}

/// Rubber between two steel tubes, with standard elements in the steel. The solution is smooth in each ring, so that the orders hold. A joint in the mesh changes nothing.
#[test]
fn rubber_between_steel_tubes_converges() {
    let rings = [
        Ring::new([0.05, 0.07], 200e9, 0.3),
        Ring::new([0.07, 0.075], 3e6, 0.4999),
        Ring::new([0.075, 0.1], 200e9, 0.3),
    ];
    let cells = [2, 4, 8];
    let run = |n: usize, split| ring_errors(&rings, &[2 * n, n, 2 * n], n, NearlyIncompressible, split);
    let errors = cells.map(|n| run(n, false));
    for (i, (quantity, order)) in
        [("displacement", 3.0), ("stress", 2.0), ("pressure", 2.0)].into_iter().enumerate()
    {
        let orders = orders(&errors.map(|e| e[i]), &cells);
        println!("rings, {quantity}: {}, {orders:.3?}", short(&errors.map(|e| e[i])));
        assert!(orders[1] > order - 0.15, "{quantity}: orders {orders:?}");
    }
    for (split, whole) in run(4, true).into_iter().zip(errors[1]) {
        assert!(
            (split - whole).abs() <= precision_for(5e3),
            "errors {split:e} with a joint, {whole:e} without"
        );
    }
}

// Supports, loads and joints of elements with bubbles.

/// Adds the mirror image at the plane x = 0, where the surface `x0` lies. The other surfaces and the regions continue in the image.
fn mirrored(mut data: MeshData) -> MeshData {
    let mut image: Vec<usize> = Vec::new();
    for n in 0..data.nodes.len() {
        let [x, y, z] = data.nodes[n];
        if x == 0.0 {
            image.push(n);
        } else {
            image.push(data.nodes.len());
            data.nodes.push([-x, y, z]);
        }
    }
    data.node_tags = (1..=data.nodes.len() as u64).collect();
    let Elements::Tet10(elements) = &mut data.elements else { unreachable!("quadratic elements") };
    let count = elements.len();
    // Exchanging two corners restores the orientation.
    elements.extend_from_within(..);
    for nodes in &mut elements[count..] {
        *nodes = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8].map(|n| image[nodes[n]]);
    }
    data.element_tags = (1..=2 * count as u64).collect();
    for (_, elements) in &mut data.regions {
        elements.extend(elements.clone().into_iter().map(|e| e + count));
    }
    data.surfaces.retain(|(name, _)| name != "x0");
    for (_, triangles) in &mut data.surfaces {
        let Triangles::Tri6(all) = triangles else { unreachable!("quadratic elements") };
        let images: Vec<_> = all.iter().map(|t| [0, 2, 1, 5, 4, 3].map(|n| image[t[n]])).collect();
        all.extend(images);
    }
    data
}

/// A body with a plane of symmetry is the same problem as one half that slides on this plane. At the plane, the support must hold the centres of faces
/// at right angles to it and leave them free along it, as the other half does.
#[test]
fn half_a_symmetric_body_behaves_like_the_whole() {
    for (name, half, parts) in [
        ("one region", quadratic_block(SIZE, [2, 2, 2]), ONLY),
        (
            "scattered",
            scattered(quadratic_block(SIZE, [2, 2, 2])),
            &[("soft", NearlyIncompressible), ("hard", Standard)][..],
        ),
    ] {
        let whole = mirrored(half.clone());
        let count = half.nodes.len();
        let material = Material::isotropic(YOUNG, 0.4999);
        let run = |data: MeshData, is_half: bool| {
            let mesh = Mesh::new(data).expect("valid mesh");
            let mut model = ElasticModel {
                elasticities: named(parts.iter().map(|&(name, _)| (name, material.elasticity()))),
                formulations: named(parts.iter().copied()),
                supports: named([("z0", Support::fixed())]),
                ..Default::default()
            };
            if is_half {
                model.supports.insert("x0".into(), along(&[X]));
            }
            // Symmetric: components along x are odd functions of x.
            let traction = |x: Vector| [2e7 * x[0], 1e5 * (20.0 * x[1]).cos(), -3e7 * x[0].abs()];
            let pressure = |x: Vector| 1e6 * (1.0 + (30.0 * x[2]).sin());
            let body_force = |x: Vector| [1e7 * x[0], 2e6, 1e7 * x[1]];
            let loads = ElasticLoads {
                tractions: named([("z1", VectorValue::Function(&traction))]),
                pressures: named([("x1", Value::Function(&pressure))]),
                body_forces: named(parts.iter().map(|&(name, _)| (name, VectorValue::Function(&body_force)))),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let stresses = problem.stresses(&found, None).expect("a value per node");
            (found, stresses)
        };
        let ((half, half_stress), (whole, whole_stress)) = (run(half, true), run(whole, false));
        let precision = precision_for(5e3);
        let scale = largest(half.values.iter().copied());
        let error =
            largest(half.values.iter().zip(&whole.values[..count]).map(|(&a, &b)| difference(a, b))) / scale;
        let (error_of_stress, scale) = largest_difference(&half_stress, &whole_stress[..half_stress.len()]);
        println!("{name}: displacement {error:.1e}, stress {:.1e}", error_of_stress / scale);
        assert!(error <= precision, "{name}: displacement {error:e}");
        assert!(error_of_stress <= precision * scale, "{name}: stress {error_of_stress:e} of {scale:e} Pa");
        // Both halves push alike along y and z, and the pressures on x1 and its image cancel.
        for (d, factor) in [(0, 0.0), (1, 2.0), (2, 2.0)] {
            let [half, whole] = [&half, &whole].map(|found| found.forces.supports["z0"][d]);
            let scale = scale * SIZE[0] * SIZE[1];
            assert!((whole - factor * half).abs() <= precision * scale, "{name}: {whole} N and {half} N");
        }
    }
}

/// Largest difference of components, and the largest component.
fn largest_difference(a: &[[[f64; 6]; 4]], b: &[[[f64; 6]; 4]]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().flatten().flatten().zip(b.iter().flatten().flatten());
    pairs.fold((0.0, 0.0), |(error, scale), (a, b)| (error.max((a - b).abs()), scale.max(b.abs())))
}

/// Function of third degree in m, whose volume change is not zero.
fn cubic(x: Vector) -> Vector {
    let [x, y, z] = x.map(|v| v / 0.1);
    [
        1e-3 * (x * x * x - 2.0 * x * y * z + 0.5 * y * y),
        1e-3 * (y * y * x + z * z * z - 0.3 * y * z * z),
        1e-3 * (0.8 * z * z * x - x * x * y + 0.4 * z * z * z),
    ]
}

fn cubic_divergence(x: Vector) -> f64 {
    let [x, y, z] = x.map(|v| v / 0.1);
    1e-2 * (3.0 * x * x - 2.0 * y * z + 2.0 * x * y - 0.3 * z * z + 1.6 * x * z + 1.2 * z * z)
}

/// Mean over the body of a function of degree 2 or less in every element, from its values at the stress points.
fn mean(mesh: &Mesh, at_points: impl Iterator<Item = f64>) -> f64 {
    let volumes = mesh.elements();
    let corner = |e: usize, c: usize| mesh.nodes()[volumes.nodes(e)[c]];
    let volume = |e: usize| {
        let [a, b, c] = [1, 2, 3].map(|c| difference(corner(e, c), corner(e, 0)));
        dot(cross(a, b), c)
    };
    let (sum, total) = at_points.enumerate().fold((0.0, 0.0), |(sum, total), (i, value)| {
        let weight = volume(i / 4);
        (sum + weight * value, total + weight)
    });
    sum / total
}

/// A surface prescribes the displacement also at the centres of its faces. If all faces of the boundary follow a function g of third degree at their seven points, the volume
/// flow `∫ g·n dA` through each of them is exact: this needs the weights 3/60 at the corners, 8/60 at the middles of the edges and 27/60 at the centre, which are exact for
/// polynomials of degree 3. The projection keeps the mean of the volume change, so that
///
/// ```text
/// mean pressure = -K (∫ g·n dA) / V = -K mean(div g) ,
/// ```
///
/// whatever happens inside. Without the centres, the flow is wrong, and in nearly incompressible materials the pressure even more.
///
/// A node set holds only its nodes. The centres can then move so that the volume does not change, at the cost of shear stress. Then the pressure is not of the order `K div g`.
#[test]
fn surfaces_prescribe_the_displacement_at_the_centres_of_their_faces() {
    let material = Material::isotropic(YOUNG, 0.4999);
    let bulk = bulk_modulus(YOUNG, 0.4999);
    let names = FACES.map(|face| face.0);
    for q in [IDENTITY, body_axes()] {
        let mut data = quadratic_block(SIZE, [2, 2, 1]);
        for name in names {
            add_part(&mut data, name, &format!("{name} again"), |_| true);
        }
        let boundary = |x: &Vector| (0..3).any(|d| x[d] == 0.0 || x[d] == SIZE[d]);
        let nodes = (0..data.nodes.len()).filter(|&n| boundary(&data.nodes[n])).collect();
        data.node_sets.push(("boundary".into(), nodes));
        data.nodes.iter_mut().for_each(|x| *x = apply(q, *x));
        let mesh = Mesh::new(data).expect("valid mesh");
        let normals = FACES.map(|face| apply(q, normal(face)));
        let sides =
            normals.map(|n| [cross(n, apply(q, [1.0, 2.0, 3.0])), cross(n, apply(q, [3.0, 1.0, -1.0]))]);
        let fixed = names.map(|name| (name.to_owned(), Support::fixed()));
        let rollers: [_; 6] = std::array::from_fn(|i| (names[i].to_owned(), along(&[normals[i]])));
        let both: Vec<_> = (0..6)
            .flat_map(|i| {
                [
                    (names[i].to_owned(), along(&[normals[i]])),
                    (format!("{} again", names[i]), along(&sides[i])),
                ]
            })
            .collect();
        let run = |supports: &[(String, Support)]| {
            let model = ElasticModel {
                elasticities: named([("body", material.elasticity())]),
                formulations: named([("body", NearlyIncompressible)]),
                supports: supports.iter().cloned().collect(),
                ..Default::default()
            };
            let displacements =
                supports.iter().map(|(name, _)| (name.clone(), VectorValue::Function(&cubic))).collect();
            let loads = ElasticLoads { displacements, ..Default::default() };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let stresses = problem.stresses(&found, None).expect("a value per node");
            (mean(&mesh, stresses.iter().flatten().map(pressure)), stresses)
        };
        let expected = -bulk * mean(&mesh, stress_points(&mesh).into_iter().flatten().map(cubic_divergence));
        let [(by_fixed, all), (by_rollers, _), (by_both, same)] = [&fixed[..], &rollers, &both].map(run);
        let (by_nodes, _) = run(&[("boundary".to_owned(), Support::fixed())]);
        println!("{by_fixed:e} {by_rollers:e} {by_both:e} {by_nodes:e} expected {expected:e}");
        for (case, found) in [("fixed", by_fixed), ("rollers", by_rollers), ("both", by_both)] {
            let error = (found / expected - 1.0).abs();
            assert!(error <= SOLVER_PRECISION, "{case}: mean pressure {found:e} instead of {expected:e} Pa");
        }
        let (error, scale) = largest_difference(&same, &all);
        assert!(error <= precision_for(5e3) * scale, "two supports for one: {error:e} of {scale:e} Pa");
        assert!(by_nodes.abs() < 1e-2 * expected.abs(), "nodes alone: {by_nodes:e} of {expected:e} Pa");
    }
}

/// Layers across z with uniform temperatures, and the shear stresses and normal stress `σ_xz, σ_yz, σ_zz` that they share.
struct Layer {
    top: f64,
    material: Material,
    expansion: f64,
    heating: f64,
}

/// Steel, rubber and aluminium on each other, sheared, compressed and heated, with sides that follow the exact displacement. In a layer, this depends linearly on z alone, so that
///
/// ```text
/// u_x' = σ_xz / G,   u_y' = σ_yz / G,   u_z' = (σ_zz + 3 K α θ) / (K + 4 G / 3),   σ_xx = σ_yy = (K - 2 G / 3) u_z' - 3 K α θ .
/// ```
///
/// All stresses are uniform in each layer, and those on the layers are continuous. Each layer has one cell. The formulations differ, and the layers may
/// be separate parts of a split mesh. An error of a shared face or of a joint would cause other stresses.
#[test]
fn bonded_layers_are_exact_for_mixed_formulations() {
    const ACROSS: Vector = [2e4, -3e4, -5e4];
    let layers = [
        Layer { top: 0.02, material: Material::isotropic(200e9, 0.3), expansion: 12e-6, heating: 30.0 },
        Layer { top: 0.03, material: Material::isotropic(3e6, 0.4999), expansion: 300e-6, heating: 20.0 },
        Layer { top: 0.06, material: Material::isotropic(70e9, 0.33), expansion: 23e-6, heating: -10.0 },
    ];
    let names = ["steel", "rubber", "aluminium"];
    let moduli = layers.each_ref().map(|layer| {
        let [young, poisson] = [layer.material.constants.young[0], layer.material.constants.poisson[0]];
        let (shear, bulk) = (0.5 * young / (1.0 + poisson), bulk_modulus(young, poisson));
        (shear, bulk, 3.0 * bulk * layer.expansion * layer.heating)
    });
    let slopes = moduli.map(|(shear, bulk, thermal)| {
        [ACROSS[0] / shear, ACROSS[1] / shear, (ACROSS[2] + thermal) / (bulk + 4.0 * shear / 3.0)]
    });
    let displacement = |x: Vector| {
        let (mut u, mut bottom) = ([0.0; 3], 0.0);
        for (layer, slope) in layers.iter().zip(slopes) {
            u = sum([u, scaled((x[2].min(layer.top) - bottom).max(0.0), slope)]);
            bottom = layer.top;
        }
        u
    };
    let stresses = std::array::from_fn::<Tensor, 3, _>(|i| {
        let (shear, bulk, thermal) = moduli[i];
        let side = (bulk - 2.0 * shear / 3.0) * slopes[i][2] - thermal;
        [[side, 0.0, ACROSS[0]], [0.0, side, ACROSS[1]], ACROSS]
    });

    // Distorted within the layers.
    let widths = [0.0, 0.03, 0.07, 0.1];
    let mut data =
        distorted_grid(Degree::Quadratic, [&[0.0, 0.02, 0.03, 0.06], &widths, &widths], 0.15, &[0.02, 0.03]);
    // The flat planes of the grid lie across x, which becomes z.
    data.nodes.iter_mut().for_each(|x| *x = [x[1], x[2], x[0]]);
    let of_layer = |z: f64| layers.iter().position(|layer| z < layer.top).expect("inside");
    let centre = |e: usize| data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][2]).sum::<f64>() / 4.0;
    let all: Vec<_> = (0..data.elements.len()).map(|e| of_layer(centre(e))).collect();
    data.regions =
        (0..3).map(|i| (names[i].to_owned(), (0..all.len()).filter(|&e| all[e] == i).collect())).collect();
    for (name, z) in [("lower", 0.02), ("upper", 0.03)] {
        add_faces(&mut data, name, |x| (x[2] - z).abs() < 1e-12);
    }
    let whole = Mesh::new(data).expect("valid mesh");
    let split = whole.split(&["lower", "upper"]).expect("internal surfaces");
    let formulations: [&[&str]; 3] = [&["rubber"], &["rubber", "steel"], &["rubber", "steel", "aluminium"]];
    for (case, mesh) in [("one part", &whole), ("split", &split)] {
        for nearly in formulations {
            let case = format!("{case}, {nearly:?}");
            // Faces across x of the grid are the bottom and the top here.
            let sides = ["x0", "y0", "y1", "z0", "z1"];
            let model = ElasticModel {
                elasticities: named((0..3).map(|i| (names[i], layers[i].material.elasticity()))),
                expansions: named(
                    (0..3).map(|i| (names[i], Expansion::isotropic(layers[i].expansion).expect("finite"))),
                ),
                stress_free_temperatures: named((0..3).map(|i| (names[i], 300.0 - layers[i].heating))),
                formulations: nearly.iter().map(|&name| (name.to_owned(), NearlyIncompressible)).collect(),
                supports: named(sides.map(|name| (name, Support::fixed()))),
                ..Default::default()
            };
            let temperature = vec![300.0; mesh.nodes().len()];
            let loads = ElasticLoads {
                displacements: named(sides.map(|name| (name, VectorValue::Function(&displacement)))),
                tractions: named([("x1", VectorValue::Uniform(ACROSS))]),
                temperature: Some(&temperature),
                ..Default::default()
            };
            let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let error = displacement_error(mesh, &found.values, &displacement);
            let found_stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
            let mut largest_error = 0.0_f64;
            for (stress, &region) in found_stresses.iter().zip(mesh.element_regions()) {
                let i =
                    names.iter().position(|name| *name == mesh.regions()[region].name()).expect("a layer");
                let exact = voigt(stresses[i]);
                // The thermal stress that nearly cancels, or the stress itself.
                let scale = moduli[i].2.abs().max(5e4);
                for (a, b) in stress.iter().flat_map(|stress| stress.iter().zip(exact)) {
                    largest_error = largest_error.max((a - b).abs() / scale);
                }
            }
            println!("{case}: displacement {error:.1e}, stress {largest_error:.1e}");
            assert!(error <= precision_for(5e3), "{case}: displacement error {error:e}");
            assert!(largest_error <= precision_for(5e3), "{case}: stress error {largest_error:e}");
        }
    }
}

/// Splitting a mesh separates its parts for heat, but not for the displacement, so that no result may change: with a joint between two formulations, one through the elements
/// with bubbles, both at once, and a support on a joint. Loads are not symmetric, the temperature varies, and the resultants are known.
#[test]
fn joints_do_not_change_the_displacement() {
    const GRAVITY: Vector = [3.0, -5.0, 9.81];
    let planes: [&[f64]; 3] = [&[0.0, 0.03, 0.06, 0.1], &[0.0, 0.04, 0.08], &[0.0, 0.03, 0.06]];
    let mut data = divide(
        distorted_grid(Degree::Quadratic, planes, 0.15, &[0.03, 0.06]),
        ["soft", "hard"],
        "between",
        |x| x[0] > 0.06,
    );
    add_faces(&mut data, "through", |x| x[0] == 0.03);
    let whole = Mesh::new(data).expect("valid mesh");
    let expansion = |value| Expansion::isotropic(value).expect("finite");
    let model = ElasticModel {
        elasticities: named([
            ("soft", Material::isotropic(3e6, 0.4999).elasticity()),
            ("hard", Material::isotropic(70e9, 0.33).elasticity()),
        ]),
        densities: named([("soft", 1100.0), ("hard", 2700.0)]),
        expansions: named([("soft", expansion(300e-6)), ("hard", expansion(23e-6))]),
        stress_free_temperatures: named([("soft", 290.0), ("hard", 310.0)]),
        formulations: named([("soft", NearlyIncompressible)]),
        supports: named([("x0", Support::fixed()), ("through", along(&[[1.0, 2.0, -1.0]]))]),
    };
    let held = |x: Vector| [1e-5 * (40.0 * x[1]).sin(), 2e-5 * x[2] / 0.06, 0.0];
    let traction = |x: Vector| [1e4 * (30.0 * x[1]).cos(), 2e4, -1e4 * (50.0 * x[2]).sin()];
    let run = |mesh: &Mesh| {
        let temperature: Vec<_> = mesh
            .nodes()
            .iter()
            .map(|x| 300.0 + 1e3 * x[0] * x[1] / 0.1 - 400.0 * x[2] * x[2] / 0.06)
            .collect();
        let loads = ElasticLoads {
            displacements: named([("through", VectorValue::Function(&held))]),
            pressures: named([("y1", Value::Uniform(2e4))]),
            tractions: named([
                ("x1", VectorValue::Function(&traction)),
                // On a joint, this acts on both parts together.
                ("between", VectorValue::Function(&traction)),
            ]),
            gravity: Some(GRAVITY),
            temperature: Some(&temperature),
            ..Default::default()
        };
        let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
        (found, stresses)
    };
    let (expected, expected_stresses) = run(&whole);
    let precision = precision_for(5e3);
    // Forces are some times the pressure times the area.
    let force = 2e4 * SIZE[0] * SIZE[2];
    assert_balanced_within(precision, &expected, force, "whole");
    let forces = &expected.forces;
    let volume = SIZE[1] * SIZE[2];
    for (name, mass) in [("soft", 1100.0 * 0.06 * volume), ("hard", 2700.0 * 0.04 * volume)] {
        assert_force_within(SOLVER_PRECISION, forces.gravity[name], scaled(mass, GRAVITY), force, name);
    }
    let pressure = [0.0, -2e4 * SIZE[0] * SIZE[2], 0.0];
    assert_force_within(SOLVER_PRECISION, forces.pressures["y1"], pressure, force, "pressure");

    for joints in [&["between"][..], &["through"], &["between", "through"]] {
        let split = whole.split(joints).expect("internal surfaces");
        assert!(split.nodes().len() > whole.nodes().len());
        let (found, stresses) = run(&split);
        // Copies keep the tag of their node, and tags count from one.
        let pairs = found
            .values
            .iter()
            .zip(split.node_tags())
            .map(|(&u, &tag)| (u, expected.values[tag as usize - 1]));
        let error = largest(pairs.map(|(a, b)| difference(a, b))) / largest(expected.values.iter().copied());
        let (error_of_stress, scale) = largest_difference(&stresses, &expected_stresses);
        println!("{joints:?}: displacement {error:.1e}, stress {:.1e}", error_of_stress / scale);
        assert!(error <= precision, "{joints:?}: displacement {error:e}");
        assert!(
            error_of_stress <= precision * scale,
            "{joints:?}: stress {error_of_stress:e} of {scale:e} Pa"
        );
        for (name, expected) in &forces.supports {
            assert_force_within(precision, found.forces.supports[name], *expected, force, name);
        }
        assert_balanced_within(precision, &found, force, "split");
    }
}

// Thermal expansion.

/// A free body with a linear temperature has the strain `α θ` and no stress, whatever the formulations. Here `θ = θ₀ + g·x`, and the
/// displacement is [`free_expansion`]. Errors are relative to `E α θ`, and may be K/G times larger than for ordinary materials.
#[test]
fn free_bodies_expand_without_stress() {
    const START: f64 = 40.0;
    const SLOPE: Vector = [200.0, -300.0, 150.0];
    let expansions = [
        ("isotropic", tensor(|i, j| if i == j { 300e-6 } else { 0.0 })),
        ("orthotropic", turned(body_axes(), [[150e-6, 0.0, 0.0], [0.0, -20e-6, 0.0], [0.0, 0.0, 480e-6]])),
    ];
    let whole = || block_with_corners(Degree::Quadratic, SIZE, [3, 2, 2], 0.15);
    for (mesh_name, data, parts) in [
        ("one region", whole(), ONLY),
        ("scattered", scattered(whole()), &[("soft", NearlyIncompressible), ("hard", Standard)][..]),
    ] {
        let mesh = Mesh::new(data).expect("valid mesh");
        for (name, strain) in expansions {
            let material = Material::isotropic(YOUNG, 0.4999);
            let expansion = match name {
                "isotropic" => Expansion::isotropic(strain[0][0]),
                _ => {
                    let axes = Orientation::from_matrix(body_axes()).expect("a rotation");
                    Expansion::orthotropic([150e-6, -20e-6, 480e-6], &axes)
                }
            };
            let model = ElasticModel {
                elasticities: named(parts.iter().map(|&(name, _)| (name, material.elasticity()))),
                expansions: named(parts.iter().map(|&(name, _)| (name, expansion.clone().expect("finite")))),
                stress_free_temperatures: named(parts.iter().map(|&(name, _)| (name, STRESS_FREE))),
                formulations: named(parts.iter().copied()),
                supports: named(
                    corner_supports().into_iter().map(|(name, directions)| (name, along(&directions))),
                ),
                ..Default::default()
            };
            let temperature: Vec<_> =
                mesh.nodes().iter().map(|&x| STRESS_FREE + START + dot(SLOPE, x)).collect();
            let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
            let exact = on_corners(|x| free_expansion(strain, START, SLOPE, x), SIZE);
            let error = displacement_error(&mesh, &found.values, &exact);
            let stress = stresses.iter().flatten().flatten().fold(0.0, |max: f64, s| max.max(s.abs()));
            let stress = stress / (YOUNG * 480e-6 * START);
            println!("{mesh_name}, {name}: displacement {error:.1e}, stress {stress:.1e} E α θ");
            assert!(error <= precision_for(5e3), "{mesh_name}, {name}: displacement error {error:e}");
            assert!(stress <= precision_for(5e3), "{mesh_name}, {name}: stress {stress:e} E α θ");
        }
    }
}

/// Uniformly heated curved elements, held by the two planes of symmetry and the bottom, which do not hinder the expansion `u = α θ x`.
#[test]
fn curved_bodies_expand_without_stress() {
    const STRAIN: f64 = 300e-6 * 40.0;
    let mut data = hollow_cylinder(Degree::Quadratic, [0.05, 0.1], 0.04, [2, 3, 1]);
    data.regions[0].0 = "body".into();
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([("body", Material::isotropic(YOUNG, 0.4999).elasticity())]),
        expansions: named([("body", Expansion::isotropic(300e-6).expect("finite"))]),
        stress_free_temperatures: named([("body", STRESS_FREE)]),
        formulations: named([("body", NearlyIncompressible)]),
        supports: named([("x0", along(&[X])), ("y0", along(&[Y])), ("bottom", along(&[Z]))]),
        ..Default::default()
    };
    let temperature = vec![STRESS_FREE + 40.0; mesh.nodes().len()];
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let error = displacement_error(&mesh, &found.values, &|x| scaled(STRAIN, x));
    let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
    let stress = stresses.iter().flatten().flatten().fold(0.0, |max: f64, s| max.max(s.abs()));
    println!("curved: displacement {error:.1e}, stress {:.1e} E α θ", stress / (YOUNG * STRAIN));
    assert!(error <= precision_for(5e3), "displacement error {error:e}");
    assert!(stress <= precision_for(5e3) * YOUNG * STRAIN, "stress {stress:e} Pa");
}

/// A single element whose surface is held, with a quadratic temperature. Its volume cannot change, so the mean of the pressure is `3 K α mean(θ)` for any K, with
/// `mean(θ) = Σ edges / 5 - Σ corners / 20`, the integrals of the quadratic shape functions. The volume change and the thermal strain are both projected onto linear
/// functions, and the cell bubble can balance the part of these that varies, at the cost of shear stress. As on the
/// octahedron, only `G α θ / s` of it remains, so for K = 1e8 G the pressure is uniform up to 1e-6 if s is above 0.01.
///
/// A thermal strain without the projection would leave its quadratic part in the pressure, multiplied by K.
#[test]
fn the_volume_of_the_thermal_strain_is_projected() {
    const EXPANSION: f64 = 1e-4;
    let corners = [[0.0, 0.0, 0.0], [0.11, 0.01, 0.0], [0.02, 0.09, 0.01], [0.01, 0.03, 0.08]];
    let edges = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    let middles = edges.map(|[a, b]| scaled(0.5, sum([corners[a], corners[b]])));
    let faces = [[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6]];
    let mesh = Mesh::new(MeshData {
        nodes: corners.into_iter().chain(middles).collect(),
        node_tags: (1..=10).collect(),
        elements: Elements::Tet10(vec![std::array::from_fn(|n| n)]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![("all".into(), Triangles::Tri6(faces.to_vec()))],
        node_sets: vec![],
    })
    .expect("valid mesh");
    let differences = [10.0, -5.0, 20.0, 0.0, 30.0, 15.0, -10.0, 25.0, 5.0, 40.0];
    let temperature = differences.map(|d| STRESS_FREE + d);
    let average = differences[4..].iter().sum::<f64>() / 5.0 - differences[..4].iter().sum::<f64>() / 20.0;
    for (ratio, limit) in [(1e2, 1.0), (1e8, 1e-6)] {
        let shear = 1e6;
        let bulk = ratio * shear;
        let elasticity =
            Elasticity::from_bulk_modulus(9.0 * bulk * shear / (3.0 * bulk + shear), bulk).expect("valid");
        let model = ElasticModel {
            elasticities: named([("body", elasticity)]),
            expansions: named([("body", Expansion::isotropic(EXPANSION).expect("finite"))]),
            stress_free_temperatures: named([("body", STRESS_FREE)]),
            formulations: named([("body", NearlyIncompressible)]),
            supports: named([("all", Support::fixed())]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
        let found = problem.solve(&loads).expect("valid loads");
        let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
        let pressures = stresses[0].map(|stress| pressure(&stress) / (3.0 * bulk * EXPANSION * average));
        println!("K = {ratio:e} G: {pressures:.9?}");
        let mean = pressures.iter().sum::<f64>() / 4.0;
        assert!((mean - 1.0).abs() <= SOLVER_PRECISION, "K = {ratio:e} G: mean {mean}");
        for p in pressures {
            assert!((p - mean).abs() <= limit, "K = {ratio:e} G: {pressures:?}");
        }
    }
}

/// The hollow cylinder with a radial heat flow of [`cylinder`], for any ν. The hoop stress varies most at the inner radius, with the second derivative
/// `E α ΔT (1 + 6 c λ b²/a²) / (2 (1 - ν) λ a²)`, where `λ = ln(b/a)` and `c = a² / (b² - a²)`. Linear interpolation over a cell of the height h is wrong by `h²/8` times that.
/// This is the limit for the root mean square of stress and pressure.
#[test]
fn thermal_stress_is_accurate_for_all_poisson_ratios() {
    let [a, b] = CYLINDER_RADII;
    let (whole, share) = ((b / a).ln(), a * a / (b * b - a * a));
    for poisson in [0.3, 0.49, 0.4999] {
        let bend = (1.0 + 6.0 * share * whole * (b / a).powi(2)) / (2.0 * (1.0 - poisson) * whole * a * a);
        for n in [4, 8, 16] {
            let size = (b - a) / n as f64;
            let data = hollow_cylinder(Degree::Quadratic, [a, b], 2.0 * size, [n, n, 1]);
            let mesh = Mesh::new(data).expect("valid mesh");
            let material = Material::isotropic(CYLINDER_YOUNG, poisson);
            let expansion = Expansion::isotropic(CYLINDER_EXPANSION).expect("finite");
            let supports = [("x0", X), ("y0", Y), ("bottom", Z), ("top", Z)];
            let model = ElasticModel {
                elasticities: named([("body", material.elasticity())]),
                expansions: named([("body", expansion)]),
                stress_free_temperatures: named([("body", STRESS_FREE)]),
                formulations: named([("body", NearlyIncompressible)]),
                supports: named(supports.map(|(name, d)| (name, along(&[d])))),
                ..Default::default()
            };
            let displacement = |x: Vector| cylinder(poisson, x).displacement;
            let temperature: Vec<_> =
                mesh.nodes().iter().map(|&x| cylinder(poisson, x).temperature).collect();
            let loads = ElasticLoads {
                displacements: named([("top", VectorValue::Function(&displacement))]),
                temperature: Some(&temperature),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let stresses = problem.stresses(&found, Some(&temperature)).expect("values for every node");
            let [stress, pressure, _] = stress_errors(&mesh, &stresses, |x| cylinder(poisson, x).stress)
                .map(|e| e / cylinder_scale());
            let limit = bend * size * size / 8.0;
            println!(
                "ν = {poisson}, {n} cells: stress {stress:.2e}, pressure {pressure:.2e}, limit {limit:.2e} E α ΔT"
            );
            assert!(
                stress <= limit && pressure <= limit,
                "ν = {poisson}, {n} cells: {stress} and {pressure} E α ΔT"
            );
        }
    }
}

// The global matrix.

/// The matrix must stay positive definite for any K/G, also where stiff standard elements share faces with the soft ones, or the Cholesky factorization fails.
/// `K = 10⁸ G` means ν = 0.499999995, beyond any material.
///
/// The result has a limit for `K → ∞`, which it approaches as `u = u_∞ + (G/K) u₁ + O((G/K)²)`. So the differences of the results for `K/G = 10³` and `10⁵` from that for `10⁸`
/// have the ratio `(10⁻³ - 10⁻⁸) / (10⁻⁵ - 10⁻⁸) = 100.1`. The next term changes it by about `10⁻³/s` with the smallest eigenvalue s of the pressure, about 0.1. Rounding
/// errors, about `10⁸ · 10⁻¹⁵` for the largest ratio, are 1 % of the smaller difference. Together these are 2 %.
#[test]
fn any_ratio_of_bulk_and_shear_modulus_is_solved() {
    const SHEAR: f64 = 1e6;
    let mesh = Mesh::new(scattered(quadratic_block(SIZE, [3, 3, 2]))).expect("valid mesh");
    let solve = |ratio: f64, hard: Elasticity| {
        let bulk = ratio * SHEAR;
        let soft =
            Elasticity::from_bulk_modulus(9.0 * bulk * SHEAR / (3.0 * bulk + SHEAR), bulk).expect("valid");
        let model = ElasticModel {
            elasticities: named([("soft", soft), ("hard", hard)]),
            formulations: named([("soft", NearlyIncompressible)]),
            supports: named([("z0", Support::fixed())]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky)
            .unwrap_or_else(|error| panic!("K = {ratio:e} G: {error}"));
        let loads = ElasticLoads {
            pressures: named([("z1", Value::Uniform(1e4))]),
            tractions: named([("x1", VectorValue::Uniform([0.0, 2e3, 1e3]))]),
            ..Default::default()
        };
        problem.solve(&loads).expect("valid loads").values
    };
    for (case, hard) in [
        ("the same shear modulus", Elasticity::isotropic(2.6e6, 0.3).expect("valid")),
        ("steel", Elasticity::isotropic(200e9, 0.3).expect("valid")),
    ] {
        let results = [1e3, 1e5, 1e8].map(|ratio| solve(ratio, hard));
        let change = |a: usize, b: usize| {
            largest(results[a].iter().zip(&results[b]).map(|(&a, &b)| difference(a, b)))
                / largest(results[b].iter().copied())
        };
        let (first, second) = (change(0, 2), change(1, 2));
        println!("{case}: changes {first:.3e} and {second:.3e}, ratio {:.3}", first / second);
        assert!((first / second / 100.1 - 1.0).abs() < 0.02, "{case}: changes {first:e} and {second:e}");
    }
}

/// Stiffness `F t / (A E δ)` of a square layer of the thickness t and the width 10 t between rigid plates that move apart by δ, for three values of ν.
///
/// From a separate program (Python, `Q_k` displacement with discontinuous `P_{k-1}` pressure on hexahedra graded towards the edges, an eighth of the layer). For ν = 0.499, k = 3, 4 and 5 on
/// refined meshes give 13.459, 13.453 and 13.453.
const LAYER: [(f64, f64); 3] = [(0.49, 7.393), (0.499, 13.453), (0.4999, 14.764)];

/// A bond with one layer of cells through its thickness, ten by ten along it. The displacement of finite elements is one of those possible, so that the layer is too stiff: by less
/// than 7 % with bubbles and by a factor of 3.4 with standard elements for ν = 0.499.
#[test]
fn a_thin_bond_has_the_right_stiffness() {
    let mesh = Mesh::new(block(Degree::Quadratic, [10.0, 10.0, 1.0], [10, 10, 1], 0.0)).expect("valid mesh");
    for (poisson, expected) in LAYER {
        let [standard, found] = [Standard, NearlyIncompressible].map(|formulation| {
            let model = ElasticModel {
                elasticities: named([("body", Material::isotropic(1.0, poisson).elasticity())]),
                supports: named([("z0", Support::fixed()), ("z1", Support::fixed())]),
                formulations: named([("body", formulation)]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let displacements = named([("z1", VectorValue::Uniform(Z))]);
            let loads = ElasticLoads { displacements, ..Default::default() };
            let found = problem.solve(&loads).expect("valid loads");
            assert_balanced_within(precision_for(5e3), &found, 100.0 * expected, "layer");
            found.forces.supports["z1"][2] / 100.0
        });
        println!("ν = {poisson}: {found:.3} and {standard:.3} instead of {expected}");
        assert!(found > expected && found < 1.07 * expected, "ν = {poisson}: {found} instead of {expected}");
        if poisson == 0.499 {
            let excess = standard / expected;
            assert!((excess - 3.4).abs() < 0.05, "standard elements are {excess} times too stiff");
        }
    }
}

/// Regions listed as [`Standard`] are like those not listed.
#[test]
fn standard_elements_are_the_default() {
    let mesh = Mesh::new(quadratic_block(SIZE, [2, 2, 2])).expect("valid mesh");
    let run = |formulations| {
        let model = ElasticModel {
            elasticities: named([("body", Material::isotropic(YOUNG, 0.3).elasticity())]),
            supports: named([("z0", Support::fixed())]),
            formulations,
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = ElasticLoads { pressures: named([("x1", Value::Uniform(1e5))]), ..Default::default() };
        problem.solve(&loads).expect("valid loads")
    };
    assert_eq!(run(named([])), run(named([("body", Standard)])));
}

/// Compares the exact solutions of this file with the equations by central differences. Needs nothing from the library.
#[test]
fn exact_solutions_satisfy_the_equations_of_elasticity() {
    for poisson in [0.3, 0.4999] {
        let flow = Flow(Material::isotropic(YOUNG, poisson));
        assert_solution(
            &format!("flow, ν = {poisson}"),
            &flow.0,
            &|x| flow.displacement(x),
            &|x| flow.stress(x),
            &|x| flow.body_force(x),
        );
    }
    let rings = under_pressure(
        vec![
            Ring::new([0.05, 0.07], 200e9, 0.3),
            Ring::new([0.07, 0.075], 3e6, 0.4999),
            Ring::new([0.075, 0.1], 200e9, 0.3),
        ],
        1e6,
    );
    for (i, ring) in rings.iter().enumerate() {
        // The solution of a ring also holds outside its radii, here from 0.05 to 0.17.
        let at = |x: Vector| sum([x, [0.05, 0.0, 0.0]]);
        let material = Material::isotropic(ring.young, ring.poisson);
        assert_solution(
            &format!("ring {i}"),
            &material,
            &|x| ring.displacement(at(x)),
            &|x| ring.stress(at(x)),
            &|_| [0.0; 3],
        );
        let pressure = -2.0 * (1.0 + ring.poisson) * ring.a / 3.0;
        let [[xx, ..], [_, yy, _], [.., zz]] = ring.stress([0.03, 0.06, 0.0]);
        assert!(((xx + yy + zz) / 3.0 + pressure).abs() <= 1e-12 * 1e6 * 1e4);
    }
    // Continuous between the rings, and the pressure acts on the first and nothing on the last.
    let near = |a: f64, b: f64, scale: f64| assert!((a - b).abs() <= 1e-9 * scale, "{a} and {b}");
    for pair in rings.windows(2) {
        let r = pair[0].radii[1];
        let ([u, stress], [v, other]) = (pair[0].radial(r), pair[1].radial(r));
        near(u, v, rings[0].radial(0.05)[0]);
        near(stress, other, 1e6);
    }
    near(rings[0].radial(0.05)[1], -1e6, 1e6);
    near(rings[2].radial(0.1)[1], 0.0, 1e6);
}

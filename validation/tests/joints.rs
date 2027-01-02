//! Joints that give way, against closed forms.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use thermo_fem::elastic::{
    Displacement, ElasticError, ElasticJoint, ElasticLoads, ElasticModel, Elastostatics, Formulation,
    RigidMotion, Support, VectorValue,
};
use thermo_fem::linsolve::{LinearSolver, Multigrid, SparseCholesky};
use thermo_fem::material::{Elasticity, Expansion, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData, TiedSurfaces, Triangles};
use thermo_fem::surface::SurfaceView;
use validation::elastic_ties::{Bonded, l2_errors};
use validation::elasticity::{
    Material, Tensor, Vector, along, apply, assert_balanced, assert_force, cross, difference,
    displacement_error, largest, length, materials, named, scaled, stress_error, sum, tensor,
};
use validation::exact::orders;
use validation::meshes::{
    Degree, add_faces, add_outer_faces, ball, cored_octant, cylinder, distorted_grid, divide, graded, grid,
    hollow_cylinder, hollow_sphere,
};
use validation::ties::{Frame, cuboid, join, moved};

/// Error of exactly representable solutions: precision of the direct solver with margin.
const PRECISION: f64 = 1e-10;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn joint(normal: f64, tangential: f64) -> ElasticJoint {
    ElasticJoint { normal, tangential }
}

fn split(data: MeshData, surfaces: &[&str]) -> Mesh {
    Mesh::new(data).expect("valid mesh").split(surfaces).expect("inside the body")
}

fn solve(mesh: &Mesh, model: &ElasticModel, loads: &ElasticLoads<'_>) -> Displacement {
    Elastostatics::new(mesh, model, &SparseCholesky).expect("valid model").solve(loads).expect("valid loads")
}

/// Block of 80 x 20 x 30 mm, divided at x = 30 mm into the regions `left` and `right`. Its elements are distorted, but the surface `joint` between them is flat.
fn two_blocks(degree: Degree) -> MeshData {
    let x: Vec<f64> = (0..=8).map(|i| 0.01 * f64::from(i)).collect();
    let data = distorted_grid(degree, [&x, &[0.0, 0.01, 0.02], &[0.0, 0.01, 0.02, 0.03]], 0.15, &[FACE]);
    divide(data, ["left", "right"], "joint", |x| x[0] > FACE)
}

/// Position of the joint of [`two_blocks`] in m.
const FACE: f64 = 0.03;
/// Area of the joint in m².
const AREA: f64 = 6e-4;

// Exact solutions in the space of the elements.

/// Both parts of [`two_blocks`] are under the same uniform stress `σ`, with displacement `ε x`, and the right one is displaced further by the jump
/// `(n·t) n / k_n + (t - (n·t) n) / k_t` for the traction `t = σ n` of the left part, here with n = (1, 0, 0). The elements contain this field. The left part is held at x = 0 and all other faces are loaded.
///
/// Stiffnesses run from 10⁻⁴ to 10³ times `E / ℓ`, with the size ℓ of the elements. A part behind a soft joint hangs on a weak spring, which makes the condition number of the matrix and with it the rounding errors larger by `E / (k ℓ)`.
#[test]
fn uniform_traction() {
    let stress = [[3e6, 1e6, -2e6], [1e6, 2e6, 0.5e6], [-2e6, 0.5e6, -1e6]];
    for degree in DEGREES {
        let mesh = split(two_blocks(degree), &["joint"]);
        for (kind, material) in materials() {
            for stiffness in [joint(1e9, 3e8), joint(1e13, 2e12), joint(1e16, 1e16)] {
                let case = format!("{degree:?}, {kind}, {stiffness:?}");
                // E / (k ℓ) for 100 GPa and 10 mm.
                let softness = 1e13 / stiffness.normal;
                let strain = material.strain(stress);
                let jump = [
                    stress[0][0] / stiffness.normal,
                    stress[1][0] / stiffness.tangential,
                    stress[2][0] / stiffness.tangential,
                ];
                let left = |x: Vector| apply(strain, x);
                let right = |x: Vector| sum([apply(strain, x), jump]);
                let traction = |n: Vector| VectorValue::Uniform(apply(stress, n));
                let model = ElasticModel {
                    elasticities: named([("left", material.elasticity()), ("right", material.elasticity())]),
                    supports: named([("x0", Support::fixed())]),
                    joints: named([("joint", stiffness)]),
                    ..Default::default()
                };
                let loads = ElasticLoads {
                    displacements: named([("x0", VectorValue::Function(&left))]),
                    tractions: named([
                        ("x1", traction([1.0, 0.0, 0.0])),
                        ("y0", traction([0.0, -1.0, 0.0])),
                        ("y1", traction([0.0, 1.0, 0.0])),
                        ("z0", traction([0.0, 0.0, -1.0])),
                        ("z1", traction([0.0, 0.0, 1.0])),
                    ]),
                    ..Default::default()
                };
                let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
                let found = problem.solve(&loads).expect("valid loads");
                let precision = PRECISION.max(1e-12 * softness);
                let largest = check_parts(&mesh, &found, [&left, &right], precision, &case);
                let stresses = problem.stresses(&found, None).expect("a value per node");
                let (error, scale) = stress_error(&mesh, &stresses, &|_| stress);
                assert!(error < 1e-9 * scale * (1.0 + softness), "{case}: stress {error:e}");
                // The joint pulls at the left part like the right part did.
                let force = scaled(AREA, apply(stress, [1.0, 0.0, 0.0]));
                // Rounding of the displacement, as a stress.
                let rounding = 16.0 * f64::EPSILON * largest * stiffness.normal * AREA;
                let error = length(difference(found.forces.joints["joint"], force));
                assert!(error < 1e-9 * length(force) + rounding, "{case}: {error:e} N");
                let imbalance = length(found.forces.imbalance());
                assert!(imbalance < 1e-9 * length(force) + rounding, "{case}: {imbalance:e} N");
            }
        }
    }
}

/// Compares the displacement of every node with that of its part, relative to the largest one, which is returned.
fn check_parts(
    mesh: &Mesh,
    found: &Displacement,
    exact: [&dyn Fn(Vector) -> Vector; 2],
    precision: f64,
    case: &str,
) -> f64 {
    let (mut error, mut largest) = (0.0_f64, 0.0_f64);
    for element in 0..mesh.elements().len() {
        for &node in mesh.elements().nodes(element) {
            let expected = exact[mesh.element_regions()[element]](mesh.nodes()[node]);
            error = error.max(length(difference(found.values[node], expected)));
            largest = largest.max(length(expected));
        }
    }
    println!("{case}: {:.1e}", error / largest);
    assert!(error < precision * largest, "{case}: {:e}", error / largest);
    largest
}

/// Pure bending by the stress `σ_x = c y` of both parts, whose joint then opens like a hinge: the jump `c y / k_n` along x is that of a rotation about z by the angle `-c / k_n`, which adds no stress. With
/// `E` and `ν` the displacement of the left part is
///
/// ```text
/// u_x = c x y / E ,     u_y = -c (x² + ν (y² - z²)) / (2 E) ,     u_z = -ν c y z / E .
/// ```
///
/// Quadratic elements contain it, and the jump varies over the joint, so that its stiffness has to be integrated exactly. The joint carries the moment `∫ y σ_x dA` and the force `c A ȳ`.
#[test]
fn bending_opens_a_joint() {
    const C: f64 = 4e8;
    let (young, poisson) = (70e9, 0.33);
    let mesh = split(two_blocks(Degree::Quadratic), &["joint"]);
    let stiffness = joint(2e12, 5e11);
    let bent = |[x, y, z]: Vector| {
        scaled(C / young, [x * y, -0.5 * (x * x + poisson * (y * y - z * z)), -poisson * y * z])
    };
    // Rotation about the line x = 30 mm, y = 0.
    let opened = |x: Vector| {
        let angle = -C / stiffness.normal;
        sum([bent(x), cross([0.0, 0.0, angle], difference(x, [FACE, 0.0, 0.0]))])
    };
    let end = |x: Vector| [C * x[1], 0.0, 0.0];
    let material = Elasticity::isotropic(young, poisson).expect("valid constants");
    let model = ElasticModel {
        elasticities: named([("left", material.clone()), ("right", material)]),
        supports: named([("x0", Support::fixed())]),
        joints: named([("joint", stiffness)]),
        ..Default::default()
    };
    let loads = ElasticLoads {
        displacements: named([("x0", VectorValue::Function(&bent))]),
        tractions: named([("x1", VectorValue::Function(&end))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads);
    check_parts(&mesh, &found, [&bent, &opened], PRECISION, "bending");
    let force = [C * AREA * 0.01, 0.0, 0.0];
    assert_force(found.forces.joints["joint"], force, force[0], "bending");
    assert_balanced(&found, force[0], "bending");
}

/// Two round bars in line, one held at its end and the other twisted by the torque `T`. The tangential traction of the joint balances the torque, `∫ r k_t r φ dA = k_t J φ = T`, so that the twist
/// jumps by `φ = T / (k_t J)` with `J = π r⁴ / 2`: 101.86 µrad for a radius of 5 mm, 0.1 N m and 10¹² N/m³.
///
/// The torque acts as the traction `T r / J` of a round bar. On a mesh whose section has another polar moment `J_h`, it adds up to `T J_h / J`, and the joint has `J_h` too. Their ratio drops out, and for the
/// rigid motions closest to the displacements on both sides the jump is exact on every mesh, whatever the bars do.
#[test]
fn a_torque_twists_a_joint() {
    const RADIUS: f64 = 5e-3;
    const TORQUE: f64 = 0.1;
    let polar = PI * RADIUS.powi(4) / 2.0;
    let twist = |[x, y, _]: Vector| scaled(TORQUE / polar, [-y, x, 0.0]);
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    for degree in DEGREES {
        let data = cylinder(degree, &[0.5 * RADIUS, RADIUS], &[0.0, 4e-3, 8e-3, 12e-3, 16e-3], 12);
        let mesh = split(divide(data, ["lower", "upper"], "joint", |x| x[2] > 8e-3), &["joint"]);
        for tangential in [1e10, 1e12, 1e14] {
            let model = ElasticModel {
                elasticities: named([("lower", steel.clone()), ("upper", steel.clone())]),
                supports: named([("bottom", Support::fixed())]),
                joints: named([("joint", joint(1e13, tangential))]),
                ..Default::default()
            };
            let loads = ElasticLoads {
                tractions: named([("top", VectorValue::Function(&twist))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads);
            let lower = SurfaceView::new(&mesh, "joint").expect("two parts");
            let upper = lower.opposite().expect("two sides");
            let [lower, upper] =
                [lower, upper].map(|side| side.rigid_fit(&found.values).expect("a value per node"));
            let jump = upper.rotation[2] - lower.rotation[2];
            let expected = TORQUE / (tangential * polar);
            println!("{degree:?}, {tangential:e}: {:.4} µrad, expected {:.4}", 1e6 * jump, 1e6 * expected);
            assert!((jump / expected - 1.0).abs() < 1e-8, "{degree:?}, {tangential:e}: {jump:e}");
            if tangential == 1e12 {
                // The number above has five digits.
                assert!((jump - 101.86e-6).abs() < 0.005e-6, "{jump:e}");
            }
        }
    }
}

// Ball in a shell.

/// Steel ball of 5 mm in an aluminium shell up to 10 mm, 20 K below the temperature without stress.
const BALL: f64 = 5e-3;
const SHELL: f64 = 1e-2;
const STEEL: (f64, f64, f64) = (210e9, 0.3, 12e-6);
const ALUMINIUM: (f64, f64, f64) = (70e9, 0.33, 24e-6);

/// Radial compliance of ball and shell for a pressure between them in m/Pa, `C_b + C_s`. Under the pressure p, the ball has the uniform stress -p and its radius changes by `-C_b p` with `C_b = (1 - 2 ν_b) a / E_b`. That of the
/// hollow sphere changes by `C_s p` with `C_s = a ((1 - 2 ν_s) a³ + (1 + ν_s) b³ / 2) / (E_s (b³ - a³))` (Lamé).
fn compliance() -> f64 {
    let (a, b) = (BALL.powi(3), SHELL.powi(3));
    let inside = (1.0 - 2.0 * STEEL.1) * BALL / STEEL.0;
    let (young, poisson, _) = ALUMINIUM;
    inside + BALL * ((1.0 - 2.0 * poisson) * a + 0.5 * (1.0 + poisson) * b) / (young * (b - a))
}

/// Pressure in Pa between ball and shell. They would grow by `α ΔT a` alone, and a joint is shorter by `p / k_n`, so `p (C_b + C_s + 1 / k_n) = (α_b - α_s) ΔT a`.
fn pressure(normal: f64) -> f64 {
    (STEEL.2 - ALUMINIUM.2) * -20.0 * BALL / (compliance() + 1.0 / normal)
}

fn ball_model(stiffness: Option<ElasticJoint>) -> ElasticModel {
    let isotropic = |(young, poisson, _)| Elasticity::isotropic(young, poisson).expect("valid constants");
    ElasticModel {
        elasticities: named([("core", isotropic(STEEL)), ("shell", isotropic(ALUMINIUM))]),
        expansions: named([
            ("core", Expansion::isotropic(STEEL.2).expect("finite")),
            ("shell", Expansion::isotropic(ALUMINIUM.2).expect("finite")),
        ]),
        stress_free_temperatures: named([("core", 293.15), ("shell", 293.15)]),
        supports: [("x0", 0), ("y0", 1), ("core_base", 2), ("shell_base", 2)]
            .map(|(name, axis)| (name.to_owned(), along(&[std::array::from_fn(|i| f64::from(i == axis))])))
            .into(),
        joints: stiffness.into_iter().map(|stiffness| ("joint".to_owned(), stiffness)).collect(),
        ..Default::default()
    }
}

/// One eighth of ball and shell with `cells` elements along the radius.
fn ball_in_shell(degree: Degree, cells: usize) -> MeshData {
    let mut data = moved(cored_octant(degree, cells), |x| scaled(SHELL, x));
    add_outer_faces(&mut data, "x0", |x| x[0] == 0.0);
    add_outer_faces(&mut data, "y0", |x| x[1] == 0.0);
    data
}

/// The numbers of this case, calculated separately.
#[test]
fn pressures_of_a_ball() {
    for (normal, expected) in [(1e12, 1.124e6), (1e13, 7.174e6), (f64::INFINITY, 17.836e6)] {
        assert!((pressure(normal) / expected - 1.0).abs() < 5e-4, "{normal:e}: {:e}", pressure(normal));
    }
}

/// Ball and shell with the displacement along the radius. In the ball it is `(α_b ΔT - (1 - 2 ν_b) p / E_b) r`. In the shell it is `α_s ΔT r + A r + B / r²` with the stress of Lamé,
/// `σ_r = S (1 - b³ / r³)` and `σ_t = S (1 + b³ / (2 r³))` for `S = p a³ / (b³ - a³)`, so that `A = (1 - 2 ν_s) S / E_s` and `B = (1 + ν_s) S b³ / (2 E_s)`.
struct Ball {
    pressure: f64,
}

impl Bonded for Ball {
    fn material(&self, part: usize) -> Material {
        let (young, poisson, _) = [STEEL, ALUMINIUM][part];
        Material::isotropic(young, poisson)
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        let (young, poisson, expansion) = [STEEL, ALUMINIUM][part];
        let free = expansion * -20.0;
        if part == 0 {
            return scaled(free - (1.0 - 2.0 * poisson) * self.pressure / young, x);
        }
        let size = self.pressure * BALL.powi(3) / (SHELL.powi(3) - BALL.powi(3));
        let bent = 0.5 * (1.0 + poisson) * size * (SHELL / length(x)).powi(3) / young;
        scaled(free + (1.0 - 2.0 * poisson) * size / young + bent, x)
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        if part == 0 {
            return tensor(|i, j| if i == j { -self.pressure } else { 0.0 });
        }
        let size = self.pressure * BALL.powi(3) / (SHELL.powi(3) - BALL.powi(3));
        let ratio = (SHELL / length(x)).powi(3);
        let (radial, across) = (size * (1.0 - ratio), size * (1.0 + 0.5 * ratio));
        let n = scaled(1.0 / length(x), x);
        tensor(|i, j| (radial - across) * n[i] * n[j] + if i == j { across } else { 0.0 })
    }
}

/// The derivation of [`Ball`]: Hooke's law and balance in both parts by central differences, no traction outside, and a gap of `p / k_n` between both.
#[test]
fn ball_satisfies_its_equations() {
    let exact = Ball { pressure: pressure(1e12) };
    // `assert_equations` adds the thermal strain of a field that depends on the position. This one is uniform, so it is taken out by hand.
    let n = scaled(1.0 / 3.0, [1.0, 2.0, 2.0]);
    for (part, r) in [(0, 0.5 * BALL), (1, 1.2 * BALL), (1, 0.9 * SHELL)] {
        const STEP: f64 = 1e-6;
        let x = scaled(r, n);
        let shifted =
            |d: usize, h: f64| -> Vector { std::array::from_fn(|i| x[i] + if i == d { h } else { 0.0 }) };
        let difference_along = |f: &dyn Fn(Vector) -> Vector, d: usize| {
            scaled(0.5 / STEP, difference(f(shifted(d, STEP)), f(shifted(d, -STEP))))
        };
        let gradient = [0, 1, 2].map(|d| difference_along(&|x| exact.displacement(part, x), d));
        let free = [STEEL, ALUMINIUM][part].2 * -20.0;
        let strain = tensor(|i, j| 0.5 * (gradient[i][j] + gradient[j][i]) - if i == j { free } else { 0.0 });
        let (found, expected) = (exact.material(part).stress(strain), exact.stress(part, x));
        for i in 0..3 {
            assert!(
                length(difference(found[i], expected[i])) < 1e-5 * exact.pressure,
                "{part}: {found:?}, {expected:?}"
            );
        }
        let force = sum((0..3).map(|d| difference_along(&|x| exact.stress(part, x)[d], d)));
        assert!(length(force) * BALL < 1e-5 * exact.pressure, "{part}: {force:?}");
    }
    assert!(length(apply(exact.stress(1, scaled(SHELL, n)), n)) < 1e-12 * exact.pressure);
    let [ball, shell] = [0, 1].map(|part| exact.displacement(part, scaled(BALL, n)));
    let closed = scaled(exact.pressure / 1e12, n);
    assert!(length(difference(difference(ball, shell), closed)) < 1e-12 * length(ball));
}

/// The displacement and stress of a ball in a shell converge with the orders 2 and 1 of linear elements and 3 and 2 of quadratic ones, for soft and stiff joints as for a bond. On these meshes, the stress of quadratic elements has not reached its order, with the bond neither:
/// 1.73 here and 1.86 from 18 to 24 cells. Hence the comparison with it. The stiffness along the face does not matter, because nothing slides, and it may be zero, because the supports hold both parts.
#[test]
fn ball_in_a_shell_converges() {
    for (degree, cells, order, limit) in
        [(Degree::Linear, [12, 18, 24], 2.0, 0.03), (Degree::Quadratic, [6, 9, 12], 3.0, 1e-3)]
    {
        let observe = |stiffness: Option<ElasticJoint>| {
            let exact = Ball { pressure: pressure(stiffness.map_or(f64::INFINITY, |joint| joint.normal)) };
            let mut errors = [vec![], vec![], vec![]];
            for cells in cells {
                let mesh = split(ball_in_shell(degree, cells), &["joint"]);
                let temperature = vec![273.15; mesh.nodes().len()];
                let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
                let model = ball_model(stiffness);
                let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid");
                let found = problem.solve(&loads).expect("valid loads");
                let stresses = problem.stresses(&found, Some(&temperature)).expect("valid");
                let [u, s] = l2_errors(&mesh, &exact, &found.values, &stresses);
                errors[0].push(u);
                errors[1].push(s);
                if let Some(joint) = stiffness {
                    errors[2].push(pressure_error(&mesh, &found, joint.normal));
                }
            }
            let observed = [0, 1].map(|i| orders(&errors[i], &cells)[1]);
            println!("{degree:?}, {stiffness:?}: errors {errors:?}, orders {observed:?}");
            (observed, errors[2].last().copied())
        };
        let (bonded, _) = observe(None);
        for stiffness in [joint(1e12, 0.0), joint(1e13, 1e13), joint(1e15, 1e14)] {
            let case = format!("{degree:?}, {stiffness:?}");
            let (observed, error) = observe(Some(stiffness));
            for (observed, (bonded, order)) in
                observed.into_iter().zip(bonded.into_iter().zip([order, order - 1.0]))
            {
                assert!(
                    observed > order - 0.35 && observed > bonded - 0.1,
                    "{case}: {observed}, bonded {bonded}"
                );
            }
            let error = error.expect("three meshes");
            assert!(error < limit, "{case}: {error:e}");
        }
    }
}

/// Relative error of the pressure between ball and shell, from the force through the joint. On one eighth, each component of this force is the pressure times the quarter of a disc.
fn pressure_error(mesh: &Mesh, found: &Displacement, normal: f64) -> f64 {
    let area = mesh.area_vector(mesh.surface("joint").expect("named")).expect("between two parts");
    // The shell shrinks more and pushes the ball inwards.
    let pressures: Vector = std::array::from_fn(|i| -found.forces.joints["joint"][i] / area[i]);
    println!("{normal:e} N/m³: {:.4} MPa, expected {:.4}", 1e-6 * pressures[2], 1e-6 * pressure(normal));
    pressures.map(|p| (p / pressure(normal) - 1.0).abs()).into_iter().fold(0.0, f64::max)
}

/// A stiff joint differs from a bond by what it gives way, so the difference falls in proportion to `1 / k`. With the direct solver, it gets down to a few 10⁻⁹ of the displacement where `k ℓ / E` is 10⁷, with the size ℓ of the elements. Beyond,
/// rounding takes over and grows in proportion to `k`, because the matrix has terms `k A` that cancel for the soft surroundings.
#[test]
fn a_stiff_joint_is_a_bond() {
    let mesh = split(ball_in_shell(Degree::Quadratic, 6), &["joint"]);
    let temperature = vec![273.15; mesh.nodes().len()];
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    for (name, solver) in [("direct", &SparseCholesky as &dyn LinearSolver), ("multigrid", &multigrid())] {
        let solve = |model: &ElasticModel| {
            Elastostatics::new(&mesh, model, solver)
                .expect("valid model")
                .solve(&loads)
                .expect("valid loads")
                .values
        };
        let bonded = solve(&ball_model(None));
        let difference_at = |k: f64| {
            let found = solve(&ball_model(Some(joint(k, k))));
            let all = found.iter().zip(&bonded).map(|(a, b)| difference(*a, *b));
            largest(all) / largest(bonded.iter().copied())
        };
        let differences = [1e17, 1e18, 1e19, 1e20, 1e21].map(difference_at);
        println!("{name}: {differences:?}");
        for pair in differences.windows(2) {
            assert!((pair[0] / pair[1] / 10.0 - 1.0).abs() < 0.05, "{name}: {differences:?}");
        }
        assert!(differences[4] < 1e-8, "{name}: {differences:?}");
    }
}

/// Limits the iterations to a number that is enough for the same models with bonded parts.
fn multigrid() -> Multigrid {
    Multigrid { max_iterations: 60 }
}

/// Without a difference of the expansion and without loads, both sides move together, whatever the stiffness. Nor do loads that do not pass the joint open it.
#[test]
fn nothing_opens_without_a_cause() {
    let mesh = split(ball_in_shell(Degree::Quadratic, 3), &["joint"]);
    let temperature = vec![273.15; mesh.nodes().len()];
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    let mut model = ball_model(Some(joint(1e12, 1e11)));
    let none = solve(&mesh, &model, &ElasticLoads::default());
    assert!(none.values.iter().flatten().all(|u| *u == 0.0));
    assert_eq!(none.forces.joints["joint"], [0.0; 3]);
    model.expansions.insert("core".into(), Expansion::isotropic(ALUMINIUM.2).expect("finite"));
    let found = solve(&mesh, &model, &loads);
    let error = displacement_error(&mesh, &found.values, &|x| scaled(ALUMINIUM.2 * -20.0, x));
    assert!(error < PRECISION, "{error:e}");
}

/// Two layers with different expansion in a joint that gives way only along its face to speak of, after Chen and Nelson. Without bending, the difference δ between the displacements of the layers, equal through the thickness of each,
/// satisfies `δ'' = β² δ` with `β² = k_t (1 / (E₁ t₁) + 1 / (E₂ t₂))`. With `δ = 0` in the middle and `δ' = (α₂ - α₁) ΔT` at the free end, the slip there is
///
/// ```text
/// δ(ℓ) = (α₂ - α₁) ΔT tanh(β ℓ) / β .
/// ```
///
/// Here the materials expand only along x and have no Poisson's ratio, and both outer faces are held across, so that nothing bends and the width does not matter.
///
/// The layers also shear, which the formula leaves out. Their compliance `t / G` is added to `1 / k_t`, so the difference is smaller than `k_t (t₁ / G₁ + t₂ / G₂)`, 1.5e-3 for 10¹⁰ N/m³, and proportional to `k_t`. The results for two stiffnesses therefore give that of layers that do not shear.
#[test]
fn layers_slip_by_different_expansion() {
    const LENGTH: f64 = 0.05;
    const LAYERS: [(f64, f64, f64); 2] = [(0.8e-3, 16.9e9, 13.5e-6), (2e-3, 70e9, 24e-6)];
    let [(t1, e1, a1), (t2, e2, a2)] = LAYERS;
    let x: Vec<f64> = graded(LENGTH, 50, 0.2).iter().rev().map(|x| LENGTH - x).collect();
    let data = grid(Degree::Quadratic, [&x, &[0.0, 1e-3], &[-t2, -0.5 * t2, 0.0, 0.5 * t1, t1]]);
    let mesh = split(divide(data, ["lower", "upper"], "joint", |x| x[2] > 0.0), &["joint"]);
    let temperature = vec![313.15; mesh.nodes().len()];
    let end = (0..mesh.nodes().len()).filter(|&n| mesh.nodes()[n] == [LENGTH, 0.0, 0.0]).collect::<Vec<_>>();
    let [lower, upper] = <[usize; 2]>::try_from(end).expect("a node on each side");
    let mut errors = Vec::new();
    for tangential in [1e9, 1e10] {
        let of = |young, expansion| {
            let expansion =
                Expansion::orthotropic([expansion, 0.0, 0.0], &Orientation::GLOBAL).expect("finite");
            (Elasticity::isotropic(young, 0.0).expect("valid constants"), expansion)
        };
        let [(upper_stiffness, upper_expansion), (lower_stiffness, lower_expansion)] =
            [of(e1, a1), of(e2, a2)];
        let model = ElasticModel {
            elasticities: named([("lower", lower_stiffness), ("upper", upper_stiffness)]),
            expansions: named([("lower", lower_expansion), ("upper", upper_expansion)]),
            stress_free_temperatures: named([("lower", 293.15), ("upper", 293.15)]),
            supports: named([
                ("x0", along(&[[1.0, 0.0, 0.0]])),
                ("y0", along(&[[0.0, 1.0, 0.0]])),
                ("z0", along(&[[0.0, 0.0, 1.0]])),
                ("z1", along(&[[0.0, 0.0, 1.0]])),
            ]),
            joints: named([("joint", joint(1e13, tangential))]),
            ..Default::default()
        };
        let found =
            solve(&mesh, &model, &ElasticLoads { temperature: Some(&temperature), ..Default::default() });
        let slip = (found.values[lower][0] - found.values[upper][0]).abs();
        let beta = (tangential * (1.0 / (e1 * t1) + 1.0 / (e2 * t2))).sqrt();
        let expected = (a2 - a1) * 20.0 * (beta * LENGTH).tanh() / beta;
        let error = slip / expected - 1.0;
        println!("{tangential:e} N/m³: {:.4} µm, expected {:.4}, {error:.1e}", 1e6 * slip, 1e6 * expected);
        let shear = tangential * 2.0 * (t1 / e1 + t2 / e2);
        assert!(error.abs() < shear, "{tangential:e}: {error:e} instead of less than {shear:e}");
        errors.push(error);
        if tangential == 1e10 {
            assert!((expected - 6.566e-6).abs() < 0.001e-6, "{expected:e}");
        }
    }
    let without_shear = (10.0 * errors[0] - errors[1]) / 9.0;
    println!("without shear: {without_shear:.1e}");
    assert!(without_shear.abs() < 2e-5, "{errors:?}");
}

// Where joints, bonds and edges meet.

/// Block of 40 mm, a region `left` up to x = 20 mm and beyond it `low` and `high` below and above z = 20 mm. The surfaces `left_low`, `left_high` and `low_high` between them meet in a line.
fn three_parts(degree: Degree) -> MeshData {
    let x = [0.0, 0.01, 0.02, 0.03, 0.04];
    let mut data = divide(grid(degree, [&x, &x, &x]), ["left", "rest"], "cut", |x| x[0] > 0.02);
    let (_, rest) = data.regions.pop().expect("two regions");
    let height = |e: &usize| {
        let nodes: &[usize] = match &data.elements {
            Elements::Tet4(all) => &all[*e],
            Elements::Tet10(all) => &all[*e][..4],
        };
        nodes.iter().map(|&n| data.nodes[n][2]).sum::<f64>() / 4.0
    };
    let (high, low): (Vec<_>, Vec<_>) = rest.into_iter().partition(|e| height(e) > 0.02);
    data.regions.extend([("low".to_owned(), low), ("high".to_owned(), high)]);
    data.surfaces.retain(|(name, _)| name != "cut");
    add_faces(&mut data, "left_low", |x| x[0] == 0.02 && x[2] <= 0.02);
    add_faces(&mut data, "left_high", |x| x[0] == 0.02 && x[2] >= 0.02);
    add_faces(&mut data, "low_high", |x| x[2] == 0.02 && x[0] >= 0.02);
    data
}

const MEETING: [&str; 3] = ["left_low", "left_high", "low_high"];

fn three_materials() -> ElasticModel {
    let isotropic = |young| Elasticity::isotropic(young, 0.3).expect("valid constants");
    ElasticModel {
        elasticities: named([
            ("left", isotropic(70e9)),
            ("low", isotropic(210e9)),
            ("high", isotropic(20e9)),
        ]),
        supports: named([("x0", Support::fixed())]),
        ..Default::default()
    }
}

/// A mesh can be split at more surfaces than those that give way, for example because all joints resist the heat. The displacement is then the same as on a mesh split at the joints alone, for every choice
/// among three surfaces that meet in a line, also if a single one of them ends there.
#[test]
fn bonds_between_joints() {
    let pull = |x: Vector| [3e5 * x[2] / 0.04, 1e5, -2e5];
    let loads =
        ElasticLoads { tractions: named([("x1", VectorValue::Function(&pull))]), ..Default::default() };
    for degree in DEGREES {
        let whole = Mesh::new(three_parts(degree)).expect("valid mesh");
        let everywhere = whole.split(&MEETING).expect("inside the body");
        let bonded = solve(&everywhere, &three_materials(), &loads);
        let by_element = |mesh: &Mesh, found: &Displacement| -> Vec<Vector> {
            (0..mesh.elements().len())
                .flat_map(|e| mesh.elements().nodes(e))
                .map(|&n| found.values[n])
                .collect()
        };
        for choice in 1..8 {
            let chosen: Vec<&str> = (0..3).filter(|i| choice >> i & 1 == 1).map(|i| MEETING[i]).collect();
            let joints = chosen.iter().map(|name| ((*name).to_owned(), joint(1e12, 1e11))).collect();
            let model = ElasticModel { joints, ..three_materials() };
            let there = whole.split(&chosen).expect("inside the body");
            let [found, expected] = [&everywhere, &there].map(|mesh| (mesh, solve(mesh, &model, &loads)));
            assert_balanced(&found.1, 1e3, &format!("{chosen:?}"));
            let [found, expected, bonded] =
                [(found.0, &found.1), (expected.0, &expected.1), (&everywhere, &bonded)]
                    .map(|(m, d)| by_element(m, d));
            let size = largest(expected.iter().copied());
            let error =
                |a: &[Vector], b: &[Vector]| largest(a.iter().zip(b).map(|(a, b)| difference(*a, *b))) / size;
            assert!(
                error(&found, &expected) < PRECISION,
                "{degree:?}, {chosen:?}: {:e}",
                error(&found, &expected)
            );
            assert!(error(&found, &bonded) > 1e-3, "{degree:?}, {chosen:?} give way");
        }
    }
}

/// The force through two joints side by side is that of the load, whichever part comes first. Turned around, it changes its sign.
#[test]
fn forces_through_joints_balance_the_load() {
    let loads = ElasticLoads {
        tractions: named([("x1", VectorValue::Uniform([1e5, 2e5, -3e5]))]),
        ..Default::default()
    };
    let joints = MEETING.map(|name| (name, joint(1e13, 1e12)));
    let model = ElasticModel { joints: named(joints), ..three_materials() };
    let load = scaled(1.6e-3, [1e5, 2e5, -3e5]);
    for is_reversed in [false, true] {
        let mut data = three_parts(Degree::Quadratic);
        if is_reversed {
            data.regions.reverse();
        }
        let mesh = split(data, &MEETING);
        let Displacement { forces, .. } = solve(&mesh, &model, &loads);
        let sign = if is_reversed { -1.0 } else { 1.0 };
        let through = sum([forces.joints["left_low"], forces.joints["left_high"]]);
        assert_force(through, scaled(sign, load), length(load), "both joints");
        assert_force(forces.supports["x0"], scaled(-1.0, load), length(load), "support");
        // `high` gets the load on its own half of the end through the other two joints.
        let on_high = sum([
            scaled(0.5, load),
            scaled(-sign, forces.joints["left_high"]),
            scaled(-sign, forces.joints["low_high"]),
        ]);
        assert_force(on_high, [0.0; 3], length(load), "upper part");
    }
}

/// A support of a surface on one part holds only the side of this part at the joint, and one of a node set holds both.
#[test]
fn supports_at_a_joint() {
    let mut data = two_blocks(Degree::Quadratic);
    add_outer_faces(&mut data, "under_left", |x| x[1] == 0.0 && x[0] <= FACE);
    let edge =
        (0..data.nodes.len()).filter(|&n| data.nodes[n][0] == FACE && data.nodes[n][1] == 0.0).collect();
    data.node_sets.push(("edge".into(), edge));
    let mesh = split(data, &["joint"]);
    let edge: Vec<usize> = mesh.node_set("edge").expect("named").nodes().to_vec();
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    for (support, both) in [("under_left", false), ("edge", true)] {
        let model = ElasticModel {
            elasticities: named([("left", steel.clone()), ("right", steel.clone())]),
            supports: named([("x0", Support::fixed()), (support, Support::fixed())]),
            joints: named([("joint", joint(1e12, 1e12))]),
            ..Default::default()
        };
        let loads = ElasticLoads {
            tractions: named([("x1", VectorValue::Uniform([1e6, 0.0, 0.0]))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads);
        let held = edge.iter().filter(|&&n| found.values[n] == [0.0; 3]).count();
        assert_eq!(held, if both { edge.len() } else { edge.len() / 2 }, "{support}");
        assert_balanced(&found, 1e6 * AREA, support);
    }
}

/// Turned with everything on it, a model gives the same displacement, turned too. The supports that hold both sides of the joint at its edges are oblique then. With an elasticity that depends on the temperature,
/// the matrix is assembled again for the load case, and must contain the joint again.
#[test]
fn turned_and_warm() {
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    let soft = Elasticity::isotropic(70e9, 0.3).expect("valid constants");
    let table = Elasticity::table([(300.0, steel.clone()), (400.0, soft)]).expect("ascending");
    let rigid = Expansion::isotropic(0.0).expect("finite");
    let turned = Frame::new([0.0; 3], [1.0, 2.0, -1.0], [0.5, 0.1, 2.0]);
    for degree in DEGREES {
        let solve = |turn: &dyn Fn(Vector) -> Vector, elasticity: &Elasticity| {
            let mesh = split(moved(two_blocks(degree), turn), &["joint"]);
            let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(turn);
            let model = ElasticModel {
                elasticities: named([("left", elasticity.clone()), ("right", elasticity.clone())]),
                expansions: named(["left", "right"].map(|name| (name, rigid.clone()))),
                stress_free_temperatures: named([("left", 300.0), ("right", 300.0)]),
                supports: named([("x0", along(&[x])), ("y0", along(&[y])), ("z0", along(&[z]))]),
                joints: named([("joint", joint(1e12, 2e11))]),
                ..Default::default()
            };
            let temperature = vec![300.0; mesh.nodes().len()];
            let traction = VectorValue::Uniform(turn([1e6, 2e6, 3e6]));
            let loads = ElasticLoads {
                temperature: Some(&temperature),
                tractions: named([("x1", traction)]),
                ..Default::default()
            };
            solve(&mesh, &model, &loads)
        };
        let straight = solve(&|x| x, &steel);
        for found in [solve(&|x| turned.global(x), &steel), solve(&|x| turned.global(x), &table)] {
            let apart = |(a, b): (&Vector, &Vector)| difference(*a, turned.global(*b));
            let error = largest(found.values.iter().zip(&straight.values).map(apart));
            assert!(error < PRECISION * largest(straight.values.iter().copied()), "{degree:?}: {error:e}");
            let [found, straight] = [&found, &straight].map(|found| found.forces.joints["joint"]);
            assert_force(found, turned.global(straight), length(straight), "joint");
        }
    }
}

// Motions that joints leave free.

/// The motions that the error for a free part lists.
fn free_motions(mesh: &Mesh, model: &ElasticModel) -> Vec<String> {
    match Elastostatics::new(mesh, model, &SparseCholesky) {
        Ok(_) => Vec::new(),
        Err(ElasticError::Free { motions, .. }) => motions.iter().map(RigidMotion::to_string).collect(),
        Err(error) => panic!("{error}"),
    }
}

/// Model of two parts, of which the named surface holds the first one and a frictionless `joint` the other.
fn sliding(mesh: &Mesh, held: &'static str) -> ElasticModel {
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    ElasticModel {
        elasticities: mesh.regions().iter().map(|region| (region.name().to_owned(), steel.clone())).collect(),
        supports: named([(held, Support::fixed())]),
        joints: named([("joint", joint(1e13, 0.0))]),
        ..Default::default()
    }
}

/// Without tangential stiffness, a flat joint leaves two translations and a rotation free. With any, it holds.
#[test]
fn a_flat_joint_slides() {
    for degree in DEGREES {
        let x = [0.0, 0.01, 0.02];
        let data = divide(grid(degree, [&x, &x, &x]), ["left", "right"], "joint", |x| x[0] > 0.01);
        let mesh = split(data, &["joint"]);
        let mut model = sliding(&mesh, "x0");
        let expected = [
            "translation along y",
            "translation along z",
            "rotation about x through (0.015000, 0.010000, 0.010000) m",
        ];
        assert_eq!(free_motions(&mesh, &model), expected);
        model.joints = named([("joint", joint(1e13, 1e3))]);
        assert!(free_motions(&mesh, &model).is_empty());
        // Or a support of the other part.
        model = ElasticModel { joints: named([("joint", joint(1e13, 0.0))]), ..model };
        model.supports.insert("x1".into(), along(&[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
        assert!(free_motions(&mesh, &model).is_empty());
    }
}

/// Merges nodes at the same place, and keeps the surfaces `kept`.
fn fused(mut data: MeshData, kept: &[&str]) -> MeshData {
    let mut first = BTreeMap::new();
    let mut nodes = Vec::new();
    let number: Vec<usize> = (data.nodes.iter())
        .map(|x| {
            let key = x.map(|x| (x * 1e9).round() as i64);
            *first.entry(key).or_insert_with(|| {
                nodes.push(*x);
                nodes.len() - 1
            })
        })
        .collect();
    match &mut data.elements {
        Elements::Tet4(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
        Elements::Tet10(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
    }
    data.surfaces.retain(|(name, _)| kept.contains(&&name[..]));
    for (_, triangles) in &mut data.surfaces {
        match triangles {
            Triangles::Tri3(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
            Triangles::Tri6(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
        }
    }
    data.node_tags = (1..=nodes.len() as u64).collect();
    MeshData { nodes, ..data }
}

/// A ball in a spherical cavity can turn about any axis. The faces of the mesh are not quite round, but that must not hold it.
#[test]
fn a_ball_turns_in_its_cavity() {
    for (degree, levels) in [(Degree::Linear, 2..4), (Degree::Quadratic, 1..3)] {
        for level in levels {
            let data = fused(
                join([ball(degree, level), hollow_sphere(degree, [1.0, 2.0], level)]),
                &["sphere", "top"],
            );
            let mut data = moved(data, |x| sum([x, [3.0, 0.0, 0.0]]));
            data.surfaces[0].0 = "joint".into();
            let mesh = split(data, &["joint"]);
            let expected = ["x", "y", "z"]
                .map(|axis| format!("rotation about {axis} through (3.000000, 0.000000, 0.000000) m"));
            assert_eq!(free_motions(&mesh, &sliding(&mesh, "top")), expected, "{degree:?}, {level}");
        }
    }
}

/// A round peg can turn and slide in its hole, also with a mesh of few flat faces, but not move sideways or tilt. In a hole that narrows by 1 in 10, it can only turn.
#[test]
fn a_peg_turns_in_its_hole() {
    let heights = [0.0, 1.0, 2.0];
    for sectors in [16, 24, 48] {
        let data = divide(
            cylinder(Degree::Quadratic, &[0.5, 1.0, 2.0], &heights, sectors),
            ["peg", "hole"],
            "joint",
            |x| x[0].hypot(x[1]) > 1.03,
        );
        let mut data = data;
        add_outer_faces(&mut data, "rim", |x| x[2] == 0.0 && x[0].hypot(x[1]) > 0.9);
        let mesh = split(data, &["joint"]);
        let expected = ["translation along z", "rotation about z through (0.000000, 0.000000, 1.000000) m"];
        assert_eq!(free_motions(&mesh, &sliding(&mesh, "rim")), expected, "{sectors}");
    }
    // A quarter of it with curved faces.
    for (taper, expected) in [(0.0, vec!["translation along z"]), (0.1, vec![])] {
        let data = hollow_cylinder(Degree::Quadratic, [0.5, 1.5], 2.0, [2, 6, 2]);
        let data = divide(data, ["peg", "hole"], "joint", |x| x[0].hypot(x[1]) > 1.0);
        let mesh =
            split(moved(data, |[x, y, z]| [x * (1.0 - taper * z), y * (1.0 - taper * z), z]), &["joint"]);
        let Err(ElasticError::Free { motions, .. }) =
            Elastostatics::new(&mesh, &sliding(&mesh, "outer"), &SparseCholesky)
        else {
            panic!("the peg is free")
        };
        // The normals of these curved faces deviate from those of the cylinder by 1e-3 rad, and so does the motion that fits best. It may be a screw with a small lead.
        let (axis, through, others) = match motions.split_last() {
            Some((RigidMotion::Rotation { axis, through }, others)) => (axis, through, others),
            Some((RigidMotion::Screw { axis, through, lead }, others)) if lead.abs() < 0.02 => {
                (axis, through, others)
            }
            _ => panic!("no rotation: {motions:?}"),
        };
        assert!(axis[2].abs() > 1.0 - 1e-3 && through[0].hypot(through[1]) < 1e-3, "{motions:?}");
        assert_eq!(others.iter().map(RigidMotion::to_string).collect::<Vec<_>>(), expected, "taper {taper}");
    }
}

/// Faces at right angles to each other belong to one joint here. Two of them leave one translation free, and those of a cavity nothing.
#[test]
fn corners_hold() {
    for degree in DEGREES {
        let x = [0.0, 1.0, 2.0, 3.0];
        for (name, is_inside, expected) in [
            ("corner", (|x| x[0] > 2.0 && x[1] > 2.0) as fn(Vector) -> bool, vec!["translation along z"]),
            ("cavity", |x| x.iter().all(|&x| x > 1.0 && x < 2.0), vec![]),
        ] {
            let mesh = split(
                divide(grid(degree, [&x, &x, &x]), ["block", "insert"], "joint", is_inside),
                &["joint"],
            );
            assert_eq!(free_motions(&mesh, &sliding(&mesh, "x0")), expected, "{degree:?}, {name}");
        }
    }
}

/// Two flat joints at an angle of 20° leave only the translation along their common edge free. Within one joint, such an edge counts as part of a curved surface.
#[test]
fn a_wedge_of_two_joints_holds() {
    let x = [-2.0, -1.0, 0.0, 1.0, 2.0];
    for degree in DEGREES {
        let mut data = divide(grid(degree, [&x, &x, &x]), ["lower", "upper"], "all", |x| x[2] > 0.0);
        add_faces(&mut data, "flat", |x| x[2] == 0.0 && x[0] <= 0.0);
        add_faces(&mut data, "slope", |x| x[2] == 0.0 && x[0] >= 0.0);
        data.surfaces.retain(|(name, _)| name != "all");
        let rise = (PI / 9.0).tan();
        let mesh = split(
            moved(data, |[x, y, z]| [x, y, z + rise * x.max(0.0) * (1.0 - 0.5 * z.abs())]),
            &["flat", "slope"],
        );
        let model = ElasticModel {
            joints: named([("flat", joint(1e13, 0.0)), ("slope", joint(1e13, 0.0))]),
            ..sliding(&mesh, "z0")
        };
        assert_eq!(free_motions(&mesh, &model), ["translation along y"], "{degree:?}");
    }
}

/// Without supports, the joint carries what accelerates the part behind it, `F m₁ / (m₁ + m₂)`. Parts that can slide are refused.
#[test]
fn inertia_relief_with_a_joint() {
    const PULL: f64 = 1e6;
    let mesh = split(two_blocks(Degree::Quadratic), &["joint"]);
    let mut model = sliding(&mesh, "x0");
    model.supports.clear();
    model.densities = named([("left", 8000.0), ("right", 2700.0)]);
    match Elastostatics::unsupported(&mesh, &model, &SparseCholesky) {
        Err(ElasticError::Separate { .. }) => {}
        other => panic!("{other:?}"),
    }
    model.joints = named([("joint", joint(1e12, 1e11))]);
    let loads = ElasticLoads {
        tractions: named([("x1", VectorValue::Uniform([PULL, 0.0, 0.0]))]),
        ..Default::default()
    };
    let problem = Elastostatics::unsupported(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let [left, right] = [0.03 * 8000.0, 0.05 * 2700.0];
    let force = [PULL * AREA * left / (left + right), 0.0, 0.0];
    assert_force(found.forces.joints["joint"], force, PULL * AREA, "joint");
    assert_balanced(&found, PULL * AREA, "inertia");
}

/// Multigrid finds the displacement of the direct solver for soft and stiff joints in as many iterations as without them.
#[test]
fn multigrid_with_joints() {
    let mesh = split(three_parts(Degree::Quadratic), &MEETING);
    let loads = ElasticLoads {
        tractions: named([("x1", VectorValue::Uniform([1e5, 2e5, -3e5]))]),
        ..Default::default()
    };
    let mut joints = BTreeMap::new();
    for stiffness in [
        None,
        Some((1e9, 1e8)),
        Some((1e12, 1e11)),
        Some((1e14, 1e13)),
        Some((1e18, 1e10)),
        Some((1e18, 1e18)),
    ] {
        if let Some((normal, tangential)) = stiffness {
            joints = named(MEETING.map(|name| (name, joint(normal, tangential))));
        }
        let model = ElasticModel { joints: joints.clone(), ..three_materials() };
        let expected = solve(&mesh, &model, &loads).values;
        let problem = Elastostatics::new(&mesh, &model, &multigrid()).expect("valid model");
        let found = problem.solve(&loads).expect("few iterations").values;
        let error = largest(found.iter().zip(&expected).map(|(a, b)| difference(*a, *b))) / largest(expected);
        println!("{stiffness:?}: {error:.1e}");
        assert!(error < 1e-8, "{stiffness:?}: {error:e}");
    }
}

// Errors.

#[test]
fn joints_that_are_not_valid() {
    let mut data = two_blocks(Degree::Quadratic);
    add_faces(&mut data, "part", |x| x[0] == FACE && x[1] <= 0.01);
    let corner = (0..data.nodes.len()).filter(|&n| data.nodes[n] == [FACE, 0.0, 0.0]).collect();
    data.node_sets.push(("corner".into(), corner));
    let whole = Mesh::new(data).expect("valid mesh");
    let mesh = whole.split(&["joint", "part"]).expect("inside the body");
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    let model = |joints: &[(&'static str, ElasticJoint)]| ElasticModel {
        elasticities: named([("left", steel.clone()), ("right", steel.clone())]),
        supports: named([("x0", Support::fixed())]),
        joints: named(joints.iter().copied()),
        ..Default::default()
    };
    let error = |mesh: &Mesh, model: &ElasticModel| {
        Elastostatics::new(mesh, model, &SparseCholesky).map(|_| ()).expect_err("not valid")
    };
    for (normal, tangential) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        let found = error(&mesh, &model(&[("joint", joint(normal, tangential))]));
        assert!(matches!(&found, ElasticError::JointStiffness { name, .. } if name == "joint"), "{found}");
    }
    let good = joint(1e12, 1e12);
    let unknown = ElasticError::UnknownName { kind: "surface", name: "nowhere".into() };
    assert_eq!(error(&mesh, &model(&[("nowhere", good)])), unknown);
    assert_eq!(error(&whole, &model(&[("joint", good)])), ElasticError::NotSplit("joint".into()));
    assert_eq!(error(&mesh, &model(&[("x1", good)])), ElasticError::NotSplit("x1".into()));
    let overlapping = ElasticError::OverlappingJoints { first: "joint".into(), second: "part".into() };
    assert_eq!(error(&mesh, &model(&[("joint", good), ("part", good)])), overlapping);
    for region in ["left", "right"] {
        let mut model = model(&[("joint", good)]);
        model.formulations = named([(region, Formulation::NearlyIncompressible)]);
        let expected = ElasticError::IncompressibleJoint { joint: "joint".into(), region: region.into() };
        assert_eq!(error(&mesh, &model), expected);
    }

    // Loads that do not tell which side they act on.
    let (traction, force) = (VectorValue::Uniform([1.0; 3]), VectorValue::Uniform([1.0; 3]));
    let model = model(&[("joint", good)]);
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let of_surface = ElasticLoads { tractions: named([("part", traction)]), ..Default::default() };
    let of_nodes = ElasticLoads { forces: named([("corner", force)]), ..Default::default() };
    for (loads, name) in [(of_surface, "part"), (of_nodes, "corner")] {
        let expected = ElasticError::LoadAtJoint { name: name.into(), joint: "joint".into() };
        assert_eq!(problem.solve(&loads).expect_err("not clear"), expected);
    }
    // Where it is bonded, both sides are one.
    let bonded = ElasticModel { joints: BTreeMap::new(), ..model };
    let loads = ElasticLoads { tractions: named([("part", traction)]), ..Default::default() };
    assert_balanced(&solve(&mesh, &bonded, &loads), 1e-3, "bonded");
}

/// A patch of a single cell has no nodes away from its edge. It can only open together with the surface around it.
#[test]
fn a_joint_within_a_bond_stays_closed() {
    let y = [0.0, 1.0, 2.0, 3.0];
    let mut data =
        divide(grid(Degree::Linear, [&[0.0, 1.0, 2.0], &y, &y]), ["left", "right"], "all", |x| x[0] > 1.0);
    let is_inside = |x: Vector| x[0] == 1.0 && x[1..].iter().all(|x| (1.0..=2.0).contains(x));
    add_faces(&mut data, "patch", is_inside);
    let Some((_, Triangles::Tri3(all))) = data.surfaces.iter().find(|(name, _)| name == "all") else {
        panic!("linear elements requested")
    };
    let rest = all.iter().filter(|face| !face.iter().all(|&n| is_inside(data.nodes[n]))).copied().collect();
    data.surfaces.push(("rest".into(), Triangles::Tri3(rest)));
    let mesh = split(data, &["patch", "rest"]);
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    let mut model = ElasticModel {
        elasticities: named([("left", steel.clone()), ("right", steel)]),
        supports: named([("x0", Support::fixed())]),
        joints: named([("patch", joint(1e12, 1e12))]),
        ..Default::default()
    };
    let found = Elastostatics::new(&mesh, &model, &SparseCholesky).map(|_| ());
    assert_eq!(found, Err(ElasticError::ClosedJoint("patch".into())));
    model.joints.insert("rest".into(), joint(1e13, 1e13));
    assert!(Elastostatics::new(&mesh, &model, &SparseCholesky).is_ok());
}

/// The conditions of a tie hold both sides of a split surface together, so a joint cannot end at tied faces. Away from them, both work in one model.
#[test]
fn joints_beside_ties() {
    let x: Vec<f64> = (0..=8).map(f64::from).collect();
    let board = divide(
        grid(Degree::Quadratic, [&x, &[0.0, 1.0, 2.0], &[0.0, 1.0]]),
        ["left", "right"],
        "joint",
        |x| x[0] > 3.0,
    );
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid constants");
    for (start, is_apart) in [(4.0, true), (2.0, false)] {
        let chip = cuboid(Degree::Quadratic, "chip", [start, 0.0, 1.0], [start + 3.0, 2.0, 2.0], [6, 4, 1]);
        let names: Vec<_> = chip.surfaces.iter().map(|(name, _)| name.clone()).collect();
        let bottom = names.iter().find(|name| name.ends_with("z0")).expect("lower face").clone();
        let data = join([board.clone(), chip]);
        let mesh = Mesh::with_ties(data, &[TiedSurfaces::new("glue", bottom, "z1")]).expect("valid tie");
        let mesh = mesh.split(&["joint"]).expect("inside the body");
        let model = ElasticModel {
            elasticities: named(["left", "right", "chip"].map(|name| (name, steel.clone()))),
            supports: named([("x0", Support::fixed())]),
            joints: named([("joint", joint(1e12, 1e12))]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky);
        if is_apart {
            let loads = ElasticLoads {
                body_forces: named([("chip", VectorValue::Uniform([1.0, 2.0, 3.0]))]),
                ..Default::default()
            };
            let found = problem.expect("valid model").solve(&loads).expect("valid loads");
            let load = [6.0, 12.0, 18.0];
            assert_force(found.forces.ties["glue"], scaled(-1.0, load), 18.0, "tie");
            assert_force(found.forces.joints["joint"], load, 18.0, "joint");
        } else {
            let expected = ElasticError::JointAtTie { joint: "joint".into(), tie: "glue".into() };
            assert_eq!(problem.map(|_| ()), Err(expected));
        }
    }
}

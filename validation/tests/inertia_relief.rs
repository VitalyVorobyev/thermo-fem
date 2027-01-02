//! Bodies without supports, which the loads accelerate. Inertia balances them, with the force `-ρ (a + α × (x - c))` per volume:
//!
//! ```text
//! m a = F ,     J α = M     with the mass m, the centre of mass c, the moments of inertia J and the moment M of the loads about c.
//! ```
//!
//! The body starts from rest, so there are no forces from an angular velocity. The displacement is relative to the mean motion of the mass,
//! `∫ ρ u dV = 0` and `∫ ρ (x - c) × u dV = 0`.
//!
//! Expected values are closed forms, or come from [`Elastostatics::new`] with supports and the forces of inertia given as loads, which other tests verify. Mean motions are removed from
//! both with integrals of this file, of degree 7. Errors are relative to the largest value in the body.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use thermo_fem::elastic::{
    Acceleration, Displacement, ElasticError, ElasticLoads, ElasticModel, Elastostatics, Formulation,
    VectorValue,
};
use thermo_fem::element::{ReferenceElement, Tet4, Tet10, map_volume};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Elasticity, Expansion};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;
use validation::elastic_ties::{Points, hold_at};
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, Vector, add_node, along, apply,
    assert_balanced_within, assert_force_within, body_axes, cross, difference, displacement_error, largest,
    length, material_axes, named, scaled, stress_error, sum, tensor, turned,
};
use validation::exact::{
    CURVATURE, FACES, free_expansion, normal, orders, patch_gradient, quadratic, quadratic_stress,
    root_mean_square, short,
};
use validation::meshes::{Degree, add_outer_faces, ball, block, distorted_grid, divide, mapped};
use validation::quadrature::{l2_error, tetrahedron};
use validation::ties::{both_ways, cuboid, join, moved, without};

use Formulation::{NearlyIncompressible, Standard};

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const ZERO: Vector = [0.0; 3];
/// Round-off of integrals of polynomials, where no system of equations is solved.
const ROUNDING: f64 = 1e-12;
/// Steel and aluminium, in kg/m³.
const STEEL: f64 = 7850.0;
const ALUMINIUM: f64 = 2700.0;

type Densities = BTreeMap<String, f64>;
type Stresses = Vec<[[f64; 6]; 4]>;

// Mass and mean motion.

/// Inverse of a matrix times a vector, by Cramer's rule.
fn solved(b: Vector, matrix: Tensor) -> Vector {
    let [p, q, r] = matrix;
    let determinant: f64 = p.iter().zip(cross(q, r)).map(|(a, b)| a * b).sum();
    let columns = [cross(q, r), cross(r, p), cross(p, q)];
    std::array::from_fn(|i| (0..3).map(|k| columns[k][i] * b[k]).sum::<f64>() / determinant)
}

/// `|d|² I - d dᵀ`: moments of inertia of a unit mass at the distance d.
fn point_inertia(d: Vector) -> Tensor {
    let square: f64 = d.iter().map(|d| d * d).sum();
    tensor(|i, j| if i == j { square - d[i] * d[i] } else { -d[i] * d[j] })
}

fn added(a: Tensor, b: Tensor) -> Tensor {
    tensor(|i, j| a[i][j] + b[i][j])
}

/// Mass in kg, centre of mass in m, and moments of inertia about it in kg m².
#[derive(Debug, Clone, Copy)]
struct Body {
    mass: f64,
    centre: Vector,
    inertia: Tensor,
}

impl Body {
    /// Closed form for cuboids with the density, the lowest and the highest corner. They may overlap, so that a negative density cuts out a part of another one.
    ///
    /// A cuboid with the edges s has the moment `m (s_y² + s_z²) / 12` about the axis x through its centre, and likewise for the others. Steiner's theorem moves it to the
    /// common centre.
    fn of_cuboids(cuboids: &[(f64, Vector, Vector)]) -> Self {
        let parts = cuboids.iter().map(|&(density, low, high)| {
            let edges = difference(high, low);
            (density * edges.iter().product::<f64>(), scaled(0.5, sum([low, high])), edges)
        });
        let mass = parts.clone().map(|(mass, ..)| mass).sum();
        let centre = scaled(1.0 / mass, sum(parts.clone().map(|(mass, centre, _)| scaled(mass, centre))));
        let inertia = parts.fold([ZERO; 3], |total, (mass, own, edges)| {
            let squares: f64 = edges.iter().map(|s| s * s).sum();
            let steiner = point_inertia(difference(own, centre));
            let about_own = |i: usize| (squares - edges[i] * edges[i]) / 12.0;
            let part = tensor(|i, j| mass * (steiner[i][j] + if i == j { about_own(i) } else { 0.0 }));
            added(total, part)
        });
        Self { mass, centre, inertia }
    }

    /// By quadrature over the elements of a mesh.
    fn of_mesh(mesh: &Mesh, densities: &Densities) -> Self {
        let (mut mass, mut first) = (0.0, ZERO);
        for_points(mesh, densities, |weight, x, _, _| {
            mass += weight;
            first = sum([first, scaled(weight, x)]);
        });
        let centre = scaled(1.0 / mass, first);
        let mut inertia = [ZERO; 3];
        for_points(mesh, densities, |weight, x, _, _| {
            inertia = added(inertia, point_inertia(difference(x, centre)).map(|row| scaled(weight, row)));
        });
        Self { mass, centre, inertia }
    }

    /// Accelerations by forces in N that act at points: `a = F / m`, `α = J⁻¹ M`.
    fn accelerated(&self, forces: &[(Vector, Vector)]) -> [Vector; 2] {
        let force = sum(forces.iter().map(|&(force, _)| force));
        let moment = sum(forces.iter().map(|&(force, at)| cross(difference(at, self.centre), force)));
        [scaled(1.0 / self.mass, force), solved(moment, self.inertia)]
    }
}

/// Calls `add` with the mass, the position, the nodes and the values of the shape functions at each point of a rule of degree 7. That is exact for elements with straight edges: the integrals
/// of mass and motion have at most degree 4 there.
fn for_points(mesh: &Mesh, densities: &Densities, mut add: impl FnMut(f64, Vector, &[usize], &[f64])) {
    fn in_element<E: ReferenceElement<3, N>, const N: usize>(
        mesh: &Mesh,
        nodes: &[usize; N],
        mut add: impl FnMut(f64, Vector, &[f64]),
    ) {
        let corners = nodes.map(|n| mesh.nodes()[n]);
        for point in tetrahedron(7) {
            let shape = E::values(point.xi);
            let x = sum(shape.iter().zip(corners).map(|(&share, x)| scaled(share, x)));
            let map = map_volume::<E, N>(&corners, point.xi).expect("elements of a checked mesh");
            add(point.weight * map.determinant, x, &shape);
        }
    }
    for (e, &region) in mesh.element_regions().iter().enumerate() {
        let density = densities[mesh.regions()[region].name()];
        match mesh.elements() {
            Elements::Tet4(all) => {
                in_element::<Tet4, 4>(mesh, &all[e], |v, x, shape| add(density * v, x, &all[e], shape));
            }
            Elements::Tet10(all) => {
                in_element::<Tet10, 10>(mesh, &all[e], |v, x, shape| add(density * v, x, &all[e], shape));
            }
        }
    }
}

/// Mean displacement `∫ ρ u dV / m` and mean rotation `J⁻¹ ∫ ρ (x - c) × u dV` of a displacement given at the nodes.
fn mean_motion(mesh: &Mesh, densities: &Densities, body: &Body, values: &[Vector]) -> [Vector; 2] {
    let (mut shift, mut turn) = (ZERO, ZERO);
    for_points(mesh, densities, |weight, x, nodes, shape| {
        let u = sum(shape.iter().zip(nodes).map(|(&share, &n)| scaled(weight * share, values[n])));
        shift = sum([shift, u]);
        turn = sum([turn, cross(difference(x, body.centre), u)]);
    });
    [scaled(1.0 / body.mass, shift), solved(turn, body.inertia)]
}

/// A displacement without its mean motion.
fn relative(mesh: &Mesh, densities: &Densities, values: &[Vector]) -> Vec<Vector> {
    let body = Body::of_mesh(mesh, densities);
    let [shift, turn] = mean_motion(mesh, densities, &body, values);
    mesh.nodes()
        .iter()
        .zip(values)
        .map(|(&x, &u)| difference(u, sum([shift, cross(turn, difference(x, body.centre))])))
        .collect()
}

/// Largest difference at a node, relative to the largest displacement.
fn deviation(found: &[Vector], expected: &[Vector]) -> f64 {
    assert_eq!(found.len(), expected.len(), "one value per node");
    largest(found.iter().zip(expected).map(|(&a, &b)| difference(a, b))) / largest(expected.iter().copied())
}

/// Largest difference of a stress component, and the largest component of `expected`, in Pa.
fn stress_deviation(found: &Stresses, expected: &Stresses) -> (f64, f64) {
    let all = |stresses: &Stresses| stresses.iter().flatten().flatten().copied().collect::<Vec<_>>();
    let (found, expected) = (all(found), all(expected));
    assert_eq!(found.len(), expected.len(), "one entry per element");
    let largest = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, |max: f64, v| max.max(v.abs()));
    (largest(&mut found.iter().zip(&expected).map(|(a, b)| a - b)), largest(&mut expected.iter().copied()))
}

// Checks.

fn unsupported<'a>(mesh: &'a Mesh, model: &ElasticModel) -> Elastostatics<'a> {
    Elastostatics::unsupported(mesh, model, &SparseCholesky).expect("valid model")
}

fn acceleration(found: &Displacement) -> Acceleration {
    found.acceleration.expect("a body without supports")
}

/// Checks a vector up to `limit` times `scale`.
#[track_caller]
fn assert_near(found: Vector, expected: Vector, limit: f64, scale: f64, case: &str) {
    let error = length(difference(found, expected)) / scale;
    assert!(error <= limit, "{case}: {found:?} instead of {expected:?}, error {error:e}");
}

/// Checks mass and centre, and the accelerations relative to the largest acceleration at the distance `size` from the centre.
#[track_caller]
fn assert_motion(
    found: &Displacement,
    body: &Body,
    [a, alpha]: [Vector; 2],
    size: f64,
    limit: f64,
    case: &str,
) {
    let Acceleration { mass, centre, linear, angular, .. } = acceleration(found);
    assert!((mass / body.mass - 1.0).abs() <= limit, "{case}: {mass} kg instead of {} kg", body.mass);
    assert_near(centre, body.centre, limit, size, &format!("{case}: centre"));
    let scale = length(a) + length(alpha) * size;
    assert_near(linear, a, limit, scale, &format!("{case}: acceleration"));
    assert_near(angular, alpha, limit, scale / size, &format!("{case}: angular acceleration"));
}

/// Checks that the mean motion of the mass vanishes, relative to the largest displacement.
#[track_caller]
fn assert_no_mean_motion(mesh: &Mesh, densities: &Densities, values: &[Vector], limit: f64, case: &str) {
    let body = Body::of_mesh(mesh, densities);
    let [shift, turn] = mean_motion(mesh, densities, &body, values);
    let scale = largest(values.iter().copied());
    let size = largest(mesh.nodes().iter().map(|&x| difference(x, body.centre)));
    assert_near(shift, ZERO, limit, scale, &format!("{case}: mean displacement"));
    assert_near(turn, ZERO, limit, scale / size, &format!("{case}: mean rotation"));
}

/// Error that rounding can cause: 1e-12 K/G with `K/G = 2 (1 + ν) / (3 (1 - 2 ν))` for nearly incompressible materials, see `docs/VERIFICATION.md`.
fn precision(poisson: f64) -> f64 {
    SOLVER_PRECISION.max(1e-12 * 2.0 * (1.0 + poisson) / (3.0 * (1.0 - 2.0 * poisson)))
}

// Uniform acceleration. The stress is linear and the displacement quadratic, which straight quadratic elements contain.

/// Bar `[0, L] x [0, W] x [0, H]` pulled by the traction P at x = 0. With `a = -P / (ρ L)` along x, the only stress is `σ = P (1 - x/L) = ρ |a| (L - x)`. Its strains `σ/E` along
/// and `-ν σ/E` across the bar are linear and hence compatible. With y and z measured from the axis,
///
/// ```text
/// u_x = P/E (x - x²/(2 L) - L/3) - ν P / (2 E L) (y² + z² - (W² + H²)/12) ,     u_y = -ν P/E (1 - x/L) y ,     u_z = -ν P/E (1 - x/L) z .
/// ```
///
/// Both shear strains vanish: `∂u_x/∂y + ∂u_y/∂x = -ν P y / (E L) + ν P y / (E L)`. The constants make the mean of u_x zero, because the means of `x - x²/(2 L)` and y² are
/// `L/3` and `W²/12`. Rotations vanish by symmetry.
///
/// The case ν = 0.4999 needs the forces of inertia on the bubbles too, or else these would not stay zero.
#[test]
fn a_pulled_bar_has_a_linear_stress() {
    const PULL: f64 = 5e6;
    const YOUNG: f64 = 70e9;
    let [l, w, h] = SIZE;
    for (poisson, formulation) in
        [(0.0, Standard), (0.33, Standard), (0.33, NearlyIncompressible), (0.4999, NearlyIncompressible)]
    {
        let case = format!("ν = {poisson}, {formulation:?}");
        let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let densities = named([("body", ALUMINIUM)]);
        let model = ElasticModel {
            elasticities: named([("body", Elasticity::isotropic(YOUNG, poisson).expect("stable"))]),
            densities: densities.clone(),
            formulations: named([("body", formulation)]),
            ..Default::default()
        };
        let problem = unsupported(&mesh, &model);
        let loads = ElasticLoads {
            tractions: named([("x0", VectorValue::Uniform([-PULL, 0.0, 0.0]))]),
            ..Default::default()
        };
        let found = problem.solve(&loads).expect("valid loads");

        let strain = PULL / YOUNG;
        let exact = |[x, y, z]: Vector| {
            let (y, z) = (y - 0.5 * w, z - 0.5 * h);
            let across = -poisson * strain * (1.0 - x / l);
            let bulge = y * y + z * z - (w * w + h * h) / 12.0;
            let along = strain * (x - 0.5 * x * x / l - l / 3.0) - 0.5 * poisson * strain / l * bulge;
            [along, across * y, across * z]
        };
        let axial = |x: Vector| PULL * (1.0 - x[0] / l);
        let stress = |x: Vector| tensor(|i, j| if i == 0 && j == 0 { axial(x) } else { 0.0 });
        let limit = precision(poisson);
        let error = displacement_error(&mesh, &found.values, &exact);
        let stresses = problem.stresses(&found, None).expect("a value per node");
        let (stress_error, scale) = stress_error(&mesh, &stresses, &stress);
        println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
        assert!(error <= limit, "{case}: displacement {error:e}");
        assert!(stress_error <= limit * scale, "{case}: stress {stress_error:e} of {scale:e} Pa");

        let body = Body::of_cuboids(&[(ALUMINIUM, ZERO, SIZE)]);
        let pulled = [[-PULL / (ALUMINIUM * l), 0.0, 0.0], ZERO];
        assert_motion(&found, &body, pulled, l, ROUNDING, &case);
        let force = PULL * w * h;
        assert_force_within(ROUNDING, found.forces.inertia["body"], [force, 0.0, 0.0], force, &case);
        assert_balanced_within(ROUNDING, &found, force, &case);
    }
}

/// Bar of two materials without lateral contraction, pulled by the traction P at x = 0. With `g = |a| = P / (ρ₁ l₁ + ρ₂ l₂)`, integration of `σ' = -ρ g` from the free end and of
/// `u' = σ/E` gives, with s measured from the joint,
///
/// ```text
/// σ = P - ρ₁ g x ,         u = u₀ + (P x - ½ ρ₁ g x²) / E₁                     in the first part,
/// σ = ρ₂ g (l₂ - s) ,      u = u₀ + U + ρ₂ g (l₂ s - ½ s²) / E₂                in the second,     U = (P l₁ - ½ ρ₁ g l₁²) / E₁ ,
/// ```
///
/// and `∫ ρ u dx = 0` the constant `u₀ = -[ρ₁ (½ P l₁² - ρ₁ g l₁³/6) / E₁ + ρ₂ (U l₂ + ρ₂ g l₂³/3 / E₂)] / (ρ₁ l₁ + ρ₂ l₂)`. A mean over the volume instead of the mass would differ
/// by a quarter of the largest displacement here. The joint carries `ρ₂ g l₂` per area, the force that accelerates the second part.
struct JointedBar {
    lengths: [f64; 2],
    densities: [f64; 2],
    young: [f64; 2],
    pull: f64,
}

impl JointedBar {
    const NAMES: [&str; 2] = ["first", "second"];
    const SECTION: [f64; 2] = [0.05, 0.04];

    fn new() -> Self {
        Self { lengths: [0.05, 0.07], densities: [STEEL, ALUMINIUM], young: [200e9, 70e9], pull: 4e6 }
    }

    fn gravity(&self) -> f64 {
        self.pull / (self.densities[0] * self.lengths[0] + self.densities[1] * self.lengths[1])
    }

    fn displacement(&self, x: f64) -> f64 {
        let (Self { lengths: [l1, l2], densities: [r1, r2], young: [e1, e2], pull, .. }, g) =
            (self, self.gravity());
        let at_joint = (pull * l1 - 0.5 * r1 * g * l1 * l1) / e1;
        let first = r1 * (0.5 * pull * l1 * l1 - r1 * g * l1.powi(3) / 6.0) / e1;
        let second = r2 * (at_joint * l2 + r2 * g * l2.powi(3) / 3.0 / e2);
        let mean = (first + second) / (r1 * l1 + r2 * l2);
        let s = x - l1;
        let from_start = if s < 0.0 {
            (pull * x - 0.5 * r1 * g * x * x) / e1
        } else {
            at_joint + r2 * g * (l2 * s - 0.5 * s * s) / e2
        };
        from_start - mean
    }

    fn stress(&self, x: f64) -> f64 {
        let ([l1, l2], [r1, r2], g) = (self.lengths, self.densities, self.gravity());
        if x < l1 { self.pull - r1 * g * x } else { r2 * g * (l1 + l2 - x) }
    }

    /// Force through the joint in N.
    fn force(&self) -> f64 {
        self.densities[1] * self.lengths[1] * self.gravity() * Self::SECTION[0] * Self::SECTION[1]
    }

    fn model(&self) -> ElasticModel {
        let elasticity = |i: usize| Elasticity::isotropic(self.young[i], 0.0).expect("stable");
        ElasticModel {
            elasticities: named([0, 1].map(|i| (Self::NAMES[i], elasticity(i)))),
            densities: named([0, 1].map(|i| (Self::NAMES[i], self.densities[i]))),
            ..Default::default()
        }
    }

    /// Checks the solution on a mesh whose points `x` lie at `R x`, pulled at the surface `end`.
    fn check(&self, mesh: &Mesh, axes: Tensor, end: &'static str, case: &str) -> Displacement {
        let model = self.model();
        let problem = unsupported(mesh, &model);
        let direction = axes.map(|row| row[0]);
        let tractions = named([(end, VectorValue::Uniform(scaled(-self.pull, direction)))]);
        let found = problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("valid loads");
        let position = |x: Vector| x.iter().zip(direction).map(|(x, d)| x * d).sum::<f64>();
        let exact = |x: Vector| scaled(self.displacement(position(x)), direction);
        // At the joint, the stress belongs to the part, but no stress point lies there.
        let stress =
            |x: Vector| turned(axes, tensor(|i, j| if i + j == 0 { self.stress(position(x)) } else { 0.0 }));
        let error = displacement_error(mesh, &found.values, &exact);
        let stresses = problem.stresses(&found, None).expect("a value per node");
        let (stress_error, scale) = stress_error(mesh, &stresses, &stress);
        println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
        assert!(error <= SOLVER_PRECISION, "{case}: displacement {error:e}");
        assert!(stress_error <= SOLVER_PRECISION * scale, "{case}: stress {stress_error:e} of {scale:e} Pa");

        let ([l1, l2], [w, h], [r1, r2]) = (self.lengths, Self::SECTION, self.densities);
        let mut body = Body::of_cuboids(&[(r1, ZERO, [l1, w, h]), (r2, [l1, 0.0, 0.0], [l1 + l2, w, h])]);
        body.centre = apply(axes, body.centre);
        let pulled = [scaled(-self.gravity(), direction), ZERO];
        assert_motion(&found, &body, pulled, l1 + l2, ROUNDING, case);
        let force = self.pull * w * h;
        for (name, part) in Self::NAMES.into_iter().zip([force - self.force(), self.force()]) {
            assert_force_within(ROUNDING, found.forces.inertia[name], scaled(part, direction), force, case);
        }
        assert_balanced_within(ROUNDING, &found, force, case);
        found
    }
}

/// One mesh, and the same one split at the joint: then both parts have nodes of their own there, but move together and are still one body.
#[test]
fn a_bar_of_two_materials_moves_about_its_centre_of_mass() {
    let bar = JointedBar::new();
    let ([l1, l2], [w, h]) = (bar.lengths, JointedBar::SECTION);
    let planes: [&[f64]; 3] =
        [&[0.0, 0.5 * l1, l1, l1 + 0.3 * l2, l1 + 0.6 * l2, l1 + l2], &[0.0, 0.4 * w, w], &[0.0, 0.5 * h, h]];
    let data = distorted_grid(Degree::Quadratic, planes, 0.15, &[l1]);
    let mesh = Mesh::new(divide(data, JointedBar::NAMES, "joint", |x| x[0] > l1)).expect("valid mesh");
    bar.check(&mesh, IDENTITY, "x0", "one mesh");
    bar.check(&mesh.split(&["joint"]).expect("internal surface"), IDENTITY, "x0", "split mesh");
}

/// The same bar, turned, from two parts whose meshes do not match. Each quadratic field fits through the tie, whose traction is uniform. The tie passes on the force that accelerates the
/// second part, whichever side is the dependent one.
#[test]
fn tied_parts_accelerate_together() {
    let bar = JointedBar::new();
    let ([l1, l2], [w, h], axes) = (bar.lengths, JointedBar::SECTION, body_axes());
    let first = cuboid(Degree::Quadratic, "first", ZERO, [l1, w, h], [2, 3, 2]);
    let second = cuboid(Degree::Quadratic, "second", [l1, 0.0, 0.0], [l1 + l2, w, h], [3, 2, 3]);
    let data = moved(join([first, second]), |x| apply(axes, x));
    for tie in both_ways("first_x1", "second_x0") {
        let case = format!("{} depends", tie.dependent);
        let sign = if tie.dependent == "second_x0" { -1.0 } else { 1.0 };
        let mesh = Mesh::with_ties(data.clone(), &[tie]).expect("valid mesh");
        let found = bar.check(&mesh, axes, "first_x0", &case);
        let through = scaled(sign * bar.force(), axes.map(|row| row[0]));
        let scale = bar.pull * w * h;
        assert_force_within(SOLVER_PRECISION, found.forces.ties["tie"], through, scale, &case);
    }
}

/// Any quadratic field u in an orthotropic material, with the tractions `σ n` on all six faces. Its stress needs the uniform force b per volume, so the body accelerates with
/// `a = -b/ρ`. Gravity g adds to it, but changes neither stress nor displacement. What must come out is u without its mean motion.
#[test]
fn any_linear_stress_is_exact() {
    const GRAVITY: Vector = [40.0, -25.0, -90.0];
    let material = Material::orthotropic(material_axes());
    let gradient = patch_gradient(&material);
    let stress = |x: Vector| quadratic_stress(&material, gradient, CURVATURE, x);
    let tractions = FACES.map(|face| move |x: Vector| apply(stress(x), normal(face)));
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let densities = named([("body", ALUMINIUM)]);
    let values: Vec<_> = mesh.nodes().iter().map(|&x| quadratic(gradient, CURVATURE, x)).collect();
    let expected = relative(&mesh, &densities, &values);
    for formulation in [Standard, NearlyIncompressible] {
        let model = ElasticModel {
            elasticities: named([("body", material.elasticity())]),
            densities: densities.clone(),
            formulations: named([("body", formulation)]),
            ..Default::default()
        };
        let problem = unsupported(&mesh, &model);
        for gravity in [None, Some(GRAVITY)] {
            let case = format!("{formulation:?}, gravity {gravity:?}");
            let tractions = FACES
                .iter()
                .zip(&tractions)
                .map(|(&(name, ..), traction)| (name, VectorValue::Function(traction)));
            let loads = ElasticLoads { tractions: named(tractions), gravity, ..Default::default() };
            let found = problem.solve(&loads).expect("valid loads");
            let error = deviation(&found.values, &expected);
            let stresses = problem.stresses(&found, None).expect("a value per node");
            let (stress_error, scale) = stress_error(&mesh, &stresses, &stress);
            println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
            assert!(error <= SOLVER_PRECISION, "{case}: displacement {error:e}");
            assert!(
                stress_error <= SOLVER_PRECISION * scale,
                "{case}: stress {stress_error:e} of {scale:e} Pa"
            );
            let needed = scaled(-1.0 / ALUMINIUM, material.body_force(CURVATURE));
            let a = sum([needed, gravity.unwrap_or_default()]);
            let body = Body::of_cuboids(&[(ALUMINIUM, ZERO, SIZE)]);
            // The tractions are far larger than what is left of them: their sum on one face is the scale of its rounding.
            let force = scale * SIZE[0] * SIZE[1];
            let limit = ROUNDING * force / (body.mass * length(a));
            assert_motion(&found, &body, [a, ZERO], SIZE[0], limit, &case);
            assert_balanced_within(ROUNDING, &found, force, &case);
        }
    }
}

/// In free fall, every part of the body accelerates equally: `a = g`, without stress or deformation. The loads of gravity and inertia cancel at every node if both use the same points, so
/// this holds on curved elements too. Errors are relative to the stress `ρ g L` and the displacement `ρ g L² / E` of a body that hangs by one end.
#[test]
fn free_fall_causes_no_stress() {
    const GRAVITY: Vector = [3.0, -5.0, -9.0];
    const YOUNG: f64 = 70e9;
    let bodies = DEGREES.into_iter().flat_map(|degree| {
        let bar = divide(block(degree, SIZE, [4, 3, 3], 0.15), ["light", "heavy"], "joint", |x| x[0] < 0.03);
        let round = divide(ball(degree, 1), ["light", "heavy"], "joint", |x| x[0] < 0.0);
        [(format!("{degree:?} block"), bar, SIZE[0]), (format!("{degree:?} ball"), round, 2.0)]
    });
    for (case, data, size) in bodies {
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ElasticModel {
            elasticities: named(
                ["light", "heavy"].map(|name| (name, Material::isotropic(YOUNG, 0.33).elasticity())),
            ),
            densities: named([("light", ALUMINIUM), ("heavy", STEEL)]),
            ..Default::default()
        };
        let problem = unsupported(&mesh, &model);
        let found = problem
            .solve(&ElasticLoads { gravity: Some(GRAVITY), ..Default::default() })
            .expect("valid loads");
        let body = Body::of_mesh(&mesh, &model.densities);
        let stress = STEEL * length(GRAVITY) * size;
        let moved = largest(found.values.iter().copied()) / (stress * size / YOUNG);
        let stresses = problem.stresses(&found, None).expect("a value per node");
        let strained = stresses.iter().flatten().flatten().fold(0.0, |max: f64, s| max.max(s.abs())) / stress;
        println!("{case}: displacement {moved:.1e}, stress {strained:.1e}");
        assert!(moved <= SOLVER_PRECISION, "{case}: displacement {moved:e}");
        assert!(strained <= SOLVER_PRECISION, "{case}: stress {strained:e}");
        let Acceleration { linear, angular, .. } = acceleration(&found);
        assert_near(linear, GRAVITY, ROUNDING, length(GRAVITY), &case);
        assert_near(angular, ZERO, ROUNDING, length(GRAVITY) / size, &case);
        for name in ["light", "heavy"] {
            let weight = body.mass * length(GRAVITY);
            let opposite = scaled(-1.0, found.forces.gravity[name]);
            assert_force_within(
                ROUNDING,
                found.forces.inertia[name],
                opposite,
                weight,
                &format!("{case}: {name}"),
            );
        }
    }
}

// Angular acceleration.

/// Unsymmetric body: the block [`SIZE`] without the octant at its highest corner. The slab up to x = 0.025 m is the region `heavy`, and the rest `light`. All products of inertia
/// differ from zero.
mod cut_block {
    use super::*;

    const HEAVY: f64 = 0.025;
    /// Where a force acts.
    const TIP: Vector = [SIZE[0], 0.0, SIZE[2]];
    const TIP_FORCE: Vector = [30.0, -50.0, 20.0];
    /// In Pa, on the face x = 0.
    const TRACTION: Vector = [2e4, 1e4, -3e4];
    /// In Pa, on the face z = 0.
    const PRESSURE: f64 = 5e4;
    /// In N/m³, in the heavy part.
    const BODY_FORCE: Vector = [1e5, 0.0, -2e5];
    const GRAVITY: Vector = [1.0, 2.0, -9.0];

    pub fn mesh(degree: Degree) -> MeshData {
        let whole = block(degree, SIZE, [4, 4, 2], 0.0);
        let data = without(&whole, |x| (0..3).all(|d| x[d] > 0.5 * SIZE[d]));
        let mut data = divide(data, ["light", "heavy"], "joint", |x| x[0] < HEAVY);
        add_outer_faces(&mut data, "side", |x| x[0] == 0.0);
        add_outer_faces(&mut data, "base", |x| x[2] == 0.0);
        add_node(&mut data, "tip", TIP);
        data
    }

    pub fn body() -> Body {
        let [_, w, h] = SIZE;
        Body::of_cuboids(&[
            (ALUMINIUM, ZERO, SIZE),
            (-ALUMINIUM, scaled(0.5, SIZE), SIZE),
            (STEEL - ALUMINIUM, ZERO, [HEAVY, w, h]),
        ])
    }

    /// Loads of every kind, with their directions turned by `axes`.
    pub fn loads(axes: Tensor) -> ElasticLoads<'static> {
        let vector = |v| VectorValue::Uniform(apply(axes, v));
        ElasticLoads {
            forces: named([("tip", vector(TIP_FORCE))]),
            tractions: named([("side", vector(TRACTION))]),
            pressures: named([("base", Value::Uniform(PRESSURE))]),
            body_forces: named([("heavy", vector(BODY_FORCE))]),
            gravity: Some(apply(axes, GRAVITY)),
            ..Default::default()
        }
    }

    /// Resultants of the loads in N, and where they act: uniform loads at the centres of their faces and regions, and gravity at the centre of mass.
    pub fn resultants() -> Vec<(Vector, Vector)> {
        let [l, w, h] = SIZE;
        vec![
            (TIP_FORCE, TIP),
            (scaled(w * h, TRACTION), [0.0, 0.5 * w, 0.5 * h]),
            ([0.0, 0.0, l * w * PRESSURE], [0.5 * l, 0.5 * w, 0.0]),
            (scaled(HEAVY * w * h, BODY_FORCE), [0.5 * HEAVY, 0.5 * w, 0.5 * h]),
            (scaled(body().mass, GRAVITY), body().centre),
        ]
    }

    /// Force of inertia on the region `heavy` in N: that of its mass in its own centre, because the moments of a linear force about the centre of a cuboid cancel.
    pub fn inertia_of_heavy([a, alpha]: [Vector; 2]) -> Vector {
        let [_, w, h] = SIZE;
        let centre = [0.5 * HEAVY, 0.5 * w, 0.5 * h];
        let own = sum([a, cross(alpha, difference(centre, body().centre))]);
        scaled(-STEEL * HEAVY * w * h, own)
    }

    /// Points that can hold it, far from each other.
    pub const HELD: [Vector; 3] = [ZERO, [SIZE[0], 0.0, 0.0], [0.0, SIZE[1], 0.0]];

    pub fn model(formulation: Formulation) -> ElasticModel {
        // The soft part hardly changes its volume, K/G = 50, so that the limit for errors stays 1e-10.
        let light = if formulation == Standard { (70e9, 0.33) } else { (10e9, 0.49) };
        let elasticity = |(young, poisson)| Elasticity::isotropic(young, poisson).expect("stable");
        ElasticModel {
            elasticities: named([("light", elasticity(light)), ("heavy", elasticity((200e9, 0.3)))]),
            densities: named([("light", ALUMINIUM), ("heavy", STEEL)]),
            formulations: named([("light", formulation)]),
            ..Default::default()
        }
    }
}

/// Compares with the same body on supports that hold six motions and nothing else, at the node sets `points`. The forces of inertia that belong to the accelerations `motion` are
/// given there as loads, so the supports must carry nothing, and stress and deformation must agree. The mean motion is removed from both displacements.
#[track_caller]
fn assert_like_supported(
    mesh: &Mesh,
    model: &ElasticModel,
    loads: &ElasticLoads<'_>,
    points: &Points,
    (body, [a, alpha]): (&Body, [Vector; 2]),
    case: &str,
) -> Displacement {
    let problem = unsupported(mesh, model);
    let found = problem.solve(loads).expect("valid loads");
    let stresses = problem.stresses(&found, loads.temperature).expect("a value per node");

    let supports = points.iter().map(|(name, directions)| ((*name).to_owned(), along(directions))).collect();
    let held = Elastostatics::new(mesh, &ElasticModel { supports, ..model.clone() }, &SparseCholesky);
    let held = held.expect("valid model");
    let given = |name: &str| match loads.body_forces.get(name) {
        Some(VectorValue::Uniform(force)) => *force,
        None => ZERO,
        Some(_) => panic!("only uniform forces"),
    };
    let forces: Vec<_> = model
        .densities
        .iter()
        .map(|(name, &density)| {
            let given = given(name);
            let inertia = move |x: Vector| {
                let local = sum([a, cross(alpha, difference(x, body.centre))]);
                difference(given, scaled(density, local))
            };
            (name.clone(), inertia)
        })
        .collect();
    let body_forces =
        forces.iter().map(|(name, force)| (name.clone(), VectorValue::Function(force))).collect();
    let expected = held.solve(&ElasticLoads { body_forces, ..loads.clone() }).expect("valid loads");
    let expected_stresses = held.stresses(&expected, loads.temperature).expect("a value per node");

    let values = [&found, &expected].map(|one| relative(mesh, &model.densities, &one.values));
    let error = deviation(&values[0], &values[1]);
    let (stress_error, scale) = stress_deviation(&stresses, &expected_stresses);
    println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
    assert!(error <= SOLVER_PRECISION, "{case}: displacement {error:e}");
    assert!(stress_error <= SOLVER_PRECISION * scale, "{case}: stress {stress_error:e} of {scale:e} Pa");
    let size = largest(mesh.nodes().iter().map(|&x| difference(x, body.centre)));
    // A temperature alone gives no force to compare with, but its stress does.
    let force = (body.mass * (length(a) + length(alpha) * size)).max(scale * size * size);
    for (name, reaction) in &expected.forces.supports {
        assert_force_within(SOLVER_PRECISION, *reaction, ZERO, force, &format!("{case}: support {name}"));
    }
    found
}

/// Loads of all kinds on an unsymmetric body, as it is and turned so that the axes of its faces are not those of the coordinates. Accelerations, forces of inertia and mean motion have closed
/// forms. The numbers come from a separate program, which divides the body into four other cuboids and integrates with Gauss points. Loads on single elements are integrated exactly by all rules involved, because the elements are straight.
#[test]
fn loads_off_the_centre_turn_the_body() {
    for degree in DEGREES {
        for (name, axes) in [("straight", IDENTITY), ("turned", body_axes())] {
            let case = format!("{degree:?}, {name}");
            let mut data = moved(cut_block::mesh(degree), |x| apply(axes, x));
            let points = hold_at(&mut data, cut_block::HELD.map(|x| apply(axes, x)));
            let mesh = Mesh::new(data).expect("valid mesh");
            let straight = cut_block::body();
            let motion = straight.accelerated(&cut_block::resultants());
            assert_near(motion[0], [79.767_123_29, 0.858_447_49, 134.835_616_44], 1e-10, 1e2, "a");
            assert_near(motion[1], [1_475.565_487_98, -6_185.021_274_36, -1_617.307_007_61], 1e-11, 1e3, "α");
            let heavy = apply(axes, cut_block::inertia_of_heavy(motion));
            let motion = motion.map(|v| apply(axes, v));
            let body = Body {
                centre: apply(axes, straight.centre),
                inertia: turned(axes, straight.inertia),
                ..straight
            };
            let (model, loads) = (cut_block::model(Standard), cut_block::loads(axes));
            let found = assert_like_supported(&mesh, &model, &loads, &points, (&body, motion), &case);
            println!("{case}: {:?}", acceleration(&found));
            assert_motion(&found, &body, motion, SIZE[0], ROUNDING, &case);
            assert_no_mean_motion(&mesh, &model.densities, &found.values, SOLVER_PRECISION, &case);
            let force = body.mass * length(motion[0]);
            assert_force_within(ROUNDING, found.forces.inertia["heavy"], heavy, force, &case);
            let inertia = sum(found.forces.inertia.values().copied());
            let expected = scaled(-body.mass, motion[0]);
            assert_force_within(ROUNDING, inertia, expected, force, &format!("{case}: inertia"));
            assert_balanced_within(ROUNDING, &found, force, &case);
        }
    }
}

/// The same with bubbles in the light part. The accelerations do not depend on the formulation.
#[test]
fn nearly_incompressible_parts_are_accelerated_too() {
    let case = "bubbles";
    let mut data = cut_block::mesh(Degree::Quadratic);
    let points = hold_at(&mut data, cut_block::HELD);
    let mesh = Mesh::new(data).expect("valid mesh");
    let body = cut_block::body();
    let motion = body.accelerated(&cut_block::resultants());
    let (model, loads) = (cut_block::model(NearlyIncompressible), cut_block::loads(IDENTITY));
    let found = assert_like_supported(&mesh, &model, &loads, &points, (&body, motion), case);
    assert_motion(&found, &body, motion, SIZE[0], ROUNDING, case);
}

/// Two blocks whose meshes do not match, side by side and shifted against each other, so that the body is unsymmetric and turns. The smaller face of the second one lies on that of the
/// first. The tie carries what the second part needs: the force of its inertia minus its own load.
#[test]
fn tied_parts_turn_together() {
    const FIRST: [Vector; 2] = [ZERO, [0.05, 0.06, 0.04]];
    const SECOND: [Vector; 2] = [[0.05, 0.03, 0.0], [0.11, 0.06, 0.03]];
    const LOAD: Vector = [1e5, 3e5, -2e5];
    let first = cuboid(Degree::Quadratic, "first", FIRST[0], FIRST[1], [2, 4, 3]);
    let second = cuboid(Degree::Quadratic, "second", SECOND[0], SECOND[1], [3, 3, 2]);
    let mut data = join([first, second]);
    let points = hold_at(&mut data, [ZERO, [0.0, 0.06, 0.0], [0.0, 0.0, 0.04]]);
    let mesh =
        Mesh::with_ties(data, &[validation::ties::tie("tie", "second_x0", "first_x1")]).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([
            ("first", Elasticity::isotropic(200e9, 0.3).expect("stable")),
            ("second", Elasticity::isotropic(70e9, 0.33).expect("stable")),
        ]),
        densities: named([("first", STEEL), ("second", ALUMINIUM)]),
        ..Default::default()
    };
    // On the end of the second part.
    let tractions = named([("second_x1", VectorValue::Uniform(LOAD))]);
    let loads = ElasticLoads { tractions, ..Default::default() };
    let body = Body::of_cuboids(&[(STEEL, FIRST[0], FIRST[1]), (ALUMINIUM, SECOND[0], SECOND[1])]);
    let force = scaled(0.03 * 0.03, LOAD);
    let motion = body.accelerated(&[(force, [0.11, 0.045, 0.015])]);
    let found = assert_like_supported(&mesh, &model, &loads, &points, (&body, motion), "tied");
    assert_motion(&found, &body, motion, 0.1, ROUNDING, "tied");
    assert_no_mean_motion(&mesh, &model.densities, &found.values, SOLVER_PRECISION, "tied");
    let part = Body::of_cuboids(&[(ALUMINIUM, SECOND[0], SECOND[1])]);
    let own = sum([motion[0], cross(motion[1], difference(part.centre, body.centre))]);
    let needed = difference(scaled(part.mass, own), force);
    assert_force_within(SOLVER_PRECISION, found.forces.ties["tie"], needed, length(force), "tied");
}

/// Whole ring with curved elements between two radii and the heights 0 and `height`. The mesh is a strip in polar coordinates whose ends are joined.
fn ring(radii: [f64; 2], height: f64, [across, around, up]: [usize; 3]) -> MeshData {
    let planes = [(radii[0], radii[1], across), (0.0, 2.0 * PI, around), (0.0, height, up)]
        .map(|(low, high, n)| (0..=n).map(|i| low + (high - low) * i as f64 / n as f64).collect::<Vec<_>>());
    let names = ["inner", "outer", "start", "end", "bottom", "top"];
    let strip = mapped(Degree::Quadratic, [&planes[0], &planes[1], &planes[2]], names, |[r, angle, z]| {
        [r * angle.cos(), r * angle.sin(), z]
    });
    let MeshData { nodes, mut elements, regions, surfaces, element_tags, .. } = strip;
    // Nodes at the same place become one. Different ones are at least 1 % of the size apart.
    let (mut index, mut kept, mut new) = (HashMap::new(), Vec::new(), Vec::new());
    for x in nodes {
        let place = x.map(|v| (v / radii[1] * 1e6).round() as i64);
        new.push(*index.entry(place).or_insert_with(|| {
            kept.push(x);
            kept.len() - 1
        }));
    }
    if let Elements::Tet10(all) = &mut elements {
        all.iter_mut().flatten().for_each(|n| *n = new[*n]);
    }
    let surfaces =
        surfaces.into_iter().filter(|(name, _)| name != "start" && name != "end").map(|(name, faces)| {
            let Triangles::Tri6(faces) = faces else { panic!("quadratic elements") };
            (name, Triangles::Tri6(faces.into_iter().map(|face| face.map(|n| new[n])).collect()))
        });
    MeshData {
        node_tags: (1..=kept.len() as u64).collect(),
        nodes: kept,
        surfaces: surfaces.collect(),
        elements,
        regions,
        element_tags,
        node_sets: Vec::new(),
    }
}

/// Ring that a tangential traction τ on one edge spins up, with `α = 2 π R² τ / (½ ρ π (R₂⁴ - R₁⁴)) = 4 τ R² / (ρ (R₂⁴ - R₁⁴))` if it acts at the radius R. Only the displacement v(r) around the
/// axis differs from zero, and only the shear stress `σ_rθ = G r (v/r)'`. The moments of a thin ring give `(r² σ_rθ)' = ρ α r³`. With a free edge at the radius F,
///
/// ```text
/// σ_rθ = ¼ ρ α (r² - F⁴/r²) ,     v = ρ α / (8 G) (r³ + F⁴/r) + K r .
/// ```
///
/// The mean rotation `∫ r v r dr` vanishes for `K = -ρ α / (2 G) [(R₂⁶ - R₁⁶)/6 + ½ F⁴ (R₂² - R₁²)] / (R₂⁴ - R₁⁴)`. The field does not depend on z or on Poisson's ratio, and the flat faces
/// stay free.
struct SpunRing {
    radii: [f64; 2],
    /// Whether the traction acts on the outer edge.
    from_outside: bool,
}

impl SpunRing {
    const TRACTION: f64 = 2e6;
    const YOUNG: f64 = 70e9;
    const POISSON: f64 = 0.33;

    fn fourth(&self) -> f64 {
        self.radii[1].powi(4) - self.radii[0].powi(4)
    }

    fn angular(&self) -> f64 {
        let driven = self.radii[usize::from(self.from_outside)];
        4.0 * Self::TRACTION * driven * driven / (ALUMINIUM * self.fourth())
    }

    fn free(&self) -> f64 {
        self.radii[usize::from(!self.from_outside)].powi(4)
    }

    fn displacement(&self, [x, y, _]: Vector) -> Vector {
        let ([inner, outer], free) = (self.radii, self.free());
        let shear = 0.5 * Self::YOUNG / (1.0 + Self::POISSON);
        let factor = ALUMINIUM * self.angular() / (8.0 * shear);
        let sixth = (outer.powi(6) - inner.powi(6)) / 6.0 + 0.5 * free * (outer * outer - inner * inner);
        let square = x * x + y * y;
        // v / r
        let turn = factor * (square + free / square) - 4.0 * factor * sixth / self.fourth();
        [-turn * y, turn * x, 0.0]
    }

    /// `σ_rθ (e_r e_θᵀ + e_θ e_rᵀ)`.
    fn stress(&self, [x, y, _]: Vector) -> Tensor {
        let square = x * x + y * y;
        let shear = 0.25 * ALUMINIUM * self.angular() * (square - self.free() / square);
        let (direct, mixed) = (-2.0 * shear * x * y / square, shear * (x * x - y * y) / square);
        [[direct, mixed, 0.0], [mixed, -direct, 0.0], ZERO]
    }
}

/// Errors on refined meshes with curved elements. The displacement is no polynomial, so orders 3 and 2 are the least to expect for it and the stress. The accelerations follow from the
/// volume of the mesh, whose edges are parabolas through three points of a circle. Their distance from it has the order 4, and so has the error of α.
///
/// A separate program, which solves for one cell around the axis and turns the solution for the others, gives the orders 3.02 and 2.99, 1.89 and 4.00 on the finer pair of these meshes. One layer of
/// elements is enough along z, because nothing depends on z.
#[test]
fn a_ring_spins_up() {
    const RADII: [f64; 2] = [0.07, 0.1];
    const HEIGHT: f64 = 0.0075;
    let cells = [1, 2, 4];
    let mut errors = [Vec::new(), Vec::new()];
    for n in cells {
        let mesh = Mesh::new(ring(RADII, HEIGHT, [n, 20 * n, 1])).expect("valid mesh");
        let densities = named([("body", ALUMINIUM)]);
        let model = ElasticModel {
            elasticities: named([(
                "body",
                Material::isotropic(SpunRing::YOUNG, SpunRing::POISSON).elasticity(),
            )]),
            densities: densities.clone(),
            ..Default::default()
        };
        let problem = unsupported(&mesh, &model);
        for (from_outside, errors) in [false, true].into_iter().zip(&mut errors) {
            let exact = SpunRing { radii: RADII, from_outside };
            let case = format!("{n} cells, driven {}", if from_outside { "outside" } else { "inside" });
            let traction = |[x, y, _]: Vector| {
                let r = x.hypot(y);
                [-SpunRing::TRACTION * y / r, SpunRing::TRACTION * x / r, 0.0]
            };
            let edge = if from_outside { "outer" } else { "inner" };
            let tractions = named([(edge, VectorValue::Function(&traction))]);
            let found =
                problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("valid loads");
            let norm = |values: &[Vector]| {
                let squares = (0..3).map(|d| {
                    let component: Vec<_> = values.iter().map(|u| u[d]).collect();
                    l2_error(&mesh, &component, |x| exact.displacement(x)[d]).powi(2)
                });
                squares.sum::<f64>().sqrt()
            };
            let size = norm(&vec![ZERO; mesh.nodes().len()]);
            let stresses = problem.stresses(&found, None).expect("a value per node");
            let stress = root_mean_square(&mesh, &stresses, &|x| exact.stress(x));
            let Acceleration { linear, angular, .. } = acceleration(&found);
            let alpha = exact.angular();
            errors.push([norm(&found.values) / size, stress, (angular[2] / alpha - 1.0).abs()]);

            // The mesh repeats itself after every twentieth of a turn or less, so the loads have no resultant but the moment about the axis.
            assert_near(linear, ZERO, SOLVER_PRECISION, alpha * RADII[1], &case);
            assert_near([angular[0], angular[1], 0.0], ZERO, SOLVER_PRECISION, alpha, &case);
            // The quadrature of the library may differ from that of this file on curved elements, by less than their error in the displacement.
            assert_no_mean_motion(&mesh, &densities, &found.values, errors[errors.len() - 1][0], &case);
            let force = SpunRing::TRACTION * 2.0 * PI * RADII[1] * HEIGHT;
            assert_balanced_within(SOLVER_PRECISION, &found, force, &case);
        }
    }
    for (edge, errors) in ["inside", "outside"].into_iter().zip(errors) {
        for (i, (quantity, order)) in
            [("displacement", 3.0), ("stress", 2.0), ("angular acceleration", 4.0)].into_iter().enumerate()
        {
            let errors: Vec<_> = errors.iter().map(|e| e[i]).collect();
            let observed = orders(&errors, &cells);
            println!("driven {edge}, {quantity}: errors {}, orders {observed:.2?}", short(&errors));
            assert!(observed[observed.len() - 1] > order - 0.15, "driven {edge}, {quantity}: {observed:?}");
        }
    }
}

// Heated bodies.

/// A temperature without loads does not accelerate a body. Its stress is that on six supports, which cannot push either, and the displacement differs by a rigid motion. Both parts have
/// other densities, expansions and stress-free temperatures, so there is a stress, and the mean motion depends on the densities.
#[test]
fn a_heated_body_has_the_stress_of_one_on_supports() {
    for (degree, formulation) in
        [(Degree::Linear, Standard), (Degree::Quadratic, Standard), (Degree::Quadratic, NearlyIncompressible)]
    {
        let case = format!("{degree:?}, {formulation:?}");
        let mut data = cut_block::mesh(degree);
        let points = hold_at(&mut data, cut_block::HELD);
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ElasticModel {
            expansions: named([("light", 23e-6), ("heavy", 12e-6)].map(|(name, a)| (name, isotropic(a)))),
            stress_free_temperatures: named([("light", 293.15), ("heavy", 330.0)]),
            ..cut_block::model(formulation)
        };
        let temperature: Vec<_> = mesh
            .nodes()
            .iter()
            .map(|[x, y, z]| 320.0 + 25.0 * (40.0 * x + 0.3).sin() * (30.0 * y - 0.8).cos() + 400.0 * z)
            .collect();
        let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
        let body = cut_block::body();
        let found = assert_like_supported(&mesh, &model, &loads, &points, (&body, [ZERO; 2]), &case);
        // The mean of a body with bubbles includes them, and the nodes alone do not show it.
        if formulation == Standard {
            assert_no_mean_motion(&mesh, &model.densities, &found.values, SOLVER_PRECISION, &case);
        }
        // Scale of the nodal forces that the thermal strain causes and that cancel in the sum.
        let force = 70e9 * 23e-6 * 50.0 * SIZE[0] * SIZE[1];
        let Acceleration { linear, angular, .. } = acceleration(&found);
        assert_near(linear, ZERO, ROUNDING, force / body.mass, &case);
        assert_near(angular, ZERO, ROUNDING, force / body.mass / SIZE[0], &case);
        assert_balanced_within(ROUNDING, &found, force, &case);
    }
}

fn isotropic(expansion: f64) -> Expansion {
    Expansion::isotropic(expansion).expect("finite")
}

/// Bar at a temperature that rises linearly along x, from 250 K to 350 K, whose Young's modulus falls linearly with the temperature while ν is constant. With the uniform mechanical
/// strain `ε₀ diag(1, -ν, -ν)`, the stress `σ = E(T(x)) ε₀` is linear too. It needs the tractions `∓σ` at both ends, and accelerates the bar by
///
/// ```text
/// a = σ' / ρ = E'(T) T' ε₀ / ρ = -4e8 Pa/K · 1000 K/m · 1e-4 / 7850 kg/m³ = -5095.54 m/s² .
/// ```
///
/// Thermal expansion adds the field [`free_expansion`] without stress. The displacement is quadratic, and exact in straight quadratic elements. Then the same problem is solved at 300 K,
/// with `E = 160 GPa` everywhere and the traction at one end only, which gives the linear stress of a pulled bar.
#[test]
fn stiffness_that_depends_on_temperature_is_taken_into_account() {
    const STRAIN: f64 = 1e-4;
    const POISSON: f64 = 0.3;
    const EXPANSION: f64 = 12e-6;
    const FREE: f64 = 290.0;
    const SLOPE: f64 = 1000.0;
    let young = |t: f64| 200e9 - 4e8 * (t - 200.0);
    let at = |x: f64| 250.0 + SLOPE * x;
    let elasticity = Elasticity::table(
        [200.0, 400.0].map(|t| (t, Elasticity::isotropic(young(t), POISSON).expect("stable"))),
    );
    let elasticity = elasticity.expect("ascending temperatures");
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let densities = named([("body", STEEL)]);
    let body = Body::of_cuboids(&[(STEEL, ZERO, SIZE)]);
    for formulation in [Standard, NearlyIncompressible] {
        let model = ElasticModel {
            elasticities: named([("body", elasticity.clone())]),
            densities: densities.clone(),
            expansions: named([("body", isotropic(EXPANSION))]),
            stress_free_temperatures: named([("body", FREE)]),
            formulations: named([("body", formulation)]),
            ..Default::default()
        };
        let problem = unsupported(&mesh, &model);
        let check = |name: &str,
                     pulls: [f64; 2],
                     temperature: &dyn Fn(f64) -> f64,
                     mechanical: &dyn Fn(Vector) -> Vector,
                     axial: &(dyn Fn(f64) -> f64 + Sync),
                     slope: f64| {
            let case = format!("{formulation:?}, {name}");
            let temperatures: Vec<_> = mesh.nodes().iter().map(|x| temperature(x[0])).collect();
            let [low, high] = pulls.map(|pull| VectorValue::Uniform([pull, 0.0, 0.0]));
            let loads = ElasticLoads {
                tractions: named([("x0", low), ("x1", high)]),
                temperature: Some(&temperatures),
                ..Default::default()
            };
            let found = problem.solve(&loads).expect("valid loads");
            let expansion = tensor(|i, j| if i == j { EXPANSION } else { 0.0 });
            let free = |x| free_expansion(expansion, temperature(0.0) - FREE, [slope, 0.0, 0.0], x);
            let values: Vec<_> = mesh.nodes().iter().map(|&x| sum([mechanical(x), free(x)])).collect();
            let error = deviation(&found.values, &relative(&mesh, &densities, &values));
            let stresses = problem.stresses(&found, Some(&temperatures)).expect("a value per node");
            let stress = |x: Vector| tensor(|i, j| if i + j == 0 { axial(x[0]) } else { 0.0 });
            let (stress_error, scale) = stress_error(&mesh, &stresses, &stress);
            println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
            assert!(error <= SOLVER_PRECISION, "{case}: displacement {error:e}");
            assert!(
                stress_error <= SOLVER_PRECISION * scale,
                "{case}: stress {stress_error:e} of {scale:e} Pa"
            );
            let a = (pulls[0] + pulls[1]) / (STEEL * SIZE[0]);
            assert_motion(&found, &body, [[a, 0.0, 0.0], ZERO], SIZE[0], SOLVER_PRECISION, &case);
            a
        };
        let stress = |x: f64| young(at(x)) * STRAIN;
        let uniform = |[x, y, z]: Vector| [STRAIN * x, -POISSON * STRAIN * y, -POISSON * STRAIN * z];
        let a = check("warmer at one end", [-stress(0.0), stress(SIZE[0])], &at, &uniform, &stress, SLOPE);
        assert!((a / -5_095.541_401_273_885 - 1.0).abs() < 1e-12, "{a}");

        // See `a_pulled_bar_has_a_linear_stress`. Constants do not matter here.
        let (pull, l) = (5e6, SIZE[0]);
        let strain = pull / 160e9;
        let bent = |[x, y, z]: Vector| {
            let bulge = y * y + z * z;
            let across = -POISSON * strain * (1.0 - x / l);
            [strain * (x - 0.5 * x * x / l - 0.5 * POISSON * bulge / l), across * y, across * z]
        };
        check("at 300 K", [-pull, 0.0], &|_| 300.0, &bent, &|x| pull * (1.0 - x / l), 0.0);
    }
}

// What the result must not depend on.

/// The same mesh whose nodes have other numbers: node n becomes `new[n]`.
fn renumbered(data: &MeshData, new: &[usize]) -> MeshData {
    let mut old = vec![0; new.len()];
    new.iter().enumerate().for_each(|(n, &m)| old[m] = n);
    let mut data = data.clone();
    data.nodes = old.iter().map(|&n| data.nodes[n]).collect();
    data.node_tags = old.iter().map(|&n| data.node_tags[n]).collect();
    match &mut data.elements {
        Elements::Tet4(all) => all.iter_mut().flatten().for_each(|n| *n = new[*n]),
        Elements::Tet10(all) => all.iter_mut().flatten().for_each(|n| *n = new[*n]),
    }
    for (_, triangles) in &mut data.surfaces {
        match triangles {
            Triangles::Tri3(all) => all.iter_mut().flatten().for_each(|n| *n = new[*n]),
            Triangles::Tri6(all) => all.iter_mut().flatten().for_each(|n| *n = new[*n]),
        }
    }
    data.node_sets.iter_mut().flat_map(|(_, nodes)| nodes).for_each(|n| *n = new[*n]);
    data
}

/// Whatever holds the body during the solution, it must not show in the result. Numbers of nodes, position and orientation may change which nodes that are, and nothing else.
///
/// Numbers and orientation leave the solution with the precision of the solver. At the distance D = 141 m from the origin, coordinates are rounded by up to `1.4e-14 m`. Relative to the
/// elements of 2 cm, this is a strain of 7e-13. Sums over thousands of points collect errors of the same kind: in a separate program, the displacement changes by 2.5e-12 and the
/// accelerations by 7e-12, so 1e-10 is a fair limit for both. Moments of inertia about the origin, from which those of the centre are subtracted, lose the factor `(D/L)² = 2e6`:
/// the same program then has an error of 4.4e-8 in α, which the limit notices.
#[test]
fn numbers_position_and_orientation_do_not_matter() {
    const FAR: Vector = [60.0, -80.0, 100.0];
    let data = cut_block::mesh(Degree::Quadratic);
    let count = data.nodes.len();
    // Multiplication by a number without a common factor permutes the numbers. 7919 is prime and larger than the number of nodes, whose other factors then do not matter.
    assert!(count < 7919, "{count} nodes");
    let model = cut_block::model(Standard);
    let solve = |data: MeshData, axes: Tensor| {
        let mesh = Mesh::new(data).expect("valid mesh");
        let problem = unsupported(&mesh, &model);
        let found = problem.solve(&cut_block::loads(axes)).expect("valid loads");
        let stresses = problem.stresses(&found, None).expect("a value per node");
        (found, stresses)
    };
    let same: Vec<usize> = (0..count).collect();
    let (reference, reference_stresses) = solve(data.clone(), IDENTITY);
    let first = acceleration(&reference);
    let axes = body_axes();
    for (case, new, axes, shift) in [
        ("backwards", same.iter().map(|n| count - 1 - n).collect(), IDENTITY, ZERO),
        ("shuffled", same.iter().map(|n| n * 7919 % count).collect(), IDENTITY, ZERO),
        ("shuffled again", same.iter().map(|n| (n * 7907 + 101) % count).collect(), IDENTITY, ZERO),
        ("turned", same.clone(), axes, ZERO),
        ("far away", same.clone(), IDENTITY, FAR),
        ("all", same.iter().map(|n| n * 7919 % count).collect(), axes, FAR),
    ] {
        let place = |x: Vector| sum([apply(axes, x), shift]);
        let (found, stresses) = solve(moved(renumbered(&data, &new), place), axes);
        let values: Vec<_> = new.iter().map(|&m| found.values[m]).collect();
        let expected: Vec<_> = reference.values.iter().map(|&u| apply(axes, u)).collect();
        let error = deviation(&values, &expected);
        let turned_stress = |s: &[f64; 6]| {
            validation::elasticity::voigt(turned(axes, validation::elasticity::from_voigt(*s)))
        };
        let expected = reference_stresses.iter().map(|points| points.each_ref().map(turned_stress)).collect();
        let (stress_error, scale) = stress_deviation(&stresses, &expected);
        println!("{case}: displacement {error:.1e}, stress {:.1e}", stress_error / scale);
        assert!(error <= SOLVER_PRECISION, "{case}: displacement {error:e}");
        assert!(stress_error <= SOLVER_PRECISION * scale, "{case}: stress {stress_error:e} of {scale:e} Pa");

        let Acceleration { mass, centre, linear, angular, .. } = acceleration(&found);
        let size = length(first.linear) + length(first.angular) * SIZE[0];
        let limit = if shift == ZERO { ROUNDING } else { SOLVER_PRECISION };
        assert!((mass / first.mass - 1.0).abs() <= limit, "{case}: {mass} kg");
        assert_near(centre, place(first.centre), limit, SIZE[0], case);
        assert_near(linear, apply(axes, first.linear), limit, size, case);
        assert_near(angular, apply(axes, first.angular), limit, size / SIZE[0], case);
    }
}

/// Without loads, nothing moves, and supports leave no trace of inertia.
#[test]
fn a_body_without_loads_stays_at_rest() {
    let mut data = cut_block::mesh(Degree::Linear);
    let points = hold_at(&mut data, cut_block::HELD);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = cut_block::model(Standard);
    let found = unsupported(&mesh, &model).solve(&ElasticLoads::default()).expect("valid loads");
    assert!(found.values.iter().flatten().all(|&u| u == 0.0));
    let Acceleration { linear, angular, .. } = acceleration(&found);
    assert_eq!([linear, angular], [ZERO; 2]);

    let supports = points.iter().map(|(name, directions)| ((*name).to_owned(), along(directions))).collect();
    let held = Elastostatics::new(&mesh, &ElasticModel { supports, ..model }, &SparseCholesky);
    let found = held.expect("valid model").solve(&cut_block::loads(IDENTITY)).expect("valid loads");
    assert!(found.acceleration.is_none() && found.forces.inertia.is_empty());
}

/// Square rod of the length L with a force F across one end. With `ξ = x/L`, it accelerates with `F (4 - 6ξ) / m`, so that the bending moment is `F L ξ (1 - ξ)²`. Integrating it twice, without mean shift and rotation, gives the
/// deflection `F L³ / (105 E I)` at the loaded end. Shear adds terms in the order of `(h/L)²`.
#[test]
fn a_slender_rod_bends_as_a_beam() {
    const YOUNG: f64 = 70e9;
    const SHEAR: f64 = 1e3;
    let model = ElasticModel {
        elasticities: named([("body", Elasticity::isotropic(YOUNG, 0.33).expect("stable"))]),
        densities: named([("body", ALUMINIUM)]),
        ..Default::default()
    };
    let loads = ElasticLoads {
        tractions: named([("x0", VectorValue::Uniform([0.0, 0.0, SHEAR]))]),
        ..Default::default()
    };
    let rod =
        |h: f64| Mesh::new(block(Degree::Quadratic, [1.0, h, h], [100, 2, 2], 0.1)).expect("valid mesh");

    let h = 3e-3;
    let found = unsupported(&rod(h), &model).solve(&loads).expect("accurate");
    let expected = SHEAR * h * h / (105.0 * YOUNG * h.powi(4) / 12.0);
    let ratio = largest(found.values.iter().copied()) / expected;
    println!("ratio to the deflection of a beam: {ratio:.5}");
    assert!((ratio - 1.0).abs() < 2e-3, "{ratio}");

    // So thin that nothing is left of the digits. There is no support that the user could add.
    let mesh = rod(1e-5);
    let result = Elastostatics::unsupported(&mesh, &model, &SparseCholesky)
        .and_then(|problem| problem.solve(&loads).map(|found| found.values));
    assert_eq!(result.expect_err("too slender"), ElasticError::Imprecise);
}

// Errors.

fn error(mesh: &Mesh, model: &ElasticModel) -> ElasticError {
    match Elastostatics::unsupported(mesh, model, &SparseCholesky) {
        Err(error) => error,
        Ok(_) => panic!("accepted"),
    }
}

#[test]
fn supports_and_missing_densities_are_errors() {
    let mut data = cut_block::mesh(Degree::Linear);
    let points = hold_at(&mut data, cut_block::HELD);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = cut_block::model(Standard);

    let (name, directions) = &points[0];
    let supported =
        error(&mesh, &ElasticModel { supports: named([(*name, along(directions))]), ..model.clone() });
    assert_eq!(supported, ElasticError::Supported((*name).into()));

    // Even without loads, the mean motion needs the density.
    let mut light = model.clone();
    light.densities.remove("heavy");
    assert_eq!(error(&mesh, &light), ElasticError::MissingDensity("heavy".into()));
    light.densities.insert("heavy".into(), 0.0);
    assert!(matches!(error(&mesh, &light), ElasticError::Density { .. }));

    // The other way still needs supports. Six motions are free, and none of them is silently balanced by inertia.
    match Elastostatics::new(&mesh, &model, &SparseCholesky) {
        Err(ElasticError::Free { motions, .. }) => assert_eq!(motions.len(), 6, "{motions:?}"),
        other => panic!("{other:?}"),
    }

    let displacements = named([("side", VectorValue::Uniform([1e-6, 0.0, 0.0]))]);
    let loads = ElasticLoads { displacements, ..Default::default() };
    let prescribed = unsupported(&mesh, &model).solve(&loads).expect_err("no support there");
    assert_eq!(prescribed, ElasticError::NotSupported("side".into()));
}

/// Parts that do not hang together in a face would need accelerations of their own. Parts with a common edge can turn about it, and those with a common corner about three axes. A tie
/// between two parts does not hold a third one.
#[test]
fn parts_that_can_move_against_each_other_are_an_error() {
    for degree in DEGREES {
        let whole = block(degree, SIZE, [4, 2, 2], 0.0);
        let [l, w, h] = SIZE;
        let upper = |x: Vector, d: usize, size: f64| x[d] > 0.5 * size;
        let middle = |x: Vector| x[0] > 0.25 * l && x[0] < 0.75 * l;
        type Removed<'a> = &'a dyn Fn(Vector) -> bool;
        let cases: [(&str, Removed<'_>); 3] = [
            ("separate", &middle),
            ("common edge", &|x| upper(x, 0, l) != upper(x, 2, h)),
            ("common corner", &|x| upper(x, 0, l) != upper(x, 2, h) || upper(x, 0, l) != upper(x, 1, w)),
        ];
        for (name, is_removed) in cases {
            let mut data = divide(without(&whole, is_removed), ["left", "right"], "none", |x| x[0] > 0.5 * l);
            data.surfaces.clear();
            let mesh = Mesh::new(data).expect("valid mesh");
            let metal = Material::isotropic(70e9, 0.33).elasticity();
            let model = ElasticModel {
                elasticities: named([("left", metal.clone()), ("right", metal)]),
                densities: named([("left", ALUMINIUM), ("right", STEEL)]),
                ..Default::default()
            };
            match error(&mesh, &model) {
                ElasticError::Separate { regions, .. } => {
                    assert!(regions == ["left"] || regions == ["right"], "{degree:?}, {name}: {regions:?}");
                }
                other => panic!("{degree:?}, {name}: {other:?}"),
            }
        }
    }
    let low = cuboid(Degree::Linear, "low", ZERO, [0.02, 0.02, 0.01], [2, 2, 1]);
    let high = cuboid(Degree::Linear, "high", [0.0, 0.0, 0.01], [0.02, 0.02, 0.02], [3, 3, 1]);
    let apart = cuboid(Degree::Linear, "apart", [0.0, 0.0, 0.03], [0.02, 0.02, 0.04], [2, 2, 1]);
    let ties = [validation::ties::tie("tie", "high_z0", "low_z1")];
    let mesh = Mesh::with_ties(join([low, high, apart]), &ties).expect("valid mesh");
    let all = ["low", "high", "apart"];
    let model = ElasticModel {
        elasticities: named(all.map(|name| (name, Material::isotropic(70e9, 0.33).elasticity()))),
        densities: named(all.map(|name| (name, ALUMINIUM))),
        ..Default::default()
    };
    // All three can move against others, and the error names one of them.
    match error(&mesh, &model) {
        ElasticError::Separate { regions, .. } => {
            assert!(regions.len() == 1 && all.contains(&&*regions[0]), "{regions:?}");
        }
        other => panic!("{other:?}"),
    }
}

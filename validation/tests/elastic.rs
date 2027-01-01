//! Linear elasticity under mechanical loads against exact solutions, beam theory and statics.
//!
//! Errors of displacements, stresses and forces are relative to the largest one in the body, never pointwise.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use thermo_fem::elastic::{
    Displacement, ElasticLoads, ElasticModel, Elastostatics, ForceBalance, Support, VectorValue,
};
use thermo_fem::element::quadrature::TET_4;
use thermo_fem::linsolve::{MAX_BACKWARD_ERROR, SparseCholesky};
use thermo_fem::material::{Elasticity, EngineeringConstants, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::thermal::Value;
use validation::meshes::{Degree, add_part, ball, block, distorted_grid, divide};
use validation::quadrature::{l2_error, tetrahedron};

type Vector = [f64; 3];
type Tensor = [Vector; 3];
type VectorField<'a> = &'a (dyn Fn(Vector) -> Vector + Sync);
type TensorField<'a> = &'a (dyn Fn(Vector) -> Tensor + Sync);
/// Name of a face, its axis, and the sign of its outward normal.
type BlockFace = (&'static str, usize, f64);

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
/// Round-off where no system of equations is solved.
const ROUNDING: f64 = 1e-12;

const FACES: [BlockFace; 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];
const SIZE: Vector = [0.1, 0.08, 0.06];
const CELLS: [usize; 3] = [4, 3, 3];
/// Tensor components in Voigt order: xx, yy, zz, yz, xz, xy.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
const IDENTITY: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// Vectors and tensors.

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

fn scaled(factor: f64, a: Vector) -> Vector {
    a.map(|v| factor * v)
}

fn sum(vectors: impl IntoIterator<Item = Vector>) -> Vector {
    vectors.into_iter().fold([0.0; 3], |a, b| std::array::from_fn(|d| a[d] + b[d]))
}

fn difference(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|d| a[d] - b[d])
}

/// Matrix times vector.
fn apply(matrix: Tensor, a: Vector) -> Vector {
    matrix.map(|row| dot(row, a))
}

fn tensor(component: impl Fn(usize, usize) -> f64) -> Tensor {
    std::array::from_fn(|i| std::array::from_fn(|j| component(i, j)))
}

fn transposed(a: Tensor) -> Tensor {
    tensor(|i, j| a[j][i])
}

fn product(a: Tensor, b: Tensor) -> Tensor {
    tensor(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}

/// `R t Rᵀ`: components in global axes of a tensor given in axes that are the columns of `R`.
fn turned(r: Tensor, t: Tensor) -> Tensor {
    product(product(r, t), transposed(r))
}

fn symmetric(a: Tensor) -> Tensor {
    tensor(|i, j| 0.5 * (a[i][j] + a[j][i]))
}

fn voigt(stress: Tensor) -> [f64; 6] {
    VOIGT.map(|(i, j)| stress[i][j])
}

fn from_voigt(stress: [f64; 6]) -> Tensor {
    let [xx, yy, zz, yz, xz, xy] = stress;
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
}

fn largest(values: impl IntoIterator<Item = Vector>) -> f64 {
    values.into_iter().map(length).fold(0.0, f64::max)
}

// Materials.

/// Rotation by 150.07 degrees about (2, 3, 1), from the quaternion (1; 2, 3, 1). It is not symmetric.
fn material_axes() -> Tensor {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

/// Another rotation, from the quaternion (2; 1, -2, 0), to turn whole bodies.
fn body_axes() -> Tensor {
    [[1.0, -4.0, -8.0], [-4.0, 7.0, -4.0], [8.0, 4.0, -1.0]].map(|row| row.map(|v| v / 9.0))
}

/// Hooke's law from the definitions of the engineering constants, without elasticity matrices or Voigt order: tensors are turned to
/// the material axes, where a stress along axis i gives the strain `1 / E_i` along i and `-ν_ij / E_i` along j, and a shear stress
/// the tensor strain `1 / (2 G)`.
#[derive(Debug, Clone, Copy)]
struct Material {
    constants: EngineeringConstants,
    /// Material axes as columns.
    axes: Tensor,
    is_isotropic: bool,
}

impl Material {
    fn isotropic(young: f64, poisson: f64) -> Self {
        let constants = EngineeringConstants {
            young: [young; 3],
            poisson: [poisson; 3],
            shear: [0.5 * young / (1.0 + poisson); 3],
        };
        Self { constants, axes: IDENTITY, is_isotropic: true }
    }

    /// Strongly orthotropic, with different constants everywhere and `ν12 / ν21 = E1 / E2 = 4`.
    fn orthotropic(axes: Tensor) -> Self {
        let constants = EngineeringConstants {
            young: [40e9, 10e9, 16e9],
            poisson: [0.25, 0.1, 0.35],
            shear: [3e9, 7e9, 5e9],
        };
        Self { constants, axes, is_isotropic: false }
    }

    fn elasticity(&self) -> Elasticity {
        let EngineeringConstants { young, poisson, .. } = self.constants;
        if self.is_isotropic {
            return Elasticity::isotropic(young[0], poisson[0]).expect("valid constants");
        }
        let orientation = Orientation::from_matrix(self.axes).expect("a rotation");
        Elasticity::orthotropic(&self.constants, &orientation).expect("valid constants")
    }

    /// Normal strains in material axes under unit normal stresses.
    fn compliance(&self) -> Tensor {
        let EngineeringConstants { young: [e1, e2, e3], poisson: [n23, n13, n12], .. } = self.constants;
        [[1.0 / e1, -n12 / e1, -n13 / e1], [-n12 / e1, 1.0 / e2, -n23 / e2], [-n13 / e1, -n23 / e2, 1.0 / e3]]
    }

    /// Twice the shear moduli, for the components 23, 13, 12.
    fn twice_shear(&self, i: usize, j: usize) -> f64 {
        2.0 * self.constants.shear[3 - i - j]
    }

    fn strain(&self, stress: Tensor) -> Tensor {
        let stress = turned(transposed(self.axes), stress);
        let normal = apply(self.compliance(), [0, 1, 2].map(|i| stress[i][i]));
        let strain =
            tensor(
                |i, j| if i == j { normal[i] } else { stress[i][j] / self.twice_shear(i.min(j), i.max(j)) },
            );
        turned(self.axes, strain)
    }

    /// Inverse of [`strain`](Self::strain), with Cramer's rule for the normal stresses.
    fn stress(&self, strain: Tensor) -> Tensor {
        let strain = turned(transposed(self.axes), strain);
        let [a, b, c] = self.compliance();
        let normal = [0, 1, 2].map(|i| strain[i][i]);
        let determinant = dot(a, cross(b, c));
        // The columns of the inverse are the cross products of the rows.
        let columns = [cross(b, c), cross(c, a), cross(a, b)];
        let normal: Vector =
            std::array::from_fn(|i| (0..3).map(|k| columns[k][i] * normal[k]).sum::<f64>() / determinant);
        let stress =
            tensor(
                |i, j| if i == j { normal[i] } else { strain[i][j] * self.twice_shear(i.min(j), i.max(j)) },
            );
        turned(self.axes, stress)
    }

    /// Volume force that keeps a displacement in equilibrium, `b_i = -Σ_j ∂σ_ij/∂x_j`, from its second derivatives
    /// `second[k][l][j] = ∂²u_k / ∂x_l ∂x_j`. The derivative of the stress is the stress of the derivative of the strain.
    fn body_force(&self, second: [Tensor; 3]) -> Vector {
        let by_axis =
            [0, 1, 2].map(|j| self.stress(symmetric(tensor(|k, l| second[k][l][j]))).map(|row| row[j]));
        scaled(-1.0, sum(by_axis))
    }
}

fn materials() -> [(&'static str, Material); 2] {
    [("isotropic", Material::isotropic(70e9, 0.33)), ("orthotropic", Material::orthotropic(material_axes()))]
}

// Comparison with exact solutions.

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn along(directions: &[Vector]) -> Support {
    Support::along(directions).expect("independent directions")
}

fn node_at(nodes: &[Vector], x: Vector) -> usize {
    let distance = |n: usize| length(difference(nodes[n], x));
    let nearest = (0..nodes.len()).min_by(|&a, &b| distance(a).total_cmp(&distance(b))).expect("nodes");
    assert!(distance(nearest) < 1e-12, "no node at {x:?}");
    nearest
}

fn add_node(mesh: &mut MeshData, name: &str, x: Vector) {
    let node = node_at(&mesh.nodes, x);
    mesh.node_sets.push((name.to_owned(), vec![node]));
}

/// Positions of the four stress points in every element with straight edges.
fn stress_points(mesh: &Mesh) -> Vec<[Vector; 4]> {
    (0..mesh.elements().len())
        .map(|e| {
            let corners: [Vector; 4] = std::array::from_fn(|c| mesh.nodes()[mesh.elements().nodes(e)[c]]);
            std::array::from_fn(|p| {
                let xi = TET_4.points[p].xi;
                let shares = [1.0 - xi.iter().sum::<f64>(), xi[0], xi[1], xi[2]];
                sum(shares.iter().zip(corners).map(|(&share, x)| scaled(share, x)))
            })
        })
        .collect()
}

/// Largest difference of the displacements at the nodes, relative to the largest displacement.
fn displacement_error(mesh: &Mesh, found: &[Vector], exact: VectorField<'_>) -> f64 {
    assert_eq!(found.len(), mesh.nodes().len(), "one value per node");
    let expected: Vec<_> = mesh.nodes().iter().map(|&x| exact(x)).collect();
    largest(found.iter().zip(&expected).map(|(&a, &b)| difference(a, b))) / largest(expected)
}

/// Largest component of the stress error at the stress points, in Pa, and the largest component of the exact stress.
fn stress_error(mesh: &Mesh, found: &[[[f64; 6]; 4]], exact: TensorField<'_>) -> (f64, f64) {
    assert_eq!(found.len(), mesh.elements().len(), "one entry per element");
    let (mut error, mut scale) = (0.0_f64, 0.0_f64);
    for (found, x) in found.iter().zip(stress_points(mesh)) {
        for (found, x) in found.iter().zip(x) {
            for (found, exact) in found.iter().zip(voigt(exact(x))) {
                error = error.max((found - exact).abs());
                scale = scale.max(exact.abs());
            }
        }
    }
    (error, scale)
}

#[track_caller]
fn assert_force(found: Vector, expected: Vector, scale: f64, case: &str) {
    let error = length(difference(found, expected)) / scale;
    assert!(error <= SOLVER_PRECISION, "{case}: {found:?} N instead of {expected:?} N, error {error:e}");
}

/// Checks that all forces are in balance, relative to `scale` in N.
#[track_caller]
fn assert_balanced(found: &Displacement, scale: f64, case: &str) {
    assert_force(found.forces.imbalance(), [0.0; 3], scale, &format!("{case}: imbalance"));
    assert!(found.backward_error <= MAX_BACKWARD_ERROR, "{case}: {:e}", found.backward_error);
}

/// What holds or loads a face of a block in a problem with a known solution.
#[derive(Debug, Clone)]
enum Condition {
    Fixed,
    /// Held along some directions. The part of the traction at right angles to them is applied.
    Along(Vec<Vector>),
    Traction,
    /// The normal part of the traction as a pressure, and the rest as a traction.
    Pressure,
}
use Condition::{Along, Fixed, Pressure, Traction};

impl Condition {
    /// The part of the traction `t` that the support provides.
    fn carried(&self, t: Vector) -> Vector {
        let part = |direction: Vector| scaled(dot(direction, t) / dot(direction, direction), direction);
        match self {
            Fixed => t,
            Along(directions) => match directions[..] {
                [a] => part(a),
                [a, b] => difference(t, part(cross(a, b))),
                _ => t,
            },
            Traction | Pressure => [0.0; 3],
        }
    }
}

struct Exact<'a> {
    displacement: VectorField<'a>,
    stress: TensorField<'a>,
    body_force: VectorValue<'a>,
}

/// Outward normal of a face of a block.
fn normal((_, axis, sign): BlockFace) -> Vector {
    std::array::from_fn(|d| if d == axis { sign } else { 0.0 })
}

/// Solves for an exact solution in a block. The tractions are `σ n`, and the pressures `-n·σ n`. The node sets `points` are held with the
/// exact displacement along the directions given for them.
fn solve_block(
    mesh: &Mesh,
    material: &Material,
    conditions: &[Condition; 6],
    points: &[(&'static str, Vec<Vector>)],
    exact: &Exact<'_>,
) -> (Displacement, Vec<[[f64; 6]; 4]>) {
    let stress = exact.stress;
    let pressures: [_; 6] = FACES.map(|face| {
        let n = normal(face);
        move |x: Vector| -dot(n, apply(stress(x), n))
    });
    let tractions: [_; 6] = std::array::from_fn(|i| {
        let n = normal(FACES[i]);
        move |x: Vector| {
            let traction = apply(stress(x), n);
            match &conditions[i] {
                Pressure => difference(traction, scaled(dot(n, traction), n)),
                condition => difference(traction, condition.carried(traction)),
            }
        }
    });
    let mut model =
        ElasticModel { elasticities: named([("body", material.elasticity())]), ..Default::default() };
    let mut loads = ElasticLoads { body_forces: named([("body", exact.body_force)]), ..Default::default() };
    for (i, condition) in conditions.iter().enumerate() {
        let name = FACES[i].0.to_owned();
        let support = match condition {
            Fixed => Some(Support::fixed()),
            Along(directions) => Some(along(directions)),
            Traction | Pressure => None,
        };
        if let Some(support) = support {
            model.supports.insert(name.clone(), support);
            loads.displacements.insert(name.clone(), VectorValue::Function(exact.displacement));
        }
        if matches!(condition, Pressure) {
            loads.pressures.insert(name.clone(), Value::Function(&pressures[i]));
        }
        if !matches!(condition, Fixed) {
            loads.tractions.insert(name, VectorValue::Function(&tractions[i]));
        }
    }
    for (name, directions) in points {
        model.supports.insert((*name).to_owned(), along(directions));
        loads.displacements.insert((*name).to_owned(), VectorValue::Function(exact.displacement));
    }
    let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found.values).expect("a value per node");
    (found, stresses)
}

/// Corners of the block that prevent rigid motion with six conditions.
fn corner_supports() -> Vec<(&'static str, Vec<Vector>)> {
    let [x, y, z] = IDENTITY;
    vec![("origin", vec![x, y, z]), ("corner_x", vec![y, z]), ("corner_y", vec![z])]
}

fn block_with_corners(degree: Degree, size: Vector, cells: [usize; 3], distortion: f64) -> MeshData {
    let mut data = block(degree, size, cells, distortion);
    add_node(&mut data, "origin", [0.0; 3]);
    add_node(&mut data, "corner_x", [size[0], 0.0, 0.0]);
    add_node(&mut data, "corner_y", [0.0, size[1], 0.0]);
    data
}

/// Solves for an exact solution whose stress is at most linear, with six sets of boundary conditions. Compares displacements,
/// stresses and all forces. The traction on each face is linear, so its resultant is the area times the value at the centre.
fn patch_test(degree: Degree, name: &str, material: &Material, exact: &Exact<'_>) {
    let mesh = Mesh::new(block_with_corners(degree, SIZE, CELLS, 0.15)).expect("valid mesh");
    let volume = SIZE.iter().product::<f64>();
    let [x, y, z] = IDENTITY;
    // The last entry tells whether the force of every support is known. If supports with oblique or equal directions share nodes, only
    // their sum follows from the traction.
    for (conditions_name, conditions, points, is_separate) in [
        ("prescribed", [Fixed, Fixed, Fixed, Fixed, Fixed, Fixed], vec![], false),
        ("tractions", [Fixed, Traction, Traction, Traction, Traction, Traction], vec![], true),
        ("pressures", [Traction, Pressure, Pressure, Fixed, Traction, Pressure], vec![], true),
        (
            "rollers",
            [Along(vec![x]), Traction, Along(vec![y]), Pressure, Pressure, Along(vec![z])],
            vec![],
            true,
        ),
        // Three directions meet at the edge of x0 and z1, and four, one of them redundant, at that of y0 and z1.
        (
            "oblique supports",
            [
                Along(vec![[1.0, 2.0, 2.0]]),
                Traction,
                Along(vec![[2.0, -1.0, 0.5], [0.0, 1.0, 1.0]]),
                Traction,
                Pressure,
                Along(vec![[1.0, 1.0, -3.0], [0.0, 2.0, 1.0]]),
            ],
            vec![],
            false,
        ),
        (
            "three points",
            [Traction, Traction, Traction, Traction, Traction, Traction],
            corner_supports(),
            true,
        ),
    ] {
        let case = format!("{name}, {degree:?}, {conditions_name}");
        let (found, stresses) = solve_block(&mesh, material, &conditions, &points, exact);
        let displacement = displacement_error(&mesh, &found.values, exact.displacement);
        let (stress, scale) = stress_error(&mesh, &stresses, exact.stress);
        println!("{case}: displacement {displacement:.1e}, stress {:.1e}", stress / scale);
        assert!(displacement <= SOLVER_PRECISION, "{case}: displacement error {displacement:e}");
        assert!(stress <= SOLVER_PRECISION * scale, "{case}: stress error {stress:e} of {scale:e} Pa");

        let resultants: [Vector; 6] = std::array::from_fn(|i| {
            let (_, axis, sign) = FACES[i];
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            scaled(volume / SIZE[axis], apply((exact.stress)(centre), normal(FACES[i])))
        });
        let force = largest(resultants);
        assert_balanced(&found, force, &case);
        let ForceBalance { supports, pressures, tractions, body_forces, .. } = &found.forces;
        let mut carried = Vec::new();
        for (i, condition) in conditions.iter().enumerate() {
            let (name, resultant) = (FACES[i].0, resultants[i]);
            let support = condition.carried(resultant);
            carried.push(support);
            let mut rest = difference(resultant, support);
            if matches!(condition, Pressure) {
                let n = normal(FACES[i]);
                let normal_part = scaled(dot(n, resultant), n);
                assert_force(pressures[name], normal_part, force, &format!("{case}: pressure on {name}"));
                rest = difference(rest, normal_part);
            }
            if !matches!(condition, Fixed) {
                assert_force(tractions[name], rest, force, &format!("{case}: traction on {name}"));
            }
            if is_separate && matches!(condition, Fixed | Along(_)) {
                assert_force(supports[name], support, force, &format!("{case}: support {name}"));
            }
        }
        for (name, _) in &points {
            assert_force(supports[*name], [0.0; 3], force, &format!("{case}: support {name}"));
        }
        let all = sum(supports.values().copied());
        assert_force(all, sum(carried), force, &format!("{case}: all supports"));
        if let VectorValue::Uniform(value) = exact.body_force {
            assert_force(body_forces["body"], scaled(volume, value), force, &format!("{case}: volume force"));
        }
    }
}

// Patch tests.

/// Uniform stress in Pa, all components different.
const STRESS: Tensor = [[30e6, -12e6, 8e6], [-12e6, -20e6, 15e6], [8e6, 15e6, 10e6]];
/// Small rotation that belongs to the displacement but not to the strain.
const ROTATION: Tensor = [[0.0, -4e-4, 2e-4], [4e-4, 0.0, -3e-4], [-2e-4, 3e-4, 0.0]];
const OFFSET: Vector = [2e-5, -1e-5, 3e-5];

fn linear(gradient: Tensor, x: Vector) -> Vector {
    sum([OFFSET, apply(gradient, x)])
}

/// The displacement gradient of a uniform stress: its strain, plus a rotation.
fn patch_gradient(material: &Material) -> Tensor {
    let strain = material.strain(STRESS);
    tensor(|i, j| strain[i][j] + ROTATION[i][j])
}

/// `u = u₀ + G x` has a uniform strain. Every element must reproduce it, whatever its shape.
#[test]
fn uniform_strain_is_exact_on_distorted_meshes() {
    for (name, material) in materials() {
        let gradient = patch_gradient(&material);
        for degree in [Degree::Linear, Degree::Quadratic] {
            let exact = Exact {
                displacement: &|x| linear(gradient, x),
                stress: &|_| STRESS,
                body_force: VectorValue::Uniform([0.0; 3]),
            };
            patch_test(degree, name, &material, &exact);
        }
    }
}

/// Second derivatives `∂²u_k / ∂x_l ∂x_j` in 1/m, one symmetric matrix for each component of the displacement.
const CURVATURE: [Tensor; 3] = [
    [[4e-3, 2.5e-3, -3e-3], [2.5e-3, -9e-3, 3.5e-3], [-3e-3, 3.5e-3, 2e-3]],
    [[-6e-3, 1e-3, 4e-3], [1e-3, 5e-3, -2e-3], [4e-3, -2e-3, 7e-3]],
    [[3e-3, -5e-3, 1.5e-3], [-5e-3, -2e-3, 6e-3], [1.5e-3, 6e-3, -8e-3]],
];

fn quadratic(gradient: Tensor, x: Vector) -> Vector {
    sum([linear(gradient, x), CURVATURE.map(|h| 0.5 * dot(x, apply(h, x)))])
}

fn quadratic_stress(material: &Material, gradient: Tensor, x: Vector) -> Tensor {
    let bent = CURVATURE.map(|h| apply(h, x));
    material.stress(symmetric(tensor(|i, j| gradient[i][j] + bent[i][j])))
}

/// `u_k = u₀_k + G_kj x_j + ½ x·H_k x` has a linear strain and stress, and needs a uniform volume force. Straight quadratic elements contain
/// all quadratic fields. The stress differs at the four points of an element, so their order matters, and mid-edge nodes
/// must be in the right places. The nodal forces are integrals of polynomials of degree 3 over flat triangles.
#[test]
fn linear_strain_is_exact_on_distorted_quadratic_meshes() {
    for (name, material) in materials() {
        let gradient = patch_gradient(&material);
        let exact = Exact {
            displacement: &|x| quadratic(gradient, x),
            stress: &|x| quadratic_stress(&material, gradient, x),
            body_force: VectorValue::Uniform(material.body_force(CURVATURE)),
        };
        patch_test(Degree::Quadratic, name, &material, &exact);
    }
}

/// The six linearized rigid motions `u = t` and `u = ω × (x - c)` with an amplitude of 1 mm and 1 mrad.
fn rigid_motions() -> Vec<(String, impl Fn(Vector) -> Vector + Sync)> {
    const CENTRE: Vector = [0.03, -0.02, 0.05];
    (0..6)
        .map(|i| {
            let axis = scaled(1e-3, IDENTITY[i % 3]);
            let motion = move |x: Vector| if i < 3 { axis } else { cross(axis, difference(x, CENTRE)) };
            (format!("{} {}", ["translation", "rotation"][i / 3], i % 3), motion)
        })
        .collect()
}

/// A rigid motion has no strain. The stress of its nodal displacements must vanish, and if one surface moves rigidly, the body
/// must follow without forces.
///
/// Elements of size h turn rounding errors of the displacement into stresses of the order `E |u| / h`, and into nodal forces of the order
/// `E |u| h`, which are the scales of the limits.
#[test]
fn rigid_motions_cause_no_stress_and_no_force() {
    let round = || {
        let mut data = ball(Degree::Quadratic, 1);
        add_part(&mut data, "sphere", "x0", |x| x.iter().all(|&v| v > 0.0));
        data.regions[0].0 = "body".into();
        data
    };
    for (mesh_name, data, size) in [
        ("linear", block(Degree::Linear, SIZE, CELLS, 0.15), 0.02),
        ("quadratic", block(Degree::Quadratic, SIZE, CELLS, 0.15), 0.02),
        ("curved", round(), 0.5),
    ] {
        let mesh = Mesh::new(data).expect("valid mesh");
        for (name, material) in materials() {
            let model = ElasticModel {
                elasticities: named([("body", material.elasticity())]),
                supports: named([("x0", Support::fixed())]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            for (motion_name, motion) in rigid_motions() {
                let case = format!("{mesh_name}, {name}, {motion_name}");
                let values: Vec<_> = mesh.nodes().iter().map(|&x| motion(x)).collect();
                let force = material.constants.young[0] * largest(values.iter().copied()) * size;
                let stress = force / (size * size);
                let largest_stress = |values: &[Vector]| {
                    problem
                        .stresses(values)
                        .expect("a value per node")
                        .iter()
                        .flatten()
                        .flatten()
                        .fold(0.0, |max: f64, s| max.max(s.abs()))
                };
                let direct = largest_stress(&values) / stress;
                assert!(direct <= ROUNDING, "{case}: stress {direct:e} E u / h");

                let displacements = named([("x0", VectorValue::Function(&motion))]);
                let loads = ElasticLoads { displacements, ..Default::default() };
                let found = problem.solve(&loads).expect("valid loads");
                let error = displacement_error(&mesh, &found.values, &motion);
                assert!(error <= SOLVER_PRECISION, "{case}: displacement error {error:e}");
                let solved = largest_stress(&found.values) / stress;
                assert!(solved <= SOLVER_PRECISION, "{case}: stress {solved:e} E u / h");
                assert_force(found.forces.supports["x0"], [0.0; 3], force, &case);
            }
        }
    }
}

// Manufactured solution.

/// Manufactured field `u_k = A_k s_k0 s_k1 s_k2` with `s_kd = sin(a_kd x_d + φ_kd)` and `c_kd = cos(a_kd x_d + φ_kd)`:
///
/// ```text
/// ∂u_k/∂x_l       =  A_k a_kl c_kl s_km s_kn                (l, m, n different)
/// ∂²u_k/∂x_l²     = -A_k a_kl² s_k0 s_k1 s_k2
/// ∂²u_k/∂x_l∂x_j  =  A_k a_kl a_kj c_kl c_kj s_kn           (l, j, n different)
/// ```
///
/// All waves and phases differ, so that no symmetry hides an exchange of components. The volume force follows from the second derivatives
/// ([`Material::body_force`](super::Material::body_force)).
mod manufactured {
    use super::{Material, SIZE, Tensor, Vector, symmetric, tensor};

    const AMPLITUDE: Vector = [2e-5, -3e-5, 2.5e-5];
    const WAVE: Tensor = [[10.8, 13.2, 18.0], [15.0, 9.6, 12.0], [8.4, 16.8, 14.4]];
    const PHASE: Tensor = [[0.4, 0.9, -0.3], [1.1, -0.5, 0.7], [-0.8, 0.2, 1.3]];

    /// Values of `sin` and `cos` for each component k and axis d.
    type Waves = [[(f64, f64); 3]; 3];

    fn waves(x: Vector) -> Waves {
        std::array::from_fn(|k| std::array::from_fn(|d| (WAVE[k][d] * x[d] + PHASE[k][d]).sin_cos()))
    }

    /// Product over the three axes, with the sine replaced by its derivative along each axis in `derivatives`.
    fn term(waves: &Waves, k: usize, derivatives: &[usize]) -> f64 {
        let factor = |d: usize| {
            let (sin, cos) = waves[k][d];
            match derivatives.iter().filter(|&&axis| axis == d).count() {
                0 => sin,
                1 => WAVE[k][d] * cos,
                _ => -WAVE[k][d].powi(2) * sin,
            }
        };
        AMPLITUDE[k] * factor(0) * factor(1) * factor(2)
    }

    pub fn displacement(x: Vector) -> Vector {
        let waves = waves(x);
        std::array::from_fn(|k| term(&waves, k, &[]))
    }

    pub fn stress(material: &Material, x: Vector) -> Tensor {
        let waves = waves(x);
        material.stress(symmetric(tensor(|k, l| term(&waves, k, &[l]))))
    }

    pub fn body_force(material: &Material, x: Vector) -> Vector {
        let waves = waves(x);
        material.body_force(std::array::from_fn(|k| tensor(|l, j| term(&waves, k, &[l, j]))))
    }

    /// Root mean square of the displacement, by the midpoint rule on 20³ cells: only a scale.
    pub fn size() -> f64 {
        const N: usize = 20;
        let point = |i: usize| [i % N, i / N % N, i / N / N].map(|i| (i as f64 + 0.5) / N as f64);
        let squares = (0..N.pow(3)).map(|i| {
            let t = point(i);
            displacement(std::array::from_fn(|d| SIZE[d] * t[d])).iter().map(|u| u * u).sum::<f64>()
        });
        (squares.sum::<f64>() / N.pow(3) as f64).sqrt()
    }
}

/// `(∫ |σ_h - σ|² dV / ∫ |σ|² dV)^½` with all nine components, by a rule that is exact for the
/// square of the leading error and at least two degrees above that of the stiffness: degree 5 for quadratic and 3 for linear elements.
///
/// In a straight element of uniform material, the stress is linear, so the values at the four points determine it: with the
/// barycentric coordinate b at one corner and a at the other three, `s_i = a Σ V + (b - a) V_i` and `Σ s = Σ V` give the
/// values `V_i = (s_i - a Σ s) / (b - a)` at the corners.
fn stress_l2_error(mesh: &Mesh, stresses: &[[[f64; 6]; 4]], exact: TensorField<'_>) -> f64 {
    let a = TET_4.points[0].xi[0];
    let b = 1.0 - 3.0 * a;
    let rule = tetrahedron(if matches!(mesh.elements(), Elements::Tet10(_)) { 5 } else { 3 });
    let (mut error, mut scale) = (0.0, 0.0);
    for (e, stress) in stresses.iter().enumerate() {
        let corners: [Vector; 4] = std::array::from_fn(|c| mesh.nodes()[mesh.elements().nodes(e)[c]]);
        let [u, v, w] = [1, 2, 3].map(|c| difference(corners[c], corners[0]));
        let determinant = dot(cross(u, v), w);
        let total: [f64; 6] = std::array::from_fn(|c| stress.iter().map(|s| s[c]).sum());
        let at_corners =
            stress.map(|s| -> [f64; 6] { std::array::from_fn(|c| (s[c] - a * total[c]) / (b - a)) });
        for point in &rule {
            let shares = [1.0 - point.xi.iter().sum::<f64>(), point.xi[0], point.xi[1], point.xi[2]];
            let x = sum(shares.iter().zip(corners).map(|(&share, x)| scaled(share, x)));
            let exact = voigt(exact(x));
            for c in 0..6 {
                let found: f64 = shares.iter().zip(&at_corners).map(|(share, s)| share * s[c]).sum();
                // Shear components occur twice in the tensor.
                let weight = point.weight * determinant * if c < 3 { 1.0 } else { 2.0 };
                error += weight * (found - exact[c]).powi(2);
                scale += weight * exact[c].powi(2);
            }
        }
    }
    (error / scale).sqrt()
}

/// Checks the observed orders of the L2 errors on the finest pair of distorted meshes with `cells` per direction.
///
/// Four faces are fixed, one has a pressure with a tangential traction, and one a traction. With only three fixed faces, linear elements are so much
/// too stiff in bending that they reach order 2 only on finer meshes. A separate finite element program without common code
/// gives the orders 1.90 to 1.92 and 0.98 for linear, 3.01 to 3.03 and 1.94 to 1.95 for quadratic elements on the meshes used here.
fn assert_orders(degree: Degree, order: f64, cells: &[usize]) {
    for (name, material) in materials() {
        let volume = SIZE.iter().product::<f64>();
        let errors: Vec<[f64; 2]> = cells
            .iter()
            .map(|&n| {
                let mesh = Mesh::new(block(degree, SIZE, [n; 3], 0.15)).expect("valid mesh");
                let stress = |x: Vector| manufactured::stress(&material, x);
                let body_force = |x: Vector| manufactured::body_force(&material, x);
                let exact = Exact {
                    displacement: &manufactured::displacement,
                    stress: &stress,
                    body_force: VectorValue::Function(&body_force),
                };
                let conditions = [Fixed, Fixed, Fixed, Pressure, Traction, Fixed];
                let (found, stresses) = solve_block(&mesh, &material, &conditions, &[], &exact);
                let largest_stress = stress_error(&mesh, &stresses, &stress).1;
                assert_balanced(
                    &found,
                    largest_stress * SIZE[0] * SIZE[1],
                    &format!("{name}, {degree:?}, {n} cells"),
                );
                let squares = (0..3).map(|d| {
                    let component: Vec<_> = found.values.iter().map(|u| u[d]).collect();
                    l2_error(&mesh, &component, |x| manufactured::displacement(x)[d]).powi(2)
                });
                let displacement = (squares.sum::<f64>() / volume).sqrt() / manufactured::size();
                [displacement, stress_l2_error(&mesh, &stresses, &stress)]
            })
            .collect();
        for (i, (quantity, order)) in
            [("displacement", order), ("stress", order - 1.0)].into_iter().enumerate()
        {
            let orders: Vec<_> = (1..cells.len())
                .map(|m| {
                    (errors[m - 1][i] / errors[m][i]).ln() / (cells[m] as f64 / cells[m - 1] as f64).ln()
                })
                .collect();
            let errors: Vec<_> = errors.iter().map(|e| format!("{:.2e}", e[i])).collect();
            let case = format!("{name}, {degree:?}, {quantity}");
            println!("{case}: errors {} with {cells:?} cells, orders {orders:.3?}", errors.join(", "));
            assert!((orders[orders.len() - 1] - order).abs() < 0.15, "{case}: orders {orders:?}");
        }
    }
}

#[test]
fn linear_elements_converge_with_order_two() {
    assert_orders(Degree::Linear, 2.0, &[4, 8, 16]);
}

#[test]
fn quadratic_elements_converge_with_order_three() {
    assert_orders(Degree::Quadratic, 3.0, &[2, 4, 8]);
}

#[test]
#[ignore = "slow: factorizes 47 000 unknowns four times"]
fn orders_hold_under_further_refinement() {
    assert_orders(Degree::Linear, 2.0, &[6, 12, 24]);
    assert_orders(Degree::Quadratic, 3.0, &[3, 6, 12]);
}

// Exact solutions with one dominant load.

/// Displacement and stress of a body with the same stress in all directions, `σ = -p(x) I` with `p = p₀ + c·x`. The strain is `ε = -p / K₃ I` with
/// `K₃ = E / (1 - 2 ν)`. For `e = -c / K₃`,
///
/// ```text
/// u = -p₀ / K₃ x + (e·x) x - ½ |x|² e,   ∂u_i/∂x_j = -p₀ / K₃ δ_ij + (e·x) δ_ij + x_i e_j - x_j e_i ,
/// ```
///
/// whose symmetric part is `-p / K₃ δ_ij`. Equilibrium needs the volume force `b = c`.
fn hydrostatic(material: &Material, pressure: f64, slope: Vector, x: Vector) -> Vector {
    let modulus = material.constants.young[0] / (1.0 - 2.0 * material.constants.poisson[0]);
    let e = scaled(-1.0 / modulus, slope);
    sum([scaled(dot(e, x) - pressure / modulus, x), scaled(-0.5 * dot(x, x), e)])
}

/// A block floats in a fluid of its own density: the pressure `p₀ + ρ g·x` on all faces balances the weight, so that the three corner supports
/// carry nothing. The buoyancy, `-ρ g V`, does not depend on `p₀`. With `g = 0`, linear elements are exact as well.
#[test]
fn a_block_under_fluid_pressure_has_equal_stress_in_all_directions() {
    const DENSITY: f64 = 2700.0;
    const PRESSURE: f64 = 3e4;
    let material = Material::isotropic(70e9, 0.33);
    let volume = SIZE.iter().product::<f64>();
    for (degree, gravity) in
        [(Degree::Linear, [0.0; 3]), (Degree::Quadratic, [0.0; 3]), (Degree::Quadratic, [-30.0, 20.0, -90.0])]
    {
        let case = format!("{degree:?}, g = {gravity:?}");
        let slope = scaled(DENSITY, gravity);
        let pressure = |x: Vector| PRESSURE + dot(slope, x);
        let mesh = Mesh::new(block_with_corners(degree, SIZE, CELLS, 0.15)).expect("valid mesh");
        let exact = |x: Vector| hydrostatic(&material, PRESSURE, slope, x);
        let model = ElasticModel {
            elasticities: named([("body", material.elasticity())]),
            densities: named([("body", DENSITY)]),
            supports: corner_supports().into_iter().map(|(name, d)| (name.to_owned(), along(&d))).collect(),
        };
        let loads = ElasticLoads {
            displacements: named(["corner_x", "corner_y"].map(|name| (name, VectorValue::Function(&exact)))),
            pressures: named(FACES.map(|(name, ..)| (name, Value::Function(&pressure)))),
            gravity: Some(gravity),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        let error = displacement_error(&mesh, &found.values, &exact);
        let stress = |x: Vector| tensor(|i, j| if i == j { -pressure(x) } else { 0.0 });
        let (stress, scale) =
            stress_error(&mesh, &problem.stresses(&found.values).expect("a value per node"), &stress);
        println!("{case}: displacement {error:.1e}, stress {:.1e}", stress / scale);
        assert!(error <= SOLVER_PRECISION, "{case}: displacement error {error:e}");
        assert!(stress <= SOLVER_PRECISION * scale, "{case}: stress error {stress:e} of {scale:e} Pa");

        let force = PRESSURE * SIZE[0] * SIZE[1];
        let weight = scaled(volume, slope);
        assert_force(found.forces.gravity["body"], weight, force, &format!("{case}: weight"));
        let pressures = &found.forces.pressures;
        let buoyancy = sum(pressures.values().copied());
        assert_force(buoyancy, scaled(-1.0, weight), force, &format!("{case}: buoyancy"));
        for face in FACES {
            let (name, axis, sign) = face;
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            let expected = scaled(-pressure(centre) * volume / SIZE[axis], normal(face));
            assert_force(pressures[name], expected, force, &format!("{case}: pressure on {name}"));
        }
        for (name, reaction) in &found.forces.supports {
            assert_force(*reaction, [0.0; 3], force, &format!("{case}: support {name}"));
        }
        assert_balanced(&found, force, &case);
    }
}

/// Area that `segments` arcs of equal length enclose with two radii in a quarter of the unit circle. For the angle θ of an arc, the triangle has
/// the area `½ sin θ`. A quadratic edge through the middle of the arc is a parabola, which adds, after Archimedes, two thirds of chord
/// times height: `2 sin(θ/2) (1 - cos(θ/2))`.
fn quarter_disc(degree: Degree, segments: usize) -> f64 {
    let angle = 0.5 * PI / segments as f64;
    let (half_chord, height) = ((0.5 * angle).sin(), 1.0 - (0.5 * angle).cos());
    let cap = if degree == Degree::Quadratic { 2.0 / 3.0 * 2.0 * half_chord * height } else { 0.0 };
    segments as f64 * (0.5 * angle.sin() + cap)
}

/// Uniform pressure on the part of a sphere with positive coordinates, whose rim consists of three quarter circles in the coordinate planes. The integral
/// of the normal over a surface depends only on its rim: each component is the area that the rim encloses in the projection along that axis, here
/// a quarter of a disc. It is known exactly for the curved elements as they are, not only in the limit.
///
/// The opposite part is fixed. Under a pressure `p₀ + ρ g·x` on the whole sphere, all normals together give the buoyancy `-ρ g V`, with the
/// volume of the mesh: `p n dA` is a polynomial of degree 4 in the coordinates of a face, within the reach of the surface rule.
#[test]
fn pressure_on_a_curved_surface_has_the_resultant_of_its_projection() {
    const PRESSURE: f64 = 2e6;
    let material = Material::isotropic(70e9, 0.33);
    for degree in [Degree::Linear, Degree::Quadratic] {
        for level in [1, 2] {
            let case = format!("{degree:?}, level {level}");
            let mut data = ball(degree, level);
            add_part(&mut data, "sphere", "loaded", |x| x.iter().all(|&v| v > 0.0));
            add_part(&mut data, "sphere", "held", |x| x.iter().all(|&v| v < 0.0));
            let mesh = Mesh::new(data).expect("valid mesh");
            let model = ElasticModel {
                elasticities: named([("ball", material.elasticity())]),
                supports: named([("held", Support::fixed())]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let solve = |name: &'static str, pressure: Value<'_>| {
                let loads = ElasticLoads { pressures: named([(name, pressure)]), ..Default::default() };
                problem.solve(&loads).expect("valid loads")
            };
            let scale = PRESSURE * PI;

            let found = solve("loaded", Value::Uniform(PRESSURE));
            let expected = [-PRESSURE * quarter_disc(degree, 1 << level); 3];
            assert_force(found.forces.pressures["loaded"], expected, scale, &case);
            assert_force(found.forces.supports["held"], scaled(-1.0, expected), scale, &case);

            let slope = [3e5, -2e5, 8e5];
            let pressure = |x: Vector| PRESSURE + dot(slope, x);
            let found = solve("sphere", Value::Function(&pressure));
            let volume = mesh.volume(&mesh.regions()[0]);
            let expected = scaled(-volume, slope);
            assert_force(found.forces.pressures["sphere"], expected, scale, &format!("{case}: buoyancy"));
            assert_balanced(&found, scale, &case);
        }
    }
}

/// Relative L2 error of the displacement and root mean square error of the stress at its points, relative to the pressure, of a ball
/// under uniform pressure p: `σ = -p I` and `u = -p (1 - 2 ν) / E x`. The centre and two nodes on the axes hold it.
fn ball_errors(degree: Degree, level: usize) -> [f64; 2] {
    const PRESSURE: f64 = 3e6;
    let material = Material::isotropic(70e9, 0.33);
    let mut data = ball(degree, level);
    let [x, y, z] = IDENTITY;
    let points = [("centre", [0.0; 3], vec![x, y, z]), ("on_x", x, vec![y, z]), ("on_y", y, vec![z])];
    for (name, position, _) in &points {
        add_node(&mut data, name, *position);
    }
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([("ball", material.elasticity())]),
        supports: named(points.map(|(name, _, directions)| (name, along(&directions)))),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let pressures = named([("sphere", Value::Uniform(PRESSURE))]);
    let found = problem.solve(&ElasticLoads { pressures, ..Default::default() }).expect("valid loads");
    let case = format!("{degree:?}, level {level}");
    let force = PRESSURE * PI;
    assert_balanced(&found, force, &case);
    for (name, reaction) in &found.forces.supports {
        assert_force(*reaction, [0.0; 3], force, &format!("{case}: support {name}"));
    }
    let contraction = |x: Vector| hydrostatic(&material, PRESSURE, [0.0; 3], x);
    let squares = (0..3).map(|d| {
        let component: Vec<_> = found.values.iter().map(|u| u[d]).collect();
        l2_error(&mesh, &component, |x| contraction(x)[d]).powi(2)
    });
    // ∫ |x|² dV = 4 π / 5.
    let displacement = (squares.sum::<f64>() / (0.8 * PI)).sqrt() / length(contraction(x));
    let stresses = problem.stresses(&found.values).expect("a value per node");
    let components = stresses
        .iter()
        .flatten()
        .flat_map(|s| s.iter().enumerate().map(|(c, s)| (s + if c < 3 { PRESSURE } else { 0.0 }).powi(2)));
    let stress = (components.sum::<f64>() / (24 * stresses.len()) as f64).sqrt() / PRESSURE;
    [displacement, stress]
}

/// A ball of straight elements reproduces the uniform stress exactly.
///
/// On curved quadratic elements, the equilibrium of nodal forces, `∫ ∇N dV = ∫ N n dA`, involves polynomials of degree 3 in the reference
/// coordinates, which the four points of the stiffness do not integrate exactly. The orders of smooth solutions, 3 for displacement and 2 for
/// stress, are the least to expect (book chapter "Elements and quadrature"). A separate program with four points gives 3.7 and 3.3, because only
/// the outermost elements are curved. If the stiffness were integrated more accurately, only rounding would remain.
fn assert_ball_converges(levels: [usize; 2]) {
    for error in ball_errors(Degree::Linear, levels[0]) {
        assert!(error <= SOLVER_PRECISION, "straight elements: {error:e}");
    }
    let [coarse, fine] = levels.map(|level| ball_errors(Degree::Quadratic, level));
    for (i, (quantity, order)) in [("displacement", 3.0), ("stress", 2.0)].into_iter().enumerate() {
        let observed = (coarse[i] / fine[i]).log2();
        println!("ball, {quantity}: errors {:.2e}, {:.2e}, order {observed:.2}", coarse[i], fine[i]);
        assert!(fine[i] <= SOLVER_PRECISION || observed > order - 0.15, "{quantity}: order {observed}");
    }
}

#[test]
fn a_ball_under_pressure_has_equal_stress_in_all_directions() {
    assert_ball_converges([1, 2]);
}

#[test]
#[ignore = "slow: factorizes 18 000 unknowns"]
fn a_finer_ball_keeps_the_order() {
    assert_ball_converges([2, 3]);
}

/// Two bars of different material on top of each other, with the x axis pointing up. Their Poisson ratios are zero, so that the fixed base does not
/// disturb the uniaxial stress. With the forces per volume `w₁` up to `x = a` and `w₂` from there to the top at `x = L`,
///
/// ```text
/// σ = w₂ (L - x),               u = u(a) + w₂ (L (x - a) - ½ (x² - a²)) / E₂      for x > a
/// σ = w₂ (L - a) + w₁ (a - x),  u = (w₂ (L - a) x + w₁ (a x - ½ x²)) / E₁         for x < a .
/// ```
///
/// Here `w₁ = -ρ₁ g` and `w₂ = -ρ₂ g + b`, where the volume force b acts on the upper bar only. The displacement is quadratic in each bar and
/// exact if element faces lie in the joint.
#[test]
fn stacked_bars_carry_their_own_weight() {
    const HEIGHT: f64 = 0.05;
    const TOP: f64 = 0.12;
    const GRAVITY: f64 = 9.81;
    const DENSITIES: [f64; 2] = [7800.0, 1900.0];
    const YOUNG: [f64; 2] = [200e9, 11e9];
    const LIFT: f64 = 4e3;
    let [w1, w2] = [-DENSITIES[0] * GRAVITY, -DENSITIES[1] * GRAVITY + LIFT];
    let lower = |x: f64| (w2 * (TOP - HEIGHT) * x + w1 * (HEIGHT * x - 0.5 * x * x)) / YOUNG[0];
    let upper = |x: f64| w2 * (TOP * (x - HEIGHT) - 0.5 * (x * x - HEIGHT * HEIGHT)) / YOUNG[1];
    let exact =
        |x: Vector| [if x[0] <= HEIGHT { lower(x[0]) } else { lower(HEIGHT) + upper(x[0]) }, 0.0, 0.0];
    let stress = |x: Vector| {
        let axial =
            if x[0] > HEIGHT { w2 * (TOP - x[0]) } else { w2 * (TOP - HEIGHT) + w1 * (HEIGHT - x[0]) };
        tensor(|i, j| if (i, j) == (0, 0) { axial } else { 0.0 })
    };
    let planes: [&[f64]; 3] = [&[0.0, 0.02, HEIGHT, 0.08, TOP], &[0.0, 0.02, 0.05], &[0.0, 0.015, 0.04]];
    let area = 0.05 * 0.04;
    for degree in [Degree::Linear, Degree::Quadratic] {
        let data = distorted_grid(degree, planes, 0.15, &[HEIGHT]);
        let data = divide(data, ["lower", "upper"], "joint", |x| x[0] > HEIGHT);
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ElasticModel {
            elasticities: named([
                ("lower", Material::isotropic(YOUNG[0], 0.0).elasticity()),
                ("upper", Material::isotropic(YOUNG[1], 0.0).elasticity()),
            ]),
            densities: named([("lower", DENSITIES[0]), ("upper", DENSITIES[1])]),
            supports: named([("x0", Support::fixed())]),
        };
        let loads = ElasticLoads {
            body_forces: named([("upper", VectorValue::Uniform([LIFT, 0.0, 0.0]))]),
            gravity: Some([-GRAVITY, 0.0, 0.0]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        let volumes = [area * HEIGHT, area * (TOP - HEIGHT)];
        let scale = DENSITIES[0] * GRAVITY * volumes[0];
        let along_x = |force: f64| [force, 0.0, 0.0];
        for (i, name) in ["lower", "upper"].into_iter().enumerate() {
            let weight = along_x(-DENSITIES[i] * GRAVITY * volumes[i]);
            assert_force(found.forces.gravity[name], weight, scale, &format!("{degree:?}: weight of {name}"));
        }
        assert_force(found.forces.body_forces["upper"], along_x(LIFT * volumes[1]), scale, "volume force");
        let reaction = along_x(-w1 * volumes[0] - w2 * volumes[1]);
        assert_force(found.forces.supports["x0"], reaction, scale, &format!("{degree:?}: base"));
        assert_balanced(&found, scale, &format!("{degree:?}"));
        if degree == Degree::Quadratic {
            let error = displacement_error(&mesh, &found.values, &exact);
            let (stress, scale) =
                stress_error(&mesh, &problem.stresses(&found.values).expect("a value per node"), &stress);
            println!("bars: displacement {error:.1e}, stress {:.1e}", stress / scale);
            assert!(error <= SOLVER_PRECISION, "displacement error {error:e}");
            assert!(stress <= SOLVER_PRECISION * scale, "stress error {stress:e} of {scale:e} Pa");
        }
    }
}

// Beams.

const BEAM: Vector = [0.2, 0.006, 0.01];
const BEAM_CELLS: [usize; 3] = [40, 2, 2];

/// Pure bending with the curvature κ about the y axis. With η and ζ measured from the axis of the beam,
///
/// ```text
/// u = κ (-x ζ, ν η ζ, ½ (x² + ν (ζ² - η²))),   ε_xx = -κ ζ,   ε_yy = ε_zz = ν κ ζ,   no shear,
/// ```
///
/// so that only `σ_xx = -E κ ζ` remains. It satisfies equilibrium and leaves the sides free: this is the exact solution for a beam that is loaded by this
/// stress at its ends, not only an approximation.
fn bending(material: &Material, curvature: f64, x: Vector) -> (Vector, Tensor) {
    let nu = material.constants.poisson[0];
    let (eta, zeta) = (x[1] - 0.5 * BEAM[1], x[2] - 0.5 * BEAM[2]);
    let displacement = [
        -curvature * x[0] * zeta,
        curvature * nu * eta * zeta,
        0.5 * curvature * (x[0] * x[0] + nu * (zeta * zeta - eta * eta)),
    ];
    let axial = -material.constants.young[0] * curvature * zeta;
    (displacement, tensor(|i, j| if (i, j) == (0, 0) { axial } else { 0.0 }))
}

/// Quadratic elements bend without error, although only two of them share the height and the mesh is distorted. The piece of the beam is five times
/// as long as high: rounding errors grow steeply with the slenderness, and at the full length they would exceed the limit.
#[test]
fn quadratic_elements_are_exact_in_pure_bending() {
    const CURVATURE: f64 = 0.05;
    let material = Material::isotropic(70e9, 0.33);
    let size = [0.05, BEAM[1], BEAM[2]];
    let mesh = Mesh::new(block_with_corners(Degree::Quadratic, size, [5, 2, 2], 0.15)).expect("valid mesh");
    let exact = Exact {
        displacement: &|x| bending(&material, CURVATURE, x).0,
        stress: &|x| bending(&material, CURVATURE, x).1,
        body_force: VectorValue::Uniform([0.0; 3]),
    };
    let [x, y, z] = IDENTITY;
    let conditions = [Along(vec![x]), Traction, Traction, Traction, Traction, Traction];
    let points = [("origin", vec![y, z]), ("corner_y", vec![z])];
    let (found, stresses) = solve_block(&mesh, &material, &conditions, &points, &exact);
    let error = displacement_error(&mesh, &found.values, exact.displacement);
    let (stress, scale) = stress_error(&mesh, &stresses, exact.stress);
    println!("pure bending: displacement {error:.1e}, stress {:.1e}", stress / scale);
    assert!(error <= SOLVER_PRECISION, "displacement error {error:e}");
    assert!(stress <= SOLVER_PRECISION * scale, "stress error {stress:e} of {scale:e} Pa");
}

/// Deflections at the tip of a cantilever under a transverse force along y and along z, each relative to Timoshenko's theory
///
/// ```text
/// w = F L³ / (3 E I) + F L / (κ G A),   κ = 5/6 for a rectangle.
/// ```
///
/// The second term, due to shear, is `(1 + ν) t² / (2 κ L²)` of the first, 0.20 % for the height t = 10 mm along z and 0.07 % for 6 mm along y at
/// L = 200 mm.
///
/// With `clamped`, all displacements are zero at `x = 0`. Otherwise only the axial displacement is, and two nodes prevent translation
/// and rotation in the plane, so that the end can change its width as the bending stress demands.
fn cantilever(degree: Degree, clamped: bool) -> [f64; 2] {
    const FORCE: f64 = 10.0;
    let material = Material::isotropic(70e9, 0.33);
    let [long, b, h] = BEAM;
    let mut data = block(degree, BEAM, BEAM_CELLS, 0.0);
    add_node(&mut data, "axis", [0.0, 0.5 * b, 0.5 * h]);
    add_node(&mut data, "above", [0.0, 0.5 * b, h]);
    let tip = node_at(&data.nodes, [long, 0.5 * b, 0.5 * h]);
    let mesh = Mesh::new(data).expect("valid mesh");
    let [x, y, z] = IDENTITY;
    let supports = if clamped {
        named([("x0", Support::fixed())])
    } else {
        named([("x0", along(&[x])), ("axis", along(&[y, z])), ("above", along(&[y]))])
    };
    let model = ElasticModel {
        elasticities: named([("body", material.elasticity())]),
        supports,
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    [(1, h, b), (2, b, h)].map(|(axis, width, height)| {
        let traction = scaled(FORCE / (b * h), IDENTITY[axis]);
        let tractions = named([("x1", VectorValue::Uniform(traction))]);
        let found = problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("valid loads");
        let force = scaled(FORCE, IDENTITY[axis]);
        // The bending moment holds the end with forces of F L / h, which cancel.
        let scale = FORCE * long / height;
        assert_force(found.forces.tractions["x1"], force, scale, "tip load");
        // The nodal forces that the supports balance are sums of stiffness times displacement, which nearly cancel: one term of up to
        // E l w for each entry of the element matrices, with cells of length l and the deflection w. Their rounding errors add up randomly.
        // For this slender beam they reach 1e-10 F L / h. The factor 10 is a margin.
        let size = 3 * mesh.elements().nodes(0).len();
        let terms = (mesh.elements().len() * size * size) as f64;
        let cell = long / BEAM_CELLS[0] as f64;
        let term = material.constants.young[0] * cell * found.values[tip][axis].abs();
        let imbalance = length(found.forces.imbalance());
        let limit = 10.0 * f64::EPSILON / 2.0 * term * terms.sqrt();
        println!("imbalance {:.1e} F L / h, limit {:.1e}", imbalance / scale, limit / scale);
        assert!(imbalance <= limit, "{imbalance:e} N, limit {limit:e} N");
        let EngineeringConstants { young: [young, ..], shear: [shear, ..], .. } = material.constants;
        let inertia = width * height.powi(3) / 12.0;
        let theory =
            FORCE * long.powi(3) / (3.0 * young * inertia) + FORCE * long / (5.0 / 6.0 * shear * b * h);
        found.values[tip][axis] / theory
    })
}

/// Quadratic elements against beam theory.
///
/// If the clamped end can change its width, as beam theory assumes, only corrections remain that are small against the shear deflection. The
/// limit of 0.1 % is half the shear deflection along z, so the result confirms that term: without it, the ratio would be 1.002. For the thin direction,
/// 0.1 % is a limit on the error alone.
///
/// A fully clamped end is stiffer, because the beam cannot contract sideways. At most, this raises the bending stiffness to that of a wide plate,
/// by the factor `1 / (1 - ν²)`. By the principle of Saint-Venant the effect reaches about one width s into the beam, where the bending moment is F L and the
/// lever arm to the tip L. The deflection `∫ M (L - x) / (E I) dx = F L³ / (3 E I)` then loses at most about `ν² s L² / (L³ / 3) = 3 ν² s / L`: 1.0 %
/// for the width of 6 mm and 1.6 % for 10 mm, and half of that if the effect decays linearly over s. The gate for slender beams is 1 %. In any case,
/// additional supports can only reduce the deflection.
///
/// A separate finite element program and CalculiX give 0.9928 along y and 0.9942 along z for the clamped beam on this mesh, and
/// the former 0.9998 and 1.0001 with the free end.
#[test]
fn quadratic_cantilever_follows_beam_theory() {
    let [free, clamped] = [false, true].map(|clamped| cantilever(Degree::Quadratic, clamped));
    println!(
        "tip deflection / Timoshenko along y, z: {free:.5?} with a free end section, {clamped:.5?} clamped"
    );
    for (free, clamped) in free.into_iter().zip(clamped) {
        assert!((free - 1.0).abs() < 1e-3, "free end section: {free}");
        assert!((clamped - 1.0).abs() < 1e-2, "clamped: {clamped}");
        assert!(clamped < free, "a support cannot increase the deflection: {clamped}, {free}");
    }
}

/// The same mesh with linear elements does not even reach half the deflection.
///
/// The strain in an element is constant, so it answers bending with shear. An element of length l whose axis should follow the curvature κ has
/// the shear angle `κ (x - x̄)` too much. Its mean square `κ² l² / 12` costs the energy `½ G A κ² l² / 12` per length, on top of
/// `½ E I κ² = ½ E A κ² t² / 12`. This cause alone makes the beam stiffer by the factor `1 + (G / E) (l / t)²`, here 1.1 to 1.3. The normal strain, which also
/// cannot vary over the height of an element, adds more. The limit of one half is what "much too stiff" means here and not a derived bound. A
/// separate program and CalculiX (C3D4) agree on 0.394 along y and 0.482 along z.
#[test]
fn linear_cantilever_is_much_too_stiff() {
    let ratios = cantilever(Degree::Linear, true);
    println!("linear elements: tip deflection / Timoshenko along y, z {ratios:.5?}");
    for ratio in ratios {
        assert!(ratio > 0.0 && ratio < 0.5, "{ratio}");
    }
}

// Supports.

fn turned_mesh(mut data: MeshData, q: Tensor) -> Mesh {
    data.nodes.iter_mut().for_each(|x| *x = apply(q, *x));
    Mesh::new(data).expect("valid mesh")
}

/// A block rests on an inclined plane that carries only normal forces, and in the second case in an inclined corner of three such planes. Different pressures push
/// on its free faces. In the axes of the block, the stress is `diag(-p₁, -p₂, -p₃)`, uniform because the block can expand along the planes, and the
/// displacement is the strain times the distance from the corner. Shear stress would show that a plane holds the block sideways.
///
/// The planes push back with the pressure times the area. In the first case, two node sets prevent sliding; nothing pushes the
/// block along the plane, so they carry nothing. In the second, nodes at the edges and at the corner belong to two or three planes.
#[test]
fn blocks_slide_freely_on_inclined_planes() {
    const PRESSURES: Vector = [2e6, 5e6, 9e6];
    let q = body_axes();
    let [x, y, z] = transposed(q);
    let aligned = [("isotropic", Material::isotropic(70e9, 0.33)), ("orthotropic", Material::orthotropic(q))];
    let volume = SIZE.iter().product::<f64>();
    for (name, material) in aligned {
        let own_stress = tensor(|i, j| if i == j { -PRESSURES[i] } else { 0.0 });
        let stress = turned(q, own_stress);
        let strain = material.strain(stress);
        for degree in [Degree::Linear, Degree::Quadratic] {
            let mesh = turned_mesh(block_with_corners(degree, SIZE, CELLS, 0.15), q);
            for (case, supports, faces) in [
                (
                    "plane",
                    named([("z0", along(&[z])), ("origin", along(&[x, y])), ("corner_x", along(&[y]))]),
                    vec!["x0", "x1", "y0", "y1", "z1"],
                ),
                (
                    "corner",
                    named([("x0", along(&[x])), ("y0", along(&[y])), ("z0", along(&[z]))]),
                    vec!["x1", "y1", "z1"],
                ),
            ] {
                let case = format!("{case}, {name}, {degree:?}");
                let model = ElasticModel {
                    elasticities: named([("body", material.elasticity())]),
                    supports,
                    ..Default::default()
                };
                let pressures = faces.iter().map(|&name| {
                    let (_, axis, _) = FACES.into_iter().find(|face| face.0 == name).expect("a face");
                    (name, Value::Uniform(PRESSURES[axis]))
                });
                let loads = ElasticLoads { pressures: named(pressures), ..Default::default() };
                let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
                let found = problem.solve(&loads).expect("valid loads");
                let error = displacement_error(&mesh, &found.values, &|x| apply(strain, x));
                let (difference, scale) =
                    stress_error(&mesh, &problem.stresses(&found.values).expect("a value per node"), &|_| {
                        stress
                    });
                println!("{case}: displacement {error:.1e}, stress {:.1e}", difference / scale);
                assert!(error <= SOLVER_PRECISION, "{case}: displacement error {error:e}");
                assert!(difference <= SOLVER_PRECISION * scale, "{case}: stress error {difference:e} Pa");
                let force = PRESSURES[2] * SIZE[0] * SIZE[1];
                for (support, reaction) in &found.forces.supports {
                    let plane = ["x0", "y0", "z0"].into_iter().position(|name| name == support);
                    let expected = plane.map_or([0.0; 3], |axis| {
                        scaled(PRESSURES[axis] * volume / SIZE[axis], [x, y, z][axis])
                    });
                    assert_force(*reaction, expected, force, &format!("{case}: {support}"));
                }
                assert_balanced(&found, force, &case);
            }
        }
    }
}

/// All kinds of loads and supports in a body with arbitrary axes `q`. Vectors and functions are defined in the axes of the body and turned.
fn general_problem(degree: Degree, q: Tensor) -> (Displacement, Vec<[[f64; 6]; 4]>) {
    let material = Material::orthotropic(product(q, material_axes()));
    let mut data = block_with_corners(degree, SIZE, CELLS, 0.15);
    add_node(&mut data, "loaded", SIZE);
    let mesh = turned_mesh(data, q);
    let own = |x: Vector| apply(transposed(q), x);
    let vector = |a: Vector| VectorValue::Uniform(apply(q, a));
    let pressure = |x: Vector| 2e6 + 3e7 * own(x)[0] - 5e7 * own(x)[1];
    let traction = |x: Vector| {
        let [_, y, z] = own(x);
        apply(q, [1e6, 4e7 * z, -2e6 + 3e7 * y])
    };
    let base = |x: Vector| {
        let [x, y, _] = own(x);
        apply(q, [0.0, 0.0, 1e-6 + 2e-4 * x * y])
    };
    let directions = |own: &[Vector]| along(&own.iter().map(|&d| apply(q, d)).collect::<Vec<_>>());
    let [x, _, z] = IDENTITY;
    let model = ElasticModel {
        elasticities: named([("body", material.elasticity())]),
        densities: named([("body", 7800.0)]),
        supports: named([
            ("z0", directions(&[z])),
            ("y0", directions(&[[0.3, 1.0, 0.2]])),
            ("corner_x", directions(&[x, [0.0, 1.0, 1.0]])),
        ]),
    };
    let loads = ElasticLoads {
        displacements: named([
            ("z0", VectorValue::Function(&base)),
            // Four directions meet at `corner_x`: 1 µm along z and 4 µm along x give (4, -1.4, 1) µm there with `u·d = 0` on y0.
            ("y0", vector([0.0, -1e-6 * 0.2, 1e-6])),
            ("corner_x", vector([4e-6, -1.4e-6, 1e-6])),
        ]),
        pressures: named([("z1", Value::Function(&pressure))]),
        tractions: named([("x1", VectorValue::Function(&traction))]),
        forces: named([("loaded", vector([800.0, -500.0, 300.0]))]),
        body_forces: named([("body", vector([1e6, 2e6, -3e6]))]),
        gravity: Some(apply(q, [100.0, -200.0, 300.0])),
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found.values).expect("a value per node");
    (found, stresses)
}

/// Turning a body with its material, supports and loads turns displacements, stresses and forces, and changes nothing else.
#[test]
fn results_turn_with_the_body() {
    let q = body_axes();
    for degree in [Degree::Linear, Degree::Quadratic] {
        let (original, original_stress) = general_problem(degree, IDENTITY);
        let (found, found_stress) = general_problem(degree, q);
        let scale = largest(original.values.iter().copied());
        let errors = found.values.iter().zip(&original.values).map(|(&a, &b)| difference(a, apply(q, b)));
        let displacement = largest(errors) / scale;
        let (mut stress, mut scale) = (0.0_f64, 0.0_f64);
        for (found, original) in found_stress.iter().flatten().zip(original_stress.iter().flatten()) {
            for (found, expected) in found.iter().zip(voigt(turned(q, from_voigt(*original)))) {
                stress = stress.max((found - expected).abs());
                scale = scale.max(expected.abs());
            }
        }
        println!("{degree:?}: displacement {displacement:.1e}, stress {:.1e}", stress / scale);
        assert!(displacement <= SOLVER_PRECISION, "{degree:?}: displacements differ by {displacement:e}");
        assert!(
            stress <= SOLVER_PRECISION * scale,
            "{degree:?}: stresses differ by {stress:e} of {scale:e} Pa"
        );

        let all = |forces: &ForceBalance| {
            let ForceBalance { supports, pressures, tractions, forces, body_forces, gravity } =
                forces.clone();
            [supports, pressures, tractions, forces, body_forces, gravity]
        };
        let (original_forces, found_forces) = (all(&original.forces), all(&found.forces));
        let scale = largest(original_forces.iter().flat_map(|f| f.values().copied()));
        for (original, found) in original_forces.iter().zip(&found_forces) {
            assert!(original.keys().eq(found.keys()) && !original.is_empty());
            for (name, force) in original {
                assert_force(found[name], apply(q, *force), scale, &format!("{degree:?}: `{name}`"));
            }
        }
        assert_balanced(&found, scale, &format!("{degree:?}"));
    }
}

/// Three nodes hold a block along three, two and one directions, none of the last three along an axis. The six reactions are determined by statics
/// alone, whatever the material and the mesh: they act along the directions of their supports, and forces and moments
/// about the origin balance the loads. With the size (L, W, H) of the block,
///
/// | Load | Force | Moment |
/// |---|---|---|
/// | p on z = H | (0, 0, -p L W) | at the centre of the face |
/// | t = (t₁, t₂, a y) on x = L | (t₁ W H, t₂ W H, a W² H / 2) | (a W³ H / 3 - t₂ W H² / 2, t₁ W H² / 2 - a L W² H / 2, t₂ L W H - t₁ W² H / 2) |
/// | gravity and volume force | times L W H | at the centre |
/// | force at one node | the same | at (L, W, H) |
///
/// where the moment of the traction is the integral of `(L, y, z) × t`.
#[test]
fn reactions_of_three_nodes_follow_from_statics() {
    const PRESSURE: f64 = 4e5;
    const SHEAR: [f64; 2] = [2e5, -1e5];
    const SLOPE: f64 = 7e6;
    const NODE_FORCE: Vector = [700.0, -300.0, 500.0];
    const VOLUME_FORCE: Vector = [2e6, -1e6, 3e6];
    const DENSITY: f64 = 7800.0;
    const GRAVITY: Vector = [30.0, 50.0, -90.0];
    let [l, w, h] = SIZE;
    let volume = l * w * h;
    let centre = scaled(0.5, SIZE);
    let traction = |x: Vector| [SHEAR[0], SHEAR[1], SLOPE * x[1]];
    let traction_force = [SHEAR[0] * w * h, SHEAR[1] * w * h, SLOPE * w * w * h / 2.0];
    let traction_moment = [
        SLOPE * w.powi(3) * h / 3.0 - SHEAR[1] * w * h * h / 2.0,
        SHEAR[0] * w * h * h / 2.0 - SLOPE * l * w * w * h / 2.0,
        SHEAR[1] * l * w * h - SHEAR[0] * w * w * h / 2.0,
    ];
    let pressure_force = [0.0, 0.0, -PRESSURE * l * w];
    let weight = scaled(DENSITY * volume, GRAVITY);
    let volume_force = scaled(volume, VOLUME_FORCE);
    let load = sum([pressure_force, traction_force, weight, volume_force, NODE_FORCE]);
    let moment = sum([
        cross([0.5 * l, 0.5 * w, h], pressure_force),
        traction_moment,
        cross(centre, sum([weight, volume_force])),
        cross(SIZE, NODE_FORCE),
    ]);

    let on_x = [[0.2, 1.0, 0.1], [0.0, 0.3, 1.0]];
    let on_y = [0.3, -0.2, 1.0];
    let [x, y, z] = IDENTITY;
    for (name, material) in materials() {
        for degree in [Degree::Linear, Degree::Quadratic] {
            let case = format!("{name}, {degree:?}");
            let mut data = block_with_corners(degree, SIZE, CELLS, 0.15);
            add_node(&mut data, "loaded", SIZE);
            let mesh = Mesh::new(data).expect("valid mesh");
            let model = ElasticModel {
                elasticities: named([("body", material.elasticity())]),
                densities: named([("body", DENSITY)]),
                supports: named([
                    ("origin", along(&[x, y, z])),
                    ("corner_x", along(&on_x)),
                    ("corner_y", along(&[on_y])),
                ]),
            };
            let loads = ElasticLoads {
                pressures: named([("z1", Value::Uniform(PRESSURE))]),
                tractions: named([("x1", VectorValue::Function(&traction))]),
                forces: named([("loaded", VectorValue::Uniform(NODE_FORCE))]),
                body_forces: named([("body", VectorValue::Uniform(VOLUME_FORCE))]),
                gravity: Some(GRAVITY),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let ForceBalance { supports, pressures, tractions, forces, body_forces, gravity } = &found.forces;
            let scale = largest([pressure_force, traction_force, weight, volume_force, NODE_FORCE]);
            assert_force(pressures["z1"], pressure_force, scale, &format!("{case}: pressure"));
            assert_force(tractions["x1"], traction_force, scale, &format!("{case}: traction"));
            assert_force(forces["loaded"], NODE_FORCE, scale, &format!("{case}: node"));
            assert_force(body_forces["body"], volume_force, scale, &format!("{case}: volume force"));
            assert_force(gravity["body"], weight, scale, &format!("{case}: weight"));
            assert_balanced(&found, scale, &case);

            let [at_x, at_y] = [supports["corner_x"], supports["corner_y"]];
            let total = sum(supports.values().copied());
            assert_force(total, scaled(-1.0, load), scale, &format!("{case}: reactions"));
            let reaction = sum([cross([l, 0.0, 0.0], at_x), cross([0.0, w, 0.0], at_y)]);
            let error = length(sum([reaction, moment])) / (scale * l);
            assert!(
                error <= SOLVER_PRECISION,
                "{case}: moments {reaction:?} and {moment:?}, error {error:e}"
            );
            let across = dot(at_x, cross(on_x[0], on_x[1])).abs().max(length(cross(at_y, on_y)));
            assert!(across <= SOLVER_PRECISION * scale, "{case}: {across} N at right angles to the supports");
            assert!(length(at_x).min(length(at_y)) > 0.01 * scale, "{case}: the supports carry a load");
        }
    }
}

// Several load cases.

/// The problem is linear: twice the first case minus three times the second one gives the same combination of displacements, stresses and forces,
/// including prescribed displacements.
#[test]
fn load_cases_superpose() {
    let material = Material::orthotropic(material_axes());
    let mut data = block(Degree::Quadratic, SIZE, [3, 2, 2], 0.15);
    add_node(&mut data, "loaded", SIZE);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([("body", material.elasticity())]),
        densities: named([("body", 7800.0)]),
        supports: named([("x0", Support::fixed()), ("x1", along(&[[0.0, 1.0, 2.0]]))]),
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    // The loads of the first case times a, plus those of the second case times b.
    let solve = |a: f64, b: f64| {
        let base = |x: Vector| [a * 1e-4 * x[1], b * 2e-4 * x[2], -a * 1e-6];
        let pressure = |x: Vector| a * (1e6 + 2e7 * x[0]) - b * 3e6;
        let traction = |x: Vector| [a * 2e6, b * 5e7 * x[0], a * 1e6 - b * 4e6];
        let loads = ElasticLoads {
            displacements: named([("x0", VectorValue::Function(&base))]),
            pressures: named([("z1", Value::Function(&pressure))]),
            tractions: named([("y1", VectorValue::Function(&traction))]),
            forces: named([("loaded", VectorValue::Uniform([a * 600.0, b * 900.0, -b * 200.0]))]),
            body_forces: named([("body", VectorValue::Uniform([b * 1e6, -a * 2e6, a * 1e6]))]),
            gravity: Some([a * 90.0, b * 70.0, a * 50.0 + b * 20.0]),
        };
        let found = problem.solve(&loads).expect("valid loads");
        let stresses = problem
            .stresses(&found.values)
            .expect("a value per node")
            .into_iter()
            .flatten()
            .flatten()
            .collect::<Vec<_>>();
        let forces = found.forces.supports.values().chain(found.forces.pressures.values());
        let forces = forces.chain(found.forces.tractions.values()).flatten().copied().collect::<Vec<_>>();
        [found.values.into_iter().flatten().collect(), stresses, forces]
    };
    let ([first, second], combined) = ([solve(1.0, 0.0), solve(0.0, 1.0)], solve(2.0, -3.0));
    for (i, quantity) in ["displacement", "stress", "force"].into_iter().enumerate() {
        let (mut error, mut scale) = (0.0_f64, 0.0_f64);
        for ((first, second), combined) in first[i].iter().zip(&second[i]).zip(&combined[i]) {
            error = error.max((2.0 * first - 3.0 * second - combined).abs());
            scale = scale.max(first.abs()).max(second.abs());
        }
        println!("superposition: {quantity} {:.1e}", error / scale);
        assert!(scale > 0.0 && error <= SOLVER_PRECISION * scale, "{quantity}: {error:e} of {scale:e}");
    }
}

// Checks of the exact solutions themselves.

/// Compares an exact solution with the equations by central differences: the stress with Hooke's law for the strain of the displacement, and the volume
/// force with the divergence of the stress. For sines, the relative error is about `(a δ)² / 6 = 1e-9` with a step of
/// `δ` = 3.5 µm and the wave number a, and rounding adds about `1e-16 |x| / δ = 1e-11`, relative to displacements of the size of strain times |x|.
#[track_caller]
fn assert_solution(
    case: &str,
    material: &Material,
    displacement: VectorField<'_>,
    stress: TensorField<'_>,
    body_force: VectorField<'_>,
) {
    const STEP: f64 = 3.5e-6;
    let shifted = |x: Vector, d: usize, step: f64| {
        let mut x = x;
        x[d] += step;
        x
    };
    let (mut errors, mut scales) = ([0.0_f64; 2], [0.0_f64; 2]);
    for i in 0..64 {
        let x: Vector = std::array::from_fn(|d| SIZE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
        let slopes = [0, 1, 2].map(|d| {
            let change = difference(displacement(shifted(x, d, STEP)), displacement(shifted(x, d, -STEP)));
            scaled(0.5 / STEP, change)
        });
        let hooke = material.stress(symmetric(transposed(slopes)));
        let divergence = sum([0, 1, 2].map(|d| {
            let [after, before] = [STEP, -STEP].map(|step| stress(shifted(x, d, step)));
            scaled(0.5 / STEP, difference(after[d], before[d]))
        }));
        errors[0] =
            errors[0].max((0..3).map(|r| length(difference(hooke[r], stress(x)[r]))).fold(0.0, f64::max));
        errors[1] = errors[1].max(length(sum([divergence, body_force(x)])));
        scales[0] = scales[0].max(stress(x).into_iter().map(length).fold(0.0, f64::max));
        scales[1] = scales[1].max(length(body_force(x)));
    }
    // Without a volume force, the scale is a change of the stress over the size of the block.
    scales[1] = scales[1].max(scales[0] / SIZE[0]);
    let errors = [errors[0] / scales[0], errors[1] / scales[1]];
    println!("{case}: Hooke's law {:.1e}, equilibrium {:.1e}", errors[0], errors[1]);
    assert!(errors.iter().all(|&e| e < 1e-7), "{case}: {errors:?}");
}

/// Needs nothing from the library.
#[test]
fn exact_solutions_satisfy_the_equations_of_elasticity() {
    for (name, material) in materials() {
        let returned = material.stress(material.strain(STRESS));
        for (returned, expected) in returned.iter().zip(STRESS) {
            assert!(length(difference(*returned, expected)) < ROUNDING * 30e6, "{name}: {returned:?}");
        }
        let gradient = patch_gradient(&material);
        assert_solution(
            &format!("{name}, linear"),
            &material,
            &|x| linear(gradient, x),
            &|_| STRESS,
            &|_| [0.0; 3],
        );
        assert_solution(
            &format!("{name}, quadratic"),
            &material,
            &|x| quadratic(gradient, x),
            &|x| quadratic_stress(&material, gradient, x),
            &|_| material.body_force(CURVATURE),
        );
        assert_solution(
            &format!("{name}, manufactured"),
            &material,
            &manufactured::displacement,
            &|x| manufactured::stress(&material, x),
            &|x| manufactured::body_force(&material, x),
        );
    }
    let material = Material::isotropic(70e9, 0.33);
    let slope = [3e5, -2e5, 8e5];
    assert_solution(
        "hydrostatic",
        &material,
        &|x| hydrostatic(&material, 3e4, slope, x),
        &|x| tensor(|i, j| if i == j { -3e4 - dot(slope, x) } else { 0.0 }),
        &|_| slope,
    );
    assert_solution(
        "pure bending",
        &material,
        &|x| bending(&material, 0.05, x).0,
        &|x| bending(&material, 0.05, x).1,
        &|_| [0.0; 3],
    );
}

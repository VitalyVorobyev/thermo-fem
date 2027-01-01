//! Tensors, Hooke's law and comparisons with exact solutions, for tests of elasticity. Nothing here uses the elasticity matrices or the strain
//! of the library.

use std::collections::BTreeMap;

use thermo_fem::elastic::{Displacement, Support};
use thermo_fem::element::quadrature::TET_4;
use thermo_fem::element::{ReferenceElement, Tet4, Tet10};
use thermo_fem::linsolve::MAX_BACKWARD_ERROR;
use thermo_fem::material::{Elasticity, EngineeringConstants, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData};

use crate::meshes::{Degree, block};

/// Point or vector.
pub type Vector = [f64; 3];
/// Tensor of second order, by rows.
pub type Tensor = [Vector; 3];
/// Vector as a function of the position.
pub type VectorField<'a> = &'a (dyn Fn(Vector) -> Vector + Sync);
/// Tensor as a function of the position.
pub type TensorField<'a> = &'a (dyn Fn(Vector) -> Tensor + Sync);

/// Error of exactly representable solutions: precision of the direct solver with margin.
pub const SOLVER_PRECISION: f64 = 1e-10;
/// Size in m of the block used in most tests.
pub const SIZE: Vector = [0.1, 0.08, 0.06];

/// Tensor components in Voigt order: xx, yy, zz, yz, xz, xy.
pub const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
/// Unit tensor, whose rows are the global axes.
pub const IDENTITY: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// Vectors and tensors.

/// Scalar product.
pub fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Vector product.
pub fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Euclidean norm.
pub fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

/// Factor times vector.
pub fn scaled(factor: f64, a: Vector) -> Vector {
    a.map(|v| factor * v)
}

/// Sum of vectors.
pub fn sum(vectors: impl IntoIterator<Item = Vector>) -> Vector {
    vectors.into_iter().fold([0.0; 3], |a, b| std::array::from_fn(|d| a[d] + b[d]))
}

/// `a - b`.
pub fn difference(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|d| a[d] - b[d])
}

/// Matrix times vector.
pub fn apply(matrix: Tensor, a: Vector) -> Vector {
    matrix.map(|row| dot(row, a))
}

/// Tensor with the given components.
pub fn tensor(component: impl Fn(usize, usize) -> f64) -> Tensor {
    std::array::from_fn(|i| std::array::from_fn(|j| component(i, j)))
}

/// `aᵀ`.
pub fn transposed(a: Tensor) -> Tensor {
    tensor(|i, j| a[j][i])
}

/// `a b`.
pub fn product(a: Tensor, b: Tensor) -> Tensor {
    tensor(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}

/// `R t Rᵀ`: components in global axes of a tensor given in axes that are the columns of `R`.
pub fn turned(r: Tensor, t: Tensor) -> Tensor {
    product(product(r, t), transposed(r))
}

/// Symmetric part: the strain of a displacement gradient.
pub fn symmetric(a: Tensor) -> Tensor {
    tensor(|i, j| 0.5 * (a[i][j] + a[j][i]))
}

/// Components of a stress in Voigt order.
pub fn voigt(stress: Tensor) -> [f64; 6] {
    VOIGT.map(|(i, j)| stress[i][j])
}

/// Inverse of [`voigt`].
pub fn from_voigt(stress: [f64; 6]) -> Tensor {
    let [xx, yy, zz, yz, xz, xy] = stress;
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
}

/// Largest norm of the vectors.
pub fn largest(values: impl IntoIterator<Item = Vector>) -> f64 {
    values.into_iter().map(length).fold(0.0, f64::max)
}

// Materials.

/// Rotation by 150.07 degrees about (2, 3, 1), from the quaternion (1; 2, 3, 1). It is not symmetric.
pub fn material_axes() -> Tensor {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

/// Another rotation, from the quaternion (2; 1, -2, 0), to turn whole bodies.
pub fn body_axes() -> Tensor {
    [[1.0, -4.0, -8.0], [-4.0, 7.0, -4.0], [8.0, 4.0, -1.0]].map(|row| row.map(|v| v / 9.0))
}

/// Hooke's law from the definitions of the engineering constants, without elasticity matrices or Voigt order: tensors are turned to
/// the material axes, where a stress along axis i gives the strain `1 / E_i` along i and `-ν_ij / E_i` along j, and a shear stress
/// the tensor strain `1 / (2 G)`.
#[derive(Debug, Clone, Copy)]
pub struct Material {
    /// Engineering constants in Pa.
    pub constants: EngineeringConstants,
    /// Material axes as columns.
    pub axes: Tensor,
    is_isotropic: bool,
}

impl Material {
    /// From Young's modulus in Pa and Poisson's ratio.
    pub fn isotropic(young: f64, poisson: f64) -> Self {
        let constants = EngineeringConstants {
            young: [young; 3],
            poisson: [poisson; 3],
            shear: [0.5 * young / (1.0 + poisson); 3],
        };
        Self { constants, axes: IDENTITY, is_isotropic: true }
    }

    /// Strongly orthotropic, with different constants everywhere and `ν12 / ν21 = E1 / E2 = 4`.
    pub fn orthotropic(axes: Tensor) -> Self {
        let constants = EngineeringConstants {
            young: [40e9, 10e9, 16e9],
            poisson: [0.25, 0.1, 0.35],
            shear: [3e9, 7e9, 5e9],
        };
        Self { constants, axes, is_isotropic: false }
    }

    /// The same material for the library.
    pub fn elasticity(&self) -> Elasticity {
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

    /// Strain under a stress, without thermal expansion.
    pub fn strain(&self, stress: Tensor) -> Tensor {
        let stress = turned(transposed(self.axes), stress);
        let normal = apply(self.compliance(), [0, 1, 2].map(|i| stress[i][i]));
        let strain =
            tensor(
                |i, j| if i == j { normal[i] } else { stress[i][j] / self.twice_shear(i.min(j), i.max(j)) },
            );
        turned(self.axes, strain)
    }

    /// Inverse of [`strain`](Self::strain), with Cramer's rule for the normal stresses.
    pub fn stress(&self, strain: Tensor) -> Tensor {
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
    pub fn body_force(&self, second: [Tensor; 3]) -> Vector {
        let by_axis =
            [0, 1, 2].map(|j| self.stress(symmetric(tensor(|k, l| second[k][l][j]))).map(|row| row[j]));
        scaled(-1.0, sum(by_axis))
    }
}

/// One isotropic and one orthotropic material, for tests of both.
pub fn materials() -> [(&'static str, Material); 2] {
    [("isotropic", Material::isotropic(70e9, 0.33)), ("orthotropic", Material::orthotropic(material_axes()))]
}

/// Map with the given names.
pub fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

/// Support along independent directions.
pub fn along(directions: &[Vector]) -> Support {
    Support::along(directions).expect("independent directions")
}

/// The node at the position `x`.
pub fn node_at(nodes: &[Vector], x: Vector) -> usize {
    let distance = |n: usize| length(difference(nodes[n], x));
    let nearest = (0..nodes.len()).min_by(|&a, &b| distance(a).total_cmp(&distance(b))).expect("nodes");
    assert!(distance(nearest) < 1e-12, "no node at {x:?}");
    nearest
}

/// Adds the node at the position `x` as a node set.
pub fn add_node(mesh: &mut MeshData, name: &str, x: Vector) {
    let node = node_at(&mesh.nodes, x);
    mesh.node_sets.push((name.to_owned(), vec![node]));
}

/// Positions of the four stress points in every element, which may be curved.
pub fn stress_points(mesh: &Mesh) -> Vec<[Vector; 4]> {
    (0..mesh.elements().len())
        .map(|e| {
            let nodes = mesh.elements().nodes(e);
            std::array::from_fn(|p| {
                let xi = TET_4.points[p].xi;
                let shape = match mesh.elements() {
                    Elements::Tet4(_) => Tet4::values(xi).to_vec(),
                    Elements::Tet10(_) => Tet10::values(xi).to_vec(),
                };
                sum(shape.into_iter().zip(nodes).map(|(share, &n)| scaled(share, mesh.nodes()[n])))
            })
        })
        .collect()
}

/// Values at the four corners of an element of the function that is linear in the reference coordinates and has the given values at the stress points.
///
/// With the barycentric coordinate b at one corner and a at the other three, `s_i = a Σ V + (b - a) V_i` and `Σ s = Σ V` give the values
/// `V_i = (s_i - a Σ s) / (b - a)` at the corners.
pub fn corner_values(stress: &[[f64; 6]; 4]) -> [[f64; 6]; 4] {
    let a = TET_4.points[0].xi[0];
    let b = 1.0 - 3.0 * a;
    let total: [f64; 6] = std::array::from_fn(|c| stress.iter().map(|s| s[c]).sum());
    stress.map(|s| std::array::from_fn(|c| (s[c] - a * total[c]) / (b - a)))
}

/// Largest difference of the displacements at the nodes, relative to the largest displacement.
pub fn displacement_error(mesh: &Mesh, found: &[Vector], exact: VectorField<'_>) -> f64 {
    assert_eq!(found.len(), mesh.nodes().len(), "one value per node");
    let expected: Vec<_> = mesh.nodes().iter().map(|&x| exact(x)).collect();
    largest(found.iter().zip(&expected).map(|(&a, &b)| difference(a, b))) / largest(expected)
}

/// Largest component of the stress error at the stress points, in Pa, and the largest component of the exact stress.
pub fn stress_error(mesh: &Mesh, found: &[[[f64; 6]; 4]], exact: TensorField<'_>) -> (f64, f64) {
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

/// Checks a force in N relative to `scale`.
#[track_caller]
pub fn assert_force(found: Vector, expected: Vector, scale: f64, case: &str) {
    assert_force_within(SOLVER_PRECISION, found, expected, scale, case);
}

/// Checks a force in N, whose error may be `limit` times `scale`.
#[track_caller]
pub fn assert_force_within(limit: f64, found: Vector, expected: Vector, scale: f64, case: &str) {
    let error = length(difference(found, expected)) / scale;
    assert!(error <= limit, "{case}: {found:?} N instead of {expected:?} N, error {error:e}");
}

/// Checks that all forces are in balance, relative to `scale` in N.
#[track_caller]
pub fn assert_balanced(found: &Displacement, scale: f64, case: &str) {
    assert_balanced_within(SOLVER_PRECISION, found, scale, case);
}

/// Checks that the sum of all forces is at most `limit` times `scale` in N.
#[track_caller]
pub fn assert_balanced_within(limit: f64, found: &Displacement, scale: f64, case: &str) {
    assert_force_within(limit, found.forces.imbalance(), [0.0; 3], scale, &format!("{case}: imbalance"));
    assert!(found.backward_error <= MAX_BACKWARD_ERROR, "{case}: {:e}", found.backward_error);
}

/// Corners of the block that prevent rigid motion with six conditions.
pub fn corner_supports() -> Vec<(&'static str, Vec<Vector>)> {
    let [x, y, z] = IDENTITY;
    vec![("origin", vec![x, y, z]), ("corner_x", vec![y, z]), ("corner_y", vec![z])]
}

/// Block with the node sets of [`corner_supports`].
pub fn block_with_corners(degree: Degree, size: Vector, cells: [usize; 3], distortion: f64) -> MeshData {
    let mut data = block(degree, size, cells, distortion);
    add_node(&mut data, "origin", [0.0; 3]);
    add_node(&mut data, "corner_x", [size[0], 0.0, 0.0]);
    add_node(&mut data, "corner_y", [0.0, size[1], 0.0]);
    data
}

/// Manufactured field `u_k = A_k s_k0 s_k1 s_k2` with `s_kd = sin(a_kd x_d + φ_kd)` and `c_kd = cos(a_kd x_d + φ_kd)`:
///
/// ```text
/// ∂u_k/∂x_l       =  A_k a_kl c_kl s_km s_kn                (l, m, n different)
/// ∂²u_k/∂x_l²     = -A_k a_kl² s_k0 s_k1 s_k2
/// ∂²u_k/∂x_l∂x_j  =  A_k a_kl a_kj c_kl c_kj s_kn           (l, j, n different)
/// ```
///
/// All waves and phases differ, so that no symmetry hides an exchange of components. The volume force follows from the second derivatives
/// ([`Material::body_force`](Material::body_force)).
pub mod manufactured {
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

    /// Derivative of the component k along each axis in `derivatives`, at most two.
    pub fn derivative(x: Vector, k: usize, derivatives: &[usize]) -> f64 {
        term(&waves(x), k, derivatives)
    }

    /// The same for the field without the factor `s_kk` in the component k. This component then does not change along its own axis, so that the field
    /// preserves volume.
    pub fn isochoric(x: Vector, k: usize, derivatives: &[usize]) -> f64 {
        if derivatives.contains(&k) {
            return 0.0;
        }
        let mut waves = waves(x);
        waves[k][k] = (1.0, 0.0);
        term(&waves, k, derivatives)
    }

    /// The field in m.
    pub fn displacement(x: Vector) -> Vector {
        let waves = waves(x);
        std::array::from_fn(|k| term(&waves, k, &[]))
    }

    /// Its stress in Pa.
    pub fn stress(material: &Material, x: Vector) -> Tensor {
        let waves = waves(x);
        material.stress(symmetric(tensor(|k, l| term(&waves, k, &[l]))))
    }

    /// Volume force in N/m³ that keeps it in equilibrium.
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

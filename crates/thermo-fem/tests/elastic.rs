//! Elasticity tensors against the definitions of the engineering constants, displacements, stresses and forces of one or
//! two elements calculated by hand, and invalid input.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{
    Displacement, ElasticError, ElasticLoads, ElasticModel, Elastostatics, ForceBalance, Formulation,
    Support, VectorValue,
};
use thermo_fem::linsolve::{Analysis, Factorization, LinearSolver, SolveError, SparseCholesky, Structure};
use thermo_fem::material::{Elasticity, EngineeringConstants, Expansion, MaterialError, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;

type Vector = [f64; 3];
type Tensor = [Vector; 3];
type Voigt = [f64; 6];

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const TOLERANCE: f64 = 1e-10;
/// Round-off of some hundred products, relative to the largest term: no system of equations is solved.
const ROUNDING: f64 = 1e-12;

/// Tensor components in Voigt order: xx, yy, zz, yz, xz, xy.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn times(matrix: &[Voigt; 6], vector: Voigt) -> Voigt {
    matrix.map(|row| row.iter().zip(vector).map(|(d, v)| d * v).sum())
}

#[track_caller]
fn assert_near<const N: usize>(found: [f64; N], expected: [f64; N], limit: f64, case: &str) {
    let is_near = found.iter().zip(expected).all(|(a, b)| (a - b).abs() <= limit);
    assert!(is_near, "{case}: {found:?} instead of {expected:?}, limit {limit:e}");
}

// Elasticity tensors.

/// Constants of a strongly orthotropic material, all different. `ν21 = ν12 E2 / E1 = 0.0875` is a quarter of `ν12`, so
/// that exchanged Poisson ratios show.
const CONSTANTS: EngineeringConstants =
    EngineeringConstants { young: [40e9, 10e9, 16e9], poisson: [0.25, 0.1, 0.35], shear: [3e9, 7e9, 5e9] };

/// Rotation by 150.07 degrees about (2, 3, 1), from the quaternion (1; 2, 3, 1) of squared norm 15. It is not
/// symmetric, so that its transpose, the opposite rotation, gives another tensor.
fn rotation() -> Tensor {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

fn turned() -> Orientation {
    Orientation::from_matrix(rotation()).expect("a rotation")
}

/// Elasticity matrix in GPa of [`CONSTANTS`] in the axes [`rotation`]. Calculated outside this project in rational numbers:
/// inverse of the compliance of the three normal strains, then `C_ijkl = R_ip R_jq R_kr R_ls C_pqrs`. With the transposed
/// rotation, the first entry would be 12.548.
const TURNED: [Voigt; 6] = [
    [
        13.819048697743908,
        6.306569368261519,
        6.475032387856038,
        0.16317999665604152,
        -1.2400649375165176,
        -1.9915192897863643,
    ],
    [
        6.306569368261519,
        35.37421970238769,
        4.654825705332535,
        -3.2808166507558965,
        1.4028944010269189,
        -7.330970643280531,
    ],
    [
        6.475032387856038,
        4.654825705332535,
        13.26895749828757,
        -1.0219682194499728,
        -1.521986785970476,
        0.7792153347464255,
    ],
    [
        0.16317999665604152,
        -3.2808166507558965,
        -1.0219682194499728,
        6.212953951534176,
        -0.6074357986936988,
        0.14932418598881392,
    ],
    [
        -1.2400649375165176,
        1.4028944010269189,
        -1.521986785970476,
        -0.6074357986936988,
        5.284501831086948,
        -0.7979461622682825,
    ],
    [
        -1.9915192897863643,
        -7.330970643280531,
        0.7792153347464255,
        0.14932418598881392,
        -0.7979461622682825,
        8.07746010172106,
    ],
];

#[track_caller]
fn assert_matrix(found: [Voigt; 6], expected: [Voigt; 6], case: &str) {
    let largest = expected.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
    for (i, (row, expected)) in found.into_iter().zip(expected).enumerate() {
        assert_near(row, expected, ROUNDING * largest, &format!("{case}, row {i}"));
    }
}

/// Lamé's form `σ = λ tr(ε) I + 2 μ ε` with `μ = E / (2 (1 + ν))` and `λ = E ν / ((1 + ν) (1 - 2 ν))`. The constants are
/// chosen so that both are integers in GPa. The shear entries are μ and not 2 μ, because the strain is `γ = 2 ε`.
#[test]
fn isotropic_elasticity_has_the_lame_constants() {
    for (young, poisson, lambda, mu) in
        [(78e9, 0.3, 45e9, 30e9), (90e9, -0.25, -20e9, 60e9), (70e9, 0.0, 0.0, 35e9)]
    {
        let expected = std::array::from_fn(|i| {
            std::array::from_fn(|j| match (i < 3, j < 3) {
                (true, true) => lambda + if i == j { 2.0 * mu } else { 0.0 },
                (false, false) if i == j => mu,
                _ => 0.0,
            })
        });
        let found = Elasticity::isotropic(young, poisson).expect("valid").matrix(300.0).expect("constant");
        assert_matrix(found, expected, &format!("E = {young:e}, ν = {poisson}"));
    }
}

/// Six tests of a material in its own axes: a unit stress in one component, and the strain that defines the constants.
/// `ν_ij` is the contraction along j under stress along i. A stress of 1 Pa along axis 1 gives the strains
/// `(1, -ν12, -ν13) / E1`; along axis 2, `(-ν21, 1, -ν23) / E2`; along axis 3, `(-ν31, -ν32, 1) / E3`, with
/// `ν_ji = ν_ij E_j / E_i`. A shear stress of 1 Pa gives `γ = 1 / G`, which is twice the tensor component.
fn material_tests() -> [(Tensor, Tensor); 6] {
    let EngineeringConstants { young: [e1, e2, e3], poisson: [n23, n13, n12], shear: [g23, g13, g12] } =
        CONSTANTS;
    let [n21, n31, n32] = [n12 * e2 / e1, n13 * e3 / e1, n23 * e3 / e2];
    let normal = |axis: usize, strain: Vector| {
        let mut tensors = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
        tensors.0[axis][axis] = 1.0;
        (0..3).for_each(|i| tensors.1[i][i] = strain[i]);
        tensors
    };
    let shear = |(i, j): (usize, usize), modulus: f64| {
        let mut tensors = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
        for (i, j) in [(i, j), (j, i)] {
            tensors.0[i][j] = 1.0;
            tensors.1[i][j] = 0.5 / modulus;
        }
        tensors
    };
    [
        normal(0, [1.0 / e1, -n12 / e1, -n13 / e1]),
        normal(1, [-n21 / e2, 1.0 / e2, -n23 / e2]),
        normal(2, [-n31 / e3, -n32 / e3, 1.0 / e3]),
        shear((1, 2), g23),
        shear((0, 2), g13),
        shear((0, 1), g12),
    ]
}

/// `R t Rᵀ`: components in global axes of a tensor given in axes that are the columns of `R`.
fn turn(r: Tensor, t: Tensor) -> Tensor {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..9).map(|k| r[i][k / 3] * t[k / 3][k % 3] * r[j][k % 3]).sum())
    })
}

/// Both tensors of each test are turned to global axes component by component, and only then written in Voigt order, with
/// doubled shear strain. The six tests are independent, so they determine all 36 entries of the matrix.
#[test]
fn orthotropic_elasticity_follows_the_engineering_constants() {
    const IDENTITY: Tensor = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (r, orientation) in [(IDENTITY, Orientation::GLOBAL), (rotation(), turned())] {
        let matrix = Elasticity::orthotropic(&CONSTANTS, &orientation)
            .expect("valid")
            .matrix(300.0)
            .expect("constant");
        for (test, (stress, strain)) in material_tests().into_iter().enumerate() {
            let (stress, strain) = (turn(r, stress), turn(r, strain));
            let strain = std::array::from_fn(|k| {
                let (i, j) = VOIGT[k];
                if k < 3 { strain[i][j] } else { 2.0 * strain[i][j] }
            });
            // The products are at most 42 GPa / 3 GPa = 14 Pa.
            assert_near(
                times(&matrix, strain),
                VOIGT.map(|(i, j)| stress[i][j]),
                14.0 * ROUNDING,
                &format!("test {test}, axes {r:?}"),
            );
        }
        let transposed = std::array::from_fn(|i| std::array::from_fn(|j| matrix[j][i]));
        assert_matrix(matrix, transposed, "symmetry");
    }
    let matrix =
        Elasticity::orthotropic(&CONSTANTS, &turned()).expect("valid").matrix(300.0).expect("constant");
    assert_matrix(matrix, TURNED.map(|row| row.map(|v| 1e9 * v)), "turned");
}

/// With equal constants and `G = E / (2 (1 + ν))`, directions have no meaning.
#[test]
fn isotropic_constants_make_orthotropic_elasticity_isotropic() {
    for (young, poisson) in [(78e9, 0.3), (90e9, -0.25), (2.4e9, 0.45)] {
        let constants = EngineeringConstants {
            young: [young; 3],
            poisson: [poisson; 3],
            shear: [0.5 * young / (1.0 + poisson); 3],
        };
        let expected = Elasticity::isotropic(young, poisson).expect("valid").matrix(300.0).expect("constant");
        for orientation in [Orientation::GLOBAL, turned()] {
            let found = Elasticity::orthotropic(&constants, &orientation)
                .expect("valid")
                .matrix(300.0)
                .expect("constant");
            assert_matrix(found, expected, &format!("ν = {poisson}, {orientation:?}"));
        }
    }
}

#[track_caller]
fn assert_not_positive(result: Result<Elasticity, MaterialError>, bad: f64) {
    match result {
        Err(MaterialError::NotPositive { value, .. }) => assert_eq!(value.to_bits(), bad.to_bits()),
        other => panic!("{other:?} for {bad}"),
    }
}

const NOT_POSITIVE: [f64; 6] = [0.0, -0.0, -3e9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// The energy of a change of shape is proportional to `E / (1 + ν)`, that of a change of volume to `E / (1 - 2 ν)`. Both are
/// positive only for -1 < ν < 1/2.
#[test]
fn impossible_isotropic_constants_are_rejected() {
    for bad in NOT_POSITIVE {
        assert_not_positive(Elasticity::isotropic(bad, 0.3), bad);
    }
    for poisson in [-0.999, 0.4999] {
        assert!(Elasticity::isotropic(70e9, poisson).is_ok(), "{poisson}");
    }
    for poisson in [0.5, 0.501, 0.7, 1.2, -1.0, -1.001, -3.0] {
        let result = Elasticity::isotropic(70e9, poisson);
        assert!(matches!(result, Err(MaterialError::Unstable(_))), "ν = {poisson}: {result:?}");
    }
    for poisson in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Elasticity::isotropic(70e9, poisson).is_err(), "{poisson}");
    }
}

/// Lamé's form with `λ = K - 2 μ / 3` and `μ = 3 K E / (9 K - E)`. In the first cases λ and μ are integers in GPa. In the others K is up to a million times μ = 1 MPa, where
/// Poisson's ratio would have to be given with 13 digits for 7 correct ones of K.
#[test]
fn bulk_modulus_and_youngs_modulus_give_the_lame_constants() {
    let nearly = |bulk: f64| (9.0 * bulk * 1e6 / (3.0 * bulk + 1e6), bulk, bulk - 2e6 / 3.0, 1e6);
    let cases = [
        (78e9, 65e9, 45e9, 30e9),
        (90e9, 20e9, -20e9, 60e9),
        (70e9, 70e9 / 3.0, 0.0, 35e9),
        nearly(1e9),
        nearly(1e12),
    ];
    for (young, bulk, lambda, mu) in cases {
        let found =
            Elasticity::from_bulk_modulus(young, bulk).expect("valid").matrix(300.0).expect("constant");
        for (i, row) in found.into_iter().enumerate() {
            for (j, found) in row.into_iter().enumerate() {
                let (expected, scale) = match (i < 3, j < 3) {
                    (true, true) => (lambda + if i == j { 2.0 * mu } else { 0.0 }, bulk),
                    (false, false) if i == j => (mu, mu),
                    _ => (0.0, mu),
                };
                let limit = ROUNDING * scale;
                assert!(
                    (found - expected).abs() <= limit,
                    "K = {bulk:e}, entry {i}, {j}: {found} not {expected}"
                );
            }
        }
    }
    let by_poisson = Elasticity::isotropic(78e9, 0.3).expect("valid").matrix(300.0).expect("constant");
    assert_matrix(
        Elasticity::from_bulk_modulus(78e9, 65e9).expect("valid").matrix(300.0).expect("constant"),
        by_poisson,
        "both ways",
    );
}

/// `μ = 3 K E / (9 K - E)` is positive only for K above E/9, where Poisson's ratio reaches -1. There is no upper limit but infinity.
#[test]
fn impossible_bulk_moduli_are_rejected() {
    for bad in NOT_POSITIVE {
        assert_not_positive(Elasticity::from_bulk_modulus(bad, 1e9), bad);
        assert_not_positive(Elasticity::from_bulk_modulus(1e9, bad), bad);
    }
    for (bulk, is_possible) in [(1e9, false), (0.999e9, false), (1.001e9, true), (1e18, true)] {
        let result = Elasticity::from_bulk_modulus(9e9, bulk);
        let is_right =
            if is_possible { result.is_ok() } else { matches!(result, Err(MaterialError::Unstable(_))) };
        assert!(is_right, "K = {bulk:e}: {result:?}");
    }
}

/// The compliance of the normal strains, scaled to a unit diagonal, is `[1 -a -b; -a 1 -c; -b -c 1]` with
/// `a = ν12 √(E2 / E1)`, `b = ν13 √(E3 / E1)` and `c = ν23 √(E3 / E2)`. It is positive definite if and only if `|a|`, `|b|`
/// and `|c|` are below 1 and the determinant `1 - a² - b² - c² - 2 a b c` is positive.
#[test]
fn impossible_orthotropic_constants_are_rejected() {
    for orientation in [Orientation::GLOBAL, turned()] {
        for bad in NOT_POSITIVE {
            for position in 0..3 {
                let mut constants = CONSTANTS;
                constants.young[position] = bad;
                assert_not_positive(Elasticity::orthotropic(&constants, &orientation), bad);
                let mut constants = CONSTANTS;
                constants.shear[position] = bad;
                assert_not_positive(Elasticity::orthotropic(&constants, &orientation), bad);
            }
        }
        for position in 0..3 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut constants = CONSTANTS;
                constants.poisson[position] = bad;
                assert!(Elasticity::orthotropic(&constants, &orientation).is_err(), "{bad}");
            }
        }
        for (young, poisson, is_possible, reason) in [
            // Ratios above 1/2 and even above 1 are possible if the stress acts along the stiffer axis.
            ([40e9, 10e9, 10e9], [0.0, 0.0, 1.9], true, "a = 0.95"),
            ([40e9, 10e9, 10e9], [0.0, 0.0, 2.1], false, "a = 1.05"),
            ([10e9, 40e9, 10e9], [0.0, 0.0, 0.45], true, "a = 0.9"),
            ([10e9, 40e9, 10e9], [0.0, 0.0, 0.55], false, "a = 1.1"),
            ([10e9, 10e9, 40e9], [0.0, 0.45, 0.0], true, "b = 0.9"),
            ([10e9, 10e9, 40e9], [0.0, 0.55, 0.0], false, "b = 1.1"),
            ([10e9, 40e9, 10e9], [1.9, 0.0, 0.0], true, "c = 0.95"),
            ([10e9, 40e9, 10e9], [2.1, 0.0, 0.0], false, "c = 1.05"),
            ([10e9, 10e9, 10e9], [0.0, 0.0, -1.05], false, "a = -1.05"),
            // Every pair is possible here, but not always all three together.
            ([10e9; 3], [0.499; 3], true, "determinant 0.0045"),
            ([10e9; 3], [0.501; 3], false, "determinant -0.0045"),
            ([10e9; 3], [0.6, 0.6, 0.6], false, "determinant -0.512"),
            ([10e9; 3], [-0.6, 0.6, 0.6], true, "determinant 0.352"),
            ([10e9; 3], [0.6, -0.6, -0.6], false, "determinant -0.512"),
            ([10e9; 3], [-0.6, -0.6, -0.6], true, "determinant 0.352"),
            ([40e9, 10e9, 10e9], [0.6, 1.2, 1.2], false, "a = b = c = 0.6"),
        ] {
            let constants = EngineeringConstants { young, poisson, shear: [4e9; 3] };
            let result = Elasticity::orthotropic(&constants, &orientation);
            let is_right =
                if is_possible { result.is_ok() } else { matches!(result, Err(MaterialError::Unstable(_))) };
            assert!(is_right, "{young:?}, {poisson:?}, {reason}: {result:?}");
        }
    }
}

// One or two elements.

/// The reference tetrahedron of 1/6 m³. `bottom` is its face at z = 0 (nodes 0, 1, 2), `front` at y = 0 (0, 1, 3), `side` at
/// x = 0 (0, 2, 3), each of 1/2 m²; `slope` is the fourth face. `top` is node 3.
fn one_element() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![10, 20, 30, 40],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            surface("bottom", [0, 1, 2]),
            surface("front", [0, 1, 3]),
            surface("side", [0, 2, 3]),
            surface("slope", [1, 2, 3]),
        ],
        node_sets: ["top", "a", "b", "c"].map(|name| (name.to_owned(), vec![3])).to_vec(),
    }
}

/// The same element with mid-edge nodes. `all` is its whole surface and `bottom` the face at z = 0. The node set `warm` is the middle of the first edge, and `others` has the other nodes.
fn one_quadratic_element() -> MeshData {
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let edges = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    let middle = |[i, j]: [usize; 2]| std::array::from_fn(|d| 0.5 * (corners[i][d] + corners[j][d]));
    let faces = vec![[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6]];
    MeshData {
        nodes: corners.into_iter().chain(edges.map(middle)).collect(),
        node_tags: (1..=10).collect(),
        elements: Elements::Tet10(vec![std::array::from_fn(|n| n)]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            ("bottom".into(), Triangles::Tri6(faces[..1].to_vec())),
            ("all".into(), Triangles::Tri6(faces)),
        ],
        node_sets: vec![("warm".into(), vec![4]), ("others".into(), vec![0, 1, 2, 3, 5, 6, 7, 8, 9])],
    }
}

/// λ = 45 GPa and μ = 30 GPa.
fn isotropic() -> Elasticity {
    Elasticity::isotropic(78e9, 0.3).expect("valid")
}

fn body(supports: impl IntoIterator<Item = (&'static str, Support)>) -> ElasticModel {
    ElasticModel {
        elasticities: named([("body", isotropic())]),
        densities: named([("body", 2400.0)]),
        supports: named(supports),
        ..Default::default()
    }
}

fn along<const N: usize>(directions: [Vector; N]) -> Support {
    Support::along(&directions).expect("independent directions")
}

fn solve(mesh: &Mesh, model: &ElasticModel, loads: &ElasticLoads<'_>) -> Result<Displacement, ElasticError> {
    Elastostatics::new(mesh, model, &SparseCholesky)?.solve(loads)
}

fn model_error(mesh: &Mesh, model: &ElasticModel) -> ElasticError {
    Elastostatics::new(mesh, model, &SparseCholesky).expect_err("invalid model")
}

/// Largest component of the forces in a balance, as the scale of their errors.
fn largest_force(forces: &ForceBalance) -> f64 {
    let ForceBalance { supports, pressures, tractions, forces, body_forces, gravity, .. } = forces;
    let all = [supports, pressures, tractions, forces, body_forces, gravity];
    all.into_iter().flat_map(|f| f.values()).flatten().fold(0.0, |max: f64, v| max.max(v.abs()))
}

#[track_caller]
fn assert_forces<const N: usize>(
    found: &BTreeMap<String, Vector>,
    expected: [(&'static str, Vector); N],
    scale: f64,
    case: &str,
) {
    assert_eq!(found.keys().collect::<Vec<_>>(), named(expected).keys().collect::<Vec<_>>(), "{case}");
    for (name, force) in expected {
        assert_near(found[name], force, TOLERANCE * scale, &format!("{case} `{name}`"));
    }
}

#[track_caller]
fn assert_balanced(found: &Displacement, case: &str) {
    let scale = largest_force(&found.forces);
    assert_near(found.forces.imbalance(), [0.0; 3], TOLERANCE * scale, &format!("{case}: imbalance"));
}

/// All five kinds of load on one linear element with E = 78 GPa and ν = 0.3, held at the bottom.
///
/// Only node 3 moves, by (u, v, w), and its shape function is z. The strains are `ε_zz = w`, `γ_yz = v` and `γ_xz = u`, so
/// the stresses are `σ_xx = σ_yy = λ w`, `σ_zz = (λ + 2 μ) w`, `σ_yz = μ v` and `σ_xz = μ u`. Three times the element volume
/// is the area 1/2 m², and the nodal force `V σ·∇z = (σ_xz, σ_yz, σ_zz) / 6` gives the stiffnesses 5, 5 and 17.5 GN/m.
///
/// | Load | Resultant in N | Share of node 3 |
/// |---|---|---|
/// | (1000, -2000, 6450) N at the node | the same | 1 |
/// | 12 kPa on `slope`, area vector (1, 1, 1) / 2 m² | -6000 (1, 1, 1) | 1/3 |
/// | (600, 1200, -1800) Pa on `side` | (300, 600, -900) | 1/3 |
/// | (2400, -4800, 7200) N/m³ | (400, -800, 1200) | 1/4 |
/// | gravity (0.5, -1, -9.5) m/s² on 400 kg | (200, -400, -3800) | 1/4 |
///
/// Node 3 gets (-750, -4100, 3500) N and moves by (-0.15, -0.82, 0.2) µm. All loads together are (-4100, -8600, -3050) N.
#[test]
fn one_linear_element_by_hand() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let loads = ElasticLoads {
        displacements: BTreeMap::new(),
        forces: named([("top", VectorValue::Uniform([1000.0, -2000.0, 6450.0]))]),
        pressures: named([("slope", Value::Uniform(12e3))]),
        tractions: named([("side", VectorValue::Uniform([600.0, 1200.0, -1800.0]))]),
        body_forces: named([("body", VectorValue::Uniform([2400.0, -4800.0, 7200.0]))]),
        gravity: Some([0.5, -1.0, -9.5]),
        ..Default::default()
    };
    let model = body([("bottom", Support::fixed())]);
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    assert_eq!(found.values[..3], [[0.0; 3]; 3], "prescribed values are kept as they are");
    assert_near(found.values[3], [-0.15e-6, -0.82e-6, 0.2e-6], TOLERANCE * 0.82e-6, "displacement");

    let stresses = problem.stresses(&found, None).expect("a value per node");
    assert_eq!(stresses.len(), 1);
    for stress in stresses[0] {
        assert_near(stress, [9e3, 9e3, 21e3, -24.6e3, -4.5e3, 0.0], TOLERANCE * 24.6e3, "stress");
    }

    let forces = &found.forces;
    assert_forces(&forces.forces, [("top", [1000.0, -2000.0, 6450.0])], 1e4, "force");
    assert_forces(&forces.pressures, [("slope", [-6000.0; 3])], 1e4, "pressure");
    assert_forces(&forces.tractions, [("side", [300.0, 600.0, -900.0])], 1e4, "traction");
    assert_forces(&forces.body_forces, [("body", [400.0, -800.0, 1200.0])], 1e4, "volume force");
    assert_forces(&forces.gravity, [("body", [200.0, -400.0, -3800.0])], 1e4, "gravity");
    assert_forces(&forces.supports, [("bottom", [4100.0, 8600.0, 3050.0])], 1e4, "support");
    assert_balanced(&found, "all loads");

    // Loads on the supported surface move nothing: 20 kPa push the bottom up with 10 kN, and the traction adds
    // (400, 100, 0) N. The support carries both.
    let mut more = loads.clone();
    more.pressures.insert("bottom".into(), Value::Uniform(20e3));
    more.tractions.insert("bottom".into(), VectorValue::Uniform([800.0, 200.0, 0.0]));
    let more = problem.solve(&more).expect("valid loads");
    assert_near(more.values[3], found.values[3], TOLERANCE * 0.82e-6, "displacement");
    assert_near(more.forces.pressures["bottom"], [0.0, 0.0, 1e4], TOLERANCE * 1e4, "pressure");
    assert_near(more.forces.tractions["bottom"], [400.0, 100.0, 0.0], TOLERANCE * 1e4, "traction");
    assert_near(more.forces.supports["bottom"], [3700.0, 8500.0, -6950.0], TOLERANCE * 1e4, "support");
    assert_balanced(&more, "loads on the support");
}

/// Every node is held, so that nothing is left to solve. The displacement is `u = G x` with the gradient, in 10⁻⁶,
///
/// ```text
/// G = [1 2 -3; 4 -2 5; -1 6 3],   ε = (1, -2, 3),   γ_yz = 5 + 6 = 11,   γ_xz = -3 - 1 = -4,   γ_xy = 2 + 4 = 6 .
/// ```
///
/// With λ tr(ε) = 90 kPa and 2 μ = 60 GPa, the stress of the isotropic element is (150, -30, 270, 330, -120, 180) kPa. The
/// orthotropic one has the product of [`TURNED`] and the strain. `V σ·∇z = (σ_xz, σ_yz, σ_zz) / 6` holds node 3, and the
/// opposite force the bottom.
#[test]
fn all_nodes_can_be_prescribed() {
    const STRAIN: Voigt = [1e-6, -2e-6, 3e-6, 11e-6, -4e-6, 6e-6];
    let field = |[x, y, z]: Vector| {
        [x + 2.0 * y - 3.0 * z, 4.0 * x - 2.0 * y + 5.0 * z, -x + 6.0 * y + 3.0 * z].map(|u| 1e-6 * u)
    };
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let orthotropic = Elasticity::orthotropic(&CONSTANTS, &turned()).expect("valid");
    for (elasticity, stress) in [
        (isotropic(), [150e3, -30e3, 270e3, 330e3, -120e3, 180e3]),
        (orthotropic, times(&TURNED, STRAIN).map(|s| 1e9 * s)),
    ] {
        let mut model = body([("bottom", Support::fixed()), ("top", Support::fixed())]);
        model.elasticities.insert("body".into(), elasticity);
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let displacements = named(["bottom", "top"].map(|name| (name, VectorValue::Function(&field))));
        let found =
            problem.solve(&ElasticLoads { displacements, ..Default::default() }).expect("valid loads");
        for (value, &x) in found.values.iter().zip(mesh.nodes()) {
            assert_near(*value, field(x), ROUNDING * 6e-6, "displacement");
        }
        for found in problem.stresses(&found, None).expect("a value per node")[0] {
            assert_near(found, stress, ROUNDING * 330e3, "stress");
        }
        let [_, _, zz, yz, xz, _] = stress;
        let force = [xz, yz, zz].map(|s| s / 6.0);
        let expected = [("bottom", force.map(|f| -f)), ("top", force)];
        assert_forces(&found.forces.supports, expected, 55e3, "supports");
        assert_balanced(&found, "all nodes prescribed");
    }
}

/// Stiffness of node 3 in N/m if the bottom is held, see [`one_linear_element_by_hand`].
const STIFFNESS: Vector = [5e9, 5e9, 17.5e9];

/// Node 3 is held along d = (2, -1, 2) / 3 only. For the displacement u = (2, -1, 0.8) µm, the element needs the force
/// `K u = (10, -5, 14)` kN. The support can give 9 kN along d, or (6, -3, 6) kN, if the load is the rest, (4, -2, 8) kN. So the
/// displacement to prescribe is `u·d = 2.2` µm.
///
/// The prescribed vector also has a component at right angles to d, (1, 2, 0) µm, which must not matter. The length and the sign of
/// the direction must not matter either.
#[test]
fn a_node_held_along_an_oblique_direction_slides_at_right_angles() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let prescribed = [2.0 * 2.2e-6 / 3.0 + 1e-6, -2.2e-6 / 3.0 + 2e-6, 2.0 * 2.2e-6 / 3.0];
    for length in [1.0, -1.0, 1e-30, 1e30] {
        let direction = [2.0, -1.0, 2.0].map(|v| length * v);
        let model = body([("bottom", Support::fixed()), ("top", along([direction]))]);
        let loads = ElasticLoads {
            displacements: named([("top", VectorValue::Uniform(prescribed))]),
            forces: named([("top", VectorValue::Uniform([4e3, -2e3, 8e3]))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads).expect("valid problem");
        assert_near(found.values[3], [2e-6, -1e-6, 0.8e-6], TOLERANCE * 2e-6, "displacement");
        assert_near(found.forces.supports["top"], [6e3, -3e3, 6e3], TOLERANCE * 14e3, "support");
        assert_near(found.forces.supports["bottom"], [-10e3, 5e3, -14e3], TOLERANCE * 14e3, "bottom");
        assert_balanced(&found, "one direction");
    }
}

/// Node 3 is held along (2, -1, 2) and (0, 1, 1), which are not at right angles: their product is 1. It can move along their cross
/// product n = (-3, -2, 2). The displacement (2, -1, 0.8) µm needs (10, -5, 14) kN, of which the support gives 1 kN times the first plus
/// 0.5 kN times the second vector, (2, -0.5, 2.5) kN. The prescribed vector is this displacement plus 0.7 µm times n.
#[test]
fn a_support_holds_directions_that_are_not_at_right_angles() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let displacement = [2e-6, -1e-6, 0.8e-6];
    let prescribed = [2e-6 - 2.1e-6, -1e-6 - 1.4e-6, 0.8e-6 + 1.4e-6];
    let directions = [[2.0, -1.0, 2.0], [0.0, 1.0, 1.0]];
    for directions in [directions, [directions[1], directions[0]]] {
        let model = body([("bottom", Support::fixed()), ("top", along(directions))]);
        let loads = ElasticLoads {
            displacements: named([("top", VectorValue::Uniform(prescribed))]),
            forces: named([("top", VectorValue::Uniform([8e3, -4.5e3, 11.5e3]))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads).expect("valid problem");
        assert_near(found.values[3], displacement, TOLERANCE * 2e-6, "displacement");
        assert_near(found.forces.supports["top"], [2e3, -0.5e3, 2.5e3], TOLERANCE * 14e3, "support");
        assert_balanced(&found, "two directions");
    }
}

/// The three node sets `a`, `b` and `c` consist of node 3, which carries (3, 1, 35) kN. A support can push and pull only along its own
/// directions, and one that repeats what the ones before it hold already gets nothing.
#[test]
fn supports_that_share_a_node_share_its_force() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let diagonal = [1.0, 1.0, 0.0];
    let zero = [0.0; 3];
    // With z free, the node moves up by 35 kN / 17.5 GN/m = 2 µm.
    for (case, [a, b, c], reactions, w) in [
        (
            "different",
            [along([x]), along([z]), along([y])],
            [[-3e3, 0.0, 0.0], [0.0, 0.0, -35e3], [0.0, -1e3, 0.0]],
            0.0,
        ),
        (
            "overlapping",
            [along([x, y]), along([y, z]), along([z, x])],
            [[-3e3, -1e3, 0.0], [0.0, 0.0, -35e3], zero],
            0.0,
        ),
        (
            "repeated",
            [along([y]), along([y]), along([x, y])],
            [[0.0, -1e3, 0.0], zero, [-3e3, 0.0, 0.0]],
            2e-6,
        ),
        (
            "repeated, opposite",
            [along([x]), along([[-7.0, 0.0, 0.0]]), along([y])],
            [[-3e3, 0.0, 0.0], zero, [0.0, -1e3, 0.0]],
            2e-6,
        ),
        // (-3, -1) kN = -1 kN (1, 1) - 2 kN (1, 0), whichever comes first.
        (
            "oblique second",
            [along([x]), along([diagonal]), along([y])],
            [[-2e3, 0.0, 0.0], [-1e3, -1e3, 0.0], zero],
            2e-6,
        ),
        (
            "oblique first",
            [along([diagonal]), along([x]), along([y])],
            [[-1e3, -1e3, 0.0], [-2e3, 0.0, 0.0], zero],
            2e-6,
        ),
    ] {
        let model = body([("bottom", Support::fixed()), ("a", a), ("b", b), ("c", c)]);
        let loads = ElasticLoads {
            forces: named([("top", VectorValue::Uniform([3e3, 1e3, 35e3]))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads).expect("valid problem");
        assert_near(found.values[3], [0.0, 0.0, w], TOLERANCE * 2e-6, case);
        let [a, b, c] = reactions;
        // The bottom holds the element down with the vertical stiffness times w.
        let bottom = [0.0, 0.0, -STIFFNESS[2] * w];
        assert_forces(&found.forces.supports, [("a", a), ("b", b), ("bottom", bottom), ("c", c)], 35e3, case);
        assert_balanced(&found, case);
    }
}

/// Two names of the same nodes: each load counts. `twice` covers `side` again, and `a` the node of `top`. Node 3 gets a third of
/// (400 + 200) Pa · 1/2 m² = 100 N, and 50 + 150 N, all along x.
#[test]
fn loads_with_several_names_add() {
    let mut data = one_element();
    data.surfaces.push(("twice".into(), Triangles::Tri3(vec![[0, 2, 3]])));
    let mesh = Mesh::new(data).expect("valid mesh");
    let along_x = |value| VectorValue::Uniform([value, 0.0, 0.0]);
    let loads = ElasticLoads {
        tractions: named([("side", along_x(400.0)), ("twice", along_x(200.0))]),
        forces: named([("top", along_x(50.0)), ("a", along_x(150.0))]),
        ..Default::default()
    };
    let found = solve(&mesh, &body([("bottom", Support::fixed())]), &loads).expect("valid problem");
    assert_near(found.values[3], [300.0 / STIFFNESS[0], 0.0, 0.0], TOLERANCE * 6e-8, "displacement");
    let x = |force| [force, 0.0, 0.0];
    assert_forces(&found.forces.tractions, [("side", x(200.0)), ("twice", x(100.0))], 500.0, "tractions");
    assert_forces(&found.forces.forces, [("top", x(50.0)), ("a", x(150.0))], 500.0, "forces");
    assert_forces(&found.forces.supports, [("bottom", x(-500.0))], 500.0, "support");
}

/// Elements of 1/6 and 1/3 m³ share the face `joint` of √3/2 m² with the nodes 1, 2, 3. `origin` and `tip` are the nodes on both
/// sides of it.
fn two_elements() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(nodes));
    let node_set = |name: &str, nodes| (name.to_owned(), nodes);
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            surface("bottom", vec![[0, 1, 2]]),
            surface("front", vec![[0, 1, 3]]),
            surface("joint", vec![[1, 2, 3]]),
            surface("mixed", vec![[1, 2, 3], [0, 1, 2]]),
            surface("both", vec![[0, 1, 2]]),
        ],
        node_sets: vec![
            node_set("origin", vec![0]),
            node_set("corner", vec![1]),
            node_set("tip", vec![4]),
            node_set("both", vec![4]),
            node_set("joint_nodes", vec![1, 2, 3]),
        ],
    }
}

/// Model and loads that are valid for [`two_elements`].
fn valid_model() -> ElasticModel {
    ElasticModel {
        elasticities: named([
            ("lower", isotropic()),
            ("upper", Elasticity::isotropic(3e9, 0.4).expect("valid")),
        ]),
        densities: named([("lower", 3000.0), ("upper", 1200.0)]),
        supports: named([("bottom", Support::fixed())]),
        ..Default::default()
    }
}

fn valid_loads() -> ElasticLoads<'static> {
    ElasticLoads {
        displacements: named([("bottom", VectorValue::Uniform([1e-6, 0.0, 0.0]))]),
        pressures: named([("front", Value::Uniform(1e3))]),
        tractions: named([("joint", VectorValue::Uniform([1e3, 2e3, 3e3]))]),
        forces: named([("tip", VectorValue::Uniform([10.0, 20.0, 30.0]))]),
        body_forces: named([("upper", VectorValue::Uniform([5e3, 6e3, 7e3]))]),
        gravity: Some([0.0, 0.0, -9.81]),
        ..Default::default()
    }
}

/// A uniform traction on a linear triangle gives each of its nodes a third of the force, here `t A / 3`. It belongs to both elements
/// together and must be counted once, not once per element.
#[test]
fn traction_on_an_internal_surface_acts_once() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let traction = [6e3, -9e3, 15e3];
    let area = 0.5 * 3.0_f64.sqrt();
    let on_joint =
        ElasticLoads { tractions: named([("joint", VectorValue::Uniform(traction))]), ..Default::default() };
    let on_nodes = ElasticLoads {
        forces: named([("joint_nodes", VectorValue::Uniform(traction.map(|t| t * area / 3.0)))]),
        ..Default::default()
    };
    let [joint, nodes] =
        [on_joint, on_nodes].map(|loads| solve(&mesh, &valid_model(), &loads).expect("valid"));
    let largest = nodes.values.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
    assert!(largest > 0.0);
    for (joint, nodes) in joint.values.iter().zip(&nodes.values) {
        assert_near(*joint, *nodes, TOLERANCE * largest, "displacement");
    }
    let force = traction.map(|t| t * area);
    assert_forces(&joint.forces.tractions, [("joint", force)], 15e3, "traction");
    // The force is given for every single node, so three nodes get it three times.
    assert_forces(&nodes.forces.forces, [("joint_nodes", force)], 15e3, "nodal forces");
    assert_forces(&joint.forces.supports, [("bottom", force.map(|f| -f))], 15e3, "support");
}

/// 3000 kg/m³ · 1/6 m³ = 500 kg and 1200 kg/m³ · 1/3 m³ = 400 kg. A force on a node set may depend on the position.
#[test]
fn every_region_has_its_own_weight() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let acceleration = [1.5, -2.0, -9.8];
    let position = |x: Vector| [100.0 * x[0], 200.0 * x[1], 300.0 * x[2] + 1.0];
    let loads = ElasticLoads {
        gravity: Some(acceleration),
        forces: named([("joint_nodes", VectorValue::Function(&position))]),
        ..Default::default()
    };
    let found = solve(&mesh, &valid_model(), &loads).expect("valid problem");
    let expected = [("lower", acceleration.map(|g| 500.0 * g)), ("upper", acceleration.map(|g| 400.0 * g))];
    assert_forces(&found.forces.gravity, expected, 4900.0, "gravity");
    assert_forces(&found.forces.forces, [("joint_nodes", [100.0, 200.0, 303.0])], 4900.0, "nodal forces");
    let support = [-1350.0 - 100.0, 1800.0 - 200.0, 8820.0 - 303.0];
    assert_forces(&found.forces.supports, [("bottom", support)], 8820.0, "support");
    assert_balanced(&found, "two regions");
}

/// Every map has its own decimal digit, so that a missing or repeated one shows.
#[test]
fn balance_adds_all_forces() {
    let mut forces = ForceBalance::default();
    forces.supports = named([("a", [-1.0, 1.0, 2.0]), ("b", [3.0, 1.0, 0.0])]);
    forces.pressures = named([("a", [30.0, -20.0, 10.0])]);
    forces.tractions = named([("c", [400.0, 500.0, -600.0])]);
    forces.forces = named([("a", [7e3, -8e3, 9e3])]);
    forces.body_forces = named([("body", [2e4, 3e4, 4e4])]);
    forces.gravity = named([("body", [0.0, 0.0, -1e5]), ("other", [0.0, 5e5, -2e5])]);
    assert_eq!(forces.imbalance(), [27432.0, 522482.0, -251588.0]);
    assert_eq!(ForceBalance::default().imbalance(), [0.0; 3]);
}

/// Counts the factorizations made by [`SparseCholesky`].
#[derive(Default)]
struct Counting {
    factorizations: Arc<AtomicUsize>,
}

struct CountingAnalysis {
    inner: Box<dyn Analysis>,
    factorizations: Arc<AtomicUsize>,
}

impl LinearSolver for Counting {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        let inner = SparseCholesky.analyse(matrix, structure)?;
        Ok(Box::new(CountingAnalysis { inner, factorizations: self.factorizations.clone() }))
    }
}

impl Analysis for CountingAnalysis {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn factor_bytes(&self) -> usize {
        self.inner.factor_bytes()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        self.factorizations.fetch_add(1, Ordering::Relaxed);
        self.inner.factorize(matrix)
    }
}

/// The same factorization serves all load cases, in any order, and a case with errors leaves it usable.
#[test]
fn load_cases_share_one_factorization() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let solver = Counting::default();
    let model = valid_model();
    let problem = Elastostatics::new(&mesh, &model, &solver).expect("valid model");
    let first = problem.solve(&valid_loads()).expect("valid loads");
    let mut bad = valid_loads();
    bad.gravity = Some([f64::NAN, 0.0, 0.0]);
    assert!(problem.solve(&bad).is_err());
    let nothing = problem.solve(&ElasticLoads::default()).expect("no loads");
    assert_eq!(nothing.values, vec![[0.0; 3]; 5]);
    assert_eq!(nothing.forces.imbalance(), [0.0; 3]);
    assert_eq!(problem.solve(&valid_loads()).expect("valid loads"), first);
    assert_eq!(solver.factorizations.load(Ordering::Relaxed), 1);
}

// Invalid input.

#[test]
fn directions_of_a_support_are_independent_unit_vectors() {
    let half = 0.5_f64.sqrt();
    for (given, expected) in [
        (vec![[0.0, -3.0, 4.0]], vec![[0.0, -0.6, 0.8]]),
        // They stay oblique to each other and in the order given.
        (vec![[30.0, 0.0, 40.0], [0.0, 1e-3, 1e-3]], vec![[0.6, 0.0, 0.8], [0.0, half, half]]),
        (
            vec![[0.0, 0.0, 2.0], [0.0, 5.0, 0.0], [3.0, 3.0, 0.0]],
            vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [half, half, 0.0]],
        ),
        // Five degrees apart.
        (
            vec![[1.0, 0.0, 0.0], [5_f64.to_radians().cos(), 5_f64.to_radians().sin(), 0.0]],
            vec![[1.0, 0.0, 0.0], [5_f64.to_radians().cos(), 5_f64.to_radians().sin(), 0.0]],
        ),
    ] {
        let support = Support::along(&given).expect("independent directions");
        assert_eq!(support.directions().len(), expected.len());
        for (found, expected) in support.directions().iter().zip(expected) {
            assert_near(*found, expected, 1e-15, &format!("{given:?}"));
        }
    }
    let fixed = Support::fixed();
    for (axis, direction) in fixed.directions().iter().enumerate() {
        assert_eq!(*direction, std::array::from_fn(|d| f64::from(u8::from(d == axis))));
    }

    let x = [1.0, 0.0, 0.0];
    for bad in [
        vec![],
        vec![[0.0; 3]],
        vec![x, [0.0; 3]],
        vec![[f64::NAN, 1.0, 0.0]],
        vec![x, [0.0, f64::INFINITY, 0.0]],
        vec![x, x],
        vec![x, [-2.0, 0.0, 0.0]],
        // Parallel up to rounding: 0.1, 0.2 and 0.3 are not exactly in the ratio 1 : 2 : 3.
        vec![[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]],
        // In one plane: the third is the sum of the others, or half of it.
        vec![[1.0, 2.0, 3.0], [-3.0, 1.0, 5.0], [-2.0, 3.0, 8.0]],
        vec![[0.1, 0.2, 0.3], [-0.3, 0.1, 0.5], [-0.1, 0.15, 0.4]],
        vec![x, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
    ] {
        assert_eq!(Support::along(&bad), Err(ElasticError::Directions), "{bad:?}");
    }
}

#[track_caller]
fn assert_unknown(error: ElasticError, expected: &str) {
    match error {
        ElasticError::UnknownName { name, .. } => assert_eq!(name, expected),
        other => panic!("{expected}: {other}"),
    }
}

#[test]
fn the_model_is_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    assert!(solve(&mesh, &valid_model(), &valid_loads()).is_ok());
    let error = |change: &dyn Fn(&mut ElasticModel)| {
        let mut model = valid_model();
        change(&mut model);
        model_error(&mesh, &model)
    };
    let missing = error(&|m| {
        m.elasticities.remove("upper");
    });
    assert_eq!(missing, ElasticError::MissingElasticity("upper".into()));
    // Names of another kind of group are as unknown as misspelled ones.
    for name in ["nowhere", "bottom", "tip"] {
        assert_unknown(
            error(&|m| {
                m.elasticities.insert(name.into(), isotropic());
            }),
            name,
        );
        assert_unknown(
            error(&|m| {
                m.densities.insert(name.into(), 1000.0);
            }),
            name,
        );
    }
    for name in ["nowhere", "lower"] {
        assert_unknown(
            error(&|m| {
                m.supports.insert(name.into(), Support::fixed());
            }),
            name,
        );
    }
    let ambiguous = error(&|m| {
        m.supports.insert("both".into(), Support::fixed());
    });
    assert_eq!(ambiguous, ElasticError::AmbiguousName("both".into()));
    for bad in [0.0, -1200.0, f64::NAN, f64::INFINITY] {
        match error(&|m| {
            m.densities.insert("upper".into(), bad);
        }) {
            ElasticError::Density { name, value } => {
                assert_eq!((name.as_str(), value.to_bits()), ("upper", bad.to_bits()));
            }
            other => panic!("{bad}: {other}"),
        }
    }
}

/// Nearly incompressible elements need mid-edge nodes. Standard ones may be named for any region.
#[test]
fn formulations_are_checked() {
    let linear = Mesh::new(two_elements()).expect("valid mesh");
    let quadratic = Mesh::new(one_quadratic_element()).expect("valid mesh");
    for formulation in [Formulation::Standard, Formulation::NearlyIncompressible] {
        for (mesh, valid, names) in [
            (&linear, valid_model(), ["nowhere", "bottom", "tip"]),
            (&quadratic, body([("all", Support::fixed())]), ["nowhere", "all", "warm"]),
        ] {
            for name in names {
                let mut model = valid.clone();
                model.formulations = named([(name, formulation)]);
                let expected = ElasticError::UnknownName { kind: "region", name: name.into() };
                assert_eq!(model_error(mesh, &model), expected);
            }
        }
    }
    let with = |formulation| {
        let formulations = named([("lower", Formulation::Standard), ("upper", formulation)]);
        ElasticModel { formulations, ..valid_model() }
    };
    let expected = solve(&linear, &valid_model(), &valid_loads()).expect("valid");
    assert_eq!(solve(&linear, &with(Formulation::Standard), &valid_loads()), Ok(expected));
    let error = model_error(&linear, &with(Formulation::NearlyIncompressible));
    assert_eq!(error, ElasticError::LinearElements("upper".into()));
}

/// The surface `all` holds the element also at the centres of its faces, where its displacement is evaluated, too. Values there are checked like those at
/// the nodes, and two supports of a face must agree.
#[test]
fn prescribed_displacements_are_checked_at_the_centres_of_faces() {
    const CENTRE: f64 = 1.0 / 3.0;
    let mesh = Mesh::new(one_quadratic_element()).expect("valid mesh");
    let is_centre = |x: Vector| (x[0] - CENTRE).abs() < 1e-9 && (x[1] - CENTRE).abs() < 1e-9;
    let mut model = body([("all", Support::fixed()), ("bottom", Support::fixed())]);
    model.formulations = named([("body", Formulation::NearlyIncompressible)]);
    let run = |at_centre: f64| {
        let function =
            |x: Vector| [0.0, if is_centre(x) && x[2] < 1e-9 { at_centre } else { 1e-3 * x[0] }, 1e-4];
        let other = |x: Vector| [0.0, 1e-3 * x[0], 1e-4];
        let displacements =
            named([("bottom", VectorValue::Function(&function)), ("all", VectorValue::Function(&other))]);
        solve(&mesh, &model, &ElasticLoads { displacements, ..Default::default() })
    };
    assert!(run(1e-3 * CENTRE).is_ok());
    match run(f64::NAN) {
        Err(ElasticError::NotFinite { quantity, name, at }) => {
            assert_eq!((quantity, name.as_str()), ("displacement", "bottom"));
            assert!(is_centre(at), "{at:?}");
        }
        other => panic!("{other:?}"),
    }
    match run(2e-3) {
        Err(ElasticError::Conflict { first, second, at }) => {
            assert_eq!((first.as_str(), second.as_str()), ("all", "bottom"));
            assert!(is_centre(at), "{at:?}");
        }
        other => panic!("{other:?}"),
    }
}

/// Only gravity needs densities, and then in every region.
#[test]
fn densities_are_needed_for_gravity_only() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let mut model = valid_model();
    model.densities.remove("upper");
    let with_gravity = solve(&mesh, &model, &valid_loads());
    assert_eq!(with_gravity, Err(ElasticError::MissingDensity("upper".into())));
    let without = ElasticLoads { gravity: None, ..valid_loads() };
    assert!(solve(&mesh, &model, &without).is_ok());
}

#[test]
fn names_in_a_load_case_are_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let error = |change: &dyn Fn(&mut ElasticLoads<'static>)| {
        let mut loads = valid_loads();
        change(&mut loads);
        solve(&mesh, &valid_model(), &loads).expect_err("invalid loads")
    };
    let vector = VectorValue::Uniform([1.0, 2.0, 3.0]);
    for name in ["nowhere", "tip", "lower"] {
        assert_unknown(
            error(&|l| {
                l.pressures.insert(name.into(), Value::Uniform(1.0));
            }),
            name,
        );
        assert_unknown(
            error(&|l| {
                l.tractions.insert(name.into(), vector);
            }),
            name,
        );
    }
    for name in ["nowhere", "bottom", "lower"] {
        assert_unknown(
            error(&|l| {
                l.forces.insert(name.into(), vector);
            }),
            name,
        );
    }
    for name in ["nowhere", "bottom", "tip"] {
        assert_unknown(
            error(&|l| {
                l.body_forces.insert(name.into(), vector);
            }),
            name,
        );
    }
    // These exist in the mesh, but are not supported.
    for name in ["front", "tip"] {
        let error = error(&|l| {
            l.displacements.insert(name.into(), vector);
        });
        assert_eq!(error, ElasticError::NotSupported(name.into()));
    }
    // One internal face is enough.
    for name in ["joint", "mixed"] {
        let error = error(&|l| {
            l.pressures.insert(name.into(), Value::Uniform(1.0));
        });
        assert_eq!(error, ElasticError::InternalPressure(name.into()));
    }
}

#[test]
fn loads_must_be_finite() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = valid_model();
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let check = |loads: &ElasticLoads<'_>, expected: &str, is_bad: &dyn Fn(Vector) -> bool| match problem
        .solve(loads)
    {
        Err(ElasticError::NotFinite { name, at, .. }) => {
            assert_eq!(name, expected);
            assert!(is_bad(at), "{name}: the value at {at:?} is finite");
        }
        other => panic!("{expected}: {other:?}"),
    };
    type Quantity = for<'a, 'b> fn(&'b mut ElasticLoads<'a>) -> &'b mut BTreeMap<String, VectorValue<'a>>;
    let quantities: [(Quantity, &str); 4] = [
        (|l| &mut l.displacements, "bottom"),
        (|l| &mut l.tractions, "joint"),
        (|l| &mut l.forces, "tip"),
        (|l| &mut l.body_forces, "upper"),
    ];
    // Wrong only in a part of the surface or region, which contains a node and quadrature points.
    let is_far = |x: Vector| x[1] > 0.3 || x[2] > 0.3;
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for component in 0..3 {
            let value: Vector = std::array::from_fn(|d| if d == component { bad } else { 1.0 });
            let partly = move |x: Vector| if is_far(x) { value } else { [1.0; 3] };
            for (quantity, name) in quantities {
                let mut loads = valid_loads();
                quantity(&mut loads).insert(name.into(), VectorValue::Uniform(value));
                check(&loads, name, &|_| true);
                let mut loads = valid_loads();
                quantity(&mut loads).insert(name.into(), VectorValue::Function(&partly));
                check(&loads, name, &is_far);
            }
            let loads = ElasticLoads { gravity: Some(value), ..valid_loads() };
            let result = problem.solve(&loads);
            assert!(matches!(result, Err(ElasticError::NotFinite { .. })), "gravity {value:?}: {result:?}");
        }
        let partly = move |x: Vector| if is_far(x) { bad } else { 1.0 };
        let mut loads = valid_loads();
        loads.pressures.insert("front".into(), Value::Uniform(bad));
        check(&loads, "front", &|_| true);
        loads.pressures.insert("front".into(), Value::Function(&partly));
        check(&loads, "front", &is_far);
    }
    assert!(problem.solve(&valid_loads()).is_ok());
}

/// `bottom` and `front` share the edge between the nodes at 0 and at (1, 0, 0), which is also the node set `corner`.
#[test]
fn shared_nodes_need_equal_displacements_along_a_common_direction() {
    const X: Vector = [1.0, 0.0, 0.0];
    const Y: Vector = [0.0, 1.0, 0.0];
    const Z: Vector = [0.0, 0.0, 1.0];
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let solve = |bottom: (&[Vector], VectorValue<'_>), front: (&[Vector], Option<VectorValue<'_>>)| {
        let mut model = valid_model();
        let support = |directions| Support::along(directions).expect("independent directions");
        model.supports = named([("bottom", support(bottom.0)), ("front", support(front.0))]);
        // Holds the body where the two do not.
        model.supports.insert("tip".into(), Support::fixed());
        let mut displacements = named([("bottom", bottom.1)]);
        displacements.extend(front.1.map(|value| ("front".to_owned(), value)));
        solve(&mesh, &model, &ElasticLoads { displacements, ..Default::default() })
    };
    let uniform = VectorValue::Uniform;
    let conflict = |result: Result<Displacement, ElasticError>| match result {
        Err(ElasticError::Conflict { first, second, at }) => {
            assert_eq!((first.as_str(), second.as_str()), ("bottom", "front"));
            assert_eq!(at[1..], [0.0, 0.0], "not a shared node: {at:?}");
            at[0]
        }
        other => panic!("{other:?}"),
    };
    let millimetre = [1e-3, 0.0, 0.0];

    // Different directions never conflict. The nodes 0 and 1 follow both supports, node 2 and 3 one of them.
    let found = solve((&[X, Z], uniform([1e-3, 9.0, 2e-3])), (&[Y], Some(uniform([9.0, 3e-3, 9.0]))));
    let found = found.expect("no common direction").values;
    for shared in &found[..2] {
        assert_near(*shared, [1e-3, 3e-3, 2e-3], TOLERANCE * 3e-3, "shared node");
    }
    assert_near([found[2][0], found[2][2], found[3][1]], [1e-3, 2e-3, 3e-3], TOLERANCE * 3e-3, "others");

    // The same direction with the same value, also if it is written with another length and sign.
    assert!(solve((&[X], uniform(millimetre)), (&[[-3.0, 0.0, 0.0], Y], Some(uniform(millimetre)))).is_ok());
    conflict(solve((&[X], uniform(millimetre)), (&[X, Y], Some(uniform([2e-3, 0.0, 0.0])))));
    // A support without a value stays where it is.
    conflict(solve((&[X], uniform(millimetre)), (&[X, Y], None)));
    // Values may differ by rounding, but not by more.
    let close = |factor: f64| Some(uniform(millimetre.map(|u| u * (1.0 + factor))));
    assert!(solve((&[X], uniform(millimetre)), (&[X, Y], close(1e-14))).is_ok());
    conflict(solve((&[X], uniform(millimetre)), (&[X, Y], close(1e-6))));
    // Only at one end of the edge.
    let tilted = |x: Vector| [1e-3 * x[0], 0.0, 0.0];
    let at = conflict(solve((&[X], uniform(millimetre)), (&[X, Y], Some(VectorValue::Function(&tilted)))));
    assert_eq!(at, 0.0);

    // (3, 4, 0) lies in the plane of X and Y, which hold (1, -2) mm: 3 · 1 - 4 · 2 = -5, so -1 mm along the unit vector.
    let held = uniform([1e-3, -2e-3, 0.0]);
    let oblique: &[Vector] = &[[3.0, 4.0, 0.0]];
    assert!(solve((&[X, Y], held), (oblique, Some(uniform([-0.6e-3, -0.8e-3, 5.0])))).is_ok());
    conflict(solve((&[X, Y], held), (oblique, Some(uniform([0.6e-3, 0.8e-3, 0.0])))));
    conflict(solve((&[X, Y], held), (oblique, None)));
}

/// A mesh that is split for heat conduction gives the same displacements: its parts stay bonded. Forces on a split node set act once.
#[test]
fn parts_of_a_split_mesh_move_together() {
    let whole = Mesh::new(two_elements()).expect("valid mesh");
    let split = whole.split(&["joint"]).expect("an internal surface");
    assert_eq!(split.nodes().len(), whole.nodes().len() + 3);
    let mut model = valid_model();
    // Its nodes 0 and 1 belong to both parts.
    model.supports.insert("front".into(), along([[0.0, 1.0, 0.0]]));
    let mut loads = valid_loads();
    loads.forces.insert("joint_nodes".into(), VectorValue::Uniform([10.0, -20.0, 30.0]));
    let expected = solve(&whole, &model, &loads).expect("valid");
    let found = solve(&split, &model, &loads).expect("valid");
    let largest = expected.values.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
    for (node, tag) in split.node_tags().iter().enumerate() {
        let original = whole.node_tags().iter().position(|other| other == tag).expect("the same tags");
        assert_near(
            found.values[node],
            expected.values[original],
            TOLERANCE * largest,
            &format!("node {tag}"),
        );
    }
    for (name, force) in &expected.forces.supports {
        assert_near(found.forces.supports[name], *force, TOLERANCE * 1e4, name);
    }
    assert_near(found.forces.forces["joint_nodes"], [30.0, -60.0, 90.0], 1e-12, "forces");
    assert_balanced(&found, "split mesh");
}

/// A third part shares only an edge of the joint. Splitting gives it nodes of its own there, too, but it must still hang on this edge.
#[test]
fn a_part_at_the_edge_of_a_split_surface_stays_connected() {
    let mut data = two_elements();
    data.nodes.extend([[1.5, 1.5, -0.5], [1.0, 1.0, -1.0]]);
    data.node_tags.extend([60, 70]);
    data.elements = Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4], [1, 2, 5, 6]]);
    data.element_tags.push(103);
    data.regions.push(("third".into(), vec![2]));
    data.node_sets.push(("end".into(), vec![6]));
    let whole = Mesh::new(data).expect("valid mesh");
    let split = whole.split(&["joint"]).expect("an internal surface");
    assert_eq!(split.nodes().len(), whole.nodes().len() + 3 + 2);
    let mut model = valid_model();
    model.elasticities.insert("third".into(), isotropic());
    model.densities.insert("third".into(), 2000.0);
    // Keeps the third part from turning about the edge.
    model.supports.insert("end".into(), along([[0.0, 0.0, 1.0]]));
    let expected = solve(&whole, &model, &valid_loads()).expect("valid");
    let found = solve(&split, &model, &valid_loads()).expect("valid");
    let largest = expected.values.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
    for (node, tag) in split.node_tags().iter().enumerate() {
        let original = whole.node_tags().iter().position(|other| other == tag).expect("the same tags");
        assert_near(
            found.values[node],
            expected.values[original],
            TOLERANCE * largest,
            &format!("node {tag}"),
        );
    }
}

/// Directions less than 1e-5 rad apart count as the same, so a rigid translation agrees with both, whatever its direction.
#[test]
fn rounded_directions_do_not_conflict() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    for second in [[1.000001, -0.999999, 0.000001], [0.999999, -1.000001, -0.000001], [1.0, -1.0, 0.000009]] {
        for translation in [[1e-3, 1e-3, 1e-3], [1e-3, 1e-3, -1e-3], [-1e-3, 1e-3, 1e-3]] {
            let mut model = valid_model();
            model.supports = named([
                ("bottom", along([[1.0, -1.0, 0.0]])),
                ("front", along([second])),
                ("joint_nodes", Support::fixed()),
            ]);
            let displacements =
                ["bottom", "front", "joint_nodes"].map(|name| (name, VectorValue::Uniform(translation)));
            let loads = ElasticLoads { displacements: named(displacements), ..Default::default() };
            let found = solve(&mesh, &model, &loads)
                .unwrap_or_else(|error| panic!("{second:?}, {translation:?}: {error}"));
            for value in found.values {
                // Node 0 follows the first direction exactly, and its stiffness decides the rest.
                assert_near(value, translation, 1e-5 * 2e-3, "translation");
            }
        }
    }
}

#[test]
fn loads_do_not_depend_on_time() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let history = |_: Vector, _: f64| 1.0;
    for value in [Value::Table(&[(0.0, 1.0)]), Value::History(&history)] {
        let loads = ElasticLoads { pressures: named([("front", value)]), ..Default::default() };
        let error = solve(&mesh, &valid_model(), &loads);
        assert_eq!(error, Err(ElasticError::TimeDependent { quantity: "pressure", name: "front".into() }));
    }
}

/// Displacement given by its values at the nodes alone.
fn nodal(values: Vec<[f64; 3]>) -> Displacement {
    let mut displacement = Displacement::default();
    displacement.values = values;
    displacement
}

#[test]
fn stresses_need_a_displacement_for_every_node() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let problem = Elastostatics::new(&mesh, &valid_model(), &SparseCholesky).expect("valid model");
    let error = problem.stresses(&nodal(vec![[0.0; 3]; 4]), None).err();
    assert_eq!(error, Some(ElasticError::Size { quantity: "displacement", expected: 5, found: 4 }));
    for bad in [f64::NAN, f64::INFINITY] {
        let mut displacement = nodal(vec![[0.0; 3]; 5]);
        displacement.values[3][1] = bad;
        let error = problem.stresses(&displacement, None).err();
        assert_eq!(error, Some(ElasticError::DisplacementNotFinite(mesh.node_tags()[3])));
    }
}

/// Three supports of one direction each: the third direction depends on both others together, but on neither alone.
#[test]
fn three_supports_can_conflict_together() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let mut model = valid_model();
    model.supports = named([
        ("bottom", along([[1.0, 0.0, 0.0]])),
        ("front", along([[0.0, 1.0, 0.0]])),
        ("origin", along([[1.0, 1.0, 0.0]])),
        ("tip", Support::fixed()),
    ]);
    let solve = |origin: Vector| {
        let displacements = named([
            ("bottom", VectorValue::Uniform([1e-3, 0.0, 0.0])),
            ("front", VectorValue::Uniform([0.0, 2e-3, 0.0])),
            ("origin", VectorValue::Uniform(origin)),
        ]);
        solve(&mesh, &model, &ElasticLoads { displacements, ..Default::default() })
    };
    // The product of (1, 2) mm and (1, 1) is 3 mm, and so is that of (3, 0) mm.
    let found = solve([3e-3, 0.0, 0.0]).expect("no conflict");
    assert_near([found.values[0][0], found.values[0][1]], [1e-3, 2e-3], TOLERANCE * 2e-3, "origin");
    match solve([1e-3, 0.0, 0.0]) {
        Err(ElasticError::Conflict { at, .. }) => assert_eq!(at, [0.0; 3]),
        other => panic!("{other:?}"),
    }
}

/// Fails in one of the steps of a solver.
struct Failing;

const FAILURE: SolveError = SolveError::OutOfMemory { bytes: 123 };

impl LinearSolver for Failing {
    fn analyse(&self, _: &SymmetricMatrix, _: &Structure<'_>) -> Result<Box<dyn Analysis>, SolveError> {
        Err(FAILURE)
    }
}

#[test]
fn errors_of_the_solver_are_passed_on() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let error = Elastostatics::new(&mesh, &valid_model(), &Failing).err();
    assert_eq!(error, Some(ElasticError::Solve(FAILURE)));
}

// Thermal expansion.

/// α = 20e-6 1/K, so that `E α / (1 - 2 ν)` = 3.9 MPa/K for [`isotropic`].
fn expansion() -> Expansion {
    Expansion::isotropic(20e-6).expect("finite")
}

const STRESS_FREE: f64 = 300.0;

/// A linear element whose nodes cannot move and are 10, 20, 30 and 40 K above the stress-free temperature. Its stress belongs to the mean of 25 K:
/// `-3.9 MPa/K · 25 K` = -97.5 MPa in all directions. It presses on the top node with `V σ·∇z`, a sixth of it, and the support holds it back.
#[test]
fn a_linear_element_has_its_mean_temperature() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let mut model = body([("bottom", Support::fixed()), ("top", Support::fixed())]);
    model.expansions = named([("body", expansion())]);
    model.stress_free_temperatures = named([("body", STRESS_FREE)]);
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let temperature = [310.0, 320.0, 330.0, 340.0];
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    let found = problem.solve(&loads).expect("valid loads");
    assert_eq!(found.values, vec![[0.0; 3]; 4]);
    let push = [0.0, 0.0, 97.5e6 / 6.0];
    let expected = [("bottom", push), ("top", push.map(|f| -f))];
    assert_forces(&found.forces.supports, expected, 97.5e6 / 6.0, "supports");
    for stress in problem.stresses(&found, Some(&temperature)).expect("a value per node")[0] {
        assert_near(stress, [-97.5e6, -97.5e6, -97.5e6, 0.0, 0.0, 0.0], ROUNDING * 97.5e6, "stress");
    }
}

/// The reference tetrahedron as a quadratic element, held at all nodes, of which only the middle of the edge from node 0 to node 1 is warmer, by Θ = 30 K.
///
/// With barycentric coordinates L, the temperature difference is `4 L₀ L₁ Θ`. At the four stress points, one coordinate is b = (5 + 3√5) / 20 and the others are
/// a = (5 - √5) / 20, so that `4 L₀ L₁` is `4 a b = (1 + √5) / 10` twice and `4 a² = (3 - √5) / 10` twice. The stress is -3.9 MPa/K times this.
///
/// The shape function of the warm node is `4 L₀ L₁`, with the gradient `4 (L₀ ∇L₁ + L₁ ∇L₀)`, where `∇L₀` = (-1, -1, -1) and `∇L₁` = (1, 0, 0). With a quarter of the
/// volume for each point, its force is
///
/// ```text
/// V/4 · 3.9 MPa/K · Θ · 16 Σ L₀² L₁ (∇L₀ + ∇L₁) = 2/3 · 117 MPa · S (0, -1, -1),   S = a b² + a² b + 2 a³ = (15 - √5) / 200 .
/// ```
///
/// Exact integration would give 1/15 instead of `S` = 0.0638, and a temperature interpolated between the corners no force at all.
#[test]
fn a_quadratic_element_uses_the_temperatures_of_its_edges() {
    let mesh = Mesh::new(one_quadratic_element()).expect("valid mesh");
    let mut model = body([("warm", Support::fixed()), ("others", Support::fixed())]);
    model.expansions = named([("body", expansion())]);
    model.stress_free_temperatures = named([("body", STRESS_FREE)]);
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let temperature: [f64; 10] = std::array::from_fn(|n| STRESS_FREE + if n == 4 { 30.0 } else { 0.0 });
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    let found = problem.solve(&loads).expect("valid loads");

    let root = 5.0_f64.sqrt();
    let force = 2.0 / 3.0 * 117e6 * (15.0 - root) / 200.0;
    let expected = [("others", [0.0, -force, -force]), ("warm", [0.0, force, force])];
    assert_forces(&found.forces.supports, expected, force, "supports");
    let stresses = problem.stresses(&found, Some(&temperature)).expect("a value per node");
    for (found, share) in stresses[0].iter().zip([1.0 + root, 1.0 + root, 3.0 - root, 3.0 - root]) {
        let normal = -11.7e6 * share;
        assert_near(*found, [normal, normal, normal, 0.0, 0.0, 0.0], ROUNDING * 117e6, "stress");
    }
}

/// [`valid_model`] with everything that a temperature needs.
fn heated_model() -> ElasticModel {
    ElasticModel {
        expansions: named([("lower", expansion()), ("upper", Expansion::isotropic(-3e-6).expect("finite"))]),
        stress_free_temperatures: named([("lower", STRESS_FREE), ("upper", 410.0)]),
        ..valid_model()
    }
}

/// Without a temperature nothing expands, and regions may lack the data for it.
#[test]
fn nothing_expands_without_a_temperature() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let run = |model: &ElasticModel| {
        let problem = Elastostatics::new(&mesh, model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&valid_loads()).expect("valid loads");
        let stresses = problem.stresses(&found, None).expect("a value per node");
        (found, stresses)
    };
    let expected = run(&valid_model());
    assert_eq!(run(&heated_model()), expected);
    let mut partial = heated_model();
    partial.expansions.remove("upper");
    partial.stress_free_temperatures.remove("lower");
    assert_eq!(run(&partial), expected);
}

/// One problem serves load cases with and without a temperature, and after a case with errors.
#[test]
fn load_cases_may_have_different_temperatures() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = heated_model();
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let (warm, invalid) = ([350.0, 360.0, 370.0, 380.0, 390.0], [350.0, 360.0, 0.0, 380.0, 390.0]);
    let heated = ElasticLoads { temperature: Some(&warm), ..valid_loads() };
    let cold = problem.solve(&valid_loads()).expect("valid loads");
    let first = problem.solve(&heated).expect("valid loads");
    assert_ne!(first, cold);
    assert!(problem.solve(&ElasticLoads { temperature: Some(&invalid), ..valid_loads() }).is_err());
    assert_eq!(problem.solve(&valid_loads()).expect("valid loads"), cold);
    assert_eq!(problem.solve(&heated).expect("valid loads"), first);
}

/// A temperature needs the expansion and the stress-free temperature of every region, for displacements and for stresses.
#[test]
fn a_temperature_needs_data_of_every_region() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let temperature = [350.0; 5];
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    assert!(solve(&mesh, &heated_model(), &loads).is_ok());
    for region in ["lower", "upper"] {
        let (mut no_expansion, mut no_temperature) = (heated_model(), heated_model());
        no_expansion.expansions.remove(region);
        no_temperature.stress_free_temperatures.remove(region);
        for (model, property) in
            [(no_expansion, "thermal expansion"), (no_temperature, "stress-free temperature")]
        {
            let expected = ElasticError::MissingExpansion { region: region.into(), property };
            let problem =
                Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid without a temperature");
            assert_eq!(problem.solve(&loads).err(), Some(expected.clone()));
            assert_eq!(problem.stresses(&nodal(vec![[0.0; 3]; 5]), Some(&temperature)).err(), Some(expected));
        }
    }
}

#[track_caller]
fn assert_temperature_error(error: Option<ElasticError>, expected: &str, at: &str, bad: f64) {
    match error {
        Some(ElasticError::Temperature { quantity, place, value }) => {
            assert_eq!((quantity, place.as_str(), value.to_bits()), (expected, at, bad.to_bits()));
        }
        other => panic!("{expected} {bad}: {other:?}"),
    }
}

/// Temperatures are absolute. Zero and negative values are the sign of degrees Celsius.
#[test]
fn temperatures_must_be_positive_and_finite() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    for bad in [0.0, -20.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut model = heated_model();
        model.stress_free_temperatures.insert("upper".into(), bad);
        // A model is checked when it is given, also without a temperature in the load case.
        let error = Elastostatics::new(&mesh, &model, &SparseCholesky).err();
        assert_temperature_error(error, "stress-free temperature", "region `upper`", bad);

        let model = heated_model();
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for node in 0..5 {
            let mut temperature = [350.0; 5];
            temperature[node] = bad;
            let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
            let at = format!("node {}", mesh.node_tags()[node]);
            assert_temperature_error(problem.solve(&loads).err(), "temperature", &at, bad);
            let error = problem.stresses(&nodal(vec![[0.0; 3]; 5]), Some(&temperature)).err();
            assert_temperature_error(error, "temperature", &at, bad);
        }
    }
}

#[test]
fn a_temperature_has_a_value_for_every_node() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = heated_model();
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    for found in [0, 4, 6] {
        let temperature = vec![350.0; found];
        let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
        let expected = Some(ElasticError::Size { quantity: "temperature", expected: 5, found });
        assert_eq!(problem.solve(&loads).err(), expected);
        assert_eq!(problem.stresses(&nodal(vec![[0.0; 3]; 5]), Some(&temperature)).err(), expected);
    }
    let error = problem.stresses(&nodal(vec![[0.0; 3]; 4]), Some(&[350.0; 5])).err();
    assert_eq!(error, Some(ElasticError::Size { quantity: "displacement", expected: 5, found: 4 }));
}

/// Names that are no region of the mesh, in both maps of the model.
#[test]
fn names_of_expanding_regions_are_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    for name in ["nowhere", "bottom", "tip"] {
        let (mut with_expansion, mut with_temperature) = (heated_model(), heated_model());
        with_expansion.expansions.insert(name.into(), expansion());
        with_temperature.stress_free_temperatures.insert(name.into(), 300.0);
        for model in [with_expansion, with_temperature] {
            assert_eq!(
                model_error(&mesh, &model),
                ElasticError::UnknownName { kind: "region", name: name.into() }
            );
        }
    }
}

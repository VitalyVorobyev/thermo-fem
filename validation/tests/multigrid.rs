//! Conjugate gradients with multigrid for elasticity, against exact solutions and the direct solver.
//!
//! What accuracy can be expected? Two vectors whose residuals are `r₁` and `r₂` differ by `K⁻¹ (r₂ - r₁)`. A backward error η means
//! `‖r‖ ≤ η (‖K‖ ‖x‖ + ‖f‖) ≤ 2 η ‖K‖ ‖x‖` in the maximum norm, hence
//!
//! ```text
//! ‖x₁ - x₂‖ / ‖x‖ ≤ 2 κ (η₁ + η₂),   κ = ‖K‖ ‖K⁻¹‖ .
//! ```
//!
//! Residuals exist that nearly reach this limit, so a smaller tolerance demands more than the accepted backward error alone promises. Each test calculates κ for its own matrix with the
//! direct solver ([`condition`]). No problem gets a tolerance that was chosen by hand.
//!
//! Errors are normally much smaller. If an iteration reduces all components of the error equally, the residual is a multiple of the load, and the relative error is `η (‖K‖ ‖x‖ + ‖f‖) / ‖f‖`. With η = 1e-14 this is at most 4e-12 for
//! the exact displacements of well held bodies of ordinary materials in this file, so these must meet the same tolerance as with the direct solver, [`SOLVER_PRECISION`].

#![allow(clippy::print_stdout, reason = "measured errors and iterations, shown with --nocapture")]

use std::sync::{Arc, Mutex};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{
    ElasticError, ElasticLoads, ElasticModel, Elastostatics, Formulation::NearlyIncompressible, Support,
    VectorValue,
};
use thermo_fem::linsolve::{
    Analysis, Automatic, ConjugateGradients, Factorization, LinearSolver, MAX_BACKWARD_ERROR, Multigrid,
    Solution, SolveError, SparseCholesky, Structure, Unknown,
};
use thermo_fem::material::Expansion;
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::thermal::Value;
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, TensorField, Vector, VectorField, along, apply,
    block_with_corners, body_axes, corner_supports, difference, displacement_error, dot, largest, length,
    material_axes, named, scaled, sum, symmetric, tensor, transposed, turned,
};
use validation::exact::{
    CURVATURE, FACES, STRESS, STRESS_FREE, free_expansion, linear, normal, patch_gradient, quadratic,
    quadratic_stress,
};
use validation::meshes::{Degree, add_faces, block, distorted_grid, grid, hollow_cylinder};

/// Unit of rounding.
const ROUNDING: f64 = 0.5 * f64::EPSILON;

/// A named surface or node set and the directions along which it is held.
type Held = (&'static str, Vec<Vector>);

// Backward error and condition number.

/// Largest absolute value.
fn maximum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |max, v| max.max(v.abs()))
}

fn rows(matrix: &SymmetricMatrix) -> impl Iterator<Item = impl Iterator<Item = (usize, f64)>> {
    matrix.row_starts().windows(2).map(|row| {
        let row = row[0]..row[1];
        matrix.columns()[row.clone()].iter().copied().zip(matrix.values()[row].iter().copied())
    })
}

/// Largest sum of absolute values in a row.
fn norm(matrix: &SymmetricMatrix) -> f64 {
    rows(matrix).map(|row| row.map(|(_, v)| v.abs()).sum()).fold(0.0, f64::max)
}

/// `‖f - K x‖ / (‖K‖ ‖x‖ + ‖f‖)`, independent of the library. Sums are formed with twice the usual number of digits: the rounding error of each product and
/// each sum is added up separately.
fn backward_error(matrix: &SymmetricMatrix, load: &[f64], x: &[f64]) -> f64 {
    let residual = rows(matrix).zip(load).map(|(row, &load)| {
        let (mut total, mut rest) = (load, 0.0);
        for (column, value) in row {
            let product = -value * x[column];
            let sum = total + product;
            let part = sum - total;
            rest += (-value).mul_add(x[column], -product) + (total - (sum - part)) + (product - part);
            total = sum;
        }
        (total + rest).abs()
    });
    let residual = residual.fold(0.0, f64::max);
    if residual == 0.0 { 0.0 } else { residual / (norm(matrix) * maximum(x) + maximum(load)) }
}

/// Estimate of `κ = ‖K‖ ‖K⁻¹‖`.
///
/// `‖K⁻¹‖` is the largest displacement by forces of at most 1 N on every unknown. It is a convex function of the forces, so the largest value belongs to forces of ±1 N. From
/// any such forces, the signs of the response to the unit force at the unknown that moves most give forces with at least as large an effect. Every step is a real response, so the
/// estimate is never too large, and a test with it is rather too strict than too generous. In 21 comparisons with the whole inverse, for blocks, a plate and a soft layer with 1000 to 6600 unknowns, it was between 0.69 and 1.00 of κ.
fn condition(factorization: &dyn Factorization) -> f64 {
    let matrix = factorization.matrix();
    let respond = |forces: &[f64]| factorization.solve(forces).expect("the direct solver is accurate").values;
    let mut forces = vec![1.0; matrix.size()];
    let mut response = 0.0;
    for _ in 0..10 {
        let moved = respond(&forces);
        let size = maximum(&moved);
        if size <= response {
            break;
        }
        response = size;
        let farthest = moved.iter().position(|u| u.abs() == size).expect("the maximum is one of them");
        let mut unit = vec![0.0; matrix.size()];
        unit[farthest] = 1.0;
        forces = respond(&unit).into_iter().map(f64::signum).collect();
    }
    norm(matrix) * response
}

// Solvers that report what they do.

/// One solution.
#[derive(Debug, Clone, Copy)]
struct Solved {
    unknowns: usize,
    iterations: usize,
    backward_error: f64,
}

#[derive(Debug, Default)]
struct Report {
    solved: Vec<Solved>,
    /// See [`condition`].
    condition: Option<f64>,
}

/// A solver whose solutions are checked and counted.
#[derive(Clone)]
struct Observed<S> {
    solver: S,
    /// Whether to calculate the condition number, which needs a direct solver.
    with_condition: bool,
    report: Arc<Mutex<Report>>,
}

impl<S> Observed<S> {
    fn new(solver: S, with_condition: bool) -> Self {
        Self { solver, with_condition, report: Arc::default() }
    }

    fn condition(&self) -> f64 {
        self.report.lock().expect("no panic").condition.expect("calculated")
    }

    fn last(&self) -> Solved {
        *self.report.lock().expect("no panic").solved.last().expect("solved")
    }
}

impl<S: LinearSolver> LinearSolver for Observed<S> {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        let inner = self.solver.analyse(matrix, structure)?;
        let (with_condition, report) = (self.with_condition, Arc::clone(&self.report));
        Ok(Box::new(ObservedPart { inner, with_condition, report }))
    }
}

/// Analysis or factorization.
struct ObservedPart<T> {
    inner: T,
    with_condition: bool,
    report: Arc<Mutex<Report>>,
}

impl Analysis for ObservedPart<Box<dyn Analysis>> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn factor_bytes(&self) -> usize {
        self.inner.factor_bytes()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        let inner = self.inner.factorize(matrix)?;
        if self.with_condition {
            self.report.lock().expect("no panic").condition = Some(condition(&*inner));
        }
        Ok(Box::new(ObservedPart { inner, with_condition: false, report: Arc::clone(&self.report) }))
    }
}

impl Factorization for ObservedPart<Box<dyn Factorization>> {
    fn matrix(&self) -> &SymmetricMatrix {
        self.inner.matrix()
    }

    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
        let solution = self.inner.solve(load)?;
        let matrix = self.inner.matrix();
        // The library calculates the residual in ordinary precision. With m terms in a row, rounding changes it by at most (m + 2) ε (‖K‖ ‖x‖ + ‖f‖).
        let terms = matrix.row_starts().windows(2).map(|row| row[1] - row[0]).max().unwrap_or(0);
        let rounding = (terms + 2) as f64 * ROUNDING;
        let found = backward_error(matrix, load, &solution.values);
        assert!(solution.backward_error <= MAX_BACKWARD_ERROR, "{:e}", solution.backward_error);
        assert!(
            (found - solution.backward_error).abs() <= rounding,
            "backward error {found:e}, reported {:e}",
            solution.backward_error
        );
        let solved = Solved { unknowns: load.len(), iterations: solution.iterations, backward_error: found };
        self.report.lock().expect("no panic").solved.push(solved);
        Ok(solution)
    }
}

/// Largest relative difference of a solution with the backward error [`MAX_BACKWARD_ERROR`] and another vector with the backward error `other`.
///
/// Errors are vectors with three components here, which makes them up to √3 times larger than the largest component.
fn limit(condition: f64, other: f64) -> f64 {
    2.0 * 3_f64.sqrt() * condition * (MAX_BACKWARD_ERROR + other)
}

/// Solves with multigrid and compares with the exact displacement or, without one, with the direct solver. The error may reach [`limit`], but not more than `at_most`.
#[track_caller]
fn assert_accurate(
    case: &str,
    mesh: &Mesh,
    model: &ElasticModel,
    loads: &ElasticLoads<'_>,
    exact: Option<VectorField<'_>>,
    at_most: f64,
) {
    let solve = |solver: &dyn LinearSolver| {
        let problem = Elastostatics::new(mesh, model, solver).unwrap_or_else(|e| panic!("{case}: {e}"));
        problem.solve(loads).unwrap_or_else(|e| panic!("{case}: {e}")).values
    };
    let (multigrid, direct) =
        (Observed::new(Multigrid::default(), false), Observed::new(SparseCholesky, true));
    let (found, reference) = (solve(&multigrid), solve(&direct));
    assert_eq!(direct.last().iterations, 0, "{case}: a direct solver does not iterate");
    let error = |values: &[Vector]| match exact {
        Some(exact) => displacement_error(mesh, values, exact),
        None => relative_difference(values, &reference),
    };
    let (condition, Solved { unknowns, iterations, .. }) = (direct.condition(), multigrid.last());
    // The nodal values of an exact displacement fulfil the equations only up to the rounding of matrix and load: their backward error, in the blocks with a clamped end, is below 1e-16.
    let other = direct.last().backward_error.max(1e-16);
    let (error, direct_error, limit) = (error(&found), error(&reference), limit(condition, other));
    let limit = limit.min(at_most);
    // Where everything may differ, nothing is tested.
    assert!(limit < 1e-2, "{case}: condition number {condition:e}");
    println!(
        "{case}: {unknowns} unknowns, {iterations} iterations, error {error:.1e}, direct {direct_error:.1e}, limit {limit:.1e}"
    );
    assert!(error <= limit, "{case}: error {error:e}, limit {limit:e}");
    // Conjugate gradients end after one step, or two with rounding, if the preconditioner is the factorized matrix.
    assert!(iterations > 2, "{case}: {iterations} iterations for {unknowns} unknowns");
}

fn relative_difference(found: &[Vector], expected: &[Vector]) -> f64 {
    assert_eq!(found.len(), expected.len());
    largest(found.iter().zip(expected).map(|(&a, &b)| difference(a, b))) / largest(expected.iter().copied())
}

// Exactly representable displacements.

/// Force per area `σ n` on each of the [`FACES`] of a block that is turned by `q`.
fn tractions<'a>(stress: TensorField<'a>, q: Tensor) -> [impl Fn(Vector) -> Vector + Sync + 'a; 6] {
    FACES.map(|face| {
        let n = apply(q, normal(face));
        move |x| apply(stress(x), n)
    })
}

/// Solves for an exact displacement that the elements contain. Supports prescribe it along their directions. All six faces have the traction of the exact
/// stress, also where a support carries a part of it, which changes the reaction alone.
#[track_caller]
fn assert_exact(
    case: &str,
    mesh: &Mesh,
    model: &ElasticModel,
    (displacement, stress, body_force): (VectorField<'_>, TensorField<'_>, Vector),
    q: Tensor,
    at_most: f64,
) {
    let tractions = tractions(stress, q);
    let all = FACES.iter().zip(&tractions);
    let loads = ElasticLoads {
        displacements: model
            .supports
            .keys()
            .map(|name| (name.clone(), VectorValue::Function(displacement)))
            .collect(),
        tractions: named(all.map(|(&(name, ..), traction)| (name, VectorValue::Function(traction)))),
        body_forces: model
            .elasticities
            .keys()
            .map(|name| (name.clone(), VectorValue::Uniform(body_force)))
            .collect(),
        ..Default::default()
    };
    assert_accurate(case, mesh, model, &loads, Some(displacement), at_most);
}

fn supports(held: &[Held]) -> std::collections::BTreeMap<String, Support> {
    named(held.iter().map(|(name, directions)| (*name, along(directions))))
}

/// Model of the region `body`.
fn model(material: &Material, held: &[Held]) -> ElasticModel {
    ElasticModel {
        elasticities: named([("body", material.elasticity())]),
        supports: supports(held),
        ..Default::default()
    }
}

/// Three oblique supports. Where two of them meet, a node is held along three directions, or along four of which one is redundant, and elsewhere along one or two. So nodes have any number of
/// unknowns from none to three, which are components along turned axes.
fn oblique_supports() -> Vec<Held> {
    vec![
        ("x0", vec![[1.0, 2.0, 2.0]]),
        ("y0", vec![[2.0, -1.0, 0.5], [0.0, 1.0, 1.0]]),
        ("z1", vec![[1.0, 1.0, -3.0], [0.0, 2.0, 1.0]]),
    ]
}

/// Adds the node sets `first`, `second` and `third` with one mid-edge node each: of a [`block`] with these cells, the ones closest to three of its corners.
fn add_mid_edge_nodes(data: &mut MeshData, cells: [usize; 3]) {
    let corners: usize = cells.iter().map(|n| n + 1).product();
    for (name, at) in [("first", [0.0; 3]), ("second", [SIZE[0], 0.0, 0.0]), ("third", [0.0, SIZE[1], 0.0])] {
        let distance = |&n: &usize| length(difference(data.nodes[n], at));
        let all = corners..data.nodes.len();
        let closest = all.min_by(|a, b| distance(a).total_cmp(&distance(b))).expect("quadratic elements");
        data.node_sets.push((name.to_owned(), vec![closest]));
    }
}

/// Six conditions at three mid-edge nodes, along directions of which none is special. A coarse problem of the corner nodes alone does not see them.
fn mid_edge_supports() -> Vec<Held> {
    let [x, y, z] = IDENTITY;
    vec![
        ("first", vec![x, y, z]),
        ("second", vec![[0.2, 1.0, 0.1], [0.0, 0.3, 1.0]]),
        ("third", vec![[0.3, -0.2, 1.0]]),
    ]
}

/// Linear displacements for both degrees, and quadratic ones with a uniform volume force for quadratic elements, on distorted meshes with about 5000 to 7000 unknowns.
#[test]
fn exact_displacements_on_distorted_meshes() {
    let corner = ("three corners", corner_supports());
    let oblique = ("oblique supports", oblique_supports());
    let middle = ("three mid-edge nodes", mid_edge_supports());
    let isotropic = Material::isotropic(70e9, 0.33);
    let orthotropic = Material::orthotropic(material_axes());
    for (degree, cells, curvature, material, all) in [
        (Degree::Linear, [14, 11, 9], [[[0.0; 3]; 3]; 3], orthotropic, vec![&corner, &oblique]),
        (Degree::Quadratic, [7, 5, 5], [[[0.0; 3]; 3]; 3], isotropic, vec![&oblique, &middle]),
        (Degree::Quadratic, [7, 5, 5], CURVATURE, orthotropic, vec![&corner, &oblique, &middle]),
    ] {
        let mut data = block_with_corners(degree, SIZE, cells, 0.15);
        if degree == Degree::Quadratic {
            add_mid_edge_nodes(&mut data, cells);
        }
        let mesh = Mesh::new(data).expect("valid mesh");
        let gradient = patch_gradient(&material);
        let bent = curvature != [[[0.0; 3]; 3]; 3];
        let displacement = |x: Vector| quadratic(gradient, curvature, x);
        let stress =
            |x: Vector| if bent { quadratic_stress(&material, gradient, curvature, x) } else { STRESS };
        if !bent {
            assert_eq!(displacement(SIZE), linear(gradient, SIZE));
        }
        let force = material.body_force(curvature);
        for (name, held) in all {
            let case =
                format!("{degree:?}, {}, {name}", if bent { "quadratic field" } else { "linear field" });
            let model = model(&material, held);
            assert_exact(&case, &mesh, &model, (&displacement, &stress, force), IDENTITY, SOLVER_PRECISION);
        }
    }
}

/// A heated body held by six conditions expands freely, by `θ A x` and a rigid motion ([`free_expansion`]), where A has three different coefficients, one of them negative. Curved quadratic elements
/// contain this field too: they describe position and displacement by the same functions. The mid-edge nodes of a curved element are not halfway between its corners.
#[test]
fn free_expansion_with_six_conditions() {
    const HEATING: f64 = 40.0;
    let material = Material::orthotropic(material_axes());
    let expansion = [15e-6, -2e-6, 48e-6];
    let orientation = thermo_fem::material::Orientation::from_matrix(body_axes()).expect("a rotation");
    let a = turned(body_axes(), tensor(|i, j| if i == j { expansion[i] } else { 0.0 }));
    let exact = |x: Vector| free_expansion(a, HEATING, [0.0; 3], x);
    let mut curved = hollow_cylinder(Degree::Quadratic, [0.05, 0.1], 0.06, [4, 8, 4]);
    for (name, at) in
        [("origin", [0.05, 0.0, 0.0]), ("corner_x", [0.1, 0.0, 0.0]), ("corner_y", [0.0, 0.1, 0.0])]
    {
        // The cosine of a right angle is not exactly zero in floating-point numbers.
        let node = curved.nodes.iter().position(|&x| length(difference(x, at)) < 1e-12).expect("a corner");
        curved.node_sets.push((name.to_owned(), vec![node]));
    }
    for (case, data) in [
        ("linear elements", block_with_corners(Degree::Linear, SIZE, [14, 11, 9], 0.15)),
        ("quadratic elements", block_with_corners(Degree::Quadratic, SIZE, [7, 5, 5], 0.15)),
        ("curved elements", curved),
    ] {
        let mesh = Mesh::new(data).expect("valid mesh");
        let mut model = model(&material, &corner_supports());
        model.expansions =
            named([("body", Expansion::orthotropic(expansion, &orientation).expect("finite"))]);
        model.stress_free_temperatures = named([("body", STRESS_FREE)]);
        let temperature = vec![STRESS_FREE + HEATING; mesh.nodes().len()];
        let loads = ElasticLoads {
            displacements: model
                .supports
                .keys()
                .map(|name| (name.clone(), VectorValue::Function(&exact)))
                .collect(),
            temperature: Some(&temperature),
            ..Default::default()
        };
        assert_accurate(&format!("expansion, {case}"), &mesh, &model, &loads, Some(&exact), SOLVER_PRECISION);
    }
}

// Thin plates.

/// Length, width and thickness in m.
const PLATE: Vector = [0.16, 0.16, 0.02];

/// Plate bent by moments along its edges, with the curvatures a and b and the twist c in 1/m. With ζ measured from the middle of the thickness,
///
/// ```text
/// u = (ζ (a x + c y),  ζ (c x + b y),  -½ (a x² + b y² + 2 c x y) - ½ ν / (1 - ν) (a + b) ζ²) ,
/// ε_xx = a ζ,   ε_yy = b ζ,   ε_xy = c ζ,   ε_zz = -ν / (1 - ν) (a + b) ζ,   ε_xz = ε_yz = 0 .
/// ```
///
/// This makes `σ_zz = λ (ε_xx + ε_yy + ε_zz) + 2 G ε_zz = 0`. The other stresses are linear in ζ and do not depend on x and y, so that they are in equilibrium without a volume force and both faces are
/// free: an exact solution in three dimensions, which quadratic elements contain. Far from a support near the origin, parts of the plate move mostly like rigid bodies and turn by up to `(a x + c y, c x + b y)`.
fn bent_plate(material: &Material, x: Vector) -> (Vector, Tensor) {
    const CURVATURES: [f64; 3] = [0.05, -0.02, 0.03];
    let [a, b, c] = CURVATURES;
    let contraction = material.constants.poisson[0] / (1.0 - material.constants.poisson[0]);
    let zeta = x[2] - 0.5 * PLATE[2];
    let [p, q] = [a * x[0] + c * x[1], c * x[0] + b * x[1]];
    let displacement =
        [zeta * p, zeta * q, -0.5 * (x[0] * p + x[1] * q) - 0.5 * contraction * (a + b) * zeta * zeta];
    let gradient =
        [[zeta * a, zeta * c, p], [zeta * c, zeta * b, q], [-p, -q, -contraction * (a + b) * zeta]];
    (displacement, material.stress(symmetric(gradient)))
}

/// The plate with `cells` along its edges and an eighth of them through its thickness, all cubes. `near`, `along` and `across` are its first corner and the next corners of elements along both edges there.
fn plate(cells: usize, distortion: f64) -> MeshData {
    let mut data = block(Degree::Quadratic, PLATE, [cells, cells, cells / 8], distortion);
    for (name, node) in [("near", 0), ("along", 1), ("across", cells + 1)] {
        data.node_sets.push((name.to_owned(), vec![node]));
    }
    data
}

/// The plate is turned in space, so that no axis is special, and held along one edge, or only at three nodes that are one cell apart, a sixteenth of its length.
#[test]
fn bent_plates_turn_far_from_their_supports() {
    let material = Material::isotropic(70e9, 0.33);
    let q = body_axes();
    let back = transposed(q);
    let mut data = plate(16, 0.15);
    data.nodes.iter_mut().for_each(|x| *x = apply(q, *x));
    let mesh = Mesh::new(data).expect("valid mesh");
    let displacement = |x: Vector| apply(q, bent_plate(&material, apply(back, x)).0);
    let stress = |x: Vector| turned(q, bent_plate(&material, apply(back, x)).1);
    let [x, y, z] = IDENTITY;
    let three = vec![("near", vec![x, y, z]), ("along", vec![y, z]), ("across", vec![z])];
    // Held near a corner, the plate is so loose that rounding alone leaves errors near 1e-10.
    for (case, held, at_most) in [
        ("held along an edge", vec![("x0", vec![x, y, z])], SOLVER_PRECISION),
        ("held near a corner", three, f64::INFINITY),
    ] {
        let held: Vec<Held> = held
            .into_iter()
            .map(|(name, directions)| (name, directions.into_iter().map(|d| apply(q, d)).collect()))
            .collect();
        let model = model(&material, &held);
        assert_exact(&format!("plate {case}"), &mesh, &model, (&displacement, &stress, [0.0; 3]), q, at_most);
    }
}

/// Cells 30 times wider than high in a plate that bends freely take the most iterations. They must not be an error, as such a model can be too large for the direct solver.
///
/// The plate is so flexible that the limit from the condition number allows any error. Instead, the error may be a tenth of the change by rounding that the solvers accept, 1 %.
#[test]
#[ignore = "slow: more than a thousand iterations"]
fn plates_of_very_flat_cells_are_solved() {
    const HEIGHT: f64 = 0.001;
    let material = Material::isotropic(200e9, 0.3);
    let mut data = block(Degree::Quadratic, [0.3, 0.3, HEIGHT], [20, 20, 2], 0.1);
    // Its middle is where the exact solution does not stretch it.
    data.nodes.iter_mut().for_each(|x| x[2] += 0.5 * (PLATE[2] - HEIGHT));
    let mesh = Mesh::new(data).expect("valid mesh");
    let displacement = |x: Vector| bent_plate(&material, x).0;
    let stress = |x: Vector| bent_plate(&material, x).1;
    let model = model(&material, &[("x0", IDENTITY.to_vec())]);
    let exact: (VectorField<'_>, TensorField<'_>, Vector) = (&displacement, &stress, [0.0; 3]);
    assert_exact("very flat cells", &mesh, &model, exact, IDENTITY, 1e-3);
}

/// Forces on the faces of the plate and its weight, without an exact solution.
#[test]
fn clamped_plates_agree_with_the_direct_solver() {
    let steel = Material::isotropic(200e9, 0.3);
    for (case, data) in [
        ("quadratic elements", plate(16, 0.1)),
        ("linear elements", block(Degree::Linear, PLATE, [32, 32, 4], 0.1)),
    ] {
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = model(&steel, &[("x0", IDENTITY.to_vec())]);
        let loads = ElasticLoads {
            pressures: named([("z1", Value::Function(&|x| 1e4 * (30.0 * x[0]).cos()))]),
            tractions: named([("x1", VectorValue::Uniform([3e5, -2e5, 1e5]))]),
            ..Default::default()
        };
        assert_accurate(&format!("clamped plate, {case}"), &mesh, &model, &loads, None, f64::INFINITY);
    }
}

// Assemblies.

/// Keeps the elements for whose centroid `part` gives a region. Nodes keep their order. All surfaces and node sets are removed.
fn assembled(mut data: MeshData, part: impl Fn(Vector) -> Option<&'static str>) -> MeshData {
    let centroid = |e: usize| scaled(0.25, sum(data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n])));
    let mut regions = std::collections::BTreeMap::<&str, Vec<usize>>::new();
    let mut kept = Vec::new();
    for e in 0..data.elements.len() {
        if let Some(name) = part(centroid(e)) {
            regions.entry(name).or_default().push(kept.len());
            kept.push(e);
        }
    }
    let mut used: Vec<_> = kept.iter().flat_map(|&e| data.elements.nodes(e).to_vec()).collect();
    used.sort_unstable();
    used.dedup();
    let mut new = vec![usize::MAX; data.nodes.len()];
    used.iter().enumerate().for_each(|(i, &n)| new[n] = i);
    data.elements = match &data.elements {
        Elements::Tet4(all) => Elements::Tet4(kept.iter().map(|&e| all[e].map(|n| new[n])).collect()),
        Elements::Tet10(all) => Elements::Tet10(kept.iter().map(|&e| all[e].map(|n| new[n])).collect()),
    };
    data.nodes = used.iter().map(|&n| data.nodes[n]).collect();
    data.node_tags = (1..=used.len() as u64).collect();
    data.element_tags = (1..=kept.len() as u64).collect();
    data.regions = regions.into_iter().map(|(name, all)| (name.to_owned(), all)).collect();
    data.surfaces.clear();
    data.node_sets.clear();
    data
}

/// Coordinates from `start` to `end` in `cells` equal steps, without the first one.
fn steps(start: f64, end: f64, cells: usize) -> impl Iterator<Item = f64> {
    (1..=cells).map(move |i| if i == cells { end } else { start + (end - start) * i as f64 / cells as f64 })
}

/// Steel and glass joined by 0.1 mm of adhesive, whose cells are 50 times as wide as high. The layers lie across x. Adhesives are an epoxy resin with a thousandth of the stiffness of steel, and silicone rubber with 1e-5 of it that
/// hardly changes its volume.
///
/// Uniform stress in each layer: the stress on the layers, `t = (σ_xx, τ_xy, τ_xz)`, and the strain along them, `e_yy, e_zz, e_yz`, are the same in all layers, so that displacement and force are
/// continuous. In a layer with the shear modulus G and `λ = 2 G ν / (1 - 2 ν)`,
///
/// ```text
/// ∂u_x/∂x = (σ_xx - λ (e_yy + e_zz)) / (λ + 2 G),   ∂u_y/∂x = τ_xy / G,   ∂u_z/∂x = τ_xz / G ,
/// ```
///
/// and `u_y` and `u_z` also contain `e_yy y + e_yz z` and `e_yz y + e_zz z`. This is linear in each element. The adhesive shears by a few percent, which moves the glass like a rigid body. The sides have the traction of the stress in
/// each layer.
///
/// At a split joint, each side has nodes of its own, but both have the same displacement, so that nothing changes.
#[test]
fn thin_adhesive_layers_are_exact() {
    const LAYERS: [f64; 3] = [0.01, 0.0101, 0.016];
    const ACROSS: Vector = [-3e4, 2e4, -1e4];
    const ALONG: [[f64; 2]; 2] = [[1e-6, 0.5e-6], [0.5e-6, -2e-6]];
    let (steel, glass) = (Material::isotropic(200e9, 0.3), Material::isotropic(80e9, 0.2));
    let mut across = vec![0.0];
    across.extend(steps(0.0, LAYERS[0], 3).chain(steps(LAYERS[0], LAYERS[1], 2)));
    across.extend(steps(LAYERS[1], LAYERS[2], 2));
    let widths = [0.0].into_iter().chain(steps(0.0, 0.02, 8)).collect::<Vec<_>>();
    let layer_at = |x: f64| LAYERS.iter().position(|&end| x < end).unwrap_or(2);
    let names = ["steel", "adhesive", "glass"];

    for (adhesive_name, adhesive, nearly, at_most) in [
        ("epoxy resin", Material::isotropic(200e6, 0.35), false, SOLVER_PRECISION),
        ("silicone", Material::isotropic(2e6, 0.499), true, f64::INFINITY),
    ] {
        let materials = [steel, adhesive, glass];
        let gradients = materials.map(|material| {
            let (nu, shear) = (material.constants.poisson[0], material.constants.shear[0]);
            let lame = 2.0 * shear * nu / (1.0 - 2.0 * nu);
            let normal = (ACROSS[0] - lame * (ALONG[0][0] + ALONG[1][1])) / (lame + 2.0 * shear);
            [
                [normal, 0.0, 0.0],
                [ACROSS[1] / shear, ALONG[0][0], ALONG[0][1]],
                [ACROSS[2] / shear, ALONG[1][0], ALONG[1][1]],
            ]
        });
        let stresses: [Tensor; 3] = std::array::from_fn(|i| materials[i].stress(symmetric(gradients[i])));
        for stress in stresses {
            let error = length(difference(stress[0], ACROSS)) / length(ACROSS);
            // Young's modulus times strain is up to 1e5 Pa, so a few digits cancel.
            assert!(error < 1e-10, "stress on the layers {:?}", stress[0]);
        }
        let displacement = |x: Vector| {
            let mut u = apply(gradients[0], [0.0, x[1], x[2]]);
            let mut start = 0.0;
            for (gradient, end) in gradients.iter().zip(LAYERS) {
                let inside = (x[0].min(end) - start).max(0.0);
                u = sum([u, apply(*gradient, [inside, 0.0, 0.0])]);
                start = end;
            }
            u
        };
        let stress = |x: Vector| stresses[layer_at(x[0])];

        let mut data = distorted_grid(Degree::Quadratic, [&across, &widths, &widths], 0.15, &LAYERS);
        let centre =
            |e: usize| data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][0]).sum::<f64>() / 4.0;
        let layer: Vec<_> = (0..data.elements.len()).map(|e| layer_at(centre(e))).collect();
        let of = |i: usize| (0..layer.len()).filter(|&e| layer[e] == i).collect();
        data.regions = (0..3).map(|i| (names[i].to_owned(), of(i))).collect();
        add_faces(&mut data, "lower", |x| x[0] == LAYERS[0]);
        add_faces(&mut data, "upper", |x| x[0] == LAYERS[1]);
        let whole = Mesh::new(data).expect("valid mesh");
        let split = whole.split(&["lower", "upper"]).expect("internal surfaces");
        assert!(split.nodes().len() > whole.nodes().len());

        let model = ElasticModel {
            elasticities: named((0..3).map(|i| (names[i], materials[i].elasticity()))),
            formulations: named(nearly.then_some(("adhesive", NearlyIncompressible))),
            supports: supports(&[("x0", IDENTITY.to_vec())]),
            ..Default::default()
        };
        for (joint, mesh) in [("bonded", &whole), ("split", &split)] {
            let case = format!("{adhesive_name}, {joint}");
            assert_exact(&case, mesh, &model, (&displacement, &stress, [0.0; 3]), IDENTITY, at_most);
        }
    }
}

/// Small steel cubes in a soft material, which they stiffen hardly at all. On coarse levels, each moves like a rigid body, so that its large entries cancel and only those of the soft material remain,
/// with the rounding errors of the large ones. The limit is that of the two backward errors and the condition number.
#[test]
fn small_stiff_parts_in_a_soft_material() {
    for (degree, cells) in [(Degree::Linear, 18), (Degree::Quadratic, 12)] {
        for soft in [1e6, 1e8] {
            let planes: Vec<f64> = [0.0].into_iter().chain(steps(0.0, 0.1, cells)).collect();
            let size = 0.1 / cells as f64;
            // Two by two by two cells in every six by six by six.
            let is_inside = |x: f64| (2.0..4.0).contains(&((x / size) % 6.0));
            let mut data = assembled(grid(degree, [&planes; 3]), |x| {
                Some(if x.into_iter().all(is_inside) { "steel" } else { "soft" })
            });
            add_faces(&mut data, "base", |x| x[2] == 0.0);
            add_faces(&mut data, "top", |x| x[2] == 0.1);
            let mesh = Mesh::new(data).expect("valid mesh");
            let model = ElasticModel {
                elasticities: named([
                    ("steel", Material::isotropic(2e11, 0.3).elasticity()),
                    ("soft", Material::isotropic(soft, 0.3).elasticity()),
                ]),
                supports: supports(&[("base", IDENTITY.to_vec())]),
                ..Default::default()
            };
            let tractions = named([("top", VectorValue::Uniform([1.0, 2.0, -3.0]))]);
            let loads = ElasticLoads { tractions, ..Default::default() };
            assert_accurate(&format!("{degree:?}, {soft:e} Pa"), &mesh, &model, &loads, None, f64::INFINITY);
        }
    }
}

/// One small part that is much stiffer than the rest, and has a higher Poisson's ratio. The largest eigenvalue of the scaled matrix belongs to it alone, and smoothing needs an estimate of this
/// eigenvalue.
#[test]
fn one_small_stiff_part_decides_the_largest_eigenvalue() {
    const CELLS: usize = 14;
    let planes: Vec<f64> = [0.0].into_iter().chain(steps(0.0, 0.14, CELLS)).collect();
    let is_inside = |x: f64| (0.06..0.08).contains(&x);
    let mut data = assembled(grid(Degree::Quadratic, [&planes; 3]), |x| {
        Some(if x.into_iter().all(is_inside) { "steel" } else { "soft" })
    });
    add_faces(&mut data, "base", |x| x[2] == 0.0);
    add_faces(&mut data, "top", |x| x[2] == 0.14);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([
            ("steel", Material::isotropic(2e11, 0.44).elasticity()),
            ("soft", Material::isotropic(1e3, 0.3).elasticity()),
        ]),
        supports: supports(&[("base", IDENTITY.to_vec())]),
        ..Default::default()
    };
    let observed = Observed::new(Multigrid::default(), false);
    let problem = Elastostatics::new(&mesh, &model, &observed).expect("valid model");
    let tractions = named([("top", VectorValue::Uniform([0.001, 0.002, -0.003]))]);
    problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("a part that is held");
    println!("{:?}", observed.last());
}

/// A steel beam 2000 times longer than high. Its bending is so soft compared with its elements that rounding changes the solution by about a thousandth, which is no reason to refuse it. The deflection is
/// `F L³ / (3 E I)`, without that by shear, which is smaller by a factor of about `(h / L)²`.
#[test]
fn slender_beams_are_solved() {
    const LENGTH: f64 = 2000.0;
    let mesh =
        Mesh::new(block(Degree::Quadratic, [LENGTH, 1.0, 1.0], [1000, 1, 1], 0.0)).expect("valid mesh");
    let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
    let tractions = named([("x1", VectorValue::Uniform([0.0, 0.0, 1.0]))]);
    let loads = ElasticLoads { tractions, ..Default::default() };
    let solvers: [&dyn LinearSolver; 2] = [&SparseCholesky, &Multigrid::default()];
    for (name, solver) in ["direct", "multigrid"].into_iter().zip(solvers) {
        let problem = Elastostatics::new(&mesh, &model, solver).expect("valid model");
        let values = problem.solve(&loads).unwrap_or_else(|error| panic!("{name}: {error}")).values;
        let ratio = largest(values) / (LENGTH.powi(3) / (3.0 * 200e9 / 12.0));
        println!("{name}: {ratio} times the deflection of a beam");
        // The mesh has only one cell in the section.
        assert!((ratio - 1.0).abs() < 0.02, "{name}: {ratio}");
    }
}

/// Two steel blocks that touch only along an edge, where one can turn about the other. Only a filler, softer by a factor of 1e-17 or less, holds it. Rounding of the steel's stiffness hides that, so no solution has a correct
/// digit, and its small residual does not tell. Whether coarse levels contain this motion depends on the number of cells.
#[test]
fn hinges_that_nothing_holds_are_errors() {
    for cells in 5..=12 {
        let planes: Vec<f64> = [0.0].into_iter().chain(steps(0.0, 0.1, 2 * cells)).collect();
        let depth: Vec<f64> = [0.0].into_iter().chain(steps(0.0, 0.05, cells)).collect();
        let mut data = assembled(grid(Degree::Linear, [&planes, &depth, &planes]), |x| {
            match (x[0] < 0.05, x[2] < 0.05) {
                (true, true) | (false, false) => Some("steel"),
                // One cell in the corner between the blocks.
                (false, true) if x[0] < 0.05 + 0.05 / cells as f64 && x[2] > 0.05 - 0.05 / cells as f64 => {
                    Some("filler")
                }
                _ => None,
            }
        });
        add_faces(&mut data, "base", |x| x[2] == 0.0);
        add_faces(&mut data, "top", |x| x[2] == 0.1);
        add_faces(&mut data, "side", |x| x[0] == 0.0);
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ElasticModel {
            elasticities: named([
                ("steel", Material::isotropic(2e11, 0.3).elasticity()),
                ("filler", Material::isotropic(1e-7, 0.3).elasticity()),
            ]),
            supports: supports(&[("base", IDENTITY.to_vec())]),
            ..Default::default()
        };
        let solvers: [&dyn LinearSolver; 2] = [&SparseCholesky, &Multigrid::default()];
        // The hinge carries all of the load, or a tiny part of it beside the block that is held.
        for (side, top) in [(0.0, 1e3), (1e3, 1e-5)] {
            let load = |value| VectorValue::Uniform([value, 0.0, 0.0]);
            let loads = ElasticLoads {
                tractions: named([("side", load(side)), ("top", load(top))]),
                ..Default::default()
            };
            for (name, solver) in ["direct", "multigrid"].into_iter().zip(solvers) {
                let result =
                    Elastostatics::new(&mesh, &model, solver).and_then(|problem| problem.solve(&loads));
                let is_refused = matches!(
                    &result,
                    Err(ElasticError::Solve(
                        SolveError::NotPositiveDefinite { .. } | SolveError::IllConditioned
                    ))
                );
                let largest = result.map(|found| largest(found.values));
                assert!(is_refused, "{cells} cells, {name}, {top} Pa: {largest:?} m");
            }
        }
    }
}

/// A glass block on three small pads of silicone rubber, 1e5 times softer than the steel below, under its weight and a force at the side. The block moves like a rigid body, held by 0.5 mm of rubber
/// in three places.
#[test]
fn a_block_on_soft_pads_agrees_with_the_direct_solver() {
    let widths = [0.0].into_iter().chain(steps(0.0, 0.05, 10)).collect::<Vec<_>>();
    let heights: Vec<_> = [0.0]
        .into_iter()
        .chain(steps(0.0, 0.01, 2))
        .chain(steps(0.01, 0.0105, 1))
        .chain(steps(0.0105, 0.0305, 4))
        .collect();
    let pads = [[0.01, 0.01], [0.04, 0.01], [0.025, 0.04]];
    let on_pad = |x: Vector| pads.iter().any(|p| (x[0] - p[0]).abs() < 0.005 && (x[1] - p[1]).abs() < 0.005);
    let mut data = assembled(grid(Degree::Quadratic, [&widths, &widths, &heights]), |x| match x[2] {
        z if z < 0.01 => Some("steel"),
        z if z > 0.0105 => Some("glass"),
        _ => on_pad(x).then_some("pads"),
    });
    add_faces(&mut data, "base", |x| x[2] == 0.0);
    add_faces(&mut data, "side", |x| x[0] == 0.05 && x[2] >= 0.0105);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([
            ("steel", Material::isotropic(200e9, 0.3).elasticity()),
            ("pads", Material::isotropic(2e6, 0.4999).elasticity()),
            ("glass", Material::isotropic(80e9, 0.2).elasticity()),
        ]),
        densities: named([("steel", 7800.0), ("pads", 1100.0), ("glass", 2500.0)]),
        formulations: named([("pads", NearlyIncompressible)]),
        supports: supports(&[("base", IDENTITY.to_vec())]),
        ..Default::default()
    };
    let loads = ElasticLoads {
        tractions: named([("side", VectorValue::Uniform([-200.0, 500.0, 0.0]))]),
        gravity: Some([0.0, 0.0, -9.81]),
        ..Default::default()
    };
    assert_accurate("block on pads", &mesh, &model, &loads, None, f64::INFINITY);
}

/// Three bodies that do not touch, of steel, rubber and glass, in one system. Each has its own kind of support. A bar under the tension `p` along z has the exact displacement `p / E (-ν x, -ν y, z)` from a
/// point on its axis; here `p = 1e-4 E`, so that all move by similar amounts although their stiffness differs by 1e5. An iteration that only looks at the stiff parts leaves the soft one wrong.
#[test]
fn separate_bodies_are_all_solved() {
    const STRAIN: f64 = 1e-4;
    let parts = [
        ("steel", Material::isotropic(200e9, 0.3), 0.00),
        ("rubber", Material::isotropic(2e6, 0.45), 0.04),
        ("glass", Material::isotropic(80e9, 0.2), 0.08),
    ];
    let part_at = |x: f64| parts.iter().position(|&(.., start)| x > start - 1e-9 && x < start + 0.03 + 1e-9);
    let along_x: Vec<_> = (0..=22).map(|i| 0.005 * f64::from(i)).collect();
    let along_y: Vec<_> = (0..=5).map(|i| 0.006 * f64::from(i)).collect();
    let along_z: Vec<_> = (0..=6).map(|i| 0.005 * f64::from(i)).collect();
    let height = along_z[6];
    let whole = distorted_grid(Degree::Quadratic, [&along_x, &along_y, &along_z], 0.15, &along_x);
    let mut data = assembled(whole, |x| part_at(x[0]).map(|i| parts[i].0));
    add_faces(&mut data, "top", |x| x[2] == height);
    add_faces(&mut data, "steel_base", |x| x[2] == 0.0 && part_at(x[0]) == Some(0));
    add_faces(&mut data, "rubber_base", |x| x[2] == 0.0 && part_at(x[0]) == Some(1));
    add_faces(&mut data, "glass_base", |x| x[2] == 0.0 && part_at(x[0]) == Some(2));
    add_faces(&mut data, "rubber_side", |x| x[0] == along_x[8]);
    // Three nodes alone hold the glass, and one keeps the rubber from sliding along its oblique support.
    for (name, at) in
        [("a", [0.08, 0.0, 0.0]), ("b", [0.11, 0.0, 0.0]), ("c", [0.08, 0.03, 0.0]), ("d", [0.04, 0.0, 0.0])]
    {
        let node = data.nodes.iter().position(|&x| length(difference(x, at)) < 1e-9).expect("a corner");
        data.node_sets.push((name.to_owned(), vec![node]));
    }
    let mesh = Mesh::new(data).expect("valid mesh");
    let [x, y, z] = IDENTITY;
    let model = ElasticModel {
        elasticities: named(parts.map(|(name, material, _)| (name, material.elasticity()))),
        supports: supports(&[
            ("steel_base", vec![x, y, z]),
            ("rubber_base", vec![z]),
            ("rubber_side", vec![[1.0, 1.0, 0.0]]),
            ("d", vec![y]),
            ("a", vec![x, y, z]),
            ("b", vec![y, z]),
            ("c", vec![z]),
        ]),
        ..Default::default()
    };
    let exact = |x: Vector| {
        let (_, material, start) = parts[part_at(x[0]).expect("inside a part")];
        let from = difference(x, [start + 0.015, 0.015, 0.0]);
        let nu = material.constants.poisson[0];
        [-nu * STRAIN * from[0], -nu * STRAIN * from[1], STRAIN * from[2]]
    };
    let tension = |x: Vector| {
        let (_, material, _) = parts[part_at(x[0]).expect("inside a part")];
        [0.0, 0.0, STRAIN * material.constants.young[0]]
    };
    let pull_down = |x: Vector| scaled(-1.0, tension(x));
    let loads = ElasticLoads {
        displacements: model
            .supports
            .keys()
            .map(|name| (name.clone(), VectorValue::Function(&exact)))
            .collect(),
        // The faces at z = 0 are pulled the other way, by the supports of steel and rubber, and by a load where three nodes alone hold the glass.
        tractions: named([
            ("top", VectorValue::Function(&tension)),
            ("glass_base", VectorValue::Function(&pull_down)),
        ]),
        ..Default::default()
    };
    assert_accurate("separate bodies", &mesh, &model, &loads, Some(&exact), f64::INFINITY);
}

// Load cases.

/// Displacement for a pressure and a traction in Pa on a clamped plate.
fn plate_loads(pressure: f64, traction: Vector) -> ElasticLoads<'static> {
    ElasticLoads {
        pressures: named([("z1", Value::Uniform(pressure))]),
        tractions: named([("x1", VectorValue::Uniform(traction))]),
        ..Default::default()
    }
}

/// One factorization serves any number of loads, in any order and of any size.
///
/// The iteration is linear in the load except for when it ends, and its decisions depend on ratios alone. Powers of two change no digit of any product or sum, so a load times `2ⁿ` must give exactly the displacement times `2ⁿ`. Other
/// factors change the rounding, and results agree up to [`limit`].
#[test]
fn one_factorization_serves_all_loads() {
    let mesh = Mesh::new(plate(16, 0.1)).expect("valid mesh");
    let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
    let limit = {
        let direct = Observed::new(SparseCholesky, true);
        Elastostatics::new(&mesh, &model, &direct).expect("valid model");
        limit(direct.condition(), MAX_BACKWARD_ERROR)
    };
    let observed = Observed::new(Multigrid::default(), false);
    let problem = Elastostatics::new(&mesh, &model, &observed).expect("valid model");
    let solve = |pressure: f64, traction: Vector| {
        problem.solve(&plate_loads(pressure, traction)).expect("valid loads").values
    };
    let (pressure, traction) = (1e4, [3e5, -2e5, 1e5]);
    let first = solve(pressure, [0.0; 3]);
    let second = solve(0.0, traction);
    let times = |factor: f64, values: &[Vector]| -> Vec<Vector> {
        values.iter().map(|&u| scaled(factor, u)).collect()
    };

    let zero = problem.solve(&plate_loads(0.0, [0.0; 3])).expect("nothing to solve");
    assert!(zero.values.iter().flatten().all(|&u| u == 0.0));
    assert_eq!(zero.backward_error, 0.0);
    assert_eq!(observed.last().iterations, 0);

    // 2 u₁ - 3 u₂, whose own errors add up.
    let both = solve(2.0 * pressure, scaled(-3.0, traction));
    let expected: Vec<_> =
        first.iter().zip(&second).map(|(&a, &b)| sum([scaled(2.0, a), scaled(-3.0, b)])).collect();
    let sizes = [times(2.0, &first), times(3.0, &second)].map(largest);
    let scale = largest(expected.iter().copied());
    let allowed = limit * (1.0 + (sizes[0] + sizes[1]) / scale);
    let error = relative_difference(&both, &expected);
    println!("superposition: error {error:.1e}, limit {allowed:.1e}");
    assert!(error <= allowed, "superposition: error {error:e}, limit {allowed:e}");

    // About 1e-200 and 1e200.
    for exponent in [-664, 664] {
        let factor = 2_f64.powi(exponent);
        assert!(solve(factor * pressure, [0.0; 3]) == times(factor, &first), "2^{exponent}");
    }
    for factor in [1e-200, 1e200] {
        let error = relative_difference(&times(1.0 / factor, &solve(factor * pressure, [0.0; 3])), &first);
        println!("{factor:e}: error {error:.1e}, limit {limit:.1e}");
        assert!(error <= limit, "{factor:e}: error {error:e}, limit {limit:e}");
    }
    assert!(solve(pressure, [0.0; 3]) == first, "earlier loads must leave no trace");
}

/// The same digits for any number of threads. Sums must therefore be formed in an order that does not depend on them, also in the coarse problems. The assembled matrix does not depend on them either.
#[test]
fn the_number_of_threads_changes_no_digit() {
    let mesh = Mesh::new(plate(16, 0.1)).expect("valid mesh");
    let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
    let solve = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("threads");
        pool.install(|| {
            let observed = Observed::new(Multigrid::default(), false);
            let problem = Elastostatics::new(&mesh, &model, &observed).expect("valid model");
            let values = problem.solve(&plate_loads(1e4, [3e5, -2e5, 1e5])).expect("valid loads").values;
            (values, observed.last().iterations)
        })
    };
    let (expected, iterations) = solve(1);
    for threads in [2, 8] {
        let (found, count) = solve(threads);
        assert_eq!(count, iterations, "{threads} threads");
        assert!(found == expected, "{threads} threads: other digits");
    }
}

// Choice of the solver.

/// Notes the predicted size of the factor of the direct solver.
#[derive(Default)]
struct Predicted(Mutex<usize>);

impl LinearSolver for Predicted {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        let analysis = SparseCholesky.analyse(matrix, structure)?;
        *self.0.lock().expect("no panic") = analysis.factor_bytes();
        Ok(analysis)
    }
}

/// Large elastic problems are solved with multigrid. With nearly incompressible regions, which take many more iterations, the factor may be four times as large before.
#[test]
fn the_automatic_choice_depends_on_the_factor_and_the_formulation() {
    let mesh = Mesh::new(block(Degree::Quadratic, [0.1; 3], [3; 3], 0.0)).expect("valid mesh");
    let standard = model(&Material::isotropic(2e6, 0.3), &[("x0", IDENTITY.to_vec())]);
    let soft = ElasticModel { formulations: named([("body", NearlyIncompressible)]), ..standard.clone() };
    for (model, times) in [(standard, 1), (soft, 4)] {
        let predicted = Predicted::default();
        let direct = Elastostatics::new(&mesh, &model, &predicted).expect("valid model").solver_name();
        let bytes = *predicted.0.lock().expect("no panic");
        let chosen = |max_factor_bytes| {
            let problem = Elastostatics::new(&mesh, &model, &Automatic { max_factor_bytes });
            problem.expect("valid model").solver_name()
        };
        assert_eq!(direct, "sparse Cholesky");
        assert_eq!(chosen(bytes.div_ceil(times)), direct);
        assert_eq!(chosen(bytes.div_ceil(times) - 1), "conjugate gradients with multigrid");
        assert_eq!(chosen(Automatic::default().max_factor_bytes), direct);
    }
}

// Number of iterations.

/// Unknowns and iterations of a block of steel that is held at one end, `x0`, and loaded at the other one. Nodes are moved by up to a tenth of a cell, as unstructured meshes have no
/// repeating pattern, and by the same distribution for every number of cells.
fn count(size: Vector, cells: [usize; 3]) -> Solved {
    let mesh = Mesh::new(block(Degree::Quadratic, size, cells, 0.1)).expect("valid mesh");
    let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
    let observed = Observed::new(Multigrid::default(), false);
    let problem = Elastostatics::new(&mesh, &model, &observed).expect("valid model");
    let tractions = named([("x1", VectorValue::Uniform([3e5, -2e5, 1e5]))]);
    problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("valid loads");
    observed.last()
}

/// Growth of the number of iterations of a cube and of a plate, 8:8:1, whose cells are all cubes, so that only their size changes. The plate bends, which takes a correct treatment of rotations; the cube is mostly sheared.
/// Without coarse problems, the number of iterations grows as the inverse of the cell size.
///
/// Iterations end at a given backward error, which needs fewer digits from the iteration in finer meshes, because `‖K‖ ‖x‖ / ‖f‖` also grows as the inverse of the cell size. Between 1e5 and 1e6 unknowns, that hides a growth of only 3 to 4 %: 10.1 instead of
/// 10.4 digits for the cube and 8.6 instead of 8.9 for the plate.
#[track_caller]
fn assert_bounded(cells: [[usize; 2]; 2], growth: f64) {
    for ((name, size, thin), [coarse, fine]) in
        [("cube", [0.1; 3], 1), ("plate", PLATE, 8)].into_iter().zip(cells)
    {
        let [first, second] = [coarse, fine].map(|n| count(size, [n, n, n / thin]));
        let found = second.iterations as f64 / first.iterations as f64;
        println!(
            "{name}: {} and {} iterations with {} and {} unknowns, growth {found:.2}",
            first.iterations, second.iterations, first.unknowns, second.unknowns
        );
        assert!(found < growth, "{name}: {first:?}, {second:?}");
    }
}

/// From 6000 to 45 000 unknowns for the cube, and from 16 000 to 112 000 for the plate. Cells become half as large, which doubles the number of iterations without coarse problems. Small problems have fewer coarse levels, whose effect ends with more levels, so the
/// growth here is no less than between large problems.
#[test]
fn iterations_hardly_grow() {
    assert_bounded([[6, 12], [16, 32]], 1.5);
}

/// From 105 000 to 1 059 000 unknowns for the cube, and from 112 000 to 569 000 for the plate. Two problems with a million unknowns in one process would need more than 8 GB.
#[test]
#[ignore = "slow: a problem with a million unknowns"]
fn iterations_hardly_grow_up_to_a_million_unknowns() {
    assert_bounded([[16, 35], [32, 56]], 1.5);
}

/// Diagonal scaling does not help against the weak bending of a thin plate. Given ten times as many iterations as multigrid needs, which is more than the same work, conjugate gradients with diagonal scaling are still not accurate. They do get there in the end: with 1e-14 as
/// the only criterion, they took about 1260 iterations for 16 000 unknowns and 2500 for 112 000.
#[track_caller]
fn assert_plate_needs_multigrid(cells: usize) {
    let with_multigrid = count(PLATE, [cells, cells, cells / 8]);
    let mesh =
        Mesh::new(block(Degree::Quadratic, PLATE, [cells, cells, cells / 8], 0.1)).expect("valid mesh");
    let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
    let max_iterations = 10 * with_multigrid.iterations;
    let solver = ConjugateGradients { max_iterations };
    let problem = Elastostatics::new(&mesh, &model, &solver).expect("valid model");
    let result = problem.solve(&plate_loads(0.0, [3e5, -2e5, 1e5])).map(|_| ());
    println!("{with_multigrid:?}, with diagonal scaling {result:?}");
    match result {
        Err(ElasticError::Solve(SolveError::NotConverged { iterations, .. })) => {
            assert_eq!(iterations, max_iterations);
        }
        other => panic!("diagonal scaling: {other:?}"),
    }
}

#[test]
fn plates_need_far_fewer_iterations_than_with_diagonal_scaling() {
    assert_plate_needs_multigrid(16);
}

#[test]
#[ignore = "slow: a plate with 112 000 unknowns"]
fn large_plates_need_far_fewer_iterations_than_with_diagonal_scaling() {
    assert_plate_needs_multigrid(32);
}

// Errors.

/// Points of a cubic grid with [`Lattice::N`] of them per direction, each with three unknowns. Neighbours are joined by springs of the stiffness B in N/m, and with `walls` also the outer points and fixed points one step outside. The
/// matrix is then the product of the 7-point Laplacian L and B:
///
/// ```text
/// B = [4 1 0; 1 3 1; 0 1 2],   B⁻¹ = [5 -2 1; -2 8 -4; 1 -4 11] / 18,   ‖B‖ = 5,   ‖B⁻¹‖ = 16/18 .
/// ```
///
/// `‖L‖ = 12`. `w = i (N + 1 - i) / 2`, with the number i of a point along one axis, has the second difference -1 along it and is not negative outside, so that `L w ≥ 1`. As L⁻¹ has no negative entries, `‖L⁻¹‖ ≤ max w = (N + 1)² / 8`.
/// Therefore `κ ≤ 12 · 5 · (N + 1)² / 8 · 16/18`. Entries, integer solutions and their loads have no rounding errors.
struct Lattice {
    unknowns: Vec<Unknown>,
    coordinates: Vec<Vector>,
}

impl Lattice {
    const N: usize = 13;
    const POINTS: usize = Self::N * Self::N * Self::N;
    const SIZE: usize = 3 * Self::POINTS;
    /// `2 κ η`, as the matrix and the load are exact.
    const LIMIT: f64 =
        2.0 * 60.0 * ((Self::N + 1) * (Self::N + 1)) as f64 / 8.0 * 16.0 / 18.0 * MAX_BACKWARD_ERROR;

    fn new() -> Self {
        let position = |p: usize| [p % Self::N, p / Self::N % Self::N, p / Self::N / Self::N];
        Self {
            unknowns: (0..Self::SIZE).map(|i| Unknown { entity: i / 3, component: i % 3 }).collect(),
            // Points 1 mm apart.
            coordinates: (0..Self::POINTS).map(|p| position(p).map(|i| 1e-3 * i as f64)).collect(),
        }
    }

    /// The matrix times `scale`, with the stiffness of the walls times `walls`, plus the `changes`: a value for a pair of unknowns and its mirror image.
    fn matrix(&self, scale: f64, walls: f64, changes: &[([usize; 2], f64)]) -> SymmetricMatrix {
        const B: Tensor = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let strides = [1, Self::N, Self::N * Self::N];
        let of = |p: usize| [3 * p, 3 * p + 1, 3 * p + 2];
        let (mut springs, mut held) = (Vec::new(), Vec::new());
        for p in 0..Self::POINTS {
            let at = strides.map(|stride| p / stride % Self::N);
            for (i, stride) in at.into_iter().zip(strides) {
                if i + 1 < Self::N {
                    let ([a, b, c], [d, e, f]) = (of(p), of(p + stride));
                    springs.push([a, b, c, d, e, f]);
                }
                held.extend([i == 0, i + 1 == Self::N].into_iter().filter(|&at_wall| at_wall).map(|_| of(p)));
            }
        }
        let mut matrix = SymmetricMatrix::with_pattern(Self::SIZE, springs.iter().map(|all| &all[..]));
        let spring = |_| {
            let sign = |a: usize, b: usize| if a / 3 == b / 3 { scale } else { -scale };
            let row = |a: usize| std::array::from_fn(|b| sign(a, b) * B[a % 3][b % 3]);
            Ok::<[[f64; 6]; 6], ()>(std::array::from_fn(row))
        };
        matrix.add(&springs, spring).expect("no local matrix fails");
        let wall = |_| Ok::<Tensor, ()>(B.map(|row| scaled(scale * walls, row)));
        matrix.add(&held, wall).expect("no local matrix fails");
        let pairs: Vec<_> = changes.iter().map(|(pair, _)| *pair).collect();
        let change = |k: usize| {
            let ([i, j], value): ([usize; 2], f64) = changes[k];
            Ok::<_, ()>(if i == j { [[value, 0.0], [0.0, 0.0]] } else { [[0.0, value], [value, 0.0]] })
        };
        matrix.add(&pairs, change).expect("no local matrix fails");
        matrix
    }

    fn analyse(&self, solver: Multigrid) -> Box<dyn Analysis> {
        let structure = Structure::new(&self.unknowns, &self.coordinates);
        solver.analyse(&self.matrix(1.0, 1.0, &[]), &structure).expect("the structure fits")
    }

    /// Integers from -50 to 50 without a pattern.
    fn integers() -> Vec<f64> {
        (0..Self::SIZE).map(|i| ((i * i * 7919 + 104_729 * i) % 101) as f64 - 50.0).collect()
    }
}

#[track_caller]
fn assert_integers(solution: &Solution, case: &str) {
    let expected = Lattice::integers();
    let error = solution.values.iter().zip(&expected).fold(0.0, |max: f64, (a, b)| max.max((a - b).abs()));
    let error = error / maximum(&expected);
    println!("{case}: {} iterations, error {error:.1e}, limit {:.1e}", solution.iterations, Lattice::LIMIT);
    assert!(error <= Lattice::LIMIT, "{case}: error {error:e}");
}

/// A failure leaves the analysis usable.
#[test]
fn matrices_that_are_not_positive_definite_are_errors() {
    let lattice = Lattice::new();
    let analysis = lattice.analyse(Multigrid::default());
    let solve = |matrix: SymmetricMatrix, load: &[f64]| analysis.factorize(matrix)?.solve(load);
    let middle = Lattice::SIZE / 2;
    for bad in [0, middle, Lattice::SIZE - 1] {
        let result = solve(lattice.matrix(1.0, 1.0, &[([bad, bad], -1000.0)]), &Lattice::integers());
        assert!(matches!(result, Err(SolveError::NotPositiveDefinite { .. })), "unknown {bad}: {result:?}");
    }

    // The diagonal stays positive. Equal displacements of 1 m of two neighbours along their first axes have the energy 2 · (24 - 44) J, which a load along them brings into the iteration.
    let pair = [3 * (middle / 3), 3 * (middle / 3) + 3];
    let mut load = vec![0.0; Lattice::SIZE];
    pair.iter().for_each(|&i| load[i] = 1.0);
    let result = solve(lattice.matrix(1.0, 1.0, &[(pair, -40.0)]), &load);
    assert!(matches!(result, Err(SolveError::NotPositiveDefinite { .. })), "pair: {result:?}");

    // Nothing holds the points, but a force moves them. Rounding can hide that, and a huge displacement would have a small backward error.
    let mut load = vec![0.0; Lattice::SIZE];
    load[middle] = 1.0;
    let result = solve(lattice.matrix(1.0, 0.0, &[]), &load);
    assert!(
        matches!(result, Err(SolveError::NotPositiveDefinite { .. } | SolveError::IllConditioned)),
        "without walls: {result:?}"
    );

    let good = lattice.matrix(1.0, 1.0, &[]);
    let load = good.multiply(&Lattice::integers());
    assert_integers(&solve(good, &load).expect("positive definite"), "after failures");
}

/// The limit holds exactly, also within a calculation with elements.
#[test]
fn too_few_iterations_are_an_error() {
    let lattice = Lattice::new();
    let matrix = lattice.matrix(1.0, 1.0, &[]);
    let load = matrix.multiply(&Lattice::integers());
    for max_iterations in [0, 1, 3] {
        let solver = Multigrid { max_iterations };
        let factorization = lattice.analyse(solver).factorize(matrix.clone()).expect("positive definite");
        match factorization.solve(&load) {
            Err(SolveError::NotConverged { iterations, backward_error }) => {
                assert_eq!(iterations, max_iterations);
                assert!(backward_error > MAX_BACKWARD_ERROR, "{backward_error:e}");
            }
            other => panic!("{max_iterations} iterations: {other:?}"),
        }
        let zero = factorization.solve(&vec![0.0; Lattice::SIZE]).expect("nothing to solve");
        assert!(zero.values.iter().all(|&x| x == 0.0) && zero.iterations == 0);

        let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [7, 5, 5], 0.1)).expect("valid mesh");
        let model = model(&Material::isotropic(200e9, 0.3), &[("x0", IDENTITY.to_vec())]);
        let problem = Elastostatics::new(&mesh, &model, &solver).expect("valid model");
        let result = problem.solve(&plate_loads(1e4, [0.0; 3])).map(|_| ());
        assert!(
            matches!(result, Err(ElasticError::Solve(SolveError::NotConverged { iterations, .. })) if iterations == max_iterations),
            "{max_iterations} iterations: {result:?}"
        );
    }
}

#[test]
fn values_that_are_not_finite_are_errors() {
    let lattice = Lattice::new();
    let analysis = lattice.analyse(Multigrid::default());
    let factorization = analysis.factorize(lattice.matrix(1.0, 1.0, &[])).expect("positive definite");
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for pair in [[0, 0], [1, 4], [Lattice::SIZE - 1, Lattice::SIZE - 1]] {
            let result = analysis.factorize(lattice.matrix(1.0, 1.0, &[(pair, value)])).err();
            assert!(matches!(result, Some(SolveError::NotFinite(_))), "{value} at {pair:?}: {result:?}");
        }
        for unknown in [0, Lattice::SIZE - 1] {
            let mut load = Lattice::integers();
            load[unknown] = value;
            let result = factorization.solve(&load);
            assert!(matches!(result, Err(SolveError::NotFinite(_))), "{value} at {unknown}: {result:?}");
        }
    }

    // Displacements near 1e309 are not numbers. The load 1e307 is one, and so are all products with entries of the matrix.
    let weak = analysis.factorize(lattice.matrix(1e-3, 1.0, &[])).expect("positive definite");
    let result = weak.solve(&vec![1e307; Lattice::SIZE]);
    assert!(matches!(result, Err(SolveError::Inaccurate { .. })), "{result:?}");
}

#[test]
fn data_that_do_not_fit_are_errors() {
    let lattice = Lattice::new();
    let matrix = lattice.matrix(1.0, 1.0, &[]);
    let solver = Multigrid::default();
    let size = Lattice::SIZE;
    // Too few and too many unknowns, and points without coordinates.
    let longer: Vec<_> = (0..size + 3).map(|i| Unknown { entity: i / 3, component: i % 3 }).collect();
    let more = vec![[0.0; 3]; Lattice::POINTS + 1];
    for (unknowns, coordinates) in [
        (&lattice.unknowns[..size - 1], &lattice.coordinates[..]),
        (&longer, &more),
        (&[], &lattice.coordinates),
        (&lattice.unknowns, &lattice.coordinates[..Lattice::POINTS - 1]),
        (&lattice.unknowns, &[]),
    ] {
        let error = solver.analyse(&matrix, &Structure::new(unknowns, coordinates)).err();
        let case = format!("{} unknowns, {} points", unknowns.len(), coordinates.len());
        assert!(matches!(error, Some(SolveError::Size { .. })), "{case}: {error:?}");
    }
    // Points without unknowns are allowed.
    assert!(solver.analyse(&matrix, &Structure::new(&lattice.unknowns, &more)).is_ok());

    let analysis = lattice.analyse(solver);
    let diagonal = |size: usize| {
        let mut matrix = SymmetricMatrix::with_pattern(size, []);
        let all: Vec<_> = (0..size).map(|i| [i]).collect();
        matrix.add(&all, |_| Ok::<_, ()>([[1.0]])).expect("no local matrix fails");
        matrix
    };
    let error = analysis.factorize(diagonal(size - 3)).err();
    assert!(
        matches!(error, Some(SolveError::Size { expected, found, .. }) if expected == size && found == size - 3),
        "{error:?}"
    );
    assert_eq!(analysis.factorize(diagonal(size)).err(), Some(SolveError::Pattern));

    let factorization = analysis.factorize(matrix).expect("positive definite");
    for length in [0, size - 1, size + 1] {
        let result = factorization.solve(&vec![1.0; length]);
        assert!(
            matches!(result, Err(SolveError::Size { expected, found, .. }) if expected == size && found == length),
            "load of length {length}: {result:?}"
        );
    }
}

/// Positions only help to find good coarse problems. If they do not belong to the matrix, rigid motions calculated from them are useless or not independent. The iteration may then fail,
/// but a solution must still be right.
#[test]
fn misleading_coordinates_give_no_wrong_solution() {
    let mut lattice = Lattice::new();
    let matrix = lattice.matrix(1.0, 1.0, &[]);
    let load = matrix.multiply(&Lattice::integers());
    type Place = fn(usize) -> Vector;
    let places: [(&str, Place); 4] = [
        ("one point", |_| [1.0; 3]),
        ("a line", |p| [p as f64, 0.0, 0.0]),
        ("huge", |p| [1e307 * (p % 13) as f64, 0.0, 1e307 * (p % 7) as f64]),
        ("not a number", |p| [if p == 5 { f64::NAN } else { p as f64 }, f64::INFINITY, 0.0]),
    ];
    for (case, place) in places {
        lattice.coordinates = (0..Lattice::POINTS).map(place).collect();
        let structure = Structure::new(&lattice.unknowns, &lattice.coordinates);
        let result = Multigrid { max_iterations: 2000 }
            .analyse(&matrix, &structure)
            .and_then(|analysis| analysis.factorize(matrix.clone()))
            .and_then(|factorization| factorization.solve(&load));
        match result {
            Ok(solution) => assert_integers(&solution, case),
            Err(error) => println!("{case}: {error}"),
        }
    }
}

// The exact solutions themselves.

/// Hooke's law and equilibrium of [`bent_plate`], by central differences with the step δ. The displacement is quadratic and the stress linear, and central differences are exact for both. Rounding leaves `1e-16 |u| / δ` = 1e-15 in strains of 5e-4, or 2e-12 of them.
#[test]
fn the_bent_plate_satisfies_its_equations() {
    const STEP: f64 = 1e-4;
    let material = Material::isotropic(70e9, 0.33);
    let [a, b] = [0, 1].map(|i| largest(bent_plate(&material, scaled(i as f64, PLATE)).1));
    let scale = a.max(b);
    for i in 0..64 {
        let x: Vector = std::array::from_fn(|d| PLATE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
        let shifted = |d: usize, step: f64| {
            bent_plate(&material, std::array::from_fn(|k| x[k] + if k == d { step } else { 0.0 }))
        };
        let pairs = [0, 1, 2].map(|d| (shifted(d, STEP), shifted(d, -STEP)));
        let slopes = pairs.map(|(after, before)| scaled(0.5 / STEP, difference(after.0, before.0)));
        let stress = bent_plate(&material, x).1;
        let hooke = material.stress(symmetric(transposed(slopes)));
        let error = largest(std::array::from_fn::<_, 3, _>(|r| difference(hooke[r], stress[r])));
        assert!(error <= 1e-10 * scale, "{x:?}: Hooke's law {error:e} of {scale:e} Pa");
        // The row d of the symmetric stress is the force on the face across the axis d.
        let divergence = sum([0, 1, 2].map(|d| {
            let (after, before) = (pairs[d].0.1, pairs[d].1.1);
            scaled(0.5 / STEP, difference(after[d], before[d]))
        }));
        assert!(length(divergence) * PLATE[2] <= 1e-10 * scale, "{x:?}: {divergence:?} N/m³");
        assert!(dot(stress[2], stress[2]).sqrt() <= 1e-12 * scale, "{x:?}: the faces are free");
    }
}

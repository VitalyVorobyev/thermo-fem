//! Steady conduction with conductivities that depend on temperature, against exact solutions.
//!
//! Temperature errors are relative to the range of the temperature in the body, never to its absolute value, and errors
//! of heat flows to the total inflow. Exact solutions follow from Kirchhoff's transformation: with `Θ(T) = ∫ k dT`, the flux is `-∇Θ`, so that Θ
//! satisfies the linear equation `-ΔΘ = Q`.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use thermo_fem::linsolve::{ConjugateGradients, LinearSolver, SolveError, SparseCholesky};
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, STEFAN_BOLTZMANN, SteadyConduction, SteadyTemperature, ThermalError,
    ThermalLoads, Value,
};
use validation::meshes::{Degree, block, distorted_grid, divide, hollow_cylinder};
use validation::quadrature::l2_error;

type Vector = [f64; 3];
type Tensor = [Vector; 3];
/// Pairs of temperature in K and conductivity in W/(m K).
type Points<'a> = &'a [(f64, f64)];

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
/// Largest imbalance of the heat flows relative to the total inflow.
const BALANCE: f64 = 1e-9;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
/// Name of a face, its axis, and the sign of its outward normal.
const FACES: [(&str, usize, f64); 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];
const SIZE: Vector = [0.1, 0.08, 0.06];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn names<const N: usize>(names: [&str; N]) -> BTreeSet<String> {
    names.map(str::to_owned).into()
}

fn isotropic(points: Points<'_>) -> Conductivity {
    let entries = points.iter().map(|&(t, k)| (t, Conductivity::isotropic(k).expect("positive")));
    Conductivity::table(entries).expect("ascending temperatures")
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn apply(matrix: Tensor, a: Vector) -> Vector {
    matrix.map(|row| dot(row, a))
}

/// `a + s b`.
fn add(a: Vector, s: f64, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + s * b[i])
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b.abs()) })
}

/// Largest difference in K at the nodes.
fn largest_error(mesh: &Mesh, values: &[f64], exact: impl Fn(Vector) -> f64) -> f64 {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    largest(values.iter().zip(mesh.nodes()).map(|(value, &x)| value - exact(x)))
}

/// Solves, and checks that the heat flows balance.
#[track_caller]
fn solve(mesh: &Mesh, model: &ConductionModel, loads: &ThermalLoads<'_>, case: &str) -> SteadyTemperature {
    let problem = SteadyConduction::new(mesh, model, &SparseCholesky).expect("valid model");
    let found = problem.solve(loads).unwrap_or_else(|error| panic!("{case}: {error}"));
    assert_balanced(&found.heat, case);
    found
}

#[track_caller]
fn assert_balanced(heat: &HeatBalance, case: &str) {
    let (imbalance, inflow) = (heat.net_flow(), heat.total_inflow());
    assert!(inflow > 0.0 && imbalance.abs() <= BALANCE * inflow, "{case}: {imbalance:e} W of {inflow} W");
}

/// Checks a heat flow in W relative to `scale`.
#[track_caller]
fn assert_heat(found: f64, expected: f64, scale: f64, case: &str) {
    let error = (found - expected).abs() / scale;
    assert!(error <= SOLVER_PRECISION, "{case}: {found} W instead of {expected} W, error {error:e}");
}

/// Observed orders between meshes with these numbers of cells per direction.
fn orders(errors: &[f64], cells: &[usize]) -> Vec<f64> {
    (1..cells.len())
        .map(|i| (errors[i - 1] / errors[i]).ln() / (cells[i] as f64 / cells[i - 1] as f64).ln())
        .collect()
}

#[track_caller]
fn assert_order(errors: &[f64], cells: &[usize], order: f64, case: &str) {
    let observed = orders(errors, cells);
    println!("{case}: errors {} K with {cells:?} cells, orders {observed:.3?}", short(errors));
    assert!((observed[observed.len() - 1] - order).abs() < 0.15, "{case}: orders {observed:?}");
}

// Solutions that the elements contain.

/// Material axes as columns: a rotation by 150.07 degrees about (2, 3, 1).
fn axes() -> Tensor {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

/// Temperatures between which all solutions of this section lie, and the principal conductivities there. Two change in opposite directions.
const SEGMENT: [(f64, Vector); 2] = [(280.0, [10.0, 2.0, 5.0]), (420.0, [4.0, 8.0, 15.0])];

/// The table continues on both sides with entirely different values, so that a wrong segment shows.
fn orthotropic() -> Conductivity {
    let axes = Orientation::from_matrix(axes()).expect("a rotation");
    let points = [(200.0, [30.0, 1.0, 1.0]), SEGMENT[0], SEGMENT[1], (500.0, [1.0, 40.0, 1.0])];
    let entries = points.map(|(t, k)| (t, Conductivity::orthotropic(k, &axes).expect("positive")));
    Conductivity::table(entries).expect("ascending temperatures")
}

/// `R diag(v) Rᵀ`.
fn turned(v: Vector) -> Tensor {
    let r = axes();
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|a| r[i][a] * v[a] * r[j][a]).sum()))
}

/// Derivative of the tensor with respect to the temperature, in W/(m K²).
fn slope() -> Tensor {
    let [(cold, low), (hot, high)] = SEGMENT;
    turned(std::array::from_fn(|a| (high[a] - low[a]) / (hot - cold)))
}

fn tensor(t: f64) -> Tensor {
    let (base, slope) = (turned(SEGMENT[0].1), slope());
    std::array::from_fn(|i| add(base[i], t - SEGMENT[0].0, slope[i]))
}

const GRADIENT: Vector = [300.0, -450.0, 250.0];

/// Film coefficients of the block faces in W/(m² K). All differ, so that an exchange between surfaces shows.
const FILM: [f64; 6] = [60.0, 80.0, 50.0, 70.0, 90.0, 40.0];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Temperature,
    Flux,
    Convection,
}
use Kind::{Convection, Flux, Temperature};

/// Calls `use_loads` with the boundary data and the source of a field: its values, its flux `k ∇T` against the gradient, and its source. With
/// `q = n·k∇T`, the ambient temperature is `T + q / h`. The same holds for changes of all quantities.
fn with_loads<R>(
    kinds: [Kind; 6],
    field: &(dyn Fn(Vector) -> f64 + Sync),
    flux: &(dyn Fn(Vector) -> Vector + Sync),
    source: &(dyn Fn(Vector) -> f64 + Sync),
    use_loads: impl FnOnce(&ThermalLoads<'_>) -> R,
) -> R {
    let inflow = FACES.map(|(_, axis, sign)| move |x: Vector| sign * flux(x)[axis]);
    let ambient: [_; 6] =
        std::array::from_fn(|i| move |x: Vector| field(x) + FACES[i].2 * flux(x)[FACES[i].1] / FILM[i]);
    let mut loads = ThermalLoads::default();
    loads.sources.insert("body".into(), Value::Function(source));
    for (i, kind) in kinds.into_iter().enumerate() {
        let name = FACES[i].0.to_owned();
        match kind {
            Temperature => loads.temperatures.insert(name, Value::Function(field)),
            Flux => loads.fluxes.insert(name, Value::Function(&inflow[i])),
            Convection => loads.ambient.insert(name, Value::Function(&ambient[i])),
        };
    }
    use_loads(&loads)
}

fn block_model(kinds: [Kind; 6]) -> ConductionModel {
    let of_kind = |kind: Kind| (0..6).filter(move |&i| kinds[i] == kind);
    ConductionModel {
        conductivities: named([("body", orthotropic())]),
        film_coefficients: of_kind(Convection).map(|i| (FACES[i].0.to_owned(), FILM[i])).collect(),
        prescribed: of_kind(Temperature).map(|i| FACES[i].0.to_owned()).collect(),
        ..Default::default()
    }
}

/// Solves for a field with three sets of boundary conditions, and compares temperatures and every heat flow.
fn patch_test(
    degree: Degree,
    field: &(dyn Fn(Vector) -> f64 + Sync),
    flux: &(dyn Fn(Vector) -> Vector + Sync),
    source: &(dyn Fn(Vector) -> f64 + Sync),
) {
    let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let exact: Vec<_> = mesh.nodes().iter().map(|&x| field(x)).collect();
    let (low, high) = exact.iter().fold((f64::MAX, f64::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    assert!(low > SEGMENT[0].0 && high < SEGMENT[1].0, "{low} to {high} K");
    // Gauss points at ±1/√3 integrate the normal flux exactly, which has degree 3 at most.
    let gauss = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
    for (name, kinds) in [
        ("fluxes", [Temperature, Flux, Flux, Flux, Flux, Flux]),
        ("everything", [Flux, Convection, Convection, Temperature, Flux, Convection]),
        ("convection only", [Convection; 6]),
    ] {
        let case = format!("{degree:?}, {name}");
        let model = block_model(kinds);
        let found = with_loads(kinds, field, flux, source, |loads| solve(&mesh, &model, loads, &case));
        let error = largest_error(&mesh, &found.values, field) / (high - low);
        println!("{case}: temperature error {error:.1e}, {} steps", found.corrections.len());
        assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
        let inflow = found.heat.total_inflow();
        for (kind, (name, axis, sign)) in kinds.into_iter().zip(FACES) {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut expected = 0.0;
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let mut x = [0.0; 3];
                x[axis] = if sign > 0.0 { SIZE[axis] } else { 0.0 };
                x[u] = gauss[a] * SIZE[u];
                x[v] = gauss[b] * SIZE[v];
                expected += 0.25 * SIZE[u] * SIZE[v] * sign * flux(x)[axis];
            }
            let heat = match kind {
                Temperature => &found.heat.prescribed,
                Flux => &found.heat.fluxes,
                Convection => &found.heat.convection,
            };
            assert_heat(heat[name], expected, inflow, &format!("{case}: heat through {name}"));
        }
    }
}

/// `T = 350 + g·x` with the conductivity `K(T) = K₀ + K' (T - T₀)`:
///
/// ```text
/// K ∇T = K(T) g ,   Q = -∇·(K ∇T) = -g·K' g = 10 975.87 W/m³ .
/// ```
///
/// The integrand `∇N·K(T) ∇T` has degree 1 in linear and 2 in quadratic elements, so that the rules for constant conductivity are exact. The
/// source and all normal fluxes differ from those of any constant conductivity.
///
/// This fails if only the first or the nearest entry of the table is used, if the iteration stops early, and if the tensor is turned the wrong way.
#[test]
fn linear_temperature_is_exact() {
    let source = -dot(GRADIENT, apply(slope(), GRADIENT));
    assert!((source - 10_975.873).abs() < 1e-3, "{source} W/m³");
    let field = |x: Vector| 350.0 + dot(GRADIENT, x);
    for degree in DEGREES {
        patch_test(degree, &field, &|x| apply(tensor(field(x)), GRADIENT), &|_| source);
    }
}

/// Two parts with a table of their own, whose conductivities change up to tenfold and back: `T = 300 + 2000 x` up to the joint at 20 mm, and
/// `T = 340 + 4000 (x - 0.02)` from there to 460 K. Both fluxes at the joint are 8000 W/m², because `k₁(340) = 4` and `k₂(340) = 2`.
///
/// The source `-k'(T) T'²` is constant between the points of the tables, and the mesh has flat planes there, at 10, 15, 25 and 35 mm. So all integrands are
/// polynomials in each element, and the solution is exact.
///
/// At the hot end, `k T' = 27 885.714 W/m²` enter: 9968.115 W/m² by radiation from surroundings at 700 K, and the rest by convection, which
/// needs an ambient temperature of 683.969 986 K.
///
/// The table of the first part ends at 350 K, and nodes of the second part are hotter. This is no error. Exchanged tables,
/// a table that is read only in its first segment, and missing radiation all change the result by many kelvins.
#[test]
fn every_region_follows_its_own_table() {
    const JOINT: f64 = 0.02;
    const TABLES: [Points<'static>; 2] = [
        &[(290.0, 0.5), (320.0, 5.0), (330.0, 2.0), (350.0, 6.0)],
        &[(320.0, 1.0), (360.0, 3.0), (400.0, 0.8), (470.0, 8.0)],
    ];
    const SLOPES: [f64; 2] = [2000.0, 4000.0];
    const SECTION: f64 = 0.02 * 0.02;
    const SURROUNDINGS: f64 = 700.0;
    const EMISSIVITY: f64 = 0.9;
    const COEFFICIENT: f64 = 80.0;
    let field = |x: Vector| {
        if x[0] < JOINT { 300.0 + SLOPES[0] * x[0] } else { 340.0 + SLOPES[1] * (x[0] - JOINT) }
    };
    let source = |part: usize| {
        move |x: Vector| {
            let t = field(x);
            let pair = TABLES[part].windows(2).find(|pair| t < pair[1].0).expect("inside the table");
            -(pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0) * SLOPES[part].powi(2)
        }
    };
    let (left, right) = (source(0), source(1));
    let hot = 460.0_f64;
    let entering = (0.8 + 7.2 * 60.0 / 70.0) * SLOPES[1];
    let radiation = EMISSIVITY * STEFAN_BOLTZMANN * (SURROUNDINGS.powi(4) - hot.powi(4));
    let ambient = hot + (entering - radiation) / COEFFICIENT;
    assert!((ambient - 683.969_986).abs() < 1e-6, "{ambient} K");

    let planes = [0.0, 0.01, 0.015, JOINT, 0.025, 0.035, 0.05];
    let across = [0.0, 0.01, 0.02];
    for degree in DEGREES {
        let data = distorted_grid(degree, [&planes, &across, &across], 0.15, &planes);
        let mesh = Mesh::new(divide(data, ["left", "right"], "joint", |x| x[0] > JOINT)).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("left", isotropic(TABLES[0])), ("right", isotropic(TABLES[1]))]),
            film_coefficients: named([("x1", COEFFICIENT)]),
            emissivities: named([("x1", EMISSIVITY)]),
            prescribed: names(["x0"]),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: named([("x0", Value::Uniform(300.0))]),
            ambient: named([("x1", Value::Uniform(ambient))]),
            surroundings: named([("x1", Value::Uniform(SURROUNDINGS))]),
            sources: named([("left", Value::Function(&left)), ("right", Value::Function(&right))]),
            ..Default::default()
        };
        let case = format!("{degree:?}, two tables");
        let found = solve(&mesh, &model, &loads, &case);
        let error = largest_error(&mesh, &found.values, field) / 160.0;
        println!("{case}: temperature error {error:.1e}, {} steps", found.corrections.len());
        assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
        let heat = &found.heat;
        let inflow = heat.total_inflow();
        for (name, found, expected) in [
            // k₁(300) = 2 W/(m K) at a slope of 2000 K/m.
            ("prescribed", heat.prescribed["x0"], -4000.0),
            ("radiation", heat.radiation["x1"], radiation),
            ("convection", heat.convection["x1"], entering - radiation),
            // ∫ Q dx: the differences of k between the ends of each part times its slope squared, per slope.
            ("source on the left", heat.sources["left"], -(4.0 - 2.0) * SLOPES[0]),
            ("source on the right", heat.sources["right"], 2.0 * SLOPES[1] - entering),
        ] {
            assert_heat(found, expected * SECTION, inflow, &format!("{case}: {name}"));
        }
    }
}

/// A table with equal entries is a constant conductivity. The field is not contained in the elements, so that
/// this compares two discrete solutions, including their errors.
#[test]
fn equal_entries_are_a_constant() {
    let axes = Orientation::from_matrix(axes()).expect("a rotation");
    let constant = || Conductivity::orthotropic([10.0, 2.0, 5.0], &axes).expect("positive");
    let table = Conductivity::table(vec![(100.0, constant()), (350.0, constant()), (900.0, constant())])
        .expect("ascending temperatures");
    let source = |x: Vector| 3e4 * (40.0 * x[0]).sin() + 2e4 * (50.0 * x[1] * x[2] / SIZE[2]).cos();
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let [expected, found] = [constant(), table.clone()].map(|conductivity| {
            let model = ConductionModel {
                conductivities: named([("body", conductivity)]),
                film_coefficients: named([("x1", 40.0), ("z1", 90.0)]),
                prescribed: names(["y0"]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                temperatures: named([("y0", Value::Uniform(330.0))]),
                ambient: named([("x1", Value::Uniform(290.0)), ("z1", Value::Uniform(360.0))]),
                sources: named([("body", Value::Function(&source))]),
                ..Default::default()
            };
            solve(&mesh, &model, &loads, "equal entries").values
        });
        let (low, high) = expected.iter().fold((f64::MAX, f64::MIN), |(l, h), &t| (l.min(t), h.max(t)));
        let error = largest(expected.iter().zip(&found).map(|(a, b)| a - b)) / (high - low);
        println!("{degree:?}: difference {error:.1e} of {:.1} K", high - low);
        assert!(error <= SOLVER_PRECISION, "{degree:?}: {error:e}");
    }
}

// Kirchhoff's transformation.

/// Integral of a table from its first point, and the inverse: in a segment from `(t, k)` with the slope `b`, `θ = k d + b d² / 2` has the root
/// `d = 2 θ / (k + √(k² + 2 b θ))`.
struct Kirchhoff(Vec<[f64; 4]>);

impl Kirchhoff {
    /// Rows of temperature, conductivity, slope and integral up to the start of each segment.
    fn new(points: Points<'_>) -> Self {
        let mut integral = 0.0;
        let rows = points.windows(2).map(|pair| {
            let [(t, k), (next, last)] = [pair[0], pair[1]];
            let row = [t, k, (last - k) / (next - t), integral];
            integral += 0.5 * (k + last) * (next - t);
            row
        });
        Self(rows.collect())
    }

    fn integral(&self, temperature: f64) -> f64 {
        let row = self.0.iter().rev().find(|row| row[0] <= temperature).unwrap_or(&self.0[0]);
        let d = temperature - row[0];
        row[3] + row[1] * d + 0.5 * row[2] * d * d
    }

    fn temperature(&self, integral: f64) -> f64 {
        let row = self.0.iter().rev().find(|row| row[3] <= integral).unwrap_or(&self.0[0]);
        let rest = integral - row[3];
        row[0] + 2.0 * rest / (row[1] + (row[1] * row[1] + 2.0 * row[2] * rest).sqrt())
    }
}

/// Slab between two temperatures at `x0` and `x1`, with `cells` along x and `cells / width` across a section of `length / width`. Returns the root
/// mean square error in K and the relative error of the heat flow.
fn slab(
    degree: Degree,
    points: Points<'_>,
    length: f64,
    ends: [f64; 2],
    cells: usize,
    width: usize,
) -> [f64; 2] {
    let kirchhoff = Kirchhoff::new(points);
    let [start, end] = ends.map(|t| kirchhoff.integral(t));
    let side = length / width as f64;
    let across = (cells / width).max(1);
    let data = block(degree, [length, side, side], [cells, across, across], 0.1);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(points))]),
        prescribed: names(["x0", "x1"]),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(ends[0])), ("x1", Value::Uniform(ends[1]))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads, &format!("{degree:?}, {cells} cells"));
    let exact = |x: Vector| kirchhoff.temperature(start + (end - start) * x[0] / length);
    let error = l2_error(&mesh, &found.values, exact) / (length * side * side).sqrt();
    [error, found.heat.prescribed["x1"] * length / (side * side * (end - start)) - 1.0]
}

/// `k = 10 + 0.025 (T - 300)`, from 10 to 15 W/(m K) in a slab of 0.1 m between 300 and 500 K:
///
/// ```text
/// (k T')' = 0   ⇒   k² = 100 + 1250 x ,   T = 300 + 40 (k - 10) ,   q = 12.5 · 200 / 0.1 = 25 000 W/m² .
/// ```
///
/// In the middle, this gives 409.902 K, and a constant conductivity 400 K.
///
/// The heat flow is exact on every mesh with linear elements. It is the sum of `∫ k(T_h) ∇T_h·∇φ` with `φ = x / L`, which the elements contain.
/// `k(T_h) ∇T_h` is the gradient of `Θ(T_h)`, and φ is harmonic and insulates the sides, so only `Θ` at the ends remains. The integrand
/// has degree 1. In quadratic elements it has degree 3, so the heat is exact only with a rule of this degree, and otherwise converges with order 4. An
/// iteration that stops early, or a conductivity from the previous step, shows here.
#[test]
fn slab_with_linear_conductivity_converges() {
    const TABLE: Points<'static> = &[(280.0, 9.5), (520.0, 15.5)];
    const CELLS: [usize; 3] = [8, 16, 32];
    let middle = Kirchhoff::new(TABLE);
    let middle = middle.temperature(0.5 * (middle.integral(300.0) + middle.integral(500.0)));
    assert!((middle - (300.0 + 40.0 * (162.5_f64.sqrt() - 10.0))).abs() < 1e-10, "{middle} K");
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 3.0)] {
        let results = CELLS.map(|cells| slab(degree, TABLE, 0.1, [300.0, 500.0], cells, 8));
        let heat = results.map(|[_, heat]| heat);
        println!("{degree:?}: relative errors of the heat {}", short(&heat));
        let limit = if degree == Degree::Linear { SOLVER_PRECISION } else { 1e-6 };
        assert!(heat.iter().all(|e| e.abs() <= limit), "{degree:?}: heat {heat:?}");
        assert_order(&results.map(|[error, _]| error), &CELLS, order, &format!("slab, {degree:?}"));
    }
}

/// Quarter of a hollow cylinder from 400 K at 50 mm to 300 K at 100 mm with `k = 10 + 0.1 (T - 300)`:
///
/// ```text
/// (r k T')' = 0   ⇒   k² = 400 - 300 ln(r / a) / ln 2 ,   T = 300 + 10 (k - 10) ,   T(75 mm) = 349.836 995 K .
/// ```
///
/// The heat through the quarter is `π/2 · 1500 / ln 2 = 3399.270 W` for each metre of height. Unlike in the slab, the flux depends on the position, and the
/// elements are curved.
#[test]
fn hollow_cylinder_with_linear_conductivity_converges() {
    const RADII: [f64; 2] = [0.05, 0.1];
    let law = |r: f64| 300.0 + 10.0 * ((400.0 - 300.0 * (r / RADII[0]).log2()).sqrt() - 10.0);
    assert!((law(0.075) - 349.836_995).abs() < 1e-6, "{} K", law(0.075));
    for (degree, order, cells) in [(Degree::Linear, 2.0, [8, 16, 32]), (Degree::Quadratic, 3.0, [4, 8, 16])] {
        let results = cells.map(|n| {
            let height = 2.0 * (RADII[1] - RADII[0]) / n as f64;
            let mesh = Mesh::new(hollow_cylinder(degree, RADII, height, [n, n, 1])).expect("valid mesh");
            let model = ConductionModel {
                conductivities: named([("body", isotropic(&[(280.0, 8.0), (420.0, 22.0)]))]),
                prescribed: names(["inner", "outer"]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                temperatures: named([("inner", Value::Uniform(400.0)), ("outer", Value::Uniform(300.0))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &format!("cylinder, {degree:?}, {n} cells"));
            let volume = 0.25 * PI * (RADII[1].powi(2) - RADII[0].powi(2)) * height;
            let error = l2_error(&mesh, &found.values, |x| law(x[0].hypot(x[1]))) / volume.sqrt();
            let heat = found.heat.prescribed["inner"] / height / (0.5 * PI * 1500.0 / 2.0_f64.ln());
            [error, heat - 1.0]
        });
        let heat = results.map(|[_, heat]| heat);
        let case = format!("cylinder, {degree:?}");
        println!("{case}: relative errors of the heat {}", short(&heat));
        // 2e-4 and 3e-7 in a separate program.
        let limit = if degree == Degree::Linear { 1e-3 } else { 1e-6 };
        assert!(heat[2].abs() <= limit, "{case}: heat {heat:?}");
        assert_order(&results.map(|[error, _]| error), &cells, order, &case);
    }
}

/// Insulation whose conductivity rises tenfold between 200 and 320 K, with bends at 240 and 280 K. Its table gives `∫ k dT` = 1, 2 and 5 W/m in the three parts, so
/// that a slab of 50 mm lets 8 / 0.05 = 160 W/m² pass, and the bends are at 1/8 and 3/8 of the thickness.
const INSULATION: Points<'static> = &[(170.0, 0.0075), (240.0, 0.032), (280.0, 0.068), (340.0, 0.239)];
const INSULATION_ENDS: [f64; 2] = [200.0, 320.0];

/// The bends of the table lie inside elements, as in practice. The second derivative of the temperature jumps there, which limits the order of
/// quadratic elements to 2.5, and the rules are not exact for a function with a bend. There is no clean order to compare, so the limits are three
/// times the errors of a separate program with other random distortions: 1.3e-3 and 9e-5 of the range, and 7e-4 and 1.5e-4 of the heat.
///
/// With the first segment alone, the heat would be 93.6 W/m², and with the lower entry instead of an interpolated one 94.4 W/m².
#[test]
fn insulation_with_bends_inside_the_elements() {
    for (degree, limits) in [(Degree::Linear, [4e-3, 2e-3]), (Degree::Quadratic, [3e-4, 5e-4])] {
        let [error, heat] = slab(degree, INSULATION, 0.05, INSULATION_ENDS, 20, 4);
        let error = error / 120.0;
        println!("{degree:?}: error {error:.1e} of the range, heat {heat:.1e}");
        assert!(error <= limits[0], "{degree:?}: error {error:e}");
        assert!(heat.abs() <= limits[1], "{degree:?}: heat {heat:e}");
    }
}

/// The same slab, cold on one side and heated with 160 W/m² on the other one, which brings the hot side to 320 K. A first step
/// with the conductivity of the cold side would lead to 644 K, far outside the table. Only the solution must lie inside.
///
/// Twice the heat needs `∫ k dT` = 16 W/m, but the table contains only 12.2 W/m above 200 K. So there is no solution inside.
#[test]
fn only_the_solution_must_lie_inside_the_table() {
    let mesh =
        Mesh::new(block(Degree::Quadratic, [0.05, 0.0125, 0.0125], [16, 2, 2], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(INSULATION))]),
        prescribed: names(["x0"]),
        ..Default::default()
    };
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let heated = |flux: f64| {
        problem.solve(&ThermalLoads {
            temperatures: named([("x0", Value::Uniform(INSULATION_ENDS[0]))]),
            fluxes: named([("x1", Value::Uniform(flux))]),
            ..Default::default()
        })
    };
    let found = heated(160.0).expect("the solution is inside the table");
    assert_balanced(&found.heat, "heated insulation");
    let hottest = found.values.iter().copied().fold(0.0, f64::max);
    // 7e-3 K in a separate program with 8 and 3e-3 K with 16 cells.
    println!("hot side {hottest:.4} K after {} steps", found.corrections.len());
    assert!((hottest - INSULATION_ENDS[1]).abs() < 0.02, "{hottest} K");
    let error = heated(320.0).expect_err("the solution is outside the table");
    assert!(matches!(error, ThermalError::OutsideTable { .. }), "{error}");
}

/// A temperature outside the table of its region is an error, above and below. Rounding is not: a body at exactly the last temperature of its table has nodes a few
/// units in the last place above it.
#[test]
fn temperatures_outside_the_table_are_errors() {
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(&[(300.0, 10.0), (400.0, 20.0)]))]),
            prescribed: names(["x0", "x1"]),
            ..Default::default()
        };
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let between = |ends: [f64; 2]| {
            let [x0, x1] = ends.map(Value::Uniform);
            problem
                .solve(&ThermalLoads { temperatures: named([("x0", x0), ("x1", x1)]), ..Default::default() })
        };
        for ends in [[310.0, 450.0], [250.0, 390.0]] {
            let error = between(ends).expect_err("outside the table");
            assert!(matches!(error, ThermalError::OutsideTable { .. }), "{degree:?}, {ends:?}: {error}");
        }
        for ends in [[300.0, 300.0], [400.0, 400.0], [300.0, 400.0]] {
            if let Err(error) = between(ends) {
                panic!("{degree:?}, {ends:?}: {error}");
            }
        }
    }
}

/// The hottest nodes lie on the boundary, where linear elements have no integration points.
#[test]
fn nodes_outside_the_table_are_an_error() {
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(300.0, 10.0), (400.0, 20.0)]))]),
        prescribed: names(["x0", "x1"]),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(310.0)), ("x1", Value::Uniform(401.0))]),
        ..Default::default()
    };
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let error = problem.solve(&loads).expect_err("one side is outside the table");
    assert!(matches!(error, ThermalError::OutsideTable { .. }), "{error}");
}

/// Conductivities that change 3-fold within 10 K, and one that is similar to that of sapphire at low temperature, on meshes whose elements span more than that. Newton's method alone fails in some of these cases.
/// The heat is the difference of `∫ k dT` between the ends, whose temperatures are prescribed.
///
/// The elements are far too large for the full order of convergence, so the limit for the error is only that of a coarse mesh: 3 %.
#[test]
fn steep_tables_on_coarse_meshes() {
    let sapphire = [
        (4.0, 100.0),
        (10.0, 1500.0),
        (30.0, 1e4),
        (50.0, 4000.0),
        (100.0, 400.0),
        (300.0, 40.0),
        (1000.0, 10.0),
    ];
    let fall = [(4.0, 3.0), (300.0, 3.0), (310.0, 1.0), (1000.0, 1.0)];
    let rise = [(4.0, 1.0), (300.0, 1.0), (310.0, 3.0), (1000.0, 3.0)];
    let cases: [(&str, Points<'_>, &[[f64; 2]]); 3] = [
        ("fall", &fall, &[[280.0, 400.0], [250.0, 330.0], [299.0, 311.0], [200.0, 900.0]]),
        ("rise", &rise, &[[280.0, 400.0], [250.0, 330.0], [299.0, 311.0], [200.0, 900.0]]),
        ("sapphire", &sapphire, &[[4.0, 300.0], [10.0, 350.0], [20.0, 80.0]]),
    ];
    for (name, points, ranges) in cases {
        let exact = Kirchhoff::new(points);
        for (degree, cells) in [(Degree::Linear, [24, 2, 2]), (Degree::Quadratic, [12, 2, 2])] {
            let mesh = Mesh::new(block(degree, [0.1, 0.02, 0.02], cells, 0.15)).expect("valid mesh");
            let model = ConductionModel {
                conductivities: named([("body", isotropic(points))]),
                prescribed: names(["x0", "x1"]),
                ..Default::default()
            };
            for range in ranges {
                for ends in [*range, [range[1], range[0]]] {
                    let case = format!("{name}, {degree:?}, {ends:?} K");
                    let loads = ThermalLoads {
                        temperatures: named([
                            ("x0", Value::Uniform(ends[0])),
                            ("x1", Value::Uniform(ends[1])),
                        ]),
                        ..Default::default()
                    };
                    let found = solve(&mesh, &model, &loads, &case);
                    assert_balanced(&found.heat, &case);
                    let heat = (exact.integral(ends[1]) - exact.integral(ends[0])) * 0.02 * 0.02 / 0.1;
                    let error = found.heat.prescribed["x1"] / heat - 1.0;
                    println!("{case}: error of the heat {error:.1e} after {} steps", found.corrections.len());
                    assert!(error.abs() < 0.03, "{case}: {error:e}");
                }
            }
        }
    }
}

/// Conjugate gradients instead of a factorization change nothing but rounding, in the solution and in its response.
#[test]
fn conjugate_gradients_find_the_same_solution() {
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(200.0, 30.0), (350.0, 10.0), (600.0, 5.0)]))]),
        film_coefficients: named([("x1", 200.0)]),
        prescribed: names(["x0"]),
        ..Default::default()
    };
    let loads = |temperature, ambient, source| ThermalLoads {
        temperatures: named([("x0", Value::Uniform(temperature))]),
        ambient: named([("x1", Value::Uniform(ambient))]),
        sources: named([("body", Value::Uniform(source))]),
        ..Default::default()
    };
    let (load, change) = (loads(250.0, 550.0, 1e4), loads(1.0, 2.0, 1e3));
    let results = [&SparseCholesky as &dyn LinearSolver, &ConjugateGradients::default()].map(|solver| {
        let problem = SteadyConduction::new(&mesh, &model, solver).expect("valid model");
        let values = problem.solve(&load).expect("valid loads").values;
        let response = problem.respond(&load, &values, &change).expect("valid change").values;
        // Temperatures from 250 to about 400 K, and changes of a few kelvin.
        [values, response]
    });
    let [direct, iterative] = &results;
    for (direct, iterative) in direct.iter().zip(iterative) {
        let difference = largest(direct.iter().zip(iterative).map(|(a, b)| a - b));
        let size = direct.iter().fold(0.0, |size: f64, value| size.max(value.abs()));
        println!("difference {difference:.1e} of {size:.1} K");
        assert!(difference <= SOLVER_PRECISION * size, "{difference:e} K");
    }
    let outside = vec![700.0; mesh.nodes().len()];
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let error = problem.respond(&load, &outside, &change).expect_err("the state is outside the table");
    assert!(matches!(error, ThermalError::OutsideTable { .. }), "{error}");
}

/// Weak convection at one end of a slender bar holds the temperature less than rounding does, which conjugate gradients notice. A table with equal entries must not hide what is an error with a constant conductivity.
#[test]
fn hardly_held_temperatures_are_an_error() {
    let mesh = Mesh::new(block(Degree::Quadratic, [0.1, 1e-3, 1e-3], [100, 1, 1], 0.0)).expect("valid mesh");
    let constant = Conductivity::isotropic(100.0).expect("positive");
    let table = isotropic(&[(1.0, 100.0), (1e9, 100.0)]);
    let ill = ThermalError::Solve(SolveError::IllConditioned);
    let mut count = 0;
    for film in [1.0, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
        let [expected, found] = [&constant, &table].map(|conductivity| {
            let model = ConductionModel {
                conductivities: named([("body", conductivity.clone())]),
                film_coefficients: named([("x1", film)]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                ambient: named([("x1", Value::Uniform(300.0))]),
                fluxes: named([("x0", Value::Uniform(10.0 * film))]),
                ..Default::default()
            };
            SteadyConduction::new(&mesh, &model, &ConjugateGradients::default()).map(|problem| {
                let response = problem.respond(&loads, &vec![300.0; mesh.nodes().len()], &loads);
                [problem.solve(&loads).err(), response.err()]
            })
        });
        println!("film {film:e}: {expected:?}, with a table {found:?}");
        if let Ok(expected) = expected {
            assert_eq!(Ok(&expected), found.as_ref(), "film {film:e}");
            count += usize::from(expected[0].as_ref() == Some(&ill));
        }
    }
    assert!(count > 0, "no case is ill-conditioned");
}

/// Heat through a slab to an end that can lose it only by radiation, `T_end⁴ = T_s⁴ + q / (ε σ)`. The conductivity rises 100-fold between 1 K and 1e5 K. At a few kelvin, radiation hardly
/// holds the temperature, so that whole steps would be far too long.
#[test]
fn heat_of_any_strength_leaves_by_radiation() {
    const EMISSIVITY: f64 = 0.5;
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [12, 2, 2], 0.0)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(1.0, 10.0), (1e3, 30.0), (1e5, 1e3)]))]),
        emissivities: named([("x1", EMISSIVITY)]),
        ..Default::default()
    };
    for surroundings in [4.0_f64, 300.0] {
        for flux in [1e-5, 1e-2, 10.0, 1e4, 1e7] {
            let case = format!("{surroundings} K, {flux} W/m²");
            let loads = ThermalLoads {
                surroundings: named([("x1", Value::Uniform(surroundings))]),
                fluxes: named([("x0", Value::Uniform(flux))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let exact = (surroundings.powi(4) + flux / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let ends = mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[0] == SIZE[0]);
            let error = ends.fold(0.0, |max: f64, (_, t)| max.max((t / exact - 1.0).abs()));
            println!("{case}: {exact:.3} K, error {error:.1e}, {} steps", found.corrections.len());
            assert!(error < 1e-3, "{case}: {error:e}");
        }
    }
}

/// Block between equal heat fluxes in and out, held only by weak radiation to surroundings at 10 K. The mean of `T⁴` on the radiating side is then that of the surroundings. The
/// iteration starts where radiation alone would carry the heat away, at thousands of kelvin, and each step from there only reduces the temperature to about 3/4. A table needs as many steps as
/// a constant.
#[test]
fn far_from_the_solution_radiation_takes_many_steps() {
    const SURROUNDINGS: f64 = 10.0;
    let mesh = Mesh::new(block(Degree::Quadratic, [0.02, 0.05, 0.05], [2, 3, 3], 0.1)).expect("valid mesh");
    let solve_with = |conductivity: Conductivity, case: &str| {
        let model = ConductionModel {
            conductivities: named([("body", conductivity)]),
            emissivities: named([("x0", 0.02)]),
            ..Default::default()
        };
        let loads = ThermalLoads {
            fluxes: named([("x0", Value::Uniform(1e5)), ("x1", Value::Uniform(-1e5))]),
            surroundings: named([("x0", Value::Uniform(SURROUNDINGS))]),
            ..Default::default()
        };
        solve(&mesh, &model, &loads, case)
    };
    let constant = solve_with(Conductivity::isotropic(4000.0).expect("valid"), "constant");
    let table = solve_with(isotropic(&[(1.0, 4000.0), (1e5, 4000.0)]), "table");
    let difference = largest_error(&mesh, &constant.values, |_| SURROUNDINGS);
    println!(
        "{} and {} steps, {difference:.2} K from the surroundings",
        constant.corrections.len(),
        table.corrections.len()
    );
    // The flux makes 0.5 K across the block.
    assert!(difference < 0.55, "{difference} K");
    // Radiation changes by only 4 ε σ T³ = 4.5e-6 W/(m² K), so that rounding errors of the flux, 1e5 W/m² times 2.2e-16, move the temperature by 5e-6 K.
    for (a, b) in constant.values.iter().zip(&table.values) {
        assert!((a - b).abs() < 1e-5, "{a} and {b} K");
    }
}

/// Slab of 50 mm from 600 K to a surface that loses heat by convection (15 W/(m² K), 290 K) and radiation (ε = 0.8, 270 K), with `k = 0.5 + (T - 250) / 200`:
///
/// ```text
/// (k(600) + k(T_s)) / 2 · (600 - T_s) / L = h (T_s - 290) + ε σ (T_s⁴ - 270⁴)
/// ```
///
/// has the root `T_s = 475.008 213 217 306 K` with a flux of 4843.483 067 064 72 W/m², found with 30 digits by mpmath. The conductivity at 600 K everywhere would give 484.8 K, and that
/// at the mean of 600 and 290 K 456.6 K.
///
/// The heat flow is the difference of `∫ k dT` between the ends, and errors of the mean surface temperature are of higher order: a separate program has at most
/// 5e-9 for the heat and 2.7e-3 K for the surface from 8 cells on.
#[test]
fn surface_with_convection_and_radiation() {
    const SURFACE: f64 = 475.008_213_217_306;
    const HEAT: f64 = 4_843.483_067_064_72;
    const SIDE: f64 = 0.0125;
    const TABLE: Points<'static> = &[(250.0, 0.5), (650.0, 2.5)];
    let loss = 15.0 * (SURFACE - 290.0) + 0.8 * STEFAN_BOLTZMANN * (SURFACE.powi(4) - 270.0_f64.powi(4));
    let kirchhoff = Kirchhoff::new(TABLE);
    let conducted = (kirchhoff.integral(600.0) - kirchhoff.integral(SURFACE)) / 0.05;
    assert!(
        (loss / HEAT - 1.0).abs() < 1e-12 && (conducted / HEAT - 1.0).abs() < 1e-12,
        "{loss} and {conducted}"
    );
    for (degree, limits) in [(Degree::Linear, [0.5, 1e-7]), (Degree::Quadratic, [1e-2, 1e-7])] {
        let mesh = Mesh::new(block(degree, [0.05, SIDE, SIDE], [8, 2, 2], 0.15)).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(TABLE))]),
            film_coefficients: named([("x1", 15.0)]),
            emissivities: named([("x1", 0.8)]),
            prescribed: names(["x0"]),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: named([("x0", Value::Uniform(600.0))]),
            ambient: named([("x1", Value::Uniform(290.0))]),
            surroundings: named([("x1", Value::Uniform(270.0))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads, "surface");
        let surface = mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[0] == 0.05);
        let error = largest(surface.map(|(_, t)| t - SURFACE));
        let heat = found.heat.prescribed["x0"] / (SIDE * SIDE * HEAT) - 1.0;
        println!("{degree:?}: surface {error:.1e} K, heat {heat:.1e}, {} steps", found.corrections.len());
        assert!(error <= limits[0], "{degree:?}: surface {error} K");
        assert!(heat.abs() <= limits[1], "{degree:?}: heat {heat:e}");
    }
}

// Response.

/// Response of the state `T = 350 + g·x` of [`linear_temperature_is_exact`] to changes of all loads that change it by `D = 5 + b·x`. The derivatives of its flux and
/// source in the direction of D are
///
/// ```text
/// K' g D + K(T) b ,   -2 g·K' b = -4233.84 W/m³ .
/// ```
///
/// All integrands have degree 2 at most, and the elements contain D, so the response is exact. It contains the change of the conductivity with the
/// temperature, which makes the equations unsymmetric. A response with the conductivity `K(T)` alone is wrong by 5 % of the range of D.
#[test]
fn response_includes_the_change_of_conductivity() {
    const CHANGE: Vector = [-40.0, 60.0, 90.0];
    let kinds = [Temperature, Flux, Convection, Convection, Flux, Temperature];
    let slope = slope();
    let state = |x: Vector| 350.0 + dot(GRADIENT, x);
    let change = |x: Vector| 5.0 + dot(CHANGE, x);
    let flux = |x: Vector| apply(tensor(state(x)), GRADIENT);
    let flux_change = |x: Vector| add(apply(tensor(state(x)), CHANGE), change(x), apply(slope, GRADIENT));
    let source = -dot(GRADIENT, apply(slope, GRADIENT));
    let source_change = -2.0 * dot(GRADIENT, apply(slope, CHANGE));
    assert!((source_change + 4_233.841).abs() < 1e-3, "{source_change} W/m³");
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let model = block_model(kinds);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = with_loads(kinds, &state, &flux, &|_| source, |loads| {
            let values = problem.solve(loads).expect("valid loads").values;
            with_loads(kinds, &change, &flux_change, &|_| source_change, |change| {
                problem.respond(loads, &values, change).expect("valid change")
            })
        });
        assert_balanced(&found.heat, "response");
        // D from 1 to 15.2 K, at the corners (L, 0, 0) and (0, W, H).
        let error = largest_error(&mesh, &found.values, change) / 14.2;
        println!("{degree:?}: response error {error:.1e}");
        assert!(error <= SOLVER_PRECISION, "{degree:?}: response error {error:e}");
    }
}

/// Two parts with different tables and all kinds of loads. Each load is `base` times its value plus a multiple of a change.
struct Assembly {
    mesh: Mesh,
    model: ConductionModel,
}

impl Assembly {
    /// Factors for the changes of: prescribed temperature, ambient temperature, surroundings, flux, sources.
    const CHANGES: [(&'static str, [f64; 5]); 3] = [
        ("temperature", [1.0, 0.0, 0.0, 0.0, 0.0]),
        ("source", [0.0, 0.0, 0.0, 0.0, 1.0]),
        ("all", [-0.7, 1.3, 0.4, -1.1, 0.9]),
    ];

    fn new(degree: Degree) -> Self {
        let (x, y) = ([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], [0.0, 0.01, 0.02]);
        let data: MeshData = distorted_grid(degree, [&x, &y, &y], 0.15, &[0.03]);
        let data = divide(data, ["left", "right"], "joint", |x| x[0] > 0.03);
        let model = ConductionModel {
            conductivities: named([
                ("left", isotropic(&[(250.0, 1.0), (800.0, 6.5)])),
                ("right", isotropic(&[(250.0, 2.4), (800.0, 0.2)])),
            ]),
            film_coefficients: named([("y1", 30.0)]),
            emissivities: named([("x1", 0.9), ("y0", 0.6)]),
            prescribed: names(["x0"]),
            ..Default::default()
        };
        Self { mesh: Mesh::new(data).expect("valid mesh"), model }
    }

    fn with_loads<R>(
        base: f64,
        [t, a, s, q, p]: [f64; 5],
        use_loads: impl FnOnce(&ThermalLoads<'_>) -> R,
    ) -> R {
        let temperature = move |x: Vector| base * 500.0 + t * (6.0 + 200.0 * x[1]);
        let ambient = move |x: Vector| base * 300.0 + a * (30.0 - 400.0 * x[0]);
        let surroundings = move |x: Vector| base * 350.0 + s * (15.0 + 400.0 * x[0]);
        let flux = move |x: Vector| base * 2000.0 + q * (150.0 + 6000.0 * x[0]);
        use_loads(&ThermalLoads {
            temperatures: named([("x0", Value::Function(&temperature))]),
            ambient: named([("y1", Value::Function(&ambient))]),
            surroundings: named([
                ("x1", Value::Function(&surroundings)),
                ("y0", Value::Function(&surroundings)),
            ]),
            fluxes: named([("z1", Value::Function(&flux))]),
            sources: named([
                ("left", Value::Uniform(base * 1e5 + p * 4e4)),
                ("right", Value::Uniform(base * 3e5 - p * 2e4)),
            ]),
        })
    }

    /// Temperatures, then heat flows in the order of their names.
    fn all_values(temperature: &[f64], heat: &HeatBalance) -> [Vec<f64>; 2] {
        let flows = [&heat.prescribed, &heat.convection, &heat.radiation, &heat.fluxes, &heat.sources];
        let flows: Vec<_> = flows.into_iter().flat_map(|flows| flows.values().copied()).collect();
        assert_eq!(flows.len(), 1 + 1 + 2 + 1 + 2, "every heat flow is reported");
        [temperature.to_vec(), flows]
    }
}

/// The response is the derivative of the nonlinear solution, also with convection, radiation and two tables. Central differences with the steps 1/8 and 1/16
/// of changes of up to 10 K have errors proportional to the square of the step, which `(4 D(δ/2) - D(δ)) / 3` removes. In a separate program, 2e-7 to 7e-6 and a quarter of it remain before
/// and 6e-12 after the extrapolation. Without the change of the conductivity, the response would be wrong by 2 to 4 %.
#[test]
fn response_is_the_derivative_of_the_solution() {
    const STEP: f64 = 0.125;
    const LIMIT: f64 = 1e-8;
    for degree in DEGREES {
        let assembly = Assembly::new(degree);
        let problem =
            SteadyConduction::new(&assembly.mesh, &assembly.model, &SparseCholesky).expect("valid model");
        let state = Assembly::with_loads(1.0, [0.0; 5], |loads| problem.solve(loads)).expect("valid loads");
        for (name, factors) in Assembly::CHANGES {
            let case = format!("{degree:?}, {name}");
            let found = Assembly::with_loads(1.0, [0.0; 5], |loads| {
                Assembly::with_loads(0.0, factors, |change| problem.respond(loads, &state.values, change))
            })
            .expect("valid change");
            assert_balanced(&found.heat, &case);
            let at = |step: f64| {
                Assembly::with_loads(1.0, factors.map(|f| f * step), |loads| problem.solve(loads))
                    .map(|found| Assembly::all_values(&found.values, &found.heat))
                    .expect("valid loads")
            };
            let difference = |step: f64| {
                let [above, below] = [step, -step].map(at);
                [0, 1].map(|i| {
                    above[i].iter().zip(&below[i]).map(|(a, b)| (a - b) / (2.0 * step)).collect::<Vec<_>>()
                })
            };
            let [whole, half] = [STEP, STEP / 2.0].map(difference);
            for (i, exact) in Assembly::all_values(&found.values, &found.heat).into_iter().enumerate() {
                let what = ["temperatures", "heat flows"][i];
                let scale = largest(exact.iter().copied());
                let error = |f: &dyn Fn(f64, f64) -> f64| {
                    let found = whole[i].iter().zip(&half[i]).map(|(&w, &h)| f(w, h));
                    largest(found.zip(&exact).map(|(d, e)| d - e)) / scale
                };
                let errors = [error(&|w, _| w), error(&|_, h| h), error(&|w, h| (4.0 * h - w) / 3.0)];
                println!("{case}: {what} up to {scale:.3}, differences {}", short(&errors));
                assert!(errors[2] <= LIMIT, "{case}: {what} {errors:?}");
            }
        }
    }
}

/// The conductivity rises 1000-fold within 10 K. Kirchhoff's transformation gives the flux, and the place of every temperature:
/// `x = ∫ k dT / ∫ k dT` up to this temperature and over the whole slab. All cells between two entries of the table cover the same range of temperature, because the part below 300 K
/// takes only 0.02 % of the length.
///
/// The discrete equations are so difficult that there may be no result, but there must not be a wrong one.
#[test]
fn a_very_steep_table_gives_no_wrong_result() {
    let entries = [(4.0, 0.01), (300.0, 0.02), (310.0, 20.0), (1000.0, 20.0)];
    let table = isotropic(&entries);
    let conductivity = |t: f64| {
        let pair = entries.windows(2).find(|pair| t <= pair[1].0).expect("inside the table");
        let [(t0, a), (t1, b)] = [pair[0], pair[1]];
        a + (b - a) * (t - t0) / (t1 - t0)
    };
    for cells in [2_u32, 4, 8] {
        // Temperatures at the corners of the cells. The trapezoidal rule integrates a linear conductivity exactly.
        let part = |from: f64, to: f64| {
            (1..=cells).map(move |i| from + (to - from) * f64::from(i) / f64::from(cells))
        };
        let levels: Vec<f64> = std::iter::once(280.0)
            .chain(part(280.0, 300.0))
            .chain(part(300.0, 310.0))
            .chain(part(310.0, 400.0))
            .collect();
        let mut integral = vec![0.0];
        for pair in levels.windows(2) {
            let last = integral[integral.len() - 1];
            integral.push(last + 0.5 * (pair[1] - pair[0]) * (conductivity(pair[0]) + conductivity(pair[1])));
        }
        let exact = integral[integral.len() - 1];
        let count = levels.len() - 1;
        let mut data = block(Degree::Quadratic, [1.0, 1e-3, 1e-3], [count, 1, 1], 0.0);
        for x in &mut data.nodes {
            // Linear within each cell, so that edges stay straight and nodes in their middles.
            let at = x[0] * count as f64;
            let cell = (at as usize).min(count - 1);
            x[0] = (integral[cell] + (at - cell as f64) * (integral[cell + 1] - integral[cell])) / exact;
        }
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = ConductionModel {
            conductivities: mesh.regions().iter().map(|r| (r.name().to_owned(), table.clone())).collect(),
            prescribed: names(["x0", "x1"]),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: named([("x0", Value::Uniform(280.0)), ("x1", Value::Uniform(400.0))]),
            ..Default::default()
        };
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = match problem.solve(&loads) {
            Ok(found) => found,
            Err(ThermalError::NoConvergence { .. }) => {
                println!("steep rise, {cells} cells: no convergence");
                continue;
            }
            Err(error) => panic!("{cells} cells: {error}"),
        };
        let error = (found.heat.prescribed["x1"] / (1e-6 * exact) - 1.0).abs();
        println!(
            "steep rise, {cells} cells: {} steps, error of the heat {error:.1e}",
            found.corrections.len()
        );
        assert!(error < 5e-3, "{cells} cells: {error}");
    }
}

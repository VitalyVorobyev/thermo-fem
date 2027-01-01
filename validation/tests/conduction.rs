//! Steady heat conduction against exact solutions.
//!
//! Temperature errors are relative to the range of the temperature in the body, never to its absolute value, and
//! errors of heat flows to the total inflow.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::linsolve::{
    Analysis, ConjugateGradients, Factorization, LinearSolver, MAX_BACKWARD_ERROR, SolveError,
    SparseCholesky, Structure,
};
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, SteadyTemperature, ThermalLoads, Value};
use validation::meshes::{Degree, add_part, ball, block, divide, graded, grid};
use validation::quadrature::l2_error;

type Vector = [f64; 3];
type Function<'a> = &'a (dyn Fn(Vector) -> f64 + Sync);
/// Name of a face, its axis, and the sign of its outward normal.
type BlockFace = (&'static str, usize, f64);

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
const BALANCE: f64 = 1e-9;

const FACES: [BlockFace; 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];
const SIZE: Vector = [0.1, 0.08, 0.06];

/// Conductivities 10, 2 and 5 W/(m K) along axes rotated by 150.07 degrees about (2, 3, 1): `R` is the matrix below
/// divided by 15.
fn conductivity() -> Conductivity {
    let r = [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0));
    let orientation = Orientation::from_matrix(r).expect("a rotation");
    Conductivity::orthotropic([10.0, 2.0, 5.0], &orientation).expect("positive")
}

/// `R diag(10, 2, 5) Rᵀ` multiplied out in integers.
fn tensor() -> [Vector; 3] {
    [[950.0, -500.0, -250.0], [-500.0, 2030.0, -290.0], [-250.0, -290.0, 845.0]]
        .map(|row| row.map(|v| v / 225.0))
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `k a` with the tensor of the tests.
fn times_k(a: Vector) -> Vector {
    tensor().map(|row| dot(row, a))
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn range(values: &[f64]) -> f64 {
    let (low, high) = values.iter().fold((f64::MAX, f64::MIN), |(low, high), &v| (low.min(v), high.max(v)));
    high - low
}

/// Checks the nodal temperatures against an exactly representable field.
#[track_caller]
fn assert_field(mesh: &Mesh, found: &SteadyTemperature, exact: impl Fn(Vector) -> f64, case: &str) {
    let expected: Vec<_> = mesh.nodes().iter().map(|&x| exact(x)).collect();
    assert_eq!(found.values.len(), expected.len(), "{case}: one value per node");
    let error = found.values.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let error = error / range(&expected);
    println!("{case}: temperature error {error:.1e}");
    assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
}

/// Checks that the heat flows balance, and returns the total inflow as the scale of their errors.
#[track_caller]
fn assert_balanced(found: &SteadyTemperature, case: &str) -> f64 {
    let (imbalance, inflow) = (found.heat.imbalance(), found.heat.total_inflow());
    println!("{case}: imbalance {:.1e} of {inflow:.4} W", imbalance / inflow);
    assert!(inflow > 0.0 && imbalance.abs() <= BALANCE * inflow, "{case}: {imbalance:e} W of {inflow} W");
    assert!(found.backward_error <= MAX_BACKWARD_ERROR, "{case}: {:e}", found.backward_error);
    inflow
}

#[track_caller]
fn assert_heat(found: f64, expected: f64, inflow: f64, case: &str) {
    let error = (found - expected).abs() / inflow;
    assert!(error <= SOLVER_PRECISION, "{case}: {found} W instead of {expected} W, error {error:e}");
}

/// Boundary condition of a face in a problem with a known solution.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Temperature,
    Flux,
    Convection,
}
use Kind::{Convection, Flux, Temperature};

/// Film coefficients of the block faces in W/(m² K), so that `h L / k` is about 1. All differ, so that an exchange
/// between surfaces shows.
const FILM: [f64; 6] = [60.0, 80.0, 50.0, 70.0, 90.0, 40.0];

/// Solves for the field `exact` in a block. `flux` is `k ∇T`, so the boundary data follow from the book's table of
/// boundary conditions: `q = n·k∇T`, and for convection `T_∞ = T + q / h`. With `one_node`, the temperature is also
/// prescribed in the node set `origin`.
fn solve_block(
    mesh: &Mesh,
    kinds: [Kind; 6],
    one_node: bool,
    exact: Function<'_>,
    flux: &(dyn Fn(Vector) -> Vector + Sync),
    source: Value<'_>,
) -> SteadyTemperature {
    let inflow = FACES.map(|(_, axis, sign)| move |x: Vector| sign * flux(x)[axis]);
    let ambient: [_; 6] =
        std::array::from_fn(|i| move |x: Vector| exact(x) + FACES[i].2 * flux(x)[FACES[i].1] / FILM[i]);
    let mut model = ConductionModel::default();
    let mut loads = ThermalLoads::default();
    model.conductivities.insert("body".into(), conductivity());
    loads.sources.insert("body".into(), source);
    for (i, kind) in kinds.into_iter().enumerate() {
        let name = FACES[i].0.to_owned();
        match kind {
            Temperature => {
                model.prescribed.insert(name.clone());
                loads.temperatures.insert(name, Value::Function(exact));
            }
            Flux => {
                loads.fluxes.insert(name, Value::Function(&inflow[i]));
            }
            Convection => {
                model.film_coefficients.insert(name.clone(), FILM[i]);
                loads.ambient.insert(name, Value::Function(&ambient[i]));
            }
        }
    }
    if one_node {
        model.prescribed.insert("origin".into());
        loads.temperatures.insert("origin".into(), Value::Function(exact));
    }
    let problem = SteadyConduction::new(mesh, &model, &SparseCholesky).expect("valid model");
    problem.solve(&loads).expect("valid loads")
}

/// Solves for `exact` with four sets of boundary conditions, and compares temperatures and every heat flow. The
/// normal flux is linear on each face, so the heat through a face is its area times the flux at its centre.
fn patch_test(degree: Degree, exact: Function<'_>, flux: &(dyn Fn(Vector) -> Vector + Sync), source: f64) {
    let mut data = block(degree, SIZE, [4, 3, 3], 0.15);
    let origin = data.nodes.iter().position(|x| *x == [0.0; 3]).expect("corner of the block");
    data.node_sets.push(("origin".into(), vec![origin]));
    let mesh = Mesh::new(data).expect("valid mesh");
    let volume = SIZE.iter().product::<f64>();
    for (name, kinds) in [
        ("fluxes", [Temperature, Flux, Flux, Flux, Flux, Flux]),
        ("convection and fluxes", [Flux, Convection, Convection, Temperature, Flux, Convection]),
        ("convection only", [Convection; 6]),
        ("one node and fluxes", [Flux; 6]),
    ] {
        let case = format!("{degree:?}, {name}");
        let one_node = kinds == [Flux; 6];
        let found = solve_block(&mesh, kinds, one_node, exact, flux, Value::Uniform(source));
        assert_field(&mesh, &found, exact, &case);
        let inflow = assert_balanced(&found, &case);
        for (kind, (name, axis, sign)) in kinds.into_iter().zip(FACES) {
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            let expected = sign * flux(centre)[axis] * volume / SIZE[axis];
            let heat = match kind {
                Temperature => &found.heat.prescribed,
                Flux => &found.heat.fluxes,
                Convection => &found.heat.convection,
            };
            assert_heat(heat[name], expected, inflow, &format!("{case}: heat through {name}"));
        }
        if one_node {
            assert_heat(
                found.heat.prescribed["origin"],
                0.0,
                inflow,
                &format!("{case}: heat through a node"),
            );
        }
        assert_heat(found.heat.sources["body"], source * volume, inflow, &format!("{case}: source"));
    }
}

const GRADIENT: Vector = [300.0, -450.0, 250.0];

/// `T = 350 + g·x` has the constant flux `k g` and no source. Every element must reproduce it, whatever its shape.
#[test]
fn linear_field_is_exact_on_distorted_meshes() {
    let flux = times_k(GRADIENT);
    for degree in [Degree::Linear, Degree::Quadratic] {
        patch_test(degree, &|x| 350.0 + dot(GRADIENT, x), &|_| flux, 0.0);
    }
}

/// `T = 350 + g·x + ½ x·H x` has the flux `k (g + H x)` and the uniform source `Q = -k : H`. Straight quadratic
/// elements contain all quadratic fields. The loads are integrals of polynomials up to degree 3 (flux) and 4
/// (convection) over flat triangles, so a surface rule of degree 2 fails here.
#[test]
fn quadratic_field_is_exact_on_distorted_quadratic_meshes() {
    const H: [Vector; 3] = [[4000.0, 2500.0, -3000.0], [2500.0, -9000.0, 3500.0], [-3000.0, 3500.0, 2000.0]];
    let curvature = |x: Vector| H.map(|row| dot(row, x));
    let source = -(0..3).map(|i| dot(tensor()[i], H[i])).sum::<f64>();
    patch_test(
        Degree::Quadratic,
        &|x| 350.0 + dot(GRADIENT, x) + 0.5 * dot(x, curvature(x)),
        &|x| {
            let bent = curvature(x);
            times_k(std::array::from_fn(|d| GRADIENT[d] + bent[d]))
        },
        source,
    );
}

/// Manufactured field `T = 350 + 40 s₀ s₁ s₂` K with `s_d = sin(a_d x_d + φ_d)`, `c_d = cos(a_d x_d + φ_d)`:
///
/// ```text
/// ∂T/∂x_i       =  40 a_i c_i s_j s_k
/// ∂²T/∂x_i²     = -40 a_i² s₀ s₁ s₂
/// ∂²T/∂x_i∂x_j  =  40 a_i a_j c_i c_j s_k
/// Q = -Σ k_ij ∂²T/∂x_i∂x_j
/// ```
///
/// The phases avoid symmetry. The three different off-diagonal conductivities contribute to `Q` and to the fluxes.
mod manufactured {
    use super::{Vector, tensor, times_k};

    const WAVE: Vector = [18.0, 22.0, 30.0];
    const PHASE: Vector = [0.4, 0.9, -0.3];
    const AMPLITUDE: f64 = 40.0;

    fn sines(x: Vector) -> [(f64, f64); 3] {
        std::array::from_fn(|d| (WAVE[d] * x[d] + PHASE[d]).sin_cos())
    }

    pub fn temperature(x: Vector) -> f64 {
        350.0 + AMPLITUDE * sines(x).iter().map(|(s, _)| s).product::<f64>()
    }

    pub fn gradient(x: Vector) -> Vector {
        let [(s0, c0), (s1, c1), (s2, c2)] = sines(x);
        let [a0, a1, a2] = WAVE.map(|a| AMPLITUDE * a);
        [a0 * c0 * s1 * s2, a1 * s0 * c1 * s2, a2 * s0 * s1 * c2]
    }

    pub fn flux(x: Vector) -> Vector {
        times_k(gradient(x))
    }

    pub fn source(x: Vector) -> f64 {
        let [(s0, c0), (s1, c1), (s2, c2)] = sines(x);
        let [a0, a1, a2] = WAVE;
        let k = tensor();
        let squares = (k[0][0] * a0 * a0 + k[1][1] * a1 * a1 + k[2][2] * a2 * a2) * s0 * s1 * s2;
        let mixed = k[0][1] * a0 * a1 * c0 * c1 * s2
            + k[0][2] * a0 * a2 * c0 * s1 * c2
            + k[1][2] * a1 * a2 * s0 * c1 * c2;
        AMPLITUDE * (squares - 2.0 * mixed)
    }
}

/// The hand derivation above against central differences: the gradient from `T`, and `Q = -∇·(k ∇T)` from the flux.
/// Their relative error is about `(a δ)² / 6 = 2e-9` with a step of `δ` = 3.5 µm times the wave number `a`.
#[test]
fn manufactured_data_satisfy_the_heat_equation() {
    const STEP: f64 = 3.5e-6;
    let derivative = |f: &dyn Fn(Vector) -> f64, x: Vector, d: usize| {
        let shifted = |step: f64| f(std::array::from_fn(|i| if i == d { x[i] + step } else { x[i] }));
        (shifted(STEP) - shifted(-STEP)) / (2.0 * STEP)
    };
    let (mut gradient_error, mut source_error, mut largest) = (0.0_f64, 0.0_f64, [0.0_f64; 2]);
    for i in 0..64 {
        let x: Vector = std::array::from_fn(|d| SIZE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
        for (d, component) in manufactured::gradient(x).into_iter().enumerate() {
            gradient_error =
                gradient_error.max((derivative(&manufactured::temperature, x, d) - component).abs());
            largest[0] = largest[0].max(component.abs());
        }
        let divergence: f64 = (0..3).map(|d| derivative(&|x| manufactured::flux(x)[d], x, d)).sum();
        source_error = source_error.max((manufactured::source(x) + divergence).abs());
        largest[1] = largest[1].max(manufactured::source(x).abs());
    }
    let errors = [gradient_error / largest[0], source_error / largest[1]];
    println!("relative differences {}", short(&errors));
    assert!(errors.iter().all(|&e| e < 1e-7), "{errors:?}");
}

/// Checks the observed order of the L2 error on the finest pair of distorted meshes with `cells` per direction.
fn assert_order(degree: Degree, order: f64, cells: &[usize]) {
    let volume = SIZE.iter().product::<f64>();
    let errors: Vec<f64> = cells
        .iter()
        .map(|&n| {
            let mesh = Mesh::new(block(degree, SIZE, [n; 3], 0.15)).expect("valid mesh");
            let found = solve_block(
                &mesh,
                [Temperature, Flux, Convection, Flux, Convection, Temperature],
                false,
                &manufactured::temperature,
                &manufactured::flux,
                Value::Function(&manufactured::source),
            );
            assert_balanced(&found, &format!("{degree:?}, {n} cells"));
            l2_error(&mesh, &found.values, manufactured::temperature) / volume.sqrt()
        })
        .collect();
    let orders: Vec<_> = (1..cells.len())
        .map(|i| (errors[i - 1] / errors[i]).ln() / (cells[i] as f64 / cells[i - 1] as f64).ln())
        .collect();
    println!("{degree:?}: errors {} K with {cells:?} cells, orders {orders:.3?}", short(&errors));
    assert!((orders[orders.len() - 1] - order).abs() < 0.15, "{degree:?}: orders {orders:?}");
}

#[test]
fn linear_elements_converge_with_order_two() {
    assert_order(Degree::Linear, 2.0, &[3, 6, 12, 24]);
}

#[test]
fn quadratic_elements_converge_with_order_three() {
    assert_order(Degree::Quadratic, 3.0, &[2, 3, 6, 12]);
}

#[test]
#[ignore = "slow: factorizes 118 000 unknowns of quadratic elements"]
fn orders_hold_under_further_refinement() {
    assert_order(Degree::Linear, 2.0, &[6, 12, 24, 48]);
    assert_order(Degree::Quadratic, 3.0, &[3, 6, 12, 24]);
}

const T4_SIZE: [f64; 2] = [0.6, 1.0];
const T4_CONDUCTIVITY: f64 = 52.0;
const T4_FILM: f64 = 750.0;

/// Exact temperature in °C of the NAFEMS T4 rectangle, whose bottom is at 100 °C (book chapter "Benchmarks").
///
/// Separation of variables with the insulated side at `x = 0` gives, for `H = h / k` and width `a`, height `b`,
///
/// ```text
/// T = Σ A_n cos(λ_n x) Y_n(y),   λ_n tan(λ_n a) = H,   n = 0, 1, ...
/// A_n = 100 ∫ cos(λ_n x) dx / ∫ cos²(λ_n x) dx = 100 (sin(λ_n a) / λ_n) / (a / 2 + sin(2 λ_n a) / (4 λ_n))
/// Y_n = [λ_n cosh(λ_n (b - y)) + H sinh(λ_n (b - y))] / [λ_n cosh(λ_n b) + H sinh(λ_n b)] ,
/// ```
///
/// where the root `λ_n a` lies between `n π` and `n π + π/2`, and `Y_n` satisfies `-Y' = H Y` at the top.
fn t4_exact(x: f64, y: f64) -> f64 {
    let [a, b] = T4_SIZE;
    let ratio = T4_FILM / T4_CONDUCTIVITY;
    (0..60)
        .map(|n| {
            let (mut low, mut high) = (n as f64 * PI / a, (n as f64 + 0.5) * PI / a);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                // λ sin(λ a) - H cos(λ a) changes sign once in the interval, from -H (-1)^n to λ (-1)^n.
                let value = middle * (middle * a).sin() - ratio * (middle * a).cos();
                if (value > 0.0) == (n % 2 == 0) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            let l = 0.5 * (low + high);
            let amplitude = 100.0 * (l * a).sin() / l / (0.5 * a + (2.0 * l * a).sin() / (4.0 * l));
            // Y_n multiplied by 2 exp(-λ b) above and below, to avoid overflow.
            let decay = (l + ratio) * (-l * y).exp() + (l - ratio) * (-l * (2.0 * b - y)).exp();
            amplitude * (l * x).cos() * decay / (l + ratio + (l - ratio) * (-2.0 * l * b).exp())
        })
        .sum()
}

/// The series gives the exact value in the book, and satisfies the convection condition on both cooled sides.
#[test]
fn nafems_t4_series_reproduces_the_exact_value() {
    let [a, b] = T4_SIZE;
    assert!((t4_exact(a, 0.2) - 18.2538).abs() < 1e-4, "{}", t4_exact(a, 0.2));
    let step = 1e-4;
    // One-sided differences of second order; their error is of the order (step / a)² ≈ 3e-8 of 100 °C / a.
    for (t, side) in [
        ([0.0, 1.0, 2.0].map(|i| t4_exact(a - i * step, 0.4)), "right"),
        ([0.0, 1.0, 2.0].map(|i| t4_exact(0.2, b - i * step)), "top"),
    ] {
        let outflow = -T4_CONDUCTIVITY * (3.0 * t[0] - 4.0 * t[1] + t[2]) / (2.0 * step);
        assert!((outflow / (T4_FILM * t[0]) - 1.0).abs() < 1e-5, "{side}: {outflow}");
    }
}

/// NAFEMS T4 as a slab with insulated front and back. The published target is 18.3 °C, the exact value 18.254 °C.
///
/// The convection on the right side starts abruptly at the corner with the bottom, where the temperature is
/// prescribed, so the gradient is singular there and the mesh is graded towards it. The upper left corner is
/// compared as well: it is the point where convection through the top matters most.
#[test]
fn nafems_t4_within_half_a_percent() {
    const CELSIUS: f64 = 273.15;
    let [a, b] = T4_SIZE;
    let exact = [t4_exact(a, 0.2), t4_exact(0.0, b)];
    for (degree, densities) in [(Degree::Linear, [4, 8]), (Degree::Quadratic, [1, 2])] {
        let errors = densities.map(|density: usize| {
            let mut x: Vec<_> = graded(a, 6 * density, 20.0).iter().map(|x| a - x).collect();
            x.reverse();
            // The target point is a node: 0.2 m above the bottom.
            let mut y = graded(0.2, 5 * density, 10.0);
            y.extend(graded(b - 0.2, 6 * density, 2.0).iter().skip(1).map(|y| 0.2 + y));
            let mesh = Mesh::new(grid(degree, [&x, &y, &[0.0, 0.05]])).expect("valid mesh");
            let mut model = ConductionModel::default();
            let conductivity = Conductivity::isotropic(T4_CONDUCTIVITY).expect("positive");
            model.conductivities.insert("body".into(), conductivity);
            model.prescribed.insert("y0".into());
            let mut loads = ThermalLoads::default();
            loads.temperatures.insert("y0".into(), Value::Uniform(100.0 + CELSIUS));
            for cooled in ["x1", "y1"] {
                model.film_coefficients.insert(cooled.into(), T4_FILM);
                loads.ambient.insert(cooled.into(), Value::Uniform(CELSIUS));
            }
            let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            assert_balanced(&found, &format!("{degree:?}, density {density}"));
            let error = |x: f64, y: f64, exact: f64| {
                let node = mesh
                    .nodes()
                    .iter()
                    .position(|n| (n[0] - x).abs() < 1e-12 && (n[1] - y).abs() < 1e-12)
                    .expect("a node at the point");
                (found.values[node] - CELSIUS - exact) / exact
            };
            [error(a, 0.2, exact[0]), error(0.0, b, exact[1])]
        });
        println!(
            "{degree:?}: relative errors in °C at point E and upper left {:?}",
            errors.map(|e| short(&e))
        );
        let [coarse, fine] = errors;
        assert!(fine[0].abs() <= 0.005, "{degree:?}: {fine:?}");
        assert!(fine[0].abs() < coarse[0].abs(), "{degree:?}: {errors:?}");
        // 0.5 % of the target in °C, as an absolute error.
        assert!((fine[1] * exact[1]).abs() <= 0.005 * exact[0], "{degree:?}: {fine:?}");
    }
}

/// Wall of two materials between `x = 0` at `T₀` and convection at `x = a + b`. The joint at `x = a` releases the heat
/// `q` per area, and the first layer `Q` per volume. With `P` for the heat per area that leaves by convection,
///
/// ```text
/// k₁ T'(x) = q - P + Q (a - x)                      in the first layer
/// k₂ T'(x) = -P                                     in the second
/// P (1/h + a/k₁ + b/k₂) = T₀ - T_∞ + (q a + Q a²/2) / k₁ ,
/// ```
///
/// where the last line is `T(a + b) - T_∞ = P / h`. The heat through `x = 0` is `P - q - Q a` per area. The kink at the
/// joint lies on element faces, so linear elements are exact without `Q`, and quadratic ones with it.
#[test]
fn wall_with_heated_joint_and_source_in_one_layer() {
    let [k1, k2, h, q] = [2.0, 0.5, 40.0, 900.0];
    let [a, b, area] = [0.03, 0.02, 0.05 * 0.04];
    let [hot, ambient] = [320.0, 290.0];
    for (degree, source) in [(Degree::Linear, 0.0), (Degree::Quadratic, 5e4)] {
        let planes = [&[0.0, 0.012, a, 0.041, a + b][..], &[0.0, 0.02, 0.05], &[0.0, 0.025, 0.04]];
        let data = divide(grid(degree, planes), ["inner", "outer"], "joint", |x| x[0] > a);
        let mesh = Mesh::new(data).expect("valid mesh");

        let mut model = ConductionModel::default();
        for (name, k) in [("inner", k1), ("outer", k2)] {
            model.conductivities.insert(name.into(), Conductivity::isotropic(k).expect("positive"));
        }
        model.prescribed.insert("x0".into());
        model.film_coefficients.insert("x1".into(), h);
        let mut loads = ThermalLoads::default();
        loads.temperatures.insert("x0".into(), Value::Uniform(hot));
        loads.ambient.insert("x1".into(), Value::Uniform(ambient));
        loads.fluxes.insert("joint".into(), Value::Uniform(q));
        loads.sources.insert("inner".into(), Value::Uniform(source));
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");

        let outflow = (hot - ambient + (q * a + 0.5 * source * a * a) / k1) / (1.0 / h + a / k1 + b / k2);
        let exact = |[x, ..]: Vector| {
            let inner = |x: f64| hot + ((q - outflow + source * a) * x - 0.5 * source * x * x) / k1;
            if x <= a { inner(x) } else { inner(a) - outflow * (x - a) / k2 }
        };
        let case = format!("wall, {degree:?}");
        assert_field(&mesh, &found, exact, &case);
        let inflow = assert_balanced(&found, &case);
        for (flows, name, expected) in [
            (&found.heat.prescribed, "x0", outflow - q - source * a),
            (&found.heat.convection, "x1", -outflow),
            // Counted once, although the joint has an element on each side.
            (&found.heat.fluxes, "joint", q),
            (&found.heat.sources, "inner", source * a),
        ] {
            assert_heat(flows[name], expected * area, inflow, &format!("{case}: heat through {name}"));
        }
    }
}

/// Unit ball with the surface `sphere` divided along the coordinate planes into `hot` (one octant), `cooled` (two)
/// and `heated` (five). The normals of these parts do not cancel, so the known flows differ.
fn divided_ball(level: usize) -> MeshData {
    let mut data = ball(Degree::Quadratic, level);
    for (part, name) in [Part::Hot, Part::Cooled, Part::Heated].into_iter().zip(PARTS) {
        add_part(&mut data, "sphere", name, |x| part_of(x) == part);
    }
    data
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    Hot,
    Cooled,
    Heated,
}
const PARTS: [&str; 3] = ["hot", "cooled", "heated"];

fn part_of([x, y, z]: Vector) -> Part {
    match (x > 0.0, y > 0.0, z > 0.0) {
        (true, true, true) => Part::Hot,
        (false, _, false) => Part::Cooled,
        _ => Part::Heated,
    }
}

const BALL_FILM: f64 = 20.0;

/// `T = 400 + g·x + c |x|²` in the unit ball with the anisotropic `k`: the source is `Q = -2 c tr k`, and through the
/// surface with normal `x` flows `q = x·k g + 2 c x·k x`. An octant with the signs `s` has
/// `∫ x_i dA = s_i π/4`, `∫ x_i² dA = π/6` and `∫ x_i x_j dA = s_i s_j / 3`, so it receives
///
/// ```text
/// π/4 Σ s_i (k g)_i + 2 c [π/6 tr k + 2/3 (s_0 s_1 k_01 + s_0 s_2 k_02 + s_1 s_2 k_12)] .
/// ```
///
/// This tests area factors and the reported flows on curved faces, for all four kinds of heat flow at once. The surface
/// of the mesh deviates from the sphere by `O(h⁴)`, see `ball_volume_and_area_converge`.
#[test]
fn known_heat_flows_through_a_curved_surface() {
    const G: Vector = [30.0, -20.0, 10.0];
    const C: f64 = -15.0;
    let k = tensor();
    let trace = k[0][0] + k[1][1] + k[2][2];
    let exact = |x: Vector| 400.0 + dot(G, x) + C * dot(x, x);
    let inflow = move |x: Vector| dot(x, times_k(G)) + 2.0 * C * dot(x, times_k(x));
    let ambient = move |x: Vector| exact(x) + inflow(x) / BALL_FILM;

    let mut expected = [0.0; 3];
    for octant in 0..8 {
        let s: Vector = std::array::from_fn(|d| if octant >> d & 1 == 0 { 1.0 } else { -1.0 });
        let mixed = s[0] * s[1] * k[0][1] + s[0] * s[2] * k[0][2] + s[1] * s[2] * k[1][2];
        expected[part_of(s) as usize] +=
            PI / 4.0 * dot(s, times_k(G)) + 2.0 * C * (PI / 6.0 * trace + 2.0 / 3.0 * mixed);
    }
    let source = -2.0 * C * trace;
    // The divergence theorem on the exact ball checks the integrals above.
    assert!((expected.iter().sum::<f64>() + source * 4.0 * PI / 3.0).abs() < 1e-12 * source);

    let mut model = ConductionModel::default();
    model.conductivities.insert("ball".into(), conductivity());
    model.prescribed.insert("hot".into());
    model.film_coefficients.insert("cooled".into(), BALL_FILM);
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("hot".into(), Value::Function(&exact));
    loads.ambient.insert("cooled".into(), Value::Function(&ambient));
    loads.fluxes.insert("heated".into(), Value::Function(&inflow));
    loads.sources.insert("ball".into(), Value::Uniform(source));

    // The same with uniform values: their heat is the value times the area or volume of the mesh itself.
    let mut uniform = loads.clone();
    uniform.fluxes.insert("heated".into(), Value::Uniform(700.0));

    let results = [1, 2, 3].map(|level| {
        let mesh = Mesh::new(divided_ball(level)).expect("valid mesh");
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        let total = assert_balanced(&found, &format!("ball, level {level}"));
        let heat = &found.heat;
        let flows = [heat.prescribed["hot"], heat.convection["cooled"], heat.fluxes["heated"]];

        let found_uniform = problem.solve(&uniform).expect("valid loads");
        assert_balanced(&found_uniform, &format!("ball with uniform flux, level {level}"));
        for (flow, expected) in [
            (
                found_uniform.heat.fluxes["heated"],
                700.0 * mesh.area(mesh.surface("heated").expect("surface")),
            ),
            (found_uniform.heat.sources["ball"], source * mesh.volume(mesh.region("ball").expect("region"))),
        ] {
            // Nothing is solved for these two, so only round-off remains.
            assert!((flow / expected - 1.0).abs() < 1e-12, "level {level}: {flow} instead of {expected}");
        }
        let errors: [f64; 3] = std::array::from_fn(|i| (flows[i] - expected[i]).abs() / total);
        (errors, l2_error(&mesh, &found.values, exact))
    });
    let flows = results.map(|(flows, _)| flows);
    println!("relative errors of the flows through {PARTS:?}: {:?}", flows.map(|e| short(&e)));
    for (part, error) in PARTS.iter().zip(flows[2]) {
        // The area of the finest mesh is 4.5e-5 too small, and errors of the flows are of that size.
        assert!(error < 1e-4, "{part}: {error:e}");
    }
    let temperature = results.map(|(_, error)| error);
    let orders = [0, 1].map(|i| (temperature[i] / temperature[i + 1]).log2());
    println!("L2 errors {} K m^1.5, orders {orders:.3?}", short(&temperature));
    // Curved elements keep the order 3 of straight ones; so few elements across the ball may converge faster.
    assert!(orders[1] > 2.85, "{orders:?}");
}

/// Two plates of 2 mm with 200 W/(m K), joined by 0.1 mm of glue with 0.2 W/(m K) in cells 25 times as wide as high. The heat flux through them in series is `ΔT / Σ (t / k)`,
/// and the temperature is linear in each layer. For the iterative solver, both the ratio of conductivities and the flat cells are unfavourable.
#[test]
fn both_solvers_reproduce_layers() {
    let sides: Vec<f64> = (0..=12).map(|i| 2.5e-3 * f64::from(i)).collect();
    let heights = [0.0, 1e-3, 2e-3, 2.1e-3, 3.1e-3, 4.1e-3];
    let in_glue = |x: Vector| x[2] > 2e-3 && x[2] < 2.1e-3;
    let mesh = grid(Degree::Quadratic, [&sides, &sides, &heights]);
    let mesh = Mesh::new(divide(mesh, ["plates", "glue"], "joint", in_glue)).expect("valid mesh");
    let isotropic = |k| Conductivity::isotropic(k).expect("positive");
    let model = ConductionModel {
        conductivities: [("plates".into(), isotropic(200.0)), ("glue".into(), isotropic(0.2))].into(),
        prescribed: ["z0".into(), "z1".into()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: [("z0".into(), Value::Uniform(290.0)), ("z1".into(), Value::Uniform(340.0))].into(),
        ..Default::default()
    };
    let flux = 50.0 / (4e-3 / 200.0 + 1e-4 / 0.2);
    let exact = |x: Vector| {
        let in_glue = (x[2] - 2e-3).clamp(0.0, 1e-4);
        290.0 + flux * (in_glue / 0.2 + (x[2] - in_glue) / 200.0)
    };
    let solvers: [(&str, &dyn LinearSolver); 2] =
        [("direct", &SparseCholesky), ("iterative", &ConjugateGradients::default())];
    for (name, solver) in solvers {
        let problem = SteadyConduction::new(&mesh, &model, solver).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        assert_field(&mesh, &found, exact, name);
        let inflow = assert_balanced(&found, name);
        assert_heat(found.heat.prescribed["z1"], flux * 0.03 * 0.03, inflow, name);
    }
}

/// Solver that counts how often it is asked to analyse and to factorize.
#[derive(Default)]
struct Counting {
    analyses: AtomicUsize,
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
        self.analyses.fetch_add(1, Ordering::Relaxed);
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

/// Changing one load at a time from a uniform state at 300 K gives rises that add up to the rise under all changes,
/// for temperatures and heat flows. Temperatures themselves do not add, because the reference state counts each time.
#[test]
fn load_cases_superpose_and_share_one_factorization() {
    const REST: f64 = 300.0;
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), conductivity());
    model.prescribed.insert("x0".into());
    model.film_coefficients.insert("y1".into(), 60.0);
    let solver = Counting::default();
    let problem = SteadyConduction::new(&mesh, &model, &solver).expect("valid model");

    let warm = |x: Vector| REST + 20.0 + 300.0 * x[1];
    let blown = |x: Vector| REST + 40.0 - 200.0 * x[0];
    let source = |x: Vector| 1e5 * (1.0 + 10.0 * x[2]);
    let case = |changed: [bool; 4]| {
        let [temperature, ambient, flux, heating] = changed;
        let mut loads = ThermalLoads::default();
        let value = if temperature { Value::Function(&warm) } else { Value::Uniform(REST) };
        loads.temperatures.insert("x0".into(), value);
        let value = if ambient { Value::Function(&blown) } else { Value::Uniform(REST) };
        loads.ambient.insert("y1".into(), value);
        if flux {
            loads.fluxes.insert("x1".into(), Value::Uniform(-2000.0));
        }
        if heating {
            loads.sources.insert("body".into(), Value::Function(&source));
        }
        problem.solve(&loads).expect("valid loads")
    };
    let rest = case([false; 4]);
    assert!(rest.values.iter().all(|t| (t - REST).abs() <= SOLVER_PRECISION * REST));
    let all = case([true; 4]);
    let inflow = assert_balanced(&all, "all loads");
    let single: [_; 4] = std::array::from_fn(|i| case(std::array::from_fn(|j| i == j)));

    let rises: Vec<_> = all.values.iter().zip(&rest.values).map(|(a, r)| a - r).collect();
    let mut error = 0.0_f64;
    for (n, rise) in rises.iter().enumerate() {
        let sum: f64 = single.iter().map(|s| s.values[n] - rest.values[n]).sum();
        error = error.max((rise - sum).abs());
    }
    println!("superposition error {:.1e} of a range of {:.1} K", error / range(&rises), range(&rises));
    assert!(error <= SOLVER_PRECISION * range(&rises), "{error:e} K");

    for (i, single) in single.iter().enumerate() {
        assert_balanced(single, &format!("load {i} alone"));
        // Each load changes the temperature, so the sum above says something about it.
        assert!(range(&single.values) > 1.0, "load {i} has no effect");
    }
    let sum = |heat: fn(&SteadyTemperature) -> f64| single.iter().map(heat).sum::<f64>();
    assert_heat(all.heat.prescribed["x0"], sum(|s| s.heat.prescribed["x0"]), inflow, "x0");
    assert_heat(all.heat.convection["y1"], sum(|s| s.heat.convection["y1"]), inflow, "y1");

    // Later cases do not depend on earlier ones.
    let again = case([true; 4]);
    for (a, b) in again.values.iter().zip(&all.values) {
        assert!((a - b).abs() <= SOLVER_PRECISION * range(&rises));
    }
    let counts = [&solver.analyses, &*solver.factorizations].map(|c| c.load(Ordering::Relaxed));
    assert_eq!(counts, [1, 1], "analyses and factorizations for seven load cases");
}

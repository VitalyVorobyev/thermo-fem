//! Transient heat conduction with given steps against exact solutions.
//!
//! Temperature errors are relative to the range of the temperature, never to its absolute value, and errors of heat to
//! the largest heat in the comparison.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::{PI, SQRT_2};

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity, Orientation};
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, SteadyConduction, ThermalLoads, TimeMethod, TransientConduction,
    TransientTemperature, Value,
};
use validation::meshes::{Degree, ball, block, graded, grid};
use validation::quadrature::l2_error;

type Vector = [f64; 3];

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;

const METHODS: [TimeMethod; 2] = [TimeMethod::TrBdf2, TimeMethod::BackwardEuler];

/// Name of a face, its axis, and the sign of its outward normal.
const FACES: [(&str, usize, f64); 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];
const SIZE: Vector = [0.1, 0.08, 0.06];
/// Heat capacity ρ c in J/(m³ K). With the conductivities below, the block needs some hundred seconds to adjust.
const CAPACITY: f64 = 2e6;
/// Smallest principal conductivity of [`conductivity`] in W/(m K).
const WEAKEST: f64 = 2.0;

/// Conductivities 10, 2 and 5 W/(m K) along axes rotated by 150.07 degrees about (2, 3, 1): `R` is the matrix below
/// divided by 15.
fn conductivity() -> Conductivity {
    let r = [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0));
    let orientation = Orientation::from_matrix(r).expect("a rotation");
    Conductivity::orthotropic([10.0, WEAKEST, 5.0], &orientation).expect("positive")
}

/// `R diag(10, 2, 5) Rᵀ` multiplied out in integers.
fn tensor() -> [Vector; 3] {
    [[950.0, -500.0, -250.0], [-500.0, 2030.0, -290.0], [-250.0, -290.0, 845.0]]
        .map(|row| row.map(|v| v / 225.0))
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn range(values: &[f64]) -> f64 {
    let (low, high) = values.iter().fold((f64::MAX, f64::MIN), |(low, high), &v| (low.min(v), high.max(v)));
    high - low
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "one value per node");
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Sum of all heat entries.
fn entered(heat: &HeatBalance) -> f64 {
    [&heat.prescribed, &heat.convection, &heat.fluxes, &heat.sources]
        .into_iter()
        .flat_map(|m| m.values())
        .sum()
}

/// Integrates from `initial` over `[0, end]` and checks that the outputs come at the start and after each step.
#[track_caller]
fn integrate(
    problem: &TransientConduction<'_>,
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    end: f64,
    steps: usize,
    method: TimeMethod,
) -> Vec<TransientTemperature> {
    let mut outputs: Vec<TransientTemperature> = Vec::new();
    problem
        .solve(initial, loads, &[Interval { end, steps }], method, |output| outputs.push(output.clone()))
        .expect("valid loads");
    assert_eq!(outputs.len(), steps + 1, "{method:?}: one output at the start and after each step");
    for (i, output) in outputs.iter().enumerate() {
        let time = end * i as f64 / steps as f64;
        assert!(
            (output.time - time).abs() <= 1e-12 * end,
            "{method:?}: {} s instead of {time} s",
            output.time
        );
    }
    outputs
}

fn capacities(value: f64) -> BTreeMap<String, HeatCapacity> {
    [("body".to_owned(), HeatCapacity::constant(value).expect("positive"))].into()
}

/// Value and first derivative of a function of time.
type Course = fn(f64) -> [f64; 2];

/// Field that is quadratic in space at every time:
///
/// ```text
/// T = 350 + s(t) + p(t) g·x + q(t) x·H x / 2 ,     k ∇T = k (p g + q H x) ,
/// Q = ρ c ∂T/∂t - ∇·(k ∇T) = ρ c (s' + p' g·x + q' x·H x / 2) - q k : H .
/// ```
///
/// Straight quadratic elements contain it, linear ones if `q = 0`. All loads are polynomials of degree 2 at most, which
/// the elements integrate exactly, so the only error is that of the time steps.
#[derive(Clone, Copy)]
struct Field {
    s: Course,
    p: Course,
    q: Course,
}

const GRADIENT: Vector = [300.0, -450.0, 250.0];
const CURVATURE: [Vector; 3] =
    [[4000.0, 2500.0, -3000.0], [2500.0, -9000.0, 3500.0], [-3000.0, 3500.0, 2000.0]];

impl Field {
    fn combine(x: Vector, [s, p, q]: [f64; 3]) -> f64 {
        s + p * dot(GRADIENT, x) + 0.5 * q * dot(x, CURVATURE.map(|row| dot(row, x)))
    }

    fn temperature(&self, x: Vector, t: f64) -> f64 {
        350.0 + Self::combine(x, [(self.s)(t)[0], (self.p)(t)[0], (self.q)(t)[0]])
    }

    /// `k ∇T`, the heat flux against the gradient.
    fn flux(&self, x: Vector, t: f64) -> Vector {
        let (p, q) = ((self.p)(t)[0], (self.q)(t)[0]);
        let bent = CURVATURE.map(|row| dot(row, x));
        let gradient = std::array::from_fn(|d| p * GRADIENT[d] + q * bent[d]);
        tensor().map(|row| dot(row, gradient))
    }

    fn source(&self, x: Vector, t: f64) -> f64 {
        let divergence = (self.q)(t)[0] * (0..3).map(|i| dot(tensor()[i], CURVATURE[i])).sum::<f64>();
        CAPACITY * Self::combine(x, [(self.s)(t)[1], (self.p)(t)[1], (self.q)(t)[1]]) - divergence
    }

    /// Mean over the block of `s + p g·x + q x·H x / 2`, with the means `S_i / 2` of `x_i`, `S_i² / 3` of `x_i²` and
    /// `S_i S_j / 4` of `x_i x_j`.
    fn mean([s, p, q]: [f64; 3]) -> f64 {
        let mut curved = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                curved += CURVATURE[i][j] * SIZE[i] * SIZE[j] / if i == j { 3.0 } else { 4.0 };
            }
        }
        s + p * dot(GRADIENT, SIZE) / 2.0 + 0.5 * q * curved
    }

    /// `∫ ρ c (T(t) - T(0)) dV`.
    fn stored(&self, t: f64) -> f64 {
        let rise = [self.s, self.p, self.q].map(|course| course(t)[0] - course(0.0)[0]);
        CAPACITY * SIZE.iter().product::<f64>() * Self::mean(rise)
    }
}

/// The derivation above against central differences in space and time, at the corners and the centre of the block. The
/// field is quadratic in space, so differences over 1 cm are exact up to rounding there. In time, their relative
/// error is about `(ω δ)² / 6 = 2e-8` with the frequency ω < 0.04 1/s and δ = 0.01 s.
#[test]
fn field_satisfies_the_heat_equation() {
    let field = SMOOTH;
    let (mut error, mut scale) = (0.0_f64, 0.0_f64);
    for i in 0..9 {
        let x: Vector =
            std::array::from_fn(|d| if i == 8 { 0.5 * SIZE[d] } else { SIZE[d] * (i >> d & 1) as f64 });
        for t in [0.0, 31.0, 77.0] {
            let moved = |d: usize, by: f64| std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] });
            let gradient: Vector = std::array::from_fn(|d| {
                (field.temperature(moved(d, 0.01), t) - field.temperature(moved(d, -0.01), t)) / 0.02
            });
            for (row, flux) in tensor().into_iter().zip(field.flux(x, t)) {
                assert!((dot(row, gradient) - flux).abs() < 1e-9 * 1e4, "flux {flux} at {x:?}, {t} s");
            }
            let divergence: f64 = (0..3)
                .map(|d| (field.flux(moved(d, 0.01), t)[d] - field.flux(moved(d, -0.01), t)[d]) / 0.02)
                .sum();
            let rate = (field.temperature(x, t + 0.01) - field.temperature(x, t - 0.01)) / 0.02;
            error = error.max((CAPACITY * rate - divergence - field.source(x, t)).abs());
            scale = scale.max(field.source(x, t).abs());
        }
    }
    assert!(error < 1e-6 * scale, "{error:e} of {scale:e} W/m³");
}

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

/// Integrates the problem that `field` solves, on a distorted mesh. The boundary data follow from
/// `q = n·k∇T` and, for convection, `T_∞ = T + q / h`. Everything depends on time.
fn solve_field(
    degree: Degree,
    field: Field,
    kinds: [Kind; 6],
    end: f64,
    steps: usize,
    method: TimeMethod,
) -> (Mesh, Vec<TransientTemperature>) {
    let mesh = Mesh::new(block(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
    let exact = move |x: Vector, t: f64| field.temperature(x, t);
    let source = move |x: Vector, t: f64| field.source(x, t);
    let inflow = FACES.map(|(_, axis, sign)| move |x: Vector, t: f64| sign * field.flux(x, t)[axis]);
    let ambient: [_; 6] =
        std::array::from_fn(|i| move |x: Vector, t: f64| field.temperature(x, t) + inflow[i](x, t) / FILM[i]);
    let mut model = ConductionModel::default();
    let mut loads = ThermalLoads::default();
    model.conductivities.insert("body".into(), conductivity());
    loads.sources.insert("body".into(), Value::History(&source));
    for (i, kind) in kinds.into_iter().enumerate() {
        let name = FACES[i].0.to_owned();
        match kind {
            Temperature => {
                model.prescribed.insert(name.clone());
                loads.temperatures.insert(name, Value::History(&exact));
            }
            Flux => {
                loads.fluxes.insert(name, Value::History(&inflow[i]));
            }
            Convection => {
                model.film_coefficients.insert(name.clone(), FILM[i]);
                loads.ambient.insert(name, Value::History(&ambient[i]));
            }
        }
    }
    let initial = |x: Vector| field.temperature(x, 0.0);
    let outputs = {
        let problem = TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky)
            .expect("valid model");
        integrate(&problem, Value::Function(&initial), &loads, end, steps, method)
    };
    (mesh, outputs)
}

/// The two faces with prescribed temperatures, `x0` and `z1`, have an edge in common.
const MIXED: [Kind; 6] = [Temperature, Flux, Convection, Convection, Flux, Temperature];

const ZERO: Course = |_| [0.0, 0.0];
const LINEAR: [Course; 3] = [|t| [0.2 * t, 0.2], |t| [1.0 - 0.012 * t, -0.012], |t| [0.3 + 0.007 * t, 0.007]];
const QUADRATIC: [Course; 3] = [
    |t| [0.2 * t - 1.5e-3 * t * t, 0.2 - 3e-3 * t],
    |t| [1.0 - 0.012 * t + 1e-4 * t * t, -0.012 + 2e-4 * t],
    |t| [0.3 + 0.007 * t - 5e-5 * t * t, 0.007 - 1e-4 * t],
];

/// Backward Euler integrates a field exactly that is linear in time, and TR-BDF2 one that is quadratic in time. The
/// trapezoidal stage integrates the linear rate `C dT/dt` exactly, and the formula of the second stage is exact up to
/// degree 2: `w + w + d = 1` and `w γ + d = 1/2`. So only rounding remains, whatever the step.
///
/// This fails if the capacity matrix is integrated with too few points or lumped, if the coupling between free nodes
/// and prescribed ones that change is missing, or if a stage takes its loads at the wrong time. The heat stored is
/// `∫ ρ c (T - T(0)) dV`, and all heat that entered has to add up to it.
#[test]
fn polynomials_in_time_are_exact() {
    for (method, [s, p, q]) in [(TimeMethod::BackwardEuler, LINEAR), (TimeMethod::TrBdf2, QUADRATIC)] {
        for (degree, q) in [(Degree::Linear, ZERO), (Degree::Quadratic, q)] {
            let field = Field { s, p, q };
            let (mesh, outputs) = solve_field(degree, field, MIXED, 100.0, 4, method);
            let largest = (1..=4).map(|i| field.stored(25.0 * i as f64).abs()).fold(0.0, f64::max);
            for output in &outputs {
                let case = format!("{degree:?}, {method:?} at {} s", output.time);
                let exact: Vec<_> = mesh.nodes().iter().map(|&x| field.temperature(x, output.time)).collect();
                let error = largest_difference(&output.values, &exact) / range(&exact);
                let stored = field.stored(output.time);
                let heat = [output.stored, entered(&output.heat)].map(|heat| (heat - stored).abs() / largest);
                println!("{case}: temperature {error:.1e}, heat stored and entered {}", short(&heat));
                assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
                assert!(
                    heat.iter().all(|&e| e <= SOLVER_PRECISION),
                    "{case}: stored {} and entered {} instead of {stored} J",
                    output.stored,
                    entered(&output.heat)
                );
            }
        }
    }
}

/// Every single entry of the heat. If the field is linear in time, so are all heat flows, and TR-BDF2 integrates them
/// exactly: the heat through a face until `t` is `t` times the flow at `t / 2`. The normal flux is linear on a face, so
/// the flow is the area times the flux at the centre.
#[test]
fn heat_through_each_face() {
    let [s, p, q] = LINEAR;
    let field = Field { s, p, q };
    let volume: f64 = SIZE.iter().product();
    let kinds = [Temperature, Temperature, Convection, Convection, Flux, Convection];
    let (_, outputs) = solve_field(Degree::Quadratic, field, kinds, 100.0, 4, TimeMethod::TrBdf2);
    for output in &outputs {
        let t = output.time;
        let mut expected = Vec::new();
        for (kind, (name, axis, sign)) in kinds.into_iter().zip(FACES) {
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            let flows = match kind {
                Temperature => &output.heat.prescribed,
                Flux => &output.heat.fluxes,
                Convection => &output.heat.convection,
            };
            expected.push((
                name,
                flows[name],
                t * sign * field.flux(centre, 0.5 * t)[axis] * volume / SIZE[axis],
            ));
        }
        // The rest of the heat stored comes from the source.
        let through_faces: f64 = expected.iter().map(|(.., heat)| heat).sum();
        expected.push(("body", output.heat.sources["body"], field.stored(t) - through_faces));
        // Heat until the end, so that the start, where nothing has entered, has a scale too.
        let scale = field.stored(100.0).abs();
        for (name, found, expected) in expected {
            let error = (found - expected).abs() / scale;
            assert!(
                error <= SOLVER_PRECISION,
                "heat through {name} until {t} s: {found} instead of {expected} J, error {error:e}"
            );
        }
    }
}

/// Smooth functions of time that no method integrates exactly.
const SMOOTH: Field = Field {
    s: |t| [20.0 * (0.03 * t).sin(), 0.6 * (0.03 * t).cos()],
    p: |t| [(0.02 * t + 0.4).cos(), -0.02 * (0.02 * t + 0.4).sin()],
    q: |t| [(-0.015 * t).exp(), -0.015 * (-0.015 * t).exp()],
};

/// The error of [`SMOOTH`] after 100 s comes from the steps alone. Two faces have prescribed temperatures that change,
/// where the order of some Runge-Kutta methods drops for stiff problems. TR-BDF2 keeps order 2, because its first stage
/// has order 2 as well.
#[test]
fn time_steps_converge_with_the_order_of_the_method() {
    let volume: f64 = SIZE.iter().product();
    for degree in [Degree::Linear, Degree::Quadratic] {
        let field = if degree == Degree::Linear { Field { q: ZERO, ..SMOOTH } } else { SMOOTH };
        for (method, order) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
            let errors = [4, 8, 16, 32, 64].map(|steps| {
                let (mesh, outputs) = solve_field(degree, field, MIXED, 100.0, steps, method);
                let last = &outputs[steps];
                l2_error(&mesh, &last.values, |x| field.temperature(x, 100.0)) / volume.sqrt()
            });
            let orders: Vec<_> = errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect();
            println!("{degree:?}, {method:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[3] - order).abs() < 0.15, "{degree:?}, {method:?}: orders {orders:?}");
        }
    }
}

const T3_LENGTH: f64 = 0.1;
const T3_CONDUCTIVITY: f64 = 35.0;
const T3_CAPACITY: f64 = 7200.0 * 440.5;

/// Exact temperature in °C of NAFEMS T3 (book chapter "Benchmarks").
///
/// With `T = 100 x / L sin ω t + v`, `v` vanishes at both ends and at time 0, and `v' = a v'' - 100 ω x / L cos ω t` with
/// the diffusivity `a`. The sine series `x / L = Σ b_n sin(n π x / L)`, `b_n = 2 (-1)^(n+1) / (n π)`, gives for
/// `v = Σ v_n(t) sin(n π x / L)` the equations `v_n' = -λ_n v_n - 100 ω b_n cos ω t` with `λ_n = a (n π / L)²`, so
///
/// ```text
/// v_n = -100 ω b_n [λ_n cos ω t + ω sin ω t - λ_n exp(-λ_n t)] / (λ_n² + ω²) .
/// ```
///
/// The terms decrease like n⁻³.
fn t3_exact(x: f64, t: f64) -> f64 {
    let omega = PI / 40.0;
    let mut sum = 100.0 * x / T3_LENGTH * (omega * t).sin();
    for n in 1..=5000 {
        let wave = n as f64 * PI / T3_LENGTH;
        let rate = T3_CONDUCTIVITY / T3_CAPACITY * wave * wave;
        let b = if n % 2 == 1 { 2.0 } else { -2.0 } / (n as f64 * PI);
        let course = rate * (omega * t).cos() + omega * (omega * t).sin() - rate * (-rate * t).exp();
        sum -= 100.0 * omega * b * course / (rate * rate + omega * omega) * (wave * x).sin();
    }
    sum
}

/// The series gives the exact value in the book, starts at zero, and satisfies the heat equation.
///
/// The central difference in space over δ has the error `a δ² / 12 ∂⁴T/∂x⁴ = δ² / (12 a) ∂²T/∂t²`, and away from the start
/// the acceleration is at most that of the heated end, `100 ω²`. With δ = 0.2 mm this is 1.9e-4 K/s. The error of the
/// difference in time over 0.1 s, `(ω 0.1 s)² / 6 · 100 ω`, is 0.8e-4 K/s.
#[test]
fn nafems_t3_series_reproduces_the_exact_value() {
    let value = t3_exact(0.08, 32.0);
    assert!((value - 36.603).abs() < 5e-4, "{value}");
    assert!(t3_exact(0.08, 0.0).abs() < 1e-6, "{}", t3_exact(0.08, 0.0));
    for (x, t) in [(0.08, 32.0), (0.05, 20.0)] {
        let rate = (t3_exact(x, t + 0.1) - t3_exact(x, t - 0.1)) / 0.2;
        let bend = (t3_exact(x + 2e-4, t) - 2.0 * t3_exact(x, t) + t3_exact(x - 2e-4, t)) / 4e-8;
        let conducted = T3_CONDUCTIVITY / T3_CAPACITY * bend;
        assert!((rate - conducted).abs() < 3e-4, "{rate} and {conducted} K/s at {x} m, {t} s");
    }
}

/// NAFEMS T3 within 0.5 % of the exact 36.603 °C at x = 0.08 m after 32 s. The published target is 36.60 °C.
#[test]
fn nafems_t3_within_half_a_percent() {
    const CELSIUS: f64 = 273.15;
    let exact = t3_exact(0.08, 32.0);
    let hot = |_: Vector, t: f64| CELSIUS + 100.0 * (PI * t / 40.0).sin();
    let mut model = ConductionModel::default();
    let conductivity = Conductivity::isotropic(T3_CONDUCTIVITY).expect("positive");
    model.conductivities.insert("body".into(), conductivity);
    model.prescribed.extend(["x0".to_owned(), "x1".to_owned()]);
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("x0".into(), Value::Uniform(CELSIUS));
    loads.temperatures.insert("x1".into(), Value::History(&hot));
    // Cells of equal length along the bar, so that the target point is a node, and steps. The first-order method needs
    // more steps for the same accuracy. The benchmark leaves the cross-section open; 5 mm suits the length of the cells.
    for (degree, method, densities) in [
        (Degree::Linear, TimeMethod::TrBdf2, [(20, 32), (40, 64)]),
        (Degree::Quadratic, TimeMethod::TrBdf2, [(5, 16), (10, 32)]),
        (Degree::Quadratic, TimeMethod::BackwardEuler, [(5, 128), (10, 256)]),
    ] {
        let errors = densities.map(|(cells, steps)| {
            let x: Vec<_> = (0..=cells).map(|i| T3_LENGTH * i as f64 / cells as f64).collect();
            let mesh = Mesh::new(grid(degree, [&x, &[0.0, 0.005], &[0.0, 0.005]])).expect("valid mesh");
            let problem = TransientConduction::new(&mesh, &model, &capacities(T3_CAPACITY), &SparseCholesky)
                .expect("valid model");
            let outputs = integrate(&problem, Value::Uniform(CELSIUS), &loads, 32.0, steps, method);
            let node =
                mesh.nodes().iter().position(|n| (n[0] - 0.08).abs() < 1e-12).expect("a node at 0.08 m");
            (outputs[steps].values[node] - CELSIUS - exact) / exact
        });
        println!("{degree:?}, {method:?}: relative errors in °C {}", short(&errors));
        let [coarse, fine] = errors;
        assert!(fine.abs() <= 0.005, "{degree:?}, {method:?}: {errors:?}");
        assert!(fine.abs() < coarse.abs(), "{degree:?}, {method:?}: {errors:?}");
    }
}

const COLD: f64 = 293.15;
const HOT: f64 = 393.15;
/// Aluminium bar with a diffusivity of 6.9e-5 m²/s.
const BAR: Vector = [0.1, 0.01, 0.01];
const BAR_CONDUCTIVITY: f64 = 167.0;
const BAR_CAPACITY: f64 = 2.43e6;

/// Slowest rate at which the bar approaches a steady state if one end is held and the rest is insulated:
/// `λ₁ = a (π / 2 L)²`. The slowest rate of a finite element model is never below it (Rayleigh quotient).
fn slowest_rate() -> f64 {
    BAR_CONDUCTIVITY / BAR_CAPACITY * (PI / (2.0 * BAR[0])).powi(2)
}

/// The bar at 293.15 K, whose end `x0` jumps to 393.15 K at time 0.
fn heated_bar(
    degree: Degree,
    method: TimeMethod,
    step: f64,
    steps: usize,
) -> (Mesh, Vec<TransientTemperature>) {
    let mesh = Mesh::new(block(degree, BAR, [20, 1, 1], 0.15)).expect("valid mesh");
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), Conductivity::isotropic(BAR_CONDUCTIVITY).expect("positive"));
    model.prescribed.insert("x0".into());
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("x0".into(), Value::Uniform(HOT));
    let outputs = {
        let problem = TransientConduction::new(&mesh, &model, &capacities(BAR_CAPACITY), &SparseCholesky)
            .expect("valid model");
        integrate(&problem, Value::Uniform(COLD), &loads, step * steps as f64, steps, method)
    };
    (mesh, outputs)
}

/// Factor by which a step changes a mode with the rate λ, for `y = λ Δt`: `1 / (1 + y)` for backward Euler, and
/// `(1 - (√2 - 1) y) / (1 + d y)²` for TR-BDF2. Crank-Nicolson has `(1 - y / 2) / (1 + y / 2)`.
///
/// This constant is the largest magnitude for TR-BDF2 with `y ≥ √2`: it is reached at `y = √2`, and with a negative sign
/// at `y = 4 + 3 √2`. Below √2 the factor is positive.
const DAMPING: f64 = (SQRT_2 - 1.0) / 2.0;

/// After a jump, long steps have to lead straight to the steady state. The deviation from it is a sum of modes that are
/// orthogonal in the inner product `∫ ρ c u v dV`, and each step multiplies every mode by its factor. With
/// `λ₁ Δt = 2`, no factor is larger than [`DAMPING`] for TR-BDF2 and 1/3 for backward Euler, so after `n` steps
///
/// ```text
/// ‖T_n - T_hot‖ ≤ factorⁿ ‖T_0 - T_hot‖      in the L2 norm.
/// ```
///
/// This is a bound for every mesh, not an estimate. Fast modes with a factor near -1, as in Crank-Nicolson, would
/// alternate for hundreds of steps instead: on this kind of mesh, λ Δt reaches some thousands, and after 10 steps their
/// deviation would exceed the bound a million times.
///
/// The heat stored deviates from `ρ c V 100 K` by at most `ρ c √V` times the same norm (Cauchy-Schwarz).
#[test]
fn long_steps_after_a_jump_do_not_oscillate() {
    let volume: f64 = BAR.iter().product();
    for degree in [Degree::Linear, Degree::Quadratic] {
        for (method, factor) in [(TimeMethod::TrBdf2, DAMPING), (TimeMethod::BackwardEuler, 1.0 / 3.0)] {
            let (mesh, outputs) = heated_bar(degree, method, 2.0 / slowest_rate(), 10);
            let deviations: Vec<_> = outputs.iter().map(|o| l2_error(&mesh, &o.values, |_| HOT)).collect();
            println!("{degree:?}, {method:?}: deviations {} K m^1.5", short(&deviations));
            assert!(deviations[0] > 50.0 * volume.sqrt(), "{degree:?}, {method:?}: the bar starts cold");
            for (n, (output, deviation)) in outputs.iter().zip(&deviations).enumerate() {
                let bound = factor.powi(n as i32) * deviations[0] + SOLVER_PRECISION * HOT * volume.sqrt();
                assert!(
                    *deviation <= bound * (1.0 + 1e-12),
                    "{degree:?}, {method:?}: deviation {deviation:e} after {n} steps, more than {bound:e}"
                );
                let missing = BAR_CAPACITY * volume * (HOT - COLD) - output.stored;
                assert!(
                    missing.abs() <= BAR_CAPACITY * volume.sqrt() * bound * (1.0 + 1e-12),
                    "{degree:?}, {method:?}: {missing} J missing after {n} steps"
                );
                let entered = output.heat.prescribed["x0"];
                assert!(
                    (entered - output.stored).abs() <= SOLVER_PRECISION * BAR_CAPACITY * volume * HOT,
                    "{degree:?}, {method:?}: {entered} J entered, {} J stored",
                    output.stored
                );
            }
        }
    }
}

/// `∫ u v dV` from `4 u v = (u + v)² - (u - v)²`.
fn inner_product(mesh: &Mesh, u: &[f64], v: &[f64]) -> f64 {
    let combine = |sign: f64| u.iter().zip(v).map(|(u, v)| u + sign * v).collect::<Vec<_>>();
    0.25 * (l2_error(mesh, &combine(1.0), |_| 0.0).powi(2) - l2_error(mesh, &combine(-1.0), |_| 0.0).powi(2))
}

/// With steps that resolve the warm-up of the bar, `λ₁ Δt = 0.05`, but not its small elements, the temperature has to
/// change in the same direction from step to step. With the changes `δ_n = T_{n+1} - T_n`, the coefficients `c_i` of the
/// first deviation and the factors `R_i` of the modes,
///
/// ```text
/// ∫ δ_n δ_{n+1} dV = Σ c_i² (1 - R_i)² R_i^(2n+1) .
/// ```
///
/// Backward Euler has only positive factors, so this is never negative. The factors of TR-BDF2 are at least
/// -[`DAMPING`], so negative terms are at most `(1 + D)² D^(2n+1) ‖T_0 - T_hot‖²` and disappear within a few steps. With
/// Crank-Nicolson the sum stays negative: fast modes reverse at every step and dominate the changes.
#[test]
fn changes_after_a_jump_do_not_alternate() {
    for degree in [Degree::Linear, Degree::Quadratic] {
        for method in METHODS {
            let (mesh, outputs) = heated_bar(degree, method, 0.05 / slowest_rate(), 12);
            let start = l2_error(&mesh, &outputs[0].values, |_| HOT).powi(2);
            let changes: Vec<Vec<f64>> = outputs
                .windows(2)
                .map(|o| o[1].values.iter().zip(&o[0].values).map(|(new, old)| new - old).collect())
                .collect();
            let products: Vec<_> =
                changes.windows(2).map(|d| inner_product(&mesh, &d[0], &d[1]) / start).collect();
            println!("{degree:?}, {method:?}: products of successive changes {}", short(&products));
            assert!(products[0] != 0.0, "{degree:?}, {method:?}: the bar does not warm up");
            for (n, product) in products.iter().enumerate() {
                let allowed = match method {
                    TimeMethod::BackwardEuler => 0.0,
                    TimeMethod::TrBdf2 => (1.0 + DAMPING).powi(2) * DAMPING.powi(2 * n as i32 + 1),
                    _ => panic!("no damping factor for {method:?}"),
                };
                assert!(
                    *product >= -allowed - SOLVER_PRECISION,
                    "{degree:?}, {method:?}: changes {n} and {} have the product {product:e}, below -{allowed:e}",
                    n + 1
                );
            }
        }
    }
}

/// Steps far below `h² / 6 a` leave some temperatures outside the range from 293.15 to 393.15 K near the heated end, with
/// any method, because the capacity matrix is consistent (book chapter "Time integration"). This must fade. The exact
/// profile depends only on `x / √(a t)`, so the elements resolve it with the relative size `h / √(a t)`, and an error of
/// second order in this size halves at least whenever the time doubles. The check begins after `h² / a`, when the
/// profile is wider than an element.
#[test]
fn overshoot_with_short_steps_fades() {
    let size = BAR[0] / 20.0;
    let unit = size * size * BAR_CAPACITY / BAR_CONDUCTIVITY;
    for degree in [Degree::Linear, Degree::Quadratic] {
        for method in METHODS {
            let (_, outputs) = heated_bar(degree, method, unit / 60.0, 16 * 60);
            let outside = |output: &TransientTemperature| {
                output.values.iter().map(|t| (COLD - t).max(t - HOT)).fold(0.0, f64::max) / (HOT - COLD)
            };
            // Largest excursions in the times 1 to 2, 2 to 4, 4 to 8 and 8 to 16, in units of `h² / a`.
            let largest = [1, 2, 4, 8].map(|start| {
                outputs[start * 60 + 1..=2 * start * 60].iter().map(outside).fold(0.0, f64::max)
            });
            println!("{degree:?}, {method:?}: largest excursions {}", short(&largest));
            for pair in largest.windows(2) {
                assert!(
                    pair[1] <= (0.5 * pair[0]).max(SOLVER_PRECISION),
                    "{degree:?}, {method:?}: excursions {largest:?} of the jump"
                );
            }
        }
    }
}

/// Long after the loads have become constant, the temperature is that of the steady problem, and each step brings the
/// steady heat flows. The smallest rate is at least `λ = k_min (π / 2 L)² / (ρ c)`: only `x0` is held, the principal
/// conductivities are at least `k_min`, and convection adds to the rate. With `λ Δt = 10⁶`, a step reduces the
/// deviation to 10⁻⁶ (backward Euler) or 5·10⁻⁶ (TR-BDF2, `(√2 - 1) / (d² λ Δt)`), so three steps leave less than
/// rounding.
#[test]
fn approaches_the_steady_state() {
    let step = 1e6 / (WEAKEST / CAPACITY * (PI / (2.0 * SIZE[0])).powi(2));
    let warm = |x: Vector| 320.0 + 300.0 * x[1];
    let source = |x: Vector| 1e5 * (1.0 + 10.0 * x[2]);
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), conductivity());
    model.prescribed.insert("x0".into());
    model.film_coefficients.insert("y1".into(), 60.0);
    model.film_coefficients.insert("z0".into(), 25.0);
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("x0".into(), Value::Function(&warm));
    loads.ambient.insert("y1".into(), Value::Uniform(340.0));
    loads.ambient.insert("z0".into(), Value::Uniform(290.0));
    loads.fluxes.insert("x1".into(), Value::Uniform(-2000.0));
    loads.sources.insert("body".into(), Value::Function(&source));
    // The same loads, reached in the first step.
    let mut varying = loads.clone();
    let ramp = [(0.0, 0.0), (0.4 * step, -2000.0)];
    varying.fluxes.insert("x1".into(), Value::Table(&ramp));
    let ramp = [(0.2 * step, 300.0), (0.5 * step, 340.0)];
    varying.ambient.insert("y1".into(), Value::Table(&ramp));

    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let steady = SteadyConduction::new(&mesh, &model, &SparseCholesky)
            .expect("valid model")
            .solve(&loads)
            .expect("valid loads");
        let inflow = steady.heat.total_inflow();
        let problem = TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky)
            .expect("valid model");
        for method in METHODS {
            let case = format!("{degree:?}, {method:?}");
            let outputs = integrate(&problem, Value::Uniform(300.0), &varying, 4.0 * step, 4, method);
            let error = largest_difference(&outputs[4].values, &steady.values) / range(&steady.values);
            println!("{case}: temperature error {error:.1e}");
            assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
            let [before, after] = [&outputs[3].heat, &outputs[4].heat];
            for (kind, before, after, expected) in [
                ("prescribed", &before.prescribed, &after.prescribed, &steady.heat.prescribed),
                ("convection", &before.convection, &after.convection, &steady.heat.convection),
                ("flux", &before.fluxes, &after.fluxes, &steady.heat.fluxes),
                ("source", &before.sources, &after.sources, &steady.heat.sources),
            ] {
                assert_eq!(after.len(), expected.len(), "{case}: {kind}");
                for (name, expected) in expected {
                    let flow = (after[name] - before[name]) / step;
                    let error = (flow - expected).abs() / inflow;
                    assert!(
                        error <= SOLVER_PRECISION,
                        "{case}: {kind} {name} brings {flow} W instead of {expected} W, error {error:e}"
                    );
                }
            }
        }
    }
}

/// An insulated block with the initial temperature `350 + g·x` keeps its heat and ends at the mean, the temperature at
/// its centre. The slowest rate is at least `λ = k_min (π / L)² / (ρ c)`. With `λ Δt = 50`, a step reduces deviations
/// at least to 1/51 (backward Euler) or 0.081 (TR-BDF2, whose factor is `(1 - 50 (√2 - 1)) / (1 + 50 d)² = -0.081` for
/// the slowest mode and closer to zero for faster ones), and 12 steps to 1e-13.
///
/// Nothing but the capacity determines the mean, and errors of the solver in it add up. They can be larger than in other
/// tests by the ratio `λ_max Δt` of conduction to capacity, about 10⁴ here. That times the precision 10⁻¹⁶ of the
/// temperature, 350 K, for 24 solutions, is 10⁻⁸ K.
#[test]
fn insulated_block_ends_at_its_mean_temperature() {
    let step = 50.0 / (WEAKEST / CAPACITY * (PI / SIZE[0]).powi(2));
    let volume: f64 = SIZE.iter().product();
    let initial = |x: Vector| 350.0 + dot(GRADIENT, x);
    let mean = initial(SIZE.map(|s| 0.5 * s));
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), conductivity());
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(block(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
        let problem = TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky)
            .expect("no support needed");
        for method in METHODS {
            let case = format!("{degree:?}, {method:?}");
            let loads = ThermalLoads::default();
            let outputs = integrate(&problem, Value::Function(&initial), &loads, 12.0 * step, 12, method);
            let start: Vec<_> = mesh.nodes().iter().map(|&x| initial(x)).collect();
            assert_eq!(outputs[0].values, start, "{case}: nothing changes at the start");
            let error = largest_difference(&outputs[12].values, &vec![mean; start.len()]);
            println!("{case}: error {error:.1e} K, stored {:.1e} J", outputs[12].stored);
            assert!(error <= 1e-8, "{case}: {error:e} K from the mean of {mean} K");
            for output in &outputs {
                assert!(
                    output.stored.abs() <= CAPACITY * volume * 1e-8,
                    "{case}: stored {} J",
                    output.stored
                );
                assert_eq!(entered(&output.heat), 0.0, "{case}: heat through an insulated surface");
            }
        }
    }
}

/// A body of uniform temperature without loads stays as it is, also with thin layers and long steps, where the
/// conductances are so large that rounding errors of absolute temperatures would act as heat sources.
#[test]
fn a_body_in_equilibrium_does_not_drift() {
    const LEVEL: f64 = 300.0;
    // Copper, 20 mm long. The thinnest layer has less than 1 µm.
    let layers = graded(0.02, 16, 2e4);
    assert!(layers[1] < 1e-6, "{layers:?}");
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), Conductivity::isotropic(390.0).expect("positive"));
    let intervals = [Interval { end: 500.0 * 86400.0, steps: 500 }];
    for (degree, method) in
        [Degree::Linear, Degree::Quadratic].into_iter().flat_map(|d| METHODS.map(|m| (d, m)))
    {
        let mesh = Mesh::new(grid(degree, [&layers, &[0.0, 0.002], &[0.0, 0.002]])).expect("valid mesh");
        let problem = TransientConduction::new(&mesh, &model, &capacities(3.45e6), &SparseCholesky)
            .expect("valid model");
        let mut last = Vec::new();
        problem
            .solve(Value::Uniform(LEVEL), &ThermalLoads::default(), &intervals, method, |output| {
                last.clone_from(&output.values);
            })
            .expect("valid loads");
        let drift = largest_difference(&last, &vec![LEVEL; last.len()]) / LEVEL;
        println!("{degree:?}, {method:?}: relative drift {drift:.1e}");
        assert!(drift <= SOLVER_PRECISION, "{degree:?}, {method:?}: {drift:e}");
    }
}

/// With a uniform source, an insulated body of one material warms uniformly by `Q t / ρc`, whatever its shape. On
/// curved elements this needs the same mapping in the capacity and in the source.
#[test]
fn insulated_ball_warms_uniformly() {
    let mesh = Mesh::new(ball(Degree::Quadratic, 1)).expect("valid mesh");
    let mut model = ConductionModel::default();
    model.conductivities.insert("ball".into(), Conductivity::isotropic(10.0).expect("positive"));
    let capacity = BTreeMap::from([("ball".to_owned(), HeatCapacity::constant(CAPACITY).expect("positive"))]);
    let problem = TransientConduction::new(&mesh, &model, &capacity, &SparseCholesky).expect("valid model");
    let mut loads = ThermalLoads::default();
    // 10 K in 100 s.
    loads.sources.insert("ball".into(), Value::Uniform(0.1 * CAPACITY));
    for method in METHODS {
        let outputs = integrate(&problem, Value::Uniform(COLD), &loads, 100.0, 4, method);
        let error = largest_difference(&outputs[4].values, &vec![COLD + 10.0; mesh.nodes().len()]) / COLD;
        assert!(error <= SOLVER_PRECISION, "{method:?}: {error:e}");
    }
}

/// When the temperatures of two opposite faces jump by different amounts, each face takes up the heat of its own
/// nodes. On linear elements, the shape functions of these nodes add up to a function that falls from 1 at the face
/// to 0 at the next layer of nodes, so half a layer of cells warms by the jump.
#[test]
fn heat_of_a_jump_belongs_to_its_surface() {
    let cells = [5, 4, 3];
    let mesh = Mesh::new(block(Degree::Linear, SIZE, cells, 0.0)).expect("valid mesh");
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), conductivity());
    model.prescribed.extend(["x0".to_owned(), "x1".to_owned()]);
    let problem =
        TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky).expect("valid model");
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("x0".into(), Value::Uniform(COLD + 30.0));
    loads.temperatures.insert("x1".into(), Value::Uniform(COLD - 10.0));
    let start = &integrate(&problem, Value::Uniform(COLD), &loads, 1.0, 1, TimeMethod::TrBdf2)[0];
    let half_layer = CAPACITY * SIZE[0] / cells[0] as f64 / 2.0 * SIZE[1] * SIZE[2];
    for (name, jump) in [("x0", 30.0), ("x1", -10.0)] {
        let error = start.heat.prescribed[name] / (half_layer * jump) - 1.0;
        assert!(error.abs() <= SOLVER_PRECISION, "{name}: {:?}", start.heat.prescribed);
    }
}

/// A bar with thin layers at one end, insulated, whose initial temperature rises linearly by 700 K, ends at the mean over
/// its volume. The nodes crowd at the cold end, so their mean is far from that.
///
/// Rounding of `K T` heats the bar like a flux `ε k ΔT / ℓ` = 6e-5 W/m² at the thinnest layer, ℓ = 0.5 µm, as long as the
/// difference ΔT from the reference lasts. If this is the final temperature, ΔT falls at least by a factor of 4.8 per step,
/// and the flux acts for about 1.3 steps of one day: 1e-4 K with the heat capacity 6.9e4 J/(m² K) of the bar.
#[test]
fn thin_layers_with_an_uneven_start_do_not_drift() {
    let layers = graded(0.02, 16, 2e4);
    let mesh =
        Mesh::new(grid(Degree::Quadratic, [&layers, &[0.0, 0.002], &[0.0, 0.002]])).expect("valid mesh");
    let mut model = ConductionModel::default();
    model.conductivities.insert("body".into(), Conductivity::isotropic(390.0).expect("positive"));
    let problem =
        TransientConduction::new(&mesh, &model, &capacities(3.45e6), &SparseCholesky).expect("valid model");
    let initial = |x: Vector| 300.0 + 700.0 * x[0] / 0.02;
    let intervals = [Interval { end: 500.0 * 86400.0, steps: 500 }];
    for method in METHODS {
        let mut last = Vec::new();
        problem
            .solve(Value::Function(&initial), &ThermalLoads::default(), &intervals, method, |output| {
                last.clone_from(&output.values);
            })
            .expect("valid loads");
        let error = largest_difference(&last, &vec![650.0; last.len()]);
        println!("{method:?}: error {error:.1e} K");
        assert!(error <= 1e-4, "{method:?}: {error:e} K");
    }
}

//! Radiation to the surroundings in transient problems on meshes, against exact solutions and separate calculations.
//!
//! Temperature errors are relative to the range of the temperature, never to its absolute value, and errors of heat to the largest heat in the
//! comparison.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;

use thermo_fem::linsolve::{ConjugateGradients, LinearSolver, SparseCholesky};
use thermo_fem::material::{Conductivity, HeatCapacity, Orientation};
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, STEFAN_BOLTZMANN, SteadyConduction, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};
use validation::meshes::{Degree, ball, block, distorted_grid, divide, graded, grid};
use validation::quadrature::l2_error;

type Vector = [f64; 3];

/// Error of exactly representable solutions: precision of the direct solver with margin, and of the iteration, whose remaining error is
/// proportional to the square of a correction that is already small.
const SOLVER_PRECISION: f64 = 1e-10;
/// Largest difference between the heat that entered and the heat stored, relative to the heat that passed through the surfaces.
const BALANCE: f64 = 1e-9;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const METHODS: [TimeMethod; 2] = [TimeMethod::TrBdf2, TimeMethod::BackwardEuler];

/// Name of a face, its axis, and the sign of its outward normal.
const FACES: [(&str, usize, f64); 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn constant(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
}

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b.abs()) })
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "one value per node");
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn range(values: &[f64]) -> f64 {
    let (low, high) = values.iter().fold((f64::MAX, f64::MIN), |(low, high), &v| (low.min(v), high.max(v)));
    high - low
}

/// Net flux in W/m² into a surface at the temperature `t`.
fn radiation(emissivity: f64, surroundings: f64, t: f64) -> f64 {
    emissivity * STEFAN_BOLTZMANN * (surroundings.powi(4) - t.powi(4))
}

/// Checks that all heat entries add up to the heat stored. `scale` in J is the heat that passed through the surfaces.
#[track_caller]
fn assert_balance(output: &TransientTemperature, scale: f64, case: &str) {
    let HeatBalance { prescribed, convection, radiation, fluxes, sources, .. } = &output.heat;
    let entries = [prescribed, convection, radiation, fluxes, sources];
    let entered: f64 = entries.into_iter().flat_map(|m| m.values()).sum();
    assert!(
        (entered - output.stored).abs() <= BALANCE * scale,
        "{case}: {entered} J entered and {} J are stored until {} s",
        output.stored,
        output.time
    );
}

#[track_caller]
fn integrate(
    problem: &TransientConduction<'_>,
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    intervals: &[Interval],
    method: TimeMethod,
) -> Vec<TransientTemperature> {
    let mut outputs = Vec::new();
    problem
        .solve(initial, loads, intervals, method, |o| outputs.push(o.clone()))
        .unwrap_or_else(|error| panic!("{method:?}: {error}"));
    let steps: usize = intervals.iter().map(|i| i.steps).sum();
    assert_eq!(outputs.len(), steps + 1, "{method:?}: one output at the start and after each step");
    outputs
}

/// Ball of copper-like heat capacity that radiates over its whole surface from 1000 K, in surroundings of 0.01 K and of 300 K. The conductivity is
/// so high that the temperature stays uniform:
///
/// ```text
/// ρ c V dT/dt = -ε σ A (T⁴ - T_s⁴) .
/// ```
///
/// In surroundings of 0 K this gives `T = (T_0⁻³ + 3 β t)^(-1/3)` with `β = ε σ A / (ρ c V)`. With surroundings, the time as a function of the temperature is
///
/// ```text
/// β t = [ln((T + T_s) / (T - T_s)) / 4 + arctan(T / T_s) / 2] / T_s³ - (the same for T_0) .
/// ```
///
/// Volume and surface are those of the mesh. The temperature between centre and surface differs by `ε σ T⁴ R / (2 k)` = 2.3e-3 K at first, which
/// slows the cooling by `4/5 ε σ T³ R / k` = 3.6e-6 of its rate (surface against mean temperature, `q R / (5 k)`). This is far below the errors of the time steps, at least
/// 1e-5 of the range.
#[test]
fn a_radiating_ball_cools_along_the_exact_curve() {
    const RADIUS: f64 = 0.01;
    const EMISSIVITY: f64 = 0.8;
    const CAPACITY: f64 = 3.4e6;
    const HOT: f64 = 1000.0;
    for degree in DEGREES {
        let mut data = ball(degree, 1);
        for x in &mut data.nodes {
            *x = x.map(|v| RADIUS * v);
        }
        let mesh = Mesh::new(data).expect("valid mesh");
        let volume = mesh.volume(mesh.region("ball").expect("a region"));
        let beta = EMISSIVITY * STEFAN_BOLTZMANN * mesh.area(mesh.surface("sphere").expect("a surface"))
            / (CAPACITY * volume);
        let model = ConductionModel {
            conductivities: named([("ball", isotropic(1e6))]),
            emissivities: named([("sphere", EMISSIVITY)]),
            ..Default::default()
        };
        let capacities = named([("ball", CAPACITY)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        for cold in [0.01_f64, 300.0] {
            let duration = 2.0 / (beta * HOT.powi(3));
            let curve = |t: f64| {
                if cold < 1.0 {
                    return (HOT.powi(-3) + 3.0 * beta * t).powf(-1.0 / 3.0);
                }
                let time = |t: f64| {
                    (((t + cold) / (t - cold)).ln() / 4.0 + (t / cold).atan() / 2.0) / (beta * cold.powi(3))
                };
                let (mut low, mut high) = (cold, HOT);
                for _ in 0..100 {
                    let middle = low.midpoint(high);
                    if time(middle) - time(HOT) > t { low = middle } else { high = middle }
                }
                low.midpoint(high)
            };
            let loads = ThermalLoads {
                surroundings: named([("sphere", Value::Uniform(cold))]),
                ..Default::default()
            };
            for (method, theory) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
                let case = format!("{degree:?}, {method:?}, {cold} K");
                let errors = [20, 40, 80].map(|steps| {
                    let intervals = [Interval { end: duration, steps }];
                    let outputs = integrate(&problem, Value::Uniform(HOT), &loads, &intervals, method);
                    let heat = CAPACITY * volume * (HOT - curve(duration));
                    largest(outputs.iter().flat_map(|output| {
                        assert_balance(output, heat, &case);
                        let expected = curve(output.time);
                        output.values.iter().map(move |t| (t - expected) / (HOT - cold))
                    }))
                });
                let orders: Vec<_> = errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect();
                println!("{case}: errors {} of the range, orders {orders:.3?}", short(&errors));
                assert!((orders[1] - theory).abs() <= 0.15, "{case}: orders {orders:?}");
                assert!(errors[2] >= 1e-5, "{case}: {errors:?} is no longer the error of the steps");
            }
        }
    }
}

const SIZE: Vector = [0.1, 0.08, 0.06];
/// Heat capacity ρ c in J/(m³ K).
const CAPACITY: f64 = 2e6;

/// Conductivities 10, 2 and 5 W/(m K) along axes rotated by 150.07 degrees about (2, 3, 1): `R` is the matrix below divided by 15.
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

/// Value and first derivative of a function of time.
type Course = fn(f64) -> [f64; 2];

/// Field that is quadratic in space at every time:
///
/// ```text
/// T = 800 + s(t) + p(t) g·x + q(t) x·H x / 2 ,     k ∇T = k (p g + q H x) ,
/// Q = ρ c ∂T/∂t - ∇·(k ∇T) = ρ c (s' + p' g·x + q' x·H x / 2) - q k : H .
/// ```
///
/// Straight quadratic elements contain it, linear ones if `q = 0`. On a radiating surface the heat balance `n·k∇T = ε σ (T_s⁴ - T⁴)` gives the
/// temperature of the surroundings,
///
/// ```text
/// T_s⁴ = T⁴ + n·k∇T / (ε σ) .
/// ```
///
/// With this, radiation is exactly `n·k∇T` at every point of a numerical integration, whatever its rule. So there is no error in space, although the
/// boundary condition is nonlinear, and only that of the time steps remains.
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
        800.0 + Self::combine(x, [(self.s)(t)[0], (self.p)(t)[0], (self.q)(t)[0]])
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
}

/// The derivation above against central differences in space and time. The field is quadratic in space, so differences over 1 cm are exact there up to rounding.
/// In time, their relative error is about `(ω δ)² / 6 = 2e-8` with the frequency ω < 0.04 1/s and δ = 0.01 s.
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
                assert!((dot(row, gradient) - flux).abs() < 1e-5, "flux {flux} at {x:?}, {t} s");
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

/// Emissivities of the radiating faces. `y0` has convection with 60 W/(m² K) as well, to air that is `40 sin(0.05 t)` K warmer than the surface.
const RADIATING: [(usize, f64); 4] = [(1, 0.9), (2, 0.6), (3, 0.75), (4, 1.0)];
const FILM: f64 = 60.0;

fn warmer(t: f64) -> f64 {
    40.0 * (0.05 * t).sin()
}

/// Temperature of the surroundings of a face, without what convection brings there.
fn surroundings(field: Field, face: usize, emissivity: f64, x: Vector, t: f64) -> f64 {
    let (name, axis, sign) = FACES[face];
    let convection = if name == "y0" { FILM * warmer(t) } else { 0.0 };
    let inflow = sign * field.flux(x, t)[axis] - convection;
    (field.temperature(x, t).powi(4) + inflow / (emissivity * STEFAN_BOLTZMANN)).sqrt().sqrt()
}

/// Integrates the problem that `field` solves over 100 s, on a distorted mesh. The faces `x0` and `z1`, which have an edge in common, have prescribed temperatures,
/// and the others radiate.
fn solve_field(
    degree: Degree,
    field: Field,
    steps: usize,
    method: TimeMethod,
) -> (Mesh, Vec<TransientTemperature>) {
    let mesh = Mesh::new(block(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
    let exact = |x: Vector, t: f64| field.temperature(x, t);
    let source = |x: Vector, t: f64| field.source(x, t);
    let ambient = |x: Vector, t: f64| field.temperature(x, t) + warmer(t);
    let around = RADIATING
        .map(|(face, emissivity)| move |x: Vector, t: f64| surroundings(field, face, emissivity, x, t));
    let model = ConductionModel {
        conductivities: named([("body", conductivity())]),
        film_coefficients: named([("y0", FILM)]),
        emissivities: named(RADIATING.map(|(face, emissivity)| (FACES[face].0, emissivity))),
        prescribed: ["x0", "z1"].map(str::to_owned).into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named(["x0", "z1"].map(|name| (name, Value::History(&exact)))),
        ambient: named([("y0", Value::History(&ambient))]),
        surroundings: RADIATING
            .iter()
            .zip(&around)
            .map(|((face, _), around)| (FACES[*face].0.to_owned(), Value::History(around)))
            .collect(),
        sources: named([("body", Value::History(&source))]),
        ..Default::default()
    };
    let initial = |x: Vector| field.temperature(x, 0.0);
    let outputs = {
        let capacities = named([("body", CAPACITY)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        integrate(&problem, Value::Function(&initial), &loads, &[Interval { end: 100.0, steps }], method)
    };
    // A change by 100 K of the whole block.
    let heat = CAPACITY * SIZE.iter().product::<f64>() * 100.0;
    for output in &outputs {
        assert_balance(output, heat, &format!("{degree:?}, {method:?}"));
    }
    (mesh, outputs)
}

const ZERO: Course = |_| [0.0, 0.0];
const LINEAR: [Course; 3] = [|t| [2.0 * t, 2.0], |t| [1.0 - 0.012 * t, -0.012], |t| [0.3 + 0.007 * t, 0.007]];
const QUADRATIC: [Course; 3] = [
    |t| [2.0 * t - 1.5e-2 * t * t, 2.0 - 3e-2 * t],
    |t| [1.0 - 0.012 * t + 1e-4 * t * t, -0.012 + 2e-4 * t],
    |t| [0.3 + 0.007 * t - 5e-5 * t * t, 0.007 - 1e-4 * t],
];
/// Smooth functions of time that no method integrates exactly.
const SMOOTH: Field = Field {
    s: |t| [200.0 * (0.03 * t).sin(), 6.0 * (0.03 * t).cos()],
    p: |t| [(0.02 * t + 0.4).cos(), -0.02 * (0.02 * t + 0.4).sin()],
    q: |t| [(-0.015 * t).exp(), -0.015 * (-0.015 * t).exp()],
};

/// The nonlinear boundary does not change which courses the methods integrate exactly. In `C dT/dt = F(t, T)`, the exact solution
/// has the rate `F(t, T(t)) = C T'(t)`, however `F` depends on `T`. The stages combine only such rates. If the course is quadratic, its rate is linear in time, and
/// the trapezoidal stage and the second stage (`w + w + d = 1`, `w γ + d = 1/2`) integrate it exactly. So the exact values
/// satisfy the equations of the stages, which have only one solution, because radiation increases with the temperature. Backward Euler does the same
/// for a linear course.
///
/// The surroundings here change by up to 190 K, and radiation by thousands of W/m². The test fails if a stage uses the surroundings of another time, if the
/// iteration ends too early, or if radiation is treated explicitly or linearized.
#[test]
fn polynomials_in_time_are_exact() {
    // Every face exchanges a flux that a wrong time would change.
    let field = Field { s: QUADRATIC[0], p: QUADRATIC[1], q: QUADRATIC[2] };
    let centre = SIZE.map(|v| 0.5 * v);
    for (face, emissivity) in RADIATING {
        let [first, last] = [0.0, 60.0].map(|t| surroundings(field, face, emissivity, centre, t));
        assert!((last - first).abs() > 20.0, "{}: {first} K and {last} K", FACES[face].0);
    }
    for (method, [s, p, q]) in [(TimeMethod::BackwardEuler, LINEAR), (TimeMethod::TrBdf2, QUADRATIC)] {
        for (degree, q) in [(Degree::Linear, ZERO), (Degree::Quadratic, q)] {
            for steps in [1, 4] {
                let field = Field { s, p, q };
                let (mesh, outputs) = solve_field(degree, field, steps, method);
                for output in &outputs {
                    let case = format!("{degree:?}, {method:?}, {steps} steps, {} s", output.time);
                    let exact: Vec<_> =
                        mesh.nodes().iter().map(|&x| field.temperature(x, output.time)).collect();
                    let error = largest_difference(&output.values, &exact) / range(&exact);
                    println!("{case}: {error:.1e}");
                    assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
                }
            }
        }
    }
}

/// Every entry of the heat. If the field is linear in time, so is the normal flux, and TR-BDF2 integrates it exactly: the heat through a face
/// until `t` is `t` times the flow at `t / 2`, and in space the area times the flux at the centre. Convection takes its part of the face `y0`,
/// `h A ∫ 40 sin(ω t) dt`, which the sum of the stages gives as `Σ_steps h A Δt [w sin ω t + w sin ω (t + γ Δt) + d sin ω (t + Δt)] 40`.
#[test]
fn heat_through_each_radiating_face() {
    let [s, p, q] = LINEAR;
    let field = Field { s, p, q };
    let volume: f64 = SIZE.iter().product();
    let (_, outputs) = solve_field(Degree::Quadratic, field, 4, TimeMethod::TrBdf2);
    let root = std::f64::consts::SQRT_2;
    let (gamma, d, w) = (2.0 - root, 1.0 - root / 2.0, root / 4.0);
    let scale = CAPACITY * volume * 100.0;
    let mut convected = 0.0;
    for (i, output) in outputs.iter().enumerate() {
        let t = output.time;
        if i > 0 {
            let start = outputs[i - 1].time;
            let step = t - start;
            let mean = w * warmer(start) + w * warmer(start + gamma * step) + d * warmer(t);
            convected += FILM * volume / SIZE[1] * step * mean;
        }
        let found = output.heat.convection["y0"];
        assert!(
            (found - convected).abs() <= BALANCE * scale,
            "convection until {t} s: {found}, {convected} J"
        );
        assert_eq!(output.heat.radiation.len(), RADIATING.len());
        for (face, _) in RADIATING {
            let (name, axis, sign) = FACES[face];
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            let mut expected = t * sign * field.flux(centre, 0.5 * t)[axis] * volume / SIZE[axis];
            if name == "y0" {
                expected -= convected;
            }
            let found = output.heat.radiation[name];
            assert!(
                (found - expected).abs() <= BALANCE * scale,
                "radiation through {name} until {t} s: {found} instead of {expected} J"
            );
        }
    }
}

/// The error of [`SMOOTH`] after 100 s comes from the steps alone.
#[test]
fn time_steps_converge_with_the_order_of_the_method() {
    let volume: f64 = SIZE.iter().product();
    for degree in DEGREES {
        let field = if degree == Degree::Linear { Field { q: ZERO, ..SMOOTH } } else { SMOOTH };
        for (method, theory) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
            let errors = [8, 16, 32, 64].map(|steps| {
                let (mesh, outputs) = solve_field(degree, field, steps, method);
                let last = &outputs[steps];
                l2_error(&mesh, &last.values, |x| field.temperature(x, 100.0)) / volume.sqrt()
            });
            let orders: Vec<_> = errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect();
            println!("{degree:?}, {method:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[2] - theory).abs() <= 0.15, "{degree:?}, {method:?}: orders {orders:?}");
        }
    }
}

/// Two parts with an interface between them. The first one is held at a temperature that changes in time; the second one radiates and has convection on the
/// same surface.
///
/// The heat flux `q(t) = 400 t` in W/m² flows along x through both parts. With `T_0(t)` at x = 0, the joint at x = J and the conductance h_c,
///
/// ```text
/// T_1 = T_0(t) - q x / k_1 ,     T_2 = T_1(J) - q / h_c - q (x - J) / k_2 ,     Q_i = ρ c_i ∂T_i/∂t .
/// ```
///
/// At the end x = L, convection removes `c(t) = 150 t` W/m² to air of `T_a = T_2 - c / h`, and radiation the rest to surroundings of
/// `T_s⁴ = T_2⁴ - (q - c) / (ε σ)`. `T_0` is quadratic in time and all fluxes are linear, so TR-BDF2 is exact, and the heat through each surface is
/// `A ∫ q dt`. The body starts with a uniform temperature.
#[test]
fn joint_radiation_and_convection_with_a_moving_temperature() {
    const JOINT: f64 = 0.02;
    const LENGTH: f64 = 0.05;
    const SECTION: f64 = 4e-4;
    const CONDUCTANCE: f64 = 500.0;
    const FLUX: f64 = 400.0;
    const BY_AIR: f64 = 150.0;
    const EMISSIVITY: f64 = 0.7;
    const END: f64 = 60.0;
    let (k, c) = ([15.0, 50.0], [4e6, 2e6]);
    let held = |t: f64| [900.0 + 4.0 * t - 0.03 * t * t, 4.0 - 0.06 * t];
    // Temperature and its rate.
    let state = |region: usize, x: f64, t: f64| {
        let resistance =
            if region == 0 { x / k[0] } else { JOINT / k[0] + 1.0 / CONDUCTANCE + (x - JOINT) / k[1] };
        [held(t)[0] - FLUX * t * resistance, held(t)[1] - FLUX * resistance]
    };
    let base = |_: Vector, t: f64| held(t)[0];
    let sources = [0, 1].map(|region| move |x: Vector, t: f64| c[region] * state(region, x[0], t)[1]);
    let air = |_: Vector, t: f64| state(1, LENGTH, t)[0] - BY_AIR * t / FILM;
    let sky = |_: Vector, t: f64| {
        let end = state(1, LENGTH, t)[0];
        (end.powi(4) - (FLUX - BY_AIR) * t / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt()
    };
    assert!(sky([0.0; 3], END) < 0.9 * state(1, LENGTH, END)[0], "clearly colder than the surface");
    let model = ConductionModel {
        conductivities: named([("base", isotropic(k[0])), ("top", isotropic(k[1]))]),
        film_coefficients: named([("x1", FILM)]),
        emissivities: named([("x1", EMISSIVITY)]),
        conductances: named([("joint", CONDUCTANCE)]),
        prescribed: ["x0".to_owned()].into(),
        enclosures: BTreeMap::new(),
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::History(&base))]),
        ambient: named([("x1", Value::History(&air))]),
        surroundings: named([("x1", Value::History(&sky))]),
        sources: named([("base", Value::History(&sources[0])), ("top", Value::History(&sources[1]))]),
        ..Default::default()
    };
    let x = [0.0, 0.01, JOINT, 0.03, 0.04, LENGTH];
    let y = [0.0, 0.01, 0.02];
    for degree in DEGREES {
        let whole = distorted_grid(degree, [&x, &y, &y], 0.15, &[JOINT]);
        let whole = Mesh::new(divide(whole, ["base", "top"], "joint", |x| x[0] > JOINT)).expect("valid mesh");
        let mesh = whole.split(&["joint"]).expect("internal surface");
        let capacities = named([("base", c[0]), ("top", c[1])]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        let intervals = [Interval { end: END, steps: 3 }];
        let outputs = integrate(&problem, Value::Uniform(900.0), &loads, &intervals, TimeMethod::TrBdf2);
        for output in &outputs {
            let (t, case) = (output.time, format!("{degree:?}, {} s", output.time));
            let error = largest((0..mesh.elements().len()).flat_map(|e| {
                let region = mesh.element_regions()[e];
                let nodes = mesh.elements().nodes(e).iter();
                let mesh = &mesh;
                nodes.map(move |&n| output.values[n] - state(region, mesh.nodes()[n][0], t)[0])
            }));
            println!("{case}: {error:.1e} K");
            assert!(error <= SOLVER_PRECISION * 100.0, "{case}: {error:e} K");
            let passed = |rate: f64| rate * t * t / 2.0 * SECTION;
            // The heat that the base needs to warm by 100 K.
            let scale = 4e6 * JOINT * SECTION * 100.0;
            for (name, found, expected) in [
                ("radiation", output.heat.radiation["x1"], -passed(FLUX - BY_AIR)),
                ("convection", output.heat.convection["x1"], -passed(BY_AIR)),
                ("interface", output.heat.interfaces["joint"].abs(), passed(FLUX)),
            ] {
                let difference = (found - expected).abs();
                assert!(difference <= BALANCE * scale, "{case}: {name} {found} instead of {expected} J");
            }
            assert_balance(output, scale, &case);
        }
    }
}

/// Long after the loads have become constant, the state is that of the steady problem, and each step brings the steady heat flows. Two exact
/// checks and one against [`SteadyConduction`]:
///
/// A wall between two surroundings carries the flux `q` with `T_b⁴ = T_2⁴ + q / (ε_2 σ)`, `T_a = T_b + q L / k` and `T_1⁴ = T_a⁴ + q / (ε_1 σ)`, and is linear in between.
///
/// Its slowest rate is at least that of a body with the smallest film, `4 ε_1 σ T_b³ / (ρ c L)`: 2.3e-5 1/s, and the equations behave like linear ones close to the
/// steady state. Steps of 10¹⁰ s reduce deviations to 5·10⁻⁶ or less each, after a first hour in short steps.
#[test]
fn approaches_the_exact_steady_state() {
    const LENGTH: f64 = 0.05;
    const SECTION: f64 = 4e-4;
    const FLUX: f64 = 1000.0;
    const COLD: f64 = 200.0;
    const K: f64 = 2.0;
    let e = [0.4, 0.9];
    let above = |t: f64, e: f64| (t.powi(4) + FLUX / (e * STEFAN_BOLTZMANN)).sqrt().sqrt();
    let end = above(COLD, e[1]);
    let start = end + FLUX * LENGTH / K;
    let hot = above(start, e[0]);
    let model = ConductionModel {
        conductivities: named([("body", isotropic(K))]),
        emissivities: named([("x0", e[0]), ("x1", e[1])]),
        ..Default::default()
    };
    // The hot side warms up during the first hour.
    let table = [(0.0, 300.0), (3600.0, hot)];
    let loads = ThermalLoads {
        surroundings: named([("x0", Value::Table(&table)), ("x1", Value::Uniform(COLD))]),
        ..Default::default()
    };
    let x = [0.0, 0.01, 0.02, 0.03, 0.04, LENGTH];
    let y = [0.0, 0.01, 0.02];
    let intervals = [Interval { end: 3600.0, steps: 10 }, Interval { end: 5e10, steps: 5 }];
    for degree in DEGREES {
        let mesh = Mesh::new(distorted_grid(degree, [&x, &y, &y], 0.15, &[])).expect("valid mesh");
        let capacities = named([("body", CAPACITY)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        for method in METHODS {
            let case = format!("{degree:?}, {method:?}");
            let outputs = integrate(&problem, Value::Uniform(300.0), &loads, &intervals, method);
            let [before, last] = &outputs[outputs.len() - 2..] else { unreachable!("many outputs") };
            let exact: Vec<_> = mesh.nodes().iter().map(|x| start + (end - start) * x[0] / LENGTH).collect();
            let error = largest_difference(&last.values, &exact) / (start - end);
            println!("{case}: {error:.1e} between {start:.1} and {end:.1} K");
            assert!(error <= SOLVER_PRECISION, "{case}: {error:e}");
            for (name, expected) in [("x0", FLUX * SECTION), ("x1", -FLUX * SECTION)] {
                let flow =
                    (last.heat.radiation[name] - before.heat.radiation[name]) / (last.time - before.time);
                assert!((flow - expected).abs() <= BALANCE * FLUX * SECTION, "{case}: {name} {flow} W");
            }
        }
    }
}

/// The same for a block of an orthotropic material with everything at once: radiation and convection on the same surface, surroundings that depend on the
/// position, a prescribed face and a source.
///
/// The steady solution comes from [`SteadyConduction`], which exact solutions check. Steps of 10¹⁰ s reduce every deviation at least to 10⁻⁵, because the slowest rate is
/// above `k_min (π / 2 L)² / (ρ c)` = 2.5e-4 1/s.
#[test]
fn approaches_the_solution_of_the_steady_problem() {
    let sky = |x: Vector| 250.0 + 2000.0 * x[1];
    let model = ConductionModel {
        conductivities: named([("body", conductivity())]),
        film_coefficients: named([("y1", 20.0)]),
        emissivities: named([("y1", 0.8), ("x1", 0.3), ("z1", 1.0)]),
        prescribed: ["x0".to_owned()].into(),
        ..Default::default()
    };
    let steady_loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(700.0))]),
        ambient: named([("y1", Value::Uniform(300.0))]),
        surroundings: named([
            ("y1", Value::Uniform(290.0)),
            ("x1", Value::Function(&sky)),
            ("z1", Value::Uniform(900.0)),
        ]),
        sources: named([("body", Value::Uniform(2e5))]),
        ..Default::default()
    };
    // The same loads, reached during the first interval.
    let mut varying = steady_loads.clone();
    let [ramp, warming] = [[(0.0, 300.0), (1000.0, 900.0)], [(100.0, 300.0), (2000.0, 700.0)]];
    varying.surroundings.insert("z1".into(), Value::Table(&ramp));
    varying.temperatures.insert("x0".into(), Value::Table(&warming));
    let intervals = [Interval { end: 2000.0, steps: 10 }, Interval { end: 5e10, steps: 5 }];
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [4, 3, 3], 0.15)).expect("valid mesh");
        let steady = SteadyConduction::new(&mesh, &model, &SparseCholesky)
            .expect("valid model")
            .solve(&steady_loads)
            .expect("valid loads");
        let capacities = named([("body", CAPACITY)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        for method in METHODS {
            let case = format!("{degree:?}, {method:?}");
            let outputs = integrate(&problem, Value::Uniform(300.0), &varying, &intervals, method);
            let [before, last] = &outputs[outputs.len() - 2..] else { unreachable!("many outputs") };
            let duration = last.time - before.time;
            let error = largest_difference(&last.values, &steady.values) / range(&steady.values);
            println!("{case}: {error:.1e} of {:.0} K", range(&steady.values));
            assert!(error <= SOLVER_PRECISION, "{case}: {error:e}");
            for (kind, before, after, expected) in [
                ("prescribed", &before.heat.prescribed, &last.heat.prescribed, &steady.heat.prescribed),
                ("convection", &before.heat.convection, &last.heat.convection, &steady.heat.convection),
                ("radiation", &before.heat.radiation, &last.heat.radiation, &steady.heat.radiation),
                ("source", &before.heat.sources, &last.heat.sources, &steady.heat.sources),
            ] {
                assert_eq!(after.len(), expected.len(), "{case}: {kind}");
                for (name, expected) in expected {
                    let flow = (after[name] - before[name]) / duration;
                    assert!(
                        (flow - expected).abs() <= BALANCE * steady.heat.total_inflow(),
                        "{case}: {kind} {name} brings {flow} W instead of {expected} W"
                    );
                }
            }
        }
    }
}

/// Slab of 50 mm that cools from 1500 K by radiation at x = 0 to surroundings of 300 K, insulated at x = L, with
/// k = 2 W/(m K), ρ c = 2e6 J/(m³ K) and ε = 0.8. At first `4 ε σ T³ L / k` = 15, so the surface cools long before the inside.
///
/// The expected temperatures at x = 0, L/2 and L come from two separate programs, which agree to 1e-6 K at the surface:
/// - Spectral elements along x (14 of degree 12, graded towards the surface) with the Radau method of order 5 in time and a relative tolerance of
///   1e-12. With 8 elements of degree 10 and 1e-11, no value changes by more than 2e-9 K.
/// - For the surface, the integral equation `T(0, t) = T_0 + ∫ q(τ) G(t - τ) dτ` with `q = ε σ (T_s⁴ - T(0, τ)⁴)` and the exact response of the slab to a flux,
///   `G(t) = (1 + 2 Σ exp(-j² L² / (a t))) / √(π k ρ c t)` with the diffusivity `a = k / (ρ c)`, extrapolated from 3200 and 6400 steps.
///
/// Automatic steps with a tolerance of 1e-3 K are used here. The errors of the steps add up to at most about 0.1 K, 1e-4 of the 1200 K between the start and the surroundings, and
/// that of the elements is smaller: their first layer is 0.2 mm thick, while the temperature changes over `√(a t)` = 3 mm at 10 s. The limit is 1e-4 of 1200 K.
#[test]
fn slab_that_cools_faster_outside_than_inside() {
    const LENGTH: f64 = 0.05;
    const TIMES: [f64; 4] = [10.0, 100.0, 1000.0, 4000.0];
    const EXPECTED: [[f64; 3]; 4] = [
        [1265.749433, 1499.999998, 1500.0],
        [1078.062009, 1477.333005, 1499.819646],
        [865.096554, 1123.640651, 1220.827476],
        [634.131896, 703.214685, 727.987028],
    ];
    const LIMIT: f64 = 1e-4;
    let mut layers = graded(LENGTH, 24, 30.0);
    // One of the planes at the middle, where a value is known.
    let middle = layers.iter().position(|&x| x > 0.5 * LENGTH).expect("a plane");
    layers[middle] = 0.5 * LENGTH;
    let width = [0.0, 0.005];
    let mesh = Mesh::new(grid(Degree::Quadratic, [&layers, &width, &width])).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(2.0))]),
        emissivities: named([("x0", 0.8)]),
        ..Default::default()
    };
    let loads = ThermalLoads { surroundings: named([("x0", Value::Uniform(300.0))]), ..Default::default() };
    let capacities = named([("body", 2e6)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let mut outputs: Vec<TransientTemperature> = Vec::new();
    let statistics = problem
        .solve_adaptive(Value::Uniform(1500.0), &loads, &TIMES, 1e-3, |o| outputs.push(o.clone()))
        .expect("solvable");
    let heat = 2e6 * LENGTH * 2.5e-5 * 1200.0;
    for output in &outputs {
        assert_balance(output, heat, "slab");
    }
    for (time, expected) in TIMES.into_iter().zip(EXPECTED) {
        let output = outputs.iter().find(|o| o.time == time).expect("an output at each end");
        let error =
            largest([0.0, 0.5 * LENGTH, LENGTH].into_iter().zip(expected).flat_map(|(x, expected)| {
                let values = mesh.nodes().iter().zip(&output.values);
                values.filter(move |(node, _)| node[0] == x).map(move |(_, value)| value - expected)
            }));
        println!("{time} s: {:.1e} of the range, {statistics:?}", error / 1200.0);
        assert!(error <= LIMIT * 1200.0, "{time} s: {error:e} K");
    }
}

/// One step of backward Euler of any length on a wall of 50 mm, insulated at x = 0 and radiating at x = L, from 3000 K into 4 K and from 4 K into 3000 K.
///
/// The step solves `ρ c (T - T_0) / Δt = k T''` with `T'(0) = 0`, so
///
/// ```text
/// T = T_0 + (T_L - T_0) cosh(m x) / cosh(m L) ,    m² = ρ c / (k Δt) ,    k m tanh(m L) (T_L - T_0) = ε σ (T_s⁴ - T_L⁴) .
/// ```
///
/// The left side of the last equation rises with `T_L` and the right side falls. For the steps here, from 100 s to 10⁷ s, the initial time constant `ρ c L / (4 ε σ T³)`
/// of the radiation is 20 s at 3000 K. All temperatures lie between `T_0` and `T_L`.
///
/// The solution is smooth. Quadratic elements of the size `h` have an interpolation error of about `(m h)³ / 72` of the range, 1e-5 with `m h` = 0.1 for the shortest step.
#[test]
fn one_long_step_of_a_wall() {
    const LENGTH: f64 = 0.05;
    const EMISSIVITY: f64 = 0.9;
    const K: f64 = 20.0;
    const LIMIT: f64 = 1e-5;
    let layers: Vec<_> = (0..=20).map(|i| LENGTH * f64::from(i) / 20.0).collect();
    let width = [0.0, 0.0025];
    let mesh = Mesh::new(grid(Degree::Quadratic, [&layers, &width, &width])).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(K))]),
        emissivities: named([("x1", EMISSIVITY)]),
        ..Default::default()
    };
    let capacities = named([("body", CAPACITY)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    for (start, around) in [(3000.0, 4.0), (4.0, 3000.0)] {
        for step in [1e2, 1e3, 1e5, 1e7_f64] {
            let m = (CAPACITY / (K * step)).sqrt();
            let slope = K * m * (m * LENGTH).tanh();
            let (mut low, mut high) = (4.0_f64, 3000.0);
            for _ in 0..100 {
                let middle = low.midpoint(high);
                if slope * (middle - start) < radiation(EMISSIVITY, around, middle) {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let end = low.midpoint(high);
            let exact = |x: Vector| start + (end - start) * (m * x[0]).cosh() / (m * LENGTH).cosh();
            let loads =
                ThermalLoads { surroundings: named([("x1", Value::Uniform(around))]), ..Default::default() };
            let intervals = [Interval { end: step, steps: 1 }];
            let outputs =
                integrate(&problem, Value::Uniform(start), &loads, &intervals, TimeMethod::BackwardEuler);
            let expected: Vec<_> = mesh.nodes().iter().map(|&x| exact(x)).collect();
            let error = largest_difference(&outputs[1].values, &expected) / 3000.0;
            let case = format!("from {start} K, {step:e} s");
            println!("{case}: surface at {end:.2} K, inside at {:.2} K, error {error:.1e}", exact([0.0; 3]));
            assert!(error <= LIMIT, "{case}: {error:e}");
            assert_balance(&outputs[1], CAPACITY * LENGTH * 6.25e-6 * 3000.0, &case);
        }
    }
}

/// Copper bar with thin layers at the radiating end, the last one `ratio` times as thick as the first. With 2·10⁴, the first has 0.5 µm. Its conductance is then 10⁸ times that
/// of the radiation, so that rounding or a coarse iteration could act as a heat source.
fn thin_layers(degree: Degree, ratio: f64) -> Mesh {
    let layers = graded(0.02, 16, ratio);
    let width = [0.0, 0.002];
    Mesh::new(grid(degree, [&layers, &width, &width])).expect("valid mesh")
}
const COPPER: (f64, f64) = (390.0, 3.45e6);

/// Nothing changes at the temperature of the surroundings, with given steps of a day and with automatic ones. No step is rejected, and even a start with a millionth of the interval reaches the end
/// after 20 doublings.
#[test]
fn a_radiating_body_in_equilibrium_does_not_drift() {
    const LEVEL: f64 = 300.0;
    let end = 500.0 * 86400.0;
    let model = ConductionModel {
        conductivities: named([("body", isotropic(COPPER.0))]),
        emissivities: named([("x0", 0.9)]),
        ..Default::default()
    };
    let loads = ThermalLoads { surroundings: named([("x0", Value::Uniform(LEVEL))]), ..Default::default() };
    for degree in DEGREES {
        let mesh = thin_layers(degree, 2e4);
        let capacities = named([("body", COPPER.1)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        let mut adapted = Vec::new();
        let statistics = problem
            .solve_adaptive(Value::Uniform(LEVEL), &loads, &[end], 1e-3, |o| adapted.push(o.clone()))
            .expect("equilibrium");
        assert!(statistics.accepted <= 21 && statistics.rejected == 0, "{degree:?}: {statistics:?}");
        let intervals = [Interval { end, steps: 500 }];
        let [by_two, by_one] =
            METHODS.map(|method| integrate(&problem, Value::Uniform(LEVEL), &loads, &intervals, method));
        for output in adapted.iter().chain(&by_two).chain(&by_one) {
            let drift = largest(output.values.iter().map(|t| t / LEVEL - 1.0));
            assert!(drift <= SOLVER_PRECISION, "{degree:?}: drift {drift:e} until {} s", output.time);
        }
    }
}

/// One step far longer than any time constant warms a cold bar of polished metal to the temperature `T_s` of its surroundings.
///
/// At 4 K the slope of the radiation, 4 ε σ T³ = 2.9e-7 W/(m² K), is less than 1e-12 of the conductance `k / Δx` of the thin layers, so that it vanishes
/// in rounding. At the solution it is at least 400 times as large.
///
/// What the step leaves, with `r = ρ c L / (Δt h)`, `h = 4 ε σ T_s³`, and heat flows of at least `h |T_s - T| / 4` for `0 < T < T_s`: backward Euler leaves `ρ c L (T - T_0) / Δt`
/// of the flux, so `|T_s - T| ≤ 4 r T_s`. In TR-BDF2, the flux at `γ Δt` is that at the start with the opposite sign, up to `ρ c L (T_1 - T_0) / (d Δt)`, and `T_1 < 2^(1/4) T_s`.
/// At the end `ρ c L / (d Δt) (1 + 2^(1/4) w / d) T_s` = 8.4 r h T_s remains, so `|T_s - T| ≤ 34 r T_s`.
///
/// With a heat flux `q` into the other end, the same holds for `(T_s⁴ + q / (ε σ))^(1/4)` instead of `T_s`, and `q x / k` is added at the distance `x` from the radiating end.
#[test]
fn a_very_long_step_from_a_few_kelvin() {
    const K: f64 = 237.0;
    const EMISSIVITY: f64 = 0.02;
    const START: f64 = 4.0;
    let solvers: [&dyn LinearSolver; 2] = [&SparseCholesky, &ConjugateGradients::default()];
    for (solver, (degree, ratio, end)) in solvers.into_iter().flat_map(|solver| {
        let of = |degree| [(degree, 100.0, "x0"), (degree, 100.0, "x1"), (degree, 1e4, "x0")];
        DEGREES.into_iter().flat_map(of).map(move |case| (solver, case))
    }) {
        let mesh = thin_layers(degree, ratio);
        let model = ConductionModel {
            conductivities: named([("body", isotropic(K))]),
            emissivities: named([(end, EMISSIVITY)]),
            ..Default::default()
        };
        let capacities = named([("body", CAPACITY)]);
        let problem =
            TransientConduction::new(&mesh, &model, &constant(&capacities), solver).expect("valid model");
        let other = if end == "x0" { "x1" } else { "x0" };
        for (around, flux, step) in [
            (30.0, 0.0, 1e12),
            (30.0, 0.0, 1e15),
            (300.0, 0.0, 1e11),
            (300.0, 0.0, 1e13),
            (3000.0, 0.0, 1e11),
            (START, 100.0, 1e13),
        ] {
            let loads = ThermalLoads {
                surroundings: named([(end, Value::Uniform(around))]),
                fluxes: named([(other, Value::Uniform(flux))]),
                ..Default::default()
            };
            let level = (f64::powi(around, 4) + flux / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let film = 4.0 * EMISSIVITY * STEFAN_BOLTZMANN * level.powi(3);
            let remains = CAPACITY * 0.02 / (step * film);
            for method in METHODS {
                let intervals = [Interval { end: step, steps: 1 }];
                let found = integrate(&problem, Value::Uniform(START), &loads, &intervals, method);
                let error = largest(mesh.nodes().iter().zip(&found[1].values).map(|(x, t)| {
                    let distance = if end == "x0" { x[0] } else { 0.02 - x[0] };
                    ((t - flux * distance / K) / level - 1.0).abs()
                }));
                let case =
                    format!("{degree:?}, {method:?}, {ratio} {end}, {around} K, {flux} W/m², {step:e} s");
                println!("{case}: {error:.1e} of {:.1e}", 34.0 * remains);
                assert!(error <= 34.0 * remains + SOLVER_PRECISION, "{case}: {error:e}");
            }
        }
    }
}

/// A difference of 0.01 K decays like that with convection of the film coefficient `h = 4 ε σ T_s³`, which is linear and has its own tests.
///
/// The exact coefficient is `ε σ (T + T_s) (T² + T_s²)`, larger than h by at most the fraction `1.5 · 0.01 K / T_s` = 5.1e-5. A relative change `δ` of the rate changes `θ e^(-λ t)` by at most
/// `δ θ λ t e^(-λ t)`, 0.37 δ θ, and the discrete solutions differ no more than that either. The time constant is 1.3e4 s.
///
/// The body conducts like glass. The conducted heat is rounded in proportion to the conductivity, and in copper the balance of so small a heat would show it,
/// with radiation as with convection.
#[test]
fn small_differences_decay_like_convection() {
    const LEVEL: f64 = 293.15;
    const SMALL: f64 = 0.01;
    const EMISSIVITY: f64 = 0.9;
    let film = 4.0 * EMISSIVITY * STEFAN_BOLTZMANN * LEVEL.powi(3);
    let conductivities = named([("body", isotropic(1.1))]);
    let radiating = ConductionModel {
        conductivities: conductivities.clone(),
        emissivities: named([("x0", EMISSIVITY)]),
        ..Default::default()
    };
    let in_air =
        ConductionModel { conductivities, film_coefficients: named([("x0", film)]), ..Default::default() };
    let level = named([("x0", Value::Uniform(LEVEL))]);
    let surrounded = ThermalLoads { surroundings: level.clone(), ..Default::default() };
    let cooled = ThermalLoads { ambient: level, ..Default::default() };
    let intervals = [Interval { end: 1e4, steps: 10 }, Interval { end: 1e5, steps: 10 }];
    let capacities = named([("body", COPPER.1)]);
    for degree in DEGREES {
        let mesh = thin_layers(degree, 1.0);
        for method in METHODS {
            let [found, expected] = [(&radiating, &surrounded), (&in_air, &cooled)].map(|(model, loads)| {
                let problem = TransientConduction::new(&mesh, model, &constant(&capacities), &SparseCholesky)
                    .expect("valid model");
                integrate(&problem, Value::Uniform(LEVEL + SMALL), loads, &intervals, method)
            });
            let error = largest(
                found.iter().zip(&expected).map(|(a, b)| largest_difference(&a.values, &b.values) / SMALL),
            );
            println!("{degree:?}, {method:?}: {error:.1e} of the difference");
            assert!(error <= 5.1e-5, "{degree:?}, {method:?}: {error:e}");
            let heat = COPPER.1 * 0.02 * 4e-6 * SMALL;
            for output in &found {
                assert_balance(output, heat, &format!("{degree:?}, {method:?}"));
            }
            let stored = found[20].stored / heat;
            assert!((-1.01..-0.99).contains(&stored), "all heat has left: {stored}");
        }
    }
}

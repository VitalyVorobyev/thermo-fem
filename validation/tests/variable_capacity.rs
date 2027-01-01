//! Transient conduction with conductivity and heat capacity that depend on temperature, against exact solutions.
//!
//! Heat is stored as the enthalpy `H(T) = ∫ c dT`, so the equation is `∂H/∂t = ∇·(k ∇T) + Q`. Temperature errors are relative to the range of the
//! temperature, and errors of heat to the largest heat in the comparison.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use thermo_fem::element::{ReferenceElement, Tet4, Tet10, map_volume};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity, Orientation};
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, SteadyConduction, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};
use validation::meshes::{Degree, block, divide};
use validation::quadrature::{l2_error, tetrahedron};

type Vector = [f64; 3];
type Tensor = [Vector; 3];
/// Pairs of temperature in K and a property.
type Points<'a> = &'a [(f64, f64)];

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const METHODS: [TimeMethod; 2] = [TimeMethod::TrBdf2, TimeMethod::BackwardEuler];
/// Name of a face, its axis, and the sign of its outward normal.
const FACES: [(&str, usize, f64); 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];
const SIZE: Vector = [0.1, 0.08, 0.06];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn isotropic(points: Points<'_>) -> Conductivity {
    let entries = points.iter().map(|&(t, k)| (t, Conductivity::isotropic(k).expect("positive")));
    Conductivity::table(entries).expect("ascending temperatures")
}

fn capacities(points: Points<'_>) -> BTreeMap<String, HeatCapacity> {
    named([("body", HeatCapacity::table(points.to_vec()).expect("ascending temperatures"))])
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn apply(matrix: Tensor, a: Vector) -> Vector {
    matrix.map(|row| dot(row, a))
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn largest_error(mesh: &Mesh, values: &[f64], exact: impl Fn(Vector) -> f64) -> f64 {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    let errors = values.iter().zip(mesh.nodes()).map(|(value, &x)| (value - exact(x)).abs());
    errors.fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b) })
}

/// Sum of all heat entries.
fn entered(heat: &HeatBalance) -> f64 {
    [&heat.prescribed, &heat.convection, &heat.radiation, &heat.fluxes, &heat.sources]
        .into_iter()
        .flat_map(|m| m.values())
        .sum()
}

/// Outputs at the start and after each of the equal steps.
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
    outputs
}

/// `c = 2e6 + 1.5e4 (T - 300)` in J/(m³ K), which doubles within 133 K. The enthalpy from 300 K is `2e6 d + 7500 d²` with `d = T - 300`.
const CAPACITY: Points<'static> = &[(260.0, 1.4e6), (540.0, 5.6e6)];
const BASE: f64 = 2e6;
const RISE: f64 = 1.5e4;

fn capacity(t: f64) -> f64 {
    BASE + RISE * (t - 300.0)
}

fn enthalpy(t: f64) -> f64 {
    (t - 300.0) * (BASE + 0.5 * RISE * (t - 300.0))
}

/// Inverse of [`enthalpy`].
fn temperature_of(enthalpy: f64) -> f64 {
    300.0 + ((BASE * BASE + 2.0 * RISE * enthalpy).sqrt() - BASE) / RISE
}

/// `∫ H(T_h) dV` in J for [`CAPACITY`]. In quadratic elements `H(T_h)` has degree 4, which the rule integrates exactly.
fn total_enthalpy(mesh: &Mesh, values: &[f64]) -> f64 {
    enthalpy_where(mesh, values, |_| true)
}

/// The same for the elements whose centroid `is_included` accepts.
fn enthalpy_where(mesh: &Mesh, values: &[f64], is_included: impl Fn(Vector) -> bool) -> f64 {
    fn sum<E: ReferenceElement<3, N>, const N: usize>(
        mesh: &Mesh,
        elements: &[[usize; N]],
        values: &[f64],
        is_included: impl Fn(Vector) -> bool,
    ) -> f64 {
        let rule = tetrahedron(4);
        let in_element = |nodes: &[usize; N]| -> f64 {
            let corners = nodes.map(|n| mesh.nodes()[n]);
            let at_point = rule.iter().map(|point| {
                let map = map_volume::<E, N>(&corners, point.xi).expect("elements of a checked mesh");
                let t: f64 = E::values(point.xi).iter().zip(nodes).map(|(shape, &n)| shape * values[n]).sum();
                point.weight * map.determinant * enthalpy(t)
            });
            at_point.sum()
        };
        let centroid = |nodes: &&[usize; N]| {
            std::array::from_fn(|i| nodes[..4].iter().map(|&n| mesh.nodes()[n][i]).sum::<f64>() / 4.0)
        };
        elements.iter().filter(|nodes| is_included(centroid(nodes))).map(in_element).sum()
    }
    match mesh.elements() {
        Elements::Tet4(elements) => sum::<Tet4, 4>(mesh, elements, values, is_included),
        Elements::Tet10(elements) => sum::<Tet10, 10>(mesh, elements, values, is_included),
    }
}

/// Insulated block with the uniform source 1.5e6 W/m³. Its temperature stays uniform, so `H(T)` rises by 1.125e8 J/m³ in each step of 75 s. The heat capacity has
/// a peak of ten times its value between 340 and 360 K, like a material that melts. Solving the quadratic equation in each segment of
/// the table gives
///
/// ```text
/// 300, 345, 351.915 030 357, 377.477 270 849, 420 K.
/// ```
///
/// `H` is linear in time, so both methods are exact with any step, but only if they store the enthalpy. With `c(T) ΔT` instead, the first step would
/// end at 356.3 K with the heat capacity at its start, and at 340.4 K with that at its end. It also needs an iteration that
/// survives the peak: in a separate program, Newton's method without a line search did not converge here.
#[test]
fn uniform_heating_follows_the_enthalpy() {
    const PEAK: Points<'static> =
        &[(280.0, 2e6), (340.0, 2e6), (350.0, 2e7), (360.0, 2e6), (420.0, 3e6), (440.0, 3e6)];
    const SOURCE: f64 = 1.5e6;
    let second = 350.0 + (2e7 - (4e14_f64 - 2.0 * 1.8e6 * 3.5e7).sqrt()) / 1.8e6;
    let slope = 1e6 / 60.0;
    let third = 360.0 + ((4e12 + 2.0 * slope * 3.75e7_f64).sqrt() - 2e6) / slope;
    assert!((second - 351.915_030_357).abs() < 1e-9 && (third - 377.477_270_849).abs() < 1e-9);
    let expected = [300.0, 345.0, second, third, 420.0];
    let volume: f64 = SIZE.iter().product();
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [2; 3], 0.15)).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(&[(250.0, 20.0), (500.0, 5.0)]))]),
            ..Default::default()
        };
        let problem =
            TransientConduction::new(&mesh, &model, &capacities(PEAK), &SparseCholesky).expect("valid model");
        let loads = ThermalLoads { sources: named([("body", Value::Uniform(SOURCE))]), ..Default::default() };
        for method in METHODS {
            let outputs = integrate(&problem, Value::Uniform(300.0), &loads, 300.0, 4, method);
            for (output, expected) in outputs.iter().zip(expected) {
                let case = format!("{degree:?}, {method:?} at {} s", output.time);
                let error = largest_error(&mesh, &output.values, |_| expected) / 120.0;
                let supplied = SOURCE * output.time * volume;
                let heat =
                    [output.stored, entered(&output.heat)].map(|q| (q - supplied).abs() / (4.5e8 * volume));
                println!("{case}: temperature {error:.1e}, heat stored and entered {}", short(&heat));
                assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
                assert!(heat.iter().all(|&e| e <= SOLVER_PRECISION), "{case}: {heat:?}");
            }
        }
    }
}

/// An insulated block with the temperature `300 + 200 x / L` ends at the temperature of its mean enthalpy. With `d = 200 x / L`,
///
/// ```text
/// mean H = 2e6 · 100 + 7500 · 200² / 3 = 3e8 J/m³   ⇒   T = 407.036 751 698 K ,
/// ```
///
/// and not at the mean temperature of 400 K. The elements contain the start, and `H` of it is integrated exactly with degree 4. The result does
/// not depend on the steps, the conductivity or the mesh, because the sum of all equations conserves the enthalpy. The slowest change decays
/// by a factor of about 400 in each step.
#[test]
fn insulated_block_ends_at_its_mean_enthalpy() {
    const LENGTH: f64 = 0.05;
    let expected = temperature_of(3e8);
    assert!((expected - 407.036_751_697_599).abs() < 1e-9, "{expected} K");
    let initial = |x: Vector| 300.0 + 200.0 * x[0] / LENGTH;
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, [LENGTH, 0.02, 0.02], [4, 2, 2], 0.15)).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(&[(260.0, 20.0), (540.0, 60.0)]))]),
            ..Default::default()
        };
        let problem = TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky)
            .expect("valid model");
        let loads = ThermalLoads::default();
        let outputs =
            integrate(&problem, Value::Function(&initial), &loads, 5e4, 5, TimeMethod::BackwardEuler);
        let error = largest_error(&mesh, &outputs[5].values, |_| expected) / 200.0;
        println!("{degree:?}: {error:.1e} of the range");
        assert!(error <= SOLVER_PRECISION, "{degree:?}: temperature error {error:e}");
    }
}

// Manufactured solutions.

/// Film coefficients of the block faces in W/(m² K).
const FILM: [f64; 6] = [60.0, 80.0, 50.0, 70.0, 90.0, 40.0];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Temperature,
    Flux,
    Convection,
}
use Kind::{Convection, Flux, Temperature};
/// The two faces with prescribed temperatures have an edge in common.
const KINDS: [Kind; 6] = [Temperature, Flux, Convection, Convection, Flux, Temperature];

type Field<'a> = &'a (dyn Fn(Vector, f64) -> f64 + Sync);
type Fluxes<'a> = &'a (dyn Fn(Vector, f64) -> Vector + Sync);

/// Integrates the problem that has the given temperature, flux `k ∇T` against the gradient, and source over 100 s.
fn solve_field(
    mesh: &Mesh,
    conductivity: Conductivity,
    (field, flux, source): (Field<'_>, Fluxes<'_>, Field<'_>),
    steps: usize,
    method: TimeMethod,
) -> Vec<TransientTemperature> {
    let inflow = FACES.map(|(_, axis, sign)| move |x: Vector, t: f64| sign * flux(x, t)[axis]);
    let ambient: [_; 6] = std::array::from_fn(|i| {
        move |x: Vector, t: f64| field(x, t) + FACES[i].2 * flux(x, t)[FACES[i].1] / FILM[i]
    });
    let mut model = ConductionModel { conductivities: named([("body", conductivity)]), ..Default::default() };
    let mut loads = ThermalLoads { sources: named([("body", Value::History(source))]), ..Default::default() };
    for (i, kind) in KINDS.into_iter().enumerate() {
        let name = FACES[i].0.to_owned();
        match kind {
            Temperature => {
                model.prescribed.insert(name.clone());
                loads.temperatures.insert(name, Value::History(field));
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
    let initial = |x: Vector| field(x, 0.0);
    let problem =
        TransientConduction::new(mesh, &model, &capacities(CAPACITY), &SparseCholesky).expect("valid model");
    integrate(&problem, Value::Function(&initial), &loads, 100.0, steps, method)
}

const GRADIENT: Vector = [300.0, -450.0, 250.0];
/// Principal conductivities at 280 and 420 K.
const PRINCIPAL: [(f64, Vector); 2] = [(280.0, [10.0, 2.0, 5.0]), (420.0, [4.0, 8.0, 15.0])];

/// Material axes as columns: a rotation by 150.07 degrees about (2, 3, 1).
fn axes() -> Tensor {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

/// `R diag(v) Rᵀ`.
fn turned(v: Vector) -> Tensor {
    let r = axes();
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|a| r[i][a] * v[a] * r[j][a]).sum()))
}

/// `s(t) + p(t) g·x` above 350 K, as `[s, s', p, p']`.
fn courses(t: f64) -> [f64; 4] {
    let (s, p) = (0.03 * t, 0.02 * t + 0.4);
    [15.0 * s.sin(), 0.45 * s.cos(), p.cos(), -0.02 * p.sin()]
}

/// `T = 350 + s(t) + p(t) g·x` with tables for both properties:
///
/// ```text
/// Q = c(T) (s' + p' g·x) - p² g·K' g ,   K ∇T = p K(T) g .
/// ```
///
/// All integrals over space are exact: linear elements contain the field, and the rules for the enthalpy and the source have
/// degree 4 in quadratic elements. So only the error of the steps remains. In linear elements both have degree 3, and a rule of degree 2 has the same error in
/// both, which cancels.
///
/// The heat balance holds to solver precision for each step size, although the temperature is not exact: what the loads bring in equals the increase of
/// `∫ H(T_h) dV`, which is integrated here independently. With `∫ c(T) ΔT dV` in place of the enthalpy, this difference would be of the order of the error in time.
#[test]
fn steps_converge_with_the_order_of_the_method() {
    let [(cold, low), (hot, high)] = PRINCIPAL;
    let slope = turned(std::array::from_fn(|a| (high[a] - low[a]) / (hot - cold)));
    let tensor = |t: f64| {
        let base = turned(low);
        let value: Tensor =
            std::array::from_fn(|i| std::array::from_fn(|j| base[i][j] + (t - cold) * slope[i][j]));
        value
    };
    let conductivity = || {
        let axes = Orientation::from_matrix(axes()).expect("a rotation");
        let entries = PRINCIPAL.map(|(t, k)| (t, Conductivity::orthotropic(k, &axes).expect("positive")));
        Conductivity::table(entries).expect("ascending temperatures")
    };
    let field = |x: Vector, t: f64| {
        let [s, _, p, _] = courses(t);
        350.0 + s + p * dot(GRADIENT, x)
    };
    let flux = |x: Vector, t: f64| apply(tensor(field(x, t)), GRADIENT).map(|q| q * courses(t)[2]);
    let source = |x: Vector, t: f64| {
        let [_, ds, p, dp] = courses(t);
        capacity(field(x, t)) * (ds + dp * dot(GRADIENT, x)) - p * p * dot(GRADIENT, apply(slope, GRADIENT))
    };
    let volume: f64 = SIZE.iter().product();
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
        for (method, order) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
            let errors = [8, 16, 32].map(|steps| {
                let outputs = solve_field(&mesh, conductivity(), (&field, &flux, &source), steps, method);
                let start = total_enthalpy(&mesh, &outputs[0].values);
                let stored: Vec<_> =
                    outputs.iter().map(|output| total_enthalpy(&mesh, &output.values) - start).collect();
                let scale = stored.iter().fold(0.0, |max: f64, q| max.max(q.abs()));
                for (output, stored) in outputs.iter().zip(stored) {
                    let heat = [output.stored, entered(&output.heat)].map(|q| (q - stored).abs() / scale);
                    assert!(
                        heat.iter().all(|&e| e <= SOLVER_PRECISION),
                        "{degree:?}, {method:?}, {steps} steps, {} s: heat stored and entered {heat:?}",
                        output.time
                    );
                }
                l2_error(&mesh, &outputs[steps].values, |x| field(x, 100.0)) / volume.sqrt()
            });
            let orders: Vec<_> = errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect();
            println!("{degree:?}, {method:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[1] - order).abs() < 0.15, "{degree:?}, {method:?}: orders {orders:?}");
        }
    }
}

/// Field whose enthalpy is linear in time, `H = 2.5e8 + 4e5 t + A S(x)` with `A = 1e8 + 6e5 t` in J/m³, `S = s₀ s₁ s₂` and `s_d = sin(a_d x_d + φ_d)`:
///
/// ```text
/// k ∇T = D A ∇S ,   D = k(T) / c(T) ,
/// Q = ∂H/∂t - ∇·(D A ∇S) = 4e5 + 6e5 S + D A |a|² S - D'(T) A² |∇S|² / c(T) ,   D' = (k' c - k c') / c² .
/// ```
///
/// Methods that store the enthalpy integrate it exactly, so that two steps are enough and the error is that of the elements: with four steps it changes by
/// less than 0.3 %. The temperature is between 383 and 446 K.
mod waves {
    use super::{Vector, capacity, temperature_of};

    const WAVE: Vector = [18.0, 22.0, 30.0];
    const PHASE: Vector = [0.4, 0.9, -0.3];
    /// `k = 10 + 0.05 (T - 300)`.
    const SLOPE: f64 = 0.05;

    fn conductivity(t: f64) -> f64 {
        10.0 + SLOPE * (t - 300.0)
    }

    fn amplitude(t: f64) -> f64 {
        1e8 + 6e5 * t
    }

    /// `S` and its gradient.
    fn shape(x: Vector) -> (f64, Vector) {
        let [(s0, c0), (s1, c1), (s2, c2)] = [0, 1, 2].map(|d: usize| (WAVE[d] * x[d] + PHASE[d]).sin_cos());
        (s0 * s1 * s2, [WAVE[0] * c0 * s1 * s2, WAVE[1] * s0 * c1 * s2, WAVE[2] * s0 * s1 * c2])
    }

    pub fn temperature(x: Vector, t: f64) -> f64 {
        temperature_of(2.5e8 + 4e5 * t + amplitude(t) * shape(x).0)
    }

    pub fn flux(x: Vector, t: f64) -> Vector {
        let at = temperature(x, t);
        shape(x).1.map(|slope| conductivity(at) / capacity(at) * amplitude(t) * slope)
    }

    pub fn source(x: Vector, t: f64) -> f64 {
        let (at, (value, gradient), a) = (temperature(x, t), shape(x), amplitude(t));
        let (k, c) = (conductivity(at), capacity(at));
        let [waves, steepness] = [WAVE, gradient].map(|v| v.iter().map(|v| v * v).sum::<f64>());
        let change = (SLOPE * c - k * super::RISE) / (c * c);
        4e5 + 6e5 * value + k / c * a * waves * value - change * a * a * steepness / c
    }
}

/// The hand derivation against central differences in space (10 µm) and time (10 ms): the flux from `k ∇T`, and the source from `∂H/∂t - ∇·(k ∇T)`.
#[test]
fn waves_satisfy_the_heat_equation() {
    let (mut errors, mut scales) = ([0.0_f64; 2], [0.0_f64; 2]);
    for i in 0..64 {
        let x: Vector = std::array::from_fn(|d| SIZE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
        let moved =
            |d: usize, by: f64| -> Vector { std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] }) };
        for t in [0.0, 60.0] {
            let at = waves::temperature(x, t);
            let mut divergence = 0.0;
            for d in 0..3 {
                let [above, below] = [1e-5, -1e-5].map(|by| moved(d, by));
                let slope = (waves::temperature(above, t) - waves::temperature(below, t)) / 2e-5;
                let flux = waves::flux(x, t)[d];
                errors[0] = errors[0].max(((10.0 + 0.05 * (at - 300.0)) * slope - flux).abs());
                scales[0] = scales[0].max(flux.abs());
                divergence += (waves::flux(above, t)[d] - waves::flux(below, t)[d]) / 2e-5;
            }
            let [after, before] = [0.01, -0.01].map(|by| enthalpy(waves::temperature(x, t + by)));
            let source = waves::source(x, t);
            errors[1] = errors[1].max(((after - before) / 0.02 - divergence - source).abs());
            scales[1] = scales[1].max(source.abs());
        }
    }
    let errors = [errors[0] / scales[0], errors[1] / scales[1]];
    println!("relative differences {}", short(&errors));
    assert!(errors.iter().all(|&e| e < 1e-7), "{errors:?}");
}

#[test]
fn elements_converge_with_their_order() {
    let volume: f64 = SIZE.iter().product();
    for (degree, order, cells) in [(Degree::Linear, 2.0, [3, 6, 12]), (Degree::Quadratic, 3.0, [2, 4, 8])] {
        let errors = cells.map(|n| {
            let mesh = Mesh::new(block(degree, SIZE, [n; 3], 0.15)).expect("valid mesh");
            let conductivity = isotropic(&[(260.0, 8.0), (540.0, 22.0)]);
            let field: (Field<'_>, Fluxes<'_>, Field<'_>) =
                (&waves::temperature, &waves::flux, &waves::source);
            let outputs = solve_field(&mesh, conductivity, field, 2, TimeMethod::TrBdf2);
            l2_error(&mesh, &outputs[2].values, |x| waves::temperature(x, 100.0)) / volume.sqrt()
        });
        let orders: Vec<_> = errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect();
        println!("{degree:?}: errors {} K with {cells:?} cells, orders {orders:.3?}", short(&errors));
        assert!((orders[1] - order).abs() < 0.15, "{degree:?}: orders {orders:?}");
    }
}

/// Insulated bar of 50 mm with `k = a c` and a = 1e-5 m²/s. Then `k ∇T = a ∇H`, and the enthalpy satisfies the linear equation `∂H/∂t = a ∇²H` exactly, although both
/// properties nearly triple:
///
/// ```text
/// H = 3.5e8 + 3e8 cos(π x / L) exp(-a (π / L)² t) ,   T = H⁻¹(H) .
/// ```
///
/// There are no loads, so the result does not depend on manufactured sources. After 20 s the ends have 454.079 391 and 381.801 078 K, and the middle
/// stays at 420.525 770 K. With the properties at 420 K, the ends would be symmetric about the middle.
///
/// The limits are 2.5 times the errors of a separate program with the same steps and elements, 1.25e-3 K and 0.165 K.
#[test]
fn bar_with_constant_diffusivity_follows_the_linear_equation() {
    const LENGTH: f64 = 0.05;
    const DIFFUSIVITY: f64 = 1e-5;
    let exact = |x: f64, t: f64| {
        let decay = (-DIFFUSIVITY * (PI / LENGTH).powi(2) * t).exp();
        temperature_of(3.5e8 + 3e8 * (PI * x / LENGTH).cos() * decay)
    };
    for (x, expected) in [(0.0, 454.079_390_800), (0.5, 420.525_770_195), (1.0, 381.801_077_897)] {
        let found = exact(x * LENGTH, 20.0);
        assert!((found - expected).abs() < 1e-8, "{found} instead of {expected} K");
    }
    let side = LENGTH / 8.0;
    let initial = |x: Vector| exact(x[0], 0.0);
    for (degree, limit) in [(Degree::Linear, 0.4), (Degree::Quadratic, 3e-3)] {
        let mesh = Mesh::new(block(degree, [LENGTH, side, side], [16, 2, 2], 0.15)).expect("valid mesh");
        let conductivity = CAPACITY.iter().map(|&(t, c)| (t, DIFFUSIVITY * c)).collect::<Vec<_>>();
        let model = ConductionModel {
            conductivities: named([("body", isotropic(&conductivity))]),
            ..Default::default()
        };
        let problem = TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky)
            .expect("valid model");
        let loads = ThermalLoads::default();
        let outputs = integrate(&problem, Value::Function(&initial), &loads, 20.0, 32, TimeMethod::TrBdf2);
        let volume = LENGTH * side * side;
        let error = l2_error(&mesh, &outputs[32].values, |x| exact(x[0], 20.0)) / volume.sqrt();
        let gained = outputs[32].stored.abs() / (3e8 * volume);
        println!("{degree:?}: error {error:.2e} K, heat gained {gained:.1e}");
        assert!(error <= limit, "{degree:?}: {error:e} K");
        assert!(gained <= SOLVER_PRECISION, "{degree:?}: heat gained {gained:e}");
    }
}

/// The block of [`uniform_heating_follows_the_enthalpy`] with a constant heat capacity warms by 0.75 K/s. Its table ends at 350 K, which it reaches after 66.7 s. So the output
/// at 60 s is the last one.
#[test]
fn leaving_the_table_ends_the_integration() {
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [2; 3], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(250.0, 20.0), (500.0, 5.0)]))]),
        ..Default::default()
    };
    let capacities = capacities(&[(280.0, 2e6), (350.0, 2e6)]);
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let loads = ThermalLoads { sources: named([("body", Value::Uniform(1.5e6))]), ..Default::default() };
    let mut times = Vec::new();
    let intervals = [Interval { end: 100.0, steps: 5 }];
    let error = problem
        .solve(Value::Uniform(300.0), &loads, &intervals, TimeMethod::TrBdf2, |output| {
            times.push(output.time)
        })
        .expect_err("outside the table");
    assert!(matches!(error, ThermalError::OutsideTable { .. }), "{error}");
    assert_eq!(times.len(), 4, "outputs at 0, 20, 40 and 60 s: {times:?}");
}

/// Two parts, one of which has tables, with every kind of load. Tables with equal entries give the results of constants, also when prescribed temperatures jump, with fixed and with automatic steps.
#[test]
fn equal_entries_are_constants() {
    let mesh =
        Mesh::new(divide(block(Degree::Quadratic, SIZE, [4, 2, 2], 0.15), ["left", "right"], "joint", |x| {
            x[0] > 0.5 * SIZE[0]
        }))
        .expect("valid mesh");
    let wall = [(0.0, 300.0), (50.0, 300.0), (50.0, 360.0), (200.0, 380.0)];
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Table(&wall))]),
        ambient: named([("y1", Value::Uniform(280.0))]),
        surroundings: named([("x1", Value::Uniform(250.0))]),
        sources: named([("right", Value::Uniform(5e4))]),
        ..Default::default()
    };
    let results = [false, true].map(|as_table| {
        let conductivity = |k: f64| match as_table {
            true => isotropic(&[(200.0, k), (350.0, k), (500.0, k)]),
            false => Conductivity::isotropic(k).expect("positive"),
        };
        let capacity = |c: f64| match as_table {
            true => {
                HeatCapacity::table([(200.0, c), (350.0, c), (500.0, c)]).expect("ascending temperatures")
            }
            false => HeatCapacity::constant(c).expect("positive"),
        };
        let model = ConductionModel {
            conductivities: named([
                ("left", conductivity(20.0)),
                ("right", Conductivity::isotropic(5.0).expect("positive")),
            ]),
            film_coefficients: named([("y1", 30.0)]),
            emissivities: named([("x1", 0.8)]),
            prescribed: ["x0".to_owned()].into(),
            ..Default::default()
        };
        let capacities =
            named([("left", capacity(2e6)), ("right", HeatCapacity::constant(1e6).expect("positive"))]);
        let problem =
            TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
        let mut outputs = Vec::new();
        let intervals = [Interval { end: 50.0, steps: 4 }, Interval { end: 200.0, steps: 5 }];
        let initial = || Value::Uniform(320.0);
        problem
            .solve(initial(), &loads, &intervals, TimeMethod::TrBdf2, |output| outputs.push(output.clone()))
            .expect("valid loads");
        problem
            .solve_adaptive(initial(), &loads, &[50.0, 200.0], 0.05, |output| {
                if output.time == 50.0 || output.time == 200.0 {
                    outputs.push(output.clone());
                }
            })
            .expect("valid loads");
        outputs
    });
    let [constants, tables] = results;
    assert_eq!(constants.len(), tables.len());
    for (constant, table) in constants.iter().zip(&tables) {
        let error = table.values.iter().zip(&constant.values).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let heat =
            [table.stored - constant.stored, entered(&table.heat) - constant.stored].map(|q| q.abs() / 1e4);
        println!("{} s: difference {error:.1e} K, heat {}", table.time, short(&heat));
        // Temperatures vary by 80 K, and the body stores up to 3e4 J. The iteration for radiation leaves small differences.
        assert!(error < 1e-7, "{} s: {error:e} K", table.time);
        assert!(heat.iter().all(|q| *q < 1e-9), "{} s: {heat:?}", table.time);
        let prescribed = (table.heat.prescribed["x0"] - constant.heat.prescribed["x0"]).abs();
        assert!(prescribed < 1e-9 * 1e4, "{} s: {prescribed:e} J", table.time);
    }
}

/// With a source that varies in time, an insulated block follows `H(T) = ∫ Q dt`. The automatic steps must neither miss a peak of the heat capacity nor be less accurate because of it: within the
/// peak, an error of the heat changes the temperature only a little, but it remains when the body leaves the peak. The peaks hold the latent heat of water over 1 K and 0.2 K.
#[test]
fn automatic_steps_follow_a_peak() {
    const LATENT: f64 = 3e8;
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [2; 3], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(280.0, 10.0), (900.0, 40.0)]))]),
        ..Default::default()
    };
    for period in [300.0, 1000.0] {
        let rate = 2.0 * PI / period;
        let source = |_: Vector, t: f64| 2e5 * (1.0 + (rate * t).sin());
        let supplied = |t: f64| 2e5 * (t + (1.0 - (rate * t).cos()) / rate);
        let end = 2500.0;
        for tolerance in [0.1, 0.01] {
            let error = |width: Option<f64>| {
                let (capacity, latent) = match width {
                    Some(width) => {
                        let top = BASE + 2.0 * LATENT / width;
                        let peak =
                            [(280.0, BASE), (340.0, BASE), (340.0 + width / 2.0, top), (340.0 + width, BASE)];
                        (capacities(&[&peak[..], &[(900.0, BASE)]].concat()), LATENT)
                    }
                    None => (named([("body", HeatCapacity::constant(BASE).expect("positive"))]), 0.0),
                };
                let problem =
                    TransientConduction::new(&mesh, &model, &capacity, &SparseCholesky).expect("valid model");
                let sources = named([("body", Value::History(&source))]);
                let loads = ThermalLoads { sources, ..Default::default() };
                let mut last = Vec::new();
                let statistics = problem
                    .solve_adaptive(Value::Uniform(300.0), &loads, &[end], tolerance, |output| {
                        last = output.values.clone()
                    })
                    .expect("valid loads");
                let error = largest_error(&mesh, &last, |_| 300.0 + (supplied(end) - latent) / BASE);
                println!("period {period} s, {tolerance} K, peak {width:?} K: {error:.1e} K, {statistics:?}");
                error
            };
            let [constant, wide, narrow] = [None, Some(1.0), Some(0.2)].map(error);
            // Both follow the same supply of heat. A step that ends within the peak can differ, by less than the tolerance allows.
            for with_peak in [wide, narrow] {
                assert!(
                    with_peak < 1.5 * constant + tolerance,
                    "{with_peak:e} K, without a peak {constant:e} K"
                );
            }
        }
    }
}

/// Every node starts at another point of a narrow peak of the heat capacity. Then a strong source lifts all of them far beyond it in a single step, where the matrix of the step before, which is the preconditioner, is wrong by
/// a factor of up to 3000. The heat must still balance, and the temperature with it.
#[test]
fn heat_balances_when_all_nodes_leave_a_peak() {
    const LATENT: f64 = 3e8;
    let wave = |x: Vector| {
        300.05 + 0.049 * (157.0 * x[0]).sin() * (131.0 * x[1] + 0.4).cos() * (173.0 * x[2] + 0.2).sin()
    };
    let peak = [(200.0, BASE), (300.0, BASE), (300.05, BASE + 20.0 * LATENT), (300.1, BASE), (900.0, BASE)];
    let model = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(20.0).expect("positive"))]),
        ..Default::default()
    };
    for (degree, cells) in [(Degree::Linear, 14), (Degree::Quadratic, 5)] {
        let mesh = Mesh::new(block(degree, [0.1; 3], [cells; 3], 0.15)).expect("valid mesh");
        let problem = TransientConduction::new(&mesh, &model, &capacities(&peak), &SparseCholesky)
            .expect("valid model");
        for method in METHODS {
            let source = (LATENT + 50.0 * BASE) / 30.0;
            let pulse = [(0.0, 0.0), (30.0, 0.0), (30.0, source), (60.0, source)];
            let loads =
                ThermalLoads { sources: named([("body", Value::Table(&pulse))]), ..Default::default() };
            let mut end = None;
            let intervals = [30.0, 60.0].map(|end| Interval { end, steps: 1 });
            problem
                .solve(Value::Function(&wave), &loads, &intervals, method, |output| {
                    end = Some(output.clone())
                })
                .expect("valid loads");
            let end = end.expect("one output per step");
            let gap = (end.stored - entered(&end.heat)).abs() / end.stored;
            println!("{degree:?} {method:?}: heat balance {gap:.1e}");
            assert!(gap < 1e-10, "{degree:?} {method:?}: {gap:e}");
        }
    }
}

/// A wall follows half a sine from 300 K to 600 K and back. In a single step, only its middle lies outside the table, and no result may hide this.
#[test]
fn stages_within_a_step_must_lie_in_the_table() {
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [3; 3], 0.0)).expect("valid mesh");
    let wall = |_: Vector, t: f64| 300.0 + 300.0 * (PI * t / 100.0).sin();
    let loads = ThermalLoads { temperatures: named([("x0", Value::History(&wall))]), ..Default::default() };
    for (conductivity, capacity) in
        [(&[(250.0, 20.0), (400.0, 20.0)], 700.0), (&[(250.0, 20.0), (700.0, 20.0)], 400.0)]
    {
        let model = ConductionModel {
            conductivities: named([("body", isotropic(conductivity))]),
            prescribed: ["x0".to_owned()].into(),
            ..Default::default()
        };
        let capacities = capacities(&[(250.0, 2e6), (capacity, 2e6)]);
        let problem =
            TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
        let interval = [Interval { end: 100.0, steps: 1 }];
        let given = problem.solve(Value::Uniform(300.0), &loads, &interval, TimeMethod::TrBdf2, |_| ());
        let automatic = problem.solve_adaptive(Value::Uniform(300.0), &loads, &[100.0], 50.0, |_| ());
        for error in [given.err(), automatic.err()] {
            assert!(matches!(error, Some(ThermalError::OutsideTable { range: [_, 400.0], .. })), "{error:?}");
        }
    }
}

/// The tables end at the temperature of the hot surroundings, which the body approaches. Automatic steps become long then, and TR-BDF2 passes the temperature of the surroundings by a small part of the
/// tolerance, which is no reason to stop.
#[test]
fn tables_can_end_at_the_final_temperature() {
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [2; 3], 0.0)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(&[(250.0, 15.0), (400.0, 30.0)]))]),
        film_coefficients: named([("x1", 500.0)]),
        ..Default::default()
    };
    let capacities = capacities(&[(250.0, 1.5e6), (400.0, 3e6)]);
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let loads = ThermalLoads { ambient: named([("x1", Value::Uniform(400.0))]), ..Default::default() };
    let mut highest: f64 = 0.0;
    let mut last = Vec::new();
    let statistics = problem
        .solve_adaptive(Value::Uniform(300.0), &loads, &[1e5], 0.1, |output| {
            highest = output.values.iter().copied().fold(highest, f64::max);
            last = output.values.clone();
        })
        .expect("inside the tables");
    let error = largest_error(&mesh, &last, |_| 400.0);
    println!("up to {highest:.4} K, at the end {error:.1e} K from 400 K, {statistics:?}");
    // Otherwise, this test would show nothing.
    assert!(highest > 400.0 + 1e-6, "{highest} K");
    assert!(error < 1e-3, "{error:e} K");
}

/// The initial temperature must lie in the table also where a prescribed temperature replaces it at once, because the heat of this jump counts.
#[test]
fn initial_temperature_must_lie_in_the_table() {
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [3; 3], 0.0)).expect("valid mesh");
    let initial = |x: Vector| if x[0] < 1e-9 { 800.0 } else { 300.0 };
    let model = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(20.0).expect("positive"))]),
        prescribed: ["x0".to_owned()].into(),
        ..Default::default()
    };
    let capacities = capacities(&[(250.0, 2e6), (400.0, 2e6)]);
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let loads = ThermalLoads { temperatures: named([("x0", Value::Uniform(300.0))]), ..Default::default() };
    let interval = [Interval { end: 100.0, steps: 1 }];
    let result = problem.solve(Value::Function(&initial), &loads, &interval, TimeMethod::TrBdf2, |_| ());
    assert!(matches!(result, Err(ThermalError::OutsideTable { .. })), "{result:?}");
}

/// Two opposite walls jump from 300 K by 80 K and by -30 K. Just after that, the temperature falls linearly from each wall to zero change over one layer of cells of the thickness `h`. With
/// `c = c₀ + b (T - 300 K)`, each wall has supplied `A ∫ (c₀ ΔT + b ΔT² / 2) dx = A h (c₀ D / 2 + b D² / 6)` for its jump `D`.
#[test]
fn jumps_supply_the_enthalpy_of_their_layer() {
    let model = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(20.0).expect("positive"))]),
        prescribed: ["x0".to_owned(), "x1".to_owned()].into(),
        ..Default::default()
    };
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [4, 2, 2], 0.0)).expect("valid mesh");
    let problem =
        TransientConduction::new(&mesh, &model, &capacities(CAPACITY), &SparseCholesky).expect("valid model");
    let jumps = [("x0", 80.0), ("x1", -30.0)];
    let loads = ThermalLoads {
        temperatures: named(jumps.map(|(wall, jump)| (wall, Value::Uniform(300.0 + jump)))),
        ..Default::default()
    };
    let start = integrate(&problem, Value::Uniform(300.0), &loads, 1.0, 1, TimeMethod::TrBdf2).remove(0);
    for (wall, jump) in jumps {
        let layer = SIZE[1] * SIZE[2] * SIZE[0] / 4.0;
        let expected = layer * (BASE * jump / 2.0 + RISE * jump * jump / 6.0);
        let error = (start.heat.prescribed[wall] / expected - 1.0).abs();
        println!("{wall}: {expected:.1} J, error {error:.1e}");
        assert!(error < SOLVER_PRECISION, "{wall}: {error:e}");
    }
}

/// Two parts with different tables and a joint between them. The right one gets heat only through the joint, so its enthalpy tells how much has passed.
#[test]
fn joint_passes_the_enthalpy_of_the_part_behind_it() {
    let middle = 0.5 * SIZE[0];
    let data =
        divide(block(Degree::Linear, SIZE, [6, 2, 2], 0.0), ["left", "right"], "joint", |x| x[0] > middle);
    let mesh = Mesh::new(data).and_then(|mesh| mesh.split(&["joint"])).expect("valid mesh");
    let peak: Points<'_> = &[(260.0, 2e6), (320.0, 2e6), (321.0, 1e8), (322.0, 2e6), (540.0, 3e6)];
    let capacities = [("left", peak), ("right", CAPACITY)]
        .map(|(part, points)| (part, HeatCapacity::table(points.to_vec()).expect("ascending temperatures")));
    for conductance in [1.0, 1e3, 1e9] {
        let model = ConductionModel {
            conductivities: named([
                ("left", isotropic(&[(250.0, 30.0), (540.0, 10.0)])),
                ("right", isotropic(&[(250.0, 5.0), (540.0, 20.0)])),
            ]),
            conductances: named([("joint", conductance)]),
            prescribed: ["x0".to_owned()].into(),
            ..Default::default()
        };
        let problem = TransientConduction::new(&mesh, &model, &named(capacities.clone()), &SparseCholesky)
            .expect("valid model");
        let loads =
            ThermalLoads { temperatures: named([("x0", Value::Uniform(500.0))]), ..Default::default() };
        let end =
            integrate(&problem, Value::Uniform(300.0), &loads, 1000.0, 10, TimeMethod::TrBdf2).remove(10);
        let behind = enthalpy_where(&mesh, &end.values, |x| x[0] > middle);
        let initial = vec![300.0; end.values.len()];
        let expected = behind - enthalpy_where(&mesh, &initial, |x| x[0] > middle);
        let error = (end.heat.interfaces["joint"].abs() / expected - 1.0).abs();
        println!("{conductance:e} W/(m² K): {expected:.3e} J, error {error:.1e}");
        // With a very large conductance, the heat is the small difference of large numbers.
        assert!(error < if conductance > 1e6 { 1e-7 } else { 1e-9 }, "{conductance:e}: {error:e}");
    }
}

/// After very long steps, the temperature is that of the steady problem, whose solution has its own tests. The tables go far beyond its 500 K, because the first stage of TR-BDF2 overshoots in the first
/// step: as in Crank and Nicolson's method, the flows at its end are almost the opposite of those at its start.
#[test]
fn long_steps_end_at_the_steady_solution() {
    let mesh = Mesh::new(block(Degree::Quadratic, SIZE, [4, 2, 2], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([(
            "body",
            isotropic(&[(200.0, 2.0), (350.0, 8.0), (700.0, 3.0), (1500.0, 3.0)]),
        )]),
        film_coefficients: named([("y1", 30.0)]),
        emissivities: named([("x1", 0.8)]),
        prescribed: ["x0".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(500.0))]),
        ambient: named([("y1", Value::Uniform(280.0))]),
        surroundings: named([("x1", Value::Uniform(250.0))]),
        ..Default::default()
    };
    let steady = SteadyConduction::new(&mesh, &model, &SparseCholesky)
        .and_then(|problem| problem.solve(&loads))
        .expect("valid model and loads");
    let capacities = capacities(&[(200.0, 1e6), (400.0, 3e6), (410.0, 3e7), (420.0, 3e6), (1500.0, 4e6)]);
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    for method in METHODS {
        let outputs = integrate(&problem, Value::Uniform(300.0), &loads, 1e9, 20, method);
        let end = &outputs[20];
        let error = end.values.iter().zip(&steady.values).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let heat = (end.stored - entered(&end.heat)).abs() / end.stored.abs();
        println!(
            "{method:?}: {error:.1e} K from the steady solution, heat balance {heat:.1e} of the heat stored"
        );
        assert!(error < 1e-7, "{method:?}: {error:e} K");
        // Over 1e9 s, 1e5 times as much heat passes through as is stored.
        assert!(heat < 1e-5, "{method:?}: {heat:e}");
    }
}

/// A wall at 50 K above the melting temperature melts a body that is at this temperature. With the thickness `s = 2 λ √(a t)` of the melt, similarity gives
///
/// ```text
/// T = T_w - 50 K · erf(x / (2 √(a t))) / erf(λ) ,   √π λ exp(λ²) erf(λ) = c · 50 K / L = 0.5 ,   q = k · 50 K / (erf(λ) √(π a t)) .
/// ```
///
/// The table spreads the latent heat L over 1 K, which is 2 % of the temperature difference.
#[test]
fn melting_front_follows_the_similarity_solution() {
    const CONDUCTIVITY: f64 = 2.0;
    const SPECIFIC: f64 = 2e6;
    const LATENT: f64 = 2e8;
    const MELTING: f64 = 300.0;
    const END: f64 = 1000.0;
    let erf = |x: f64| {
        let n = 2000;
        let f = |i: i32| (-(x * f64::from(i) / f64::from(n)).powi(2)).exp();
        let sum: f64 = (1..n).map(|i| if i % 2 == 1 { 4.0 * f(i) } else { 2.0 * f(i) }).sum();
        2.0 / PI.sqrt() * x / f64::from(3 * n) * (f(0) + sum + f(n))
    };
    let stefan = |l: f64| PI.sqrt() * l * (l * l).exp() * erf(l);
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if stefan(middle) < 0.5 { low = middle } else { high = middle }
    }
    let lambda = low;
    assert!((lambda - 0.464_8).abs() < 1e-3, "{lambda}");
    let scale = 2.0 * (CONDUCTIVITY / SPECIFIC * END).sqrt();
    let exact = |x: Vector| match x[0] < lambda * scale {
        true => MELTING + 50.0 - 50.0 * erf(x[0] / scale) / erf(lambda),
        false => MELTING,
    };
    // `∫ q dt = 2 q t`, as q falls with √t.
    let heat = 2.0 * END * CONDUCTIVITY * 50.0 / (erf(lambda) * 0.5 * PI.sqrt() * scale);

    let mesh = Mesh::new(block(Degree::Linear, [0.06, 1e-3, 1e-3], [60, 1, 1], 0.0)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(CONDUCTIVITY).expect("positive"))]),
        prescribed: ["x0".to_owned()].into(),
        ..Default::default()
    };
    let peak = 2.0 * LATENT + SPECIFIC;
    let capacities = capacities(&[
        (250.0, SPECIFIC),
        (MELTING - 1.0, SPECIFIC),
        (MELTING - 0.5, peak),
        (MELTING, SPECIFIC),
        (400.0, SPECIFIC),
    ]);
    let loads =
        ThermalLoads { temperatures: named([("x0", Value::Uniform(MELTING + 50.0))]), ..Default::default() };
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let mut last = None;
    let statistics = problem
        .solve_adaptive(Value::Uniform(MELTING - 1.0), &loads, &[END], 0.5, |output| {
            last = Some(output.clone())
        })
        .expect("valid loads");
    let last = last.expect("an output");
    let error = largest_error(&mesh, &last.values, exact);
    let ratio = last.stored / (heat * 1e-6);
    println!(
        "front at {:.4} m, error {error:.2} K, heat {ratio:.4} of the exact one, {statistics:?}",
        lambda * scale
    );
    // The spread of 1 K and, at the kink at the front, half a cell of 1 mm with a gradient of 1.5 K/mm.
    assert!(error < 1.75, "{error} K");
    assert!((ratio - 1.0).abs() < 0.03, "{ratio}");
    assert!((last.stored - entered(&last.heat)).abs() < 1e-9 * last.stored);
}

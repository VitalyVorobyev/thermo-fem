//! Radiation to the surroundings in transient problems on one or two elements: single steps, whose nonlinear equations are solved
//! here by bisection, exact cooling curves, automatic steps, and invalid input.
//!
//! A regular tetrahedron that radiates from all faces keeps a uniform temperature, so that the discrete problem is the
//! ordinary differential equation `ρ c V dT/dt = ε σ A (T_s⁴ - T⁴)` without any error in space.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;
use std::mem::discriminant;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, StepStatistics, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};

/// Largest error from solving the nonlinear equations of the steps. The heat stored has to agree with the heat that entered to this fraction,
/// which limits the residual of the equations. The temperature at the end of a step gets the same fraction of the largest
/// temperature in the comparison.
const ITERATION: f64 = 1e-9;

/// CODATA 2018 in W/(m² K⁴).
const SIGMA: f64 = 5.670_374_419e-8;

const METHODS: [TimeMethod; 2] = [TimeMethod::TrBdf2, TimeMethod::BackwardEuler];

/// Far more steps than any case here needs, so that a faulty step size ends in a message and not in a long wait.
const MANY: usize = 20_000;

/// Function of the time in s.
type History<'a> = &'a dyn Fn(f64) -> f64;

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn constant(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
}

#[track_caller]
fn assert_close(found: f64, expected: f64, tolerance: f64, case: &str) {
    assert!((found - expected).abs() <= tolerance, "{case}: {found} instead of {expected} ± {tolerance:e}");
}

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn interval(end: f64, steps: usize) -> Interval {
    Interval { end, steps }
}

/// Integrates one load case and collects the outputs.
fn integrate(
    problem: &TransientConduction<'_>,
    initial: f64,
    loads: &ThermalLoads<'_>,
    intervals: &[Interval],
    method: TimeMethod,
) -> Result<Vec<TransientTemperature>, ThermalError> {
    let mut outputs = Vec::new();
    problem.solve(Value::Uniform(initial), loads, intervals, method, |o| outputs.push(o.clone()))?;
    Ok(outputs)
}

/// Integrates one load case with automatic steps and collects the outputs.
fn adapt(
    problem: &TransientConduction<'_>,
    initial: f64,
    loads: &ThermalLoads<'_>,
    ends: &[f64],
    tolerance: f64,
) -> Result<(Vec<TransientTemperature>, StepStatistics), ThermalError> {
    let mut outputs: Vec<TransientTemperature> = Vec::new();
    let statistics = problem.solve_adaptive(Value::Uniform(initial), loads, ends, tolerance, |o| {
        assert!(outputs.len() < MANY, "still at {} s after {MANY} outputs", o.time);
        outputs.push(o.clone());
    })?;
    assert_eq!(outputs.len(), statistics.accepted + 1, "one output per step, {statistics:?}");
    for end in ends {
        assert!(outputs.iter().any(|o| o.time.to_bits() == end.to_bits()), "no output at exactly {end} s");
    }
    Ok((outputs, statistics))
}

/// Checks that all heat entries together are the heat stored. `scale` in J is the heat that passed through the surfaces.
#[track_caller]
fn assert_balance(output: &TransientTemperature, scale: f64, case: &str) {
    let HeatBalance { prescribed, convection, radiation, fluxes, sources, .. } = &output.heat;
    let entries = [prescribed, convection, radiation, fluxes, sources];
    let entered: f64 = entries.into_iter().flat_map(|m| m.values()).sum();
    let case = format!("{case}: heat entered instead of stored until {} s", output.time);
    assert_close(entered, output.stored, ITERATION * scale, &case);
}

/// `c T' + s' = F(t, T)` for one temperature `T`, where `s` is what the capacity matrix adds from prescribed temperatures and `F`
/// falls as `T` rises.
///
/// `T` can count from any `zero` in K. Close to equilibrium, `F` is more accurate if it is a function of a small difference.
struct Scalar<'a> {
    capacity: f64,
    held: History<'a>,
    flow: &'a dyn Fn(f64, f64) -> f64,
    zero: f64,
}

/// Time and temperature at which a step evaluates the heat flows, and the duration for which they count.
#[derive(Debug, Clone, Copy)]
struct Stage {
    duration: f64,
    time: f64,
    temperature: f64,
}

impl Scalar<'_> {
    /// Root `T` of `c T - weight F(time, T) = content`, whose left side rises with `T`. None if it is below 0 K.
    fn root(&self, weight: f64, time: f64, content: f64) -> Option<f64> {
        let excess = |t: f64| self.capacity * t - weight * (self.flow)(time, t) - content;
        let (mut low, mut high) = (-self.zero, 1e6);
        if excess(low) > 0.0 {
            return None;
        }
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if excess(middle) > 0.0 { high = middle } else { low = middle }
        }
        Some(0.5 * (low + high))
    }

    /// Stages of the step from `time` with the length `step`. The last one is the end of the step. None if a stage has no temperature
    /// above 0 K.
    ///
    /// Backward Euler counts the flows at the end for the whole step. The TR-BDF2 formulas of the book chapter "Time integration"
    /// count those at the start and at `t + γ Δt` for `w Δt` each, and those at the end for `d Δt`.
    fn step(&self, method: TimeMethod, time: f64, step: f64, temperature: f64) -> Option<Vec<Stage>> {
        let content = self.capacity * temperature + (self.held)(time);
        let end = time + step;
        match method {
            TimeMethod::BackwardEuler => {
                let next = self.root(step, end, content - (self.held)(end))?;
                Some(vec![Stage { duration: step, time: end, temperature: next }])
            }
            TimeMethod::TrBdf2 => {
                let (gamma, d, w) = (2.0 - SQRT_2, 1.0 - SQRT_2 / 2.0, SQRT_2 / 4.0);
                let middle = time + gamma * step;
                let first = (self.flow)(time, temperature);
                let at_middle =
                    self.root(d * step, middle, content - (self.held)(middle) + d * step * first)?;
                let second = (self.flow)(middle, at_middle);
                let load = content - (self.held)(end) + w * step * (first + second);
                Some(vec![
                    Stage { duration: w * step, time, temperature },
                    Stage { duration: w * step, time: middle, temperature: at_middle },
                    Stage { duration: d * step, time: end, temperature: self.root(d * step, end, load)? },
                ])
            }
            _ => panic!("no formulas for {method:?}"),
        }
    }
}

/// Regular tetrahedron with the corners (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1). Its symmetry makes the four nodes equal if all
/// faces have the same load, so the temperature stays uniform for any conductivity. `skin` and `coat` both cover all faces.
fn regular() -> Mesh {
    let faces = vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let data = MeshData {
        nodes: vec![[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
        node_tags: vec![1, 2, 3, 4],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            ("skin".into(), Triangles::Tri3(faces.clone())),
            ("coat".into(), Triangles::Tri3(faces)),
        ],
        node_sets: Vec::new(),
    };
    Mesh::new(data).expect("valid mesh")
}

/// Volume in m³ and surface in m² of [`regular`].
const VOLUME: f64 = 8.0 / 3.0;
fn area() -> f64 {
    8.0 * 3.0_f64.sqrt()
}

const EMISSIVITY: f64 = 0.8;

/// [`regular`] radiating from `skin`, with the heat capacity chosen such that `dT/dt = β (T_s⁴ - T⁴)` with β = 10⁻⁹ K⁻³ s⁻¹.
///
/// At 1000 K this body cools by 1000 K/s, and it follows small changes with the time constant `1 / (4 β T³)` of 0.25 s.
struct Radiator {
    mesh: Mesh,
    model: ConductionModel,
    capacities: BTreeMap<String, f64>,
}

const BETA: f64 = 1e-9;

impl Radiator {
    fn new() -> Self {
        let model = ConductionModel {
            conductivities: named([("body", isotropic(30.0))]),
            emissivities: named([("skin", EMISSIVITY)]),
            ..Default::default()
        };
        Self { mesh: regular(), model, capacities: named([("body", Self::capacity() / VOLUME)]) }
    }

    /// `ρ c V` in J/K.
    fn capacity() -> f64 {
        EMISSIVITY * SIGMA * area() / BETA
    }

    fn problem(&self) -> TransientConduction<'_> {
        TransientConduction::new(&self.mesh, &self.model, &constant(&self.capacities), &SparseCholesky)
            .expect("valid model")
    }

    fn loads(surroundings: Value<'_>) -> ThermalLoads<'_> {
        ThermalLoads { surroundings: named([("skin", surroundings)]), ..Default::default() }
    }

    /// Checks the uniform temperature and the heat of one output. `scale` in K is the largest temperature so far.
    #[track_caller]
    fn check(output: &TransientTemperature, expected: f64, initial: f64, scale: f64, case: &str) {
        let case = format!("{case}, {} s", output.time);
        for value in &output.values {
            assert_close(*value, expected, ITERATION * scale, &case);
        }
        let heat = Self::capacity() * scale;
        let stored = Self::capacity() * (expected - initial);
        assert_close(output.stored, stored, ITERATION * heat, &format!("{case}: stored"));
        assert_eq!(output.heat.radiation.keys().collect::<Vec<_>>(), ["skin"], "{case}");
        // Nothing but radiation brings heat.
        assert_close(output.heat.radiation["skin"], stored, ITERATION * heat, &format!("{case}: radiation"));
        assert_balance(output, heat, &case);
    }
}

/// Exact temperature of `dT/dt = β (s⁴ - T⁴)` after the time `t`, from `T = start`.
///
/// With `x = T / s`, the differential equation is `dx / (1 - x⁴) = β s³ dt`. Its left side is the derivative of
/// `(artanh x + arctan x) / 2` for `x < 1`. For `x > 1`, `u = 1/x` satisfies `u² du / (1 - u⁴) = β s³ dt`, with the integral
/// `(artanh u - arctan u) / 2`, which is `u³/3 + u⁷/7 + u¹¹/11 + …`. For s → 0 only the first term remains: `T⁻³` grows by `3 β t`.
fn exact(start: f64, s: f64, t: f64) -> f64 {
    if start == s {
        return s;
    }
    let cools = start > s;
    let integral = |v: f64| {
        if v < 0.1 {
            let first = if cools { 3 } else { 1 };
            (0..6).map(|i| v.powi(first + 4 * i) / f64::from(first + 4 * i)).sum::<f64>()
        } else if cools {
            0.5 * (v.atanh() - v.atan())
        } else {
            0.5 * (v.atanh() + v.atan())
        }
    };
    let begin = if cools { s / start } else { start / s };
    let target = integral(begin) + BETA * s.powi(3) * t;
    let (mut low, mut high) = (begin, 1.0);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if integral(middle) > target { high = middle } else { low = middle }
    }
    let v = 0.5 * (low + high);
    if cools { s / v } else { s * v }
}

/// [`exact`] satisfies the differential equation, by central differences, and tends to `(T_0⁻³ + 3 β t)^(-1/3)` for cold surroundings.
///
/// A difference over ± δ has the relative error `δ² T''' / (6 T')`, which is at most `7 (β T³ δ)² / 1.5` for cooling to 0 K. With
/// `β T³ δ` = 1e-4 this is 5e-8. Rounding adds `1e-16 T / (β T⁴ δ)` = 1e-12.
#[test]
fn exact_curve_satisfies_the_differential_equation() {
    for (start, s) in [(3000.0, 4.0), (1000.0, 300.0), (310.0, 300.0), (290.0, 300.0), (4.0, 3000.0)] {
        assert_close(exact(start, s, 0.0), start, 1e-12 * start, "start");
        let hot = f64::max(start, s);
        for duration in [0.01, 0.1, 1.0, 3.0] {
            let time = duration / (BETA * hot.powi(3));
            let step = 1e-4 / (BETA * hot.powi(3));
            let found = exact(start, s, time);
            let rate = (exact(start, s, time + step) - exact(start, s, time - step)) / (2.0 * step);
            let expected = BETA * (s.powi(4) - found.powi(4));
            let limit = 1e-7 * expected.abs() + 1e-11 * BETA * hot.powi(4);
            assert_close(rate, expected, limit, &format!("from {start} K to {s} K, {time} s"));
        }
    }
    let explicit = (1000.0_f64.powi(-3) + 3.0 * BETA * 5.0).powf(-1.0 / 3.0);
    assert_close(exact(1000.0, 0.01, 5.0), explicit, 1e-12 * explicit, "surroundings of 0.01 K");
}

/// Two radiating surfaces, convection and a source act on the same body in one step. The temperatures are chosen, and the source
/// is calculated such that they satisfy the equations of each method, so that no equation has to be solved here.
///
/// With `F(T) = A [h (T_a - T) + ε_1 σ (T_1⁴ - T⁴) + ε_2 σ (T_2⁴ - T⁴)]` and the source `P` in W, backward Euler needs
/// `C (T_e - T_0) = Δt (F(T_e) + P_e)`, and TR-BDF2
///
/// ```text
/// C (T_γ - T_0) = d Δt (F(T_0) + P_0 + F(T_γ) + P_γ) ,
/// C (T_e - T_0) = w Δt (F(T_0) + P_0 + F(T_γ) + P_γ) + d Δt (F(T_e) + P_e) .
/// ```
///
/// All temperatures of the surroundings change in time, so each stage needs its own.
#[test]
fn one_step_with_all_exchanges() {
    const STEP: f64 = 2.0;
    const FILM: f64 = 40.0;
    const COAT: f64 = 0.3;
    const CAPACITY: f64 = 3000.0;
    let (gamma, d, w) = (2.0 - SQRT_2, 1.0 - SQRT_2 / 2.0, SQRT_2 / 4.0);
    let mesh = regular();
    let model = ConductionModel {
        conductivities: named([("body", isotropic(5.0))]),
        film_coefficients: named([("skin", FILM)]),
        emissivities: named([("skin", EMISSIVITY), ("coat", COAT)]),
        ..Default::default()
    };
    let capacities = named([("body", CAPACITY / VOLUME)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    // Around the skin, around the coat, and of the air, all quadratic in time.
    let around: [fn(f64) -> f64; 3] =
        [|t| 700.0 + 50.0 * t * t, |t| 1000.0 - 200.0 * t, |t| 350.0 + 30.0 * t + 10.0 * t * t];
    let flows = |t: f64, temperature: f64| {
        let [skin, coat, air] = around.map(|f| f(t));
        [
            area() * EMISSIVITY * SIGMA * (skin.powi(4) - temperature.powi(4)),
            area() * COAT * SIGMA * (coat.powi(4) - temperature.powi(4)),
            area() * FILM * (air - temperature),
        ]
    };
    let [skin, coat, air] = around.map(|f| move |_: [f64; 3], t: f64| f(t));
    for (start, middle, end) in [(900.0, 700.0, 620.0), (400.0, 800.0, 1100.0), (4.0, 300.0, 280.0)] {
        for method in METHODS {
            let case = format!("{method:?}, {start} K to {end} K");
            let stages = match method {
                TimeMethod::BackwardEuler => vec![(STEP, STEP, end)],
                TimeMethod::TrBdf2 => {
                    vec![(w * STEP, 0.0, start), (w * STEP, gamma * STEP, middle), (d * STEP, STEP, end)]
                }
                _ => panic!("no formulas for {method:?}"),
            };
            let sum = |t: f64, temperature: f64| flows(t, temperature).iter().sum::<f64>();
            let powers = match method {
                TimeMethod::BackwardEuler => vec![CAPACITY * (end - start) / STEP - sum(STEP, end)],
                TimeMethod::TrBdf2 => {
                    // Without a source at the start.
                    let first = sum(0.0, start);
                    let second = CAPACITY * (middle - start) / (d * STEP) - first;
                    let third = (CAPACITY * (end - start) - w * STEP * (first + second)) / (d * STEP);
                    vec![0.0, second - sum(gamma * STEP, middle), third - sum(STEP, end)]
                }
                _ => panic!("no formulas for {method:?}"),
            };
            let table: Vec<_> =
                stages.iter().zip(&powers).map(|((_, time, _), p)| (*time, p / VOLUME)).collect();
            let loads = ThermalLoads {
                ambient: named([("skin", Value::History(&air))]),
                surroundings: named([("skin", Value::History(&skin)), ("coat", Value::History(&coat))]),
                sources: named([("body", Value::Table(&table))]),
                ..Default::default()
            };
            let found =
                integrate(&problem, start, &loads, &[interval(STEP, 1)], method).expect("valid loads");
            let mut heat = [0.0; 4];
            for ((duration, time, temperature), power) in stages.iter().zip(&powers) {
                let [skin, coat, air] = flows(*time, *temperature);
                for (heat, flow) in heat.iter_mut().zip([skin, coat, air, *power]) {
                    *heat += duration * flow;
                }
            }
            let [first, last] = &found[..] else { panic!("{case}: {} outputs", found.len()) };
            assert_eq!(
                first.heat.radiation,
                named([("skin", 0.0), ("coat", 0.0)]),
                "{case}: no heat at time 0"
            );
            // The largest amounts of heat in the comparison are those of single stages.
            let scale = CAPACITY * 1100.0;
            for value in &last.values {
                assert_close(*value, end, ITERATION * 1100.0, &case);
            }
            for (found, expected, name) in [
                (last.heat.radiation["skin"], heat[0], "skin"),
                (last.heat.radiation["coat"], heat[1], "coat"),
                (last.heat.convection["skin"], heat[2], "convection"),
                (last.heat.sources["body"], heat[3], "source"),
            ] {
                assert_close(found, expected, 10.0 * ITERATION * scale, &format!("{case}: {name}"));
            }
            assert_close(
                last.stored,
                CAPACITY * (end - start),
                ITERATION * scale,
                &format!("{case}: stored"),
            );
            assert_balance(last, scale, &case);
        }
    }
}

/// `Σ weight(a, b, c) T_0^a T_1^b T_2^c` over all `a + b + c = degree`.
///
/// On a triangle of area `A` with a linear temperature, such sums give the exact integrals (derived and checked in `tests/radiation.rs`)
///
/// ```text
/// ∫ T⁴ dA     = A / 15  Σ 1 ,          ∫ T⁴ L_2 dA = A / 105 Σ (c + 1) .
/// ```
fn sum(degree: i32, t: [f64; 3], weight: impl Fn([f64; 3]) -> f64) -> f64 {
    let mut total = 0.0;
    for a in 0..=degree {
        for b in 0..=degree - a {
            let c = degree - a - b;
            total += weight([a, b, c].map(f64::from)) * t[0].powi(a) * t[1].powi(b) * t[2].powi(c);
        }
    }
    total
}

/// The reference tetrahedron with a volume of 1/6 m³. `bottom` is its face at z = 0 (nodes 0, 1, 2), `front` at y = 0 (0, 1, 3), each with
/// an area of 1/2 m².
fn one_element() -> Mesh {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    let data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![10, 20, 30, 40],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![surface("bottom", [0, 1, 2]), surface("front", [0, 1, 3])],
        node_sets: Vec::new(),
    };
    Mesh::new(data).expect("valid mesh")
}

/// One free node beside prescribed temperatures that change in time, with radiation and convection on the same face, whose temperature
/// and whose surroundings vary in space and in time. The surroundings jump at the end of the first interval.
///
/// With k = 120 W/(m K), ρ c = 3600 J/(m³ K), h = 60 W/(m² K) and ε = 0.8, the equation of node 3 is
///
/// ```text
/// 60 T₃' + 30 (T₀ + T₁ + T₂)' = 20 (T₀ - T₃) + 2.5 (4 T_a - T₀ - T₁ - 2 T₃) + ε σ (∫ T_s⁴ L₃ dA - ∫ T⁴ L₃ dA) .
/// ```
///
/// The time constant of radiation is about 1 s at 1200 K, so the steps of 0.5 to 2 s are strongly nonlinear. Each output is compared with
/// the bisection above, and the heat through each surface with the sum over the stages; the bottom takes what is left.
#[test]
fn steps_beside_moving_temperatures() {
    let mesh = one_element();
    let model = ConductionModel {
        conductivities: named([("body", isotropic(120.0))]),
        film_coefficients: named([("front", 60.0)]),
        emissivities: named([("front", EMISSIVITY)]),
        prescribed: ["bottom".to_owned()].into(),
        ..Default::default()
    };
    let capacities = named([("body", 3600.0)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");

    // Prescribed at the nodes 0, 1, 2.
    let held = |t: f64| [600.0 + 40.0 * t, 900.0 - 30.0 * t + 5.0 * t * t, 700.0 + 60.0 * (0.8 * t).sin()];
    let bottom = move |[x, y, _]: [f64; 3], t: f64| {
        let [a, b, c] = held(t);
        a + (b - a) * x + (c - a) * y
    };
    // Around the front at the nodes 0, 1, 3, linear in space, in the intervals before and after 2 s.
    type Corners = fn(f64) -> [f64; 3];
    let around: [Corners; 2] = [
        |t| [400.0 + 20.0 * t, 1500.0 - 100.0 * t * t, 1100.0 + 90.0 * t],
        |t| [800.0 + 100.0 * (t - 2.0), 300.0 + 10.0 * t, 80.0 + 15.0 * t],
    ];
    let surroundings = move |[x, _, z]: [f64; 3], t: f64| {
        let [a, b, c] = around[usize::from(t > 2.0)](t);
        a + (b - a) * x + (c - a) * z
    };
    let air = |t: f64| 500.0 + 30.0 * t;
    let ambient = move |_: [f64; 3], t: f64| air(t);
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(&bottom))]),
        ambient: named([("front", Value::History(&ambient))]),
        surroundings: named([("front", Value::History(&surroundings))]),
        ..Default::default()
    };
    let start = 1200.0;
    let content = |t: f64| 30.0 * held(t).iter().sum::<f64>();
    // Heat for a change by 1000 K of `ρ c V` = 600 J/K.
    let heat = 6e5;
    for method in METHODS {
        for steps in [[1, 2], [4, 7]] {
            let intervals = [interval(2.0, steps[0]), interval(5.0, steps[1])];
            // `bottom` replaces 1200 K at once at time 0.
            let found = integrate(&problem, start, &loads, &intervals, method).expect("valid loads");
            let mut outputs = found.iter();
            let first = outputs.next().expect("an output at time 0");
            // `ρ c V / 4` = 150 J/K for each node.
            let jump = 5.0 * (content(0.0) - 90.0 * start);
            assert_close(first.stored, jump, ITERATION * heat, "heat of the jump at time 0");
            let (mut begin, mut free, mut by_radiation, mut by_convection) = (0.0, start, 0.0, 0.0);
            for (around, Interval { end, steps }) in around.into_iter().zip(intervals) {
                let front = |t: f64, free: f64| [held(t)[0], held(t)[1], free];
                let flow = |t: f64, free: f64| {
                    let [a, b, c] = front(t, free);
                    let weighted = |t| 0.5 / 105.0 * sum(4, t, |[_, _, c]| c + 1.0);
                    20.0 * (a - c)
                        + 2.5 * (4.0 * air(t) - a - b - 2.0 * c)
                        + EMISSIVITY * SIGMA * (weighted(around(t)) - weighted([a, b, c]))
                };
                let equation = Scalar { capacity: 60.0, held: &content, flow: &flow, zero: 0.0 };
                let step = (end - begin) / steps as f64;
                for i in 0..steps {
                    let time = begin + i as f64 * step;
                    let stages = equation.step(method, time, step, free).expect("above 0 K");
                    for stage in &stages {
                        let whole = |t| 0.5 / 15.0 * sum(4, t, |_| 1.0);
                        let on_front = front(stage.time, stage.temperature);
                        let mean = on_front.iter().sum::<f64>() / 3.0;
                        by_radiation += stage.duration
                            * EMISSIVITY
                            * SIGMA
                            * (whole(around(stage.time)) - whole(on_front));
                        by_convection += stage.duration * 30.0 * (air(stage.time) - mean);
                    }
                    free = stages[stages.len() - 1].temperature;
                    let output = outputs.next().expect("one output per step");
                    let case = format!("{method:?}, {steps} steps, {} s", output.time);
                    let end = time + step;
                    for (value, expected) in output.values.iter().zip(held(end).into_iter().chain([free])) {
                        assert_close(*value, expected, ITERATION * 1500.0, &case);
                    }
                    let stored = 5.0 * (content(end) + 30.0 * free) - 600.0 * start;
                    assert_close(output.stored, stored, ITERATION * heat, &format!("{case}: stored"));
                    let radiated = output.heat.radiation["front"];
                    assert_close(radiated, by_radiation, ITERATION * heat, &format!("{case}: radiation"));
                    let convected = output.heat.convection["front"];
                    assert_close(convected, by_convection, ITERATION * heat, &format!("{case}: convection"));
                    let rest = stored - by_radiation - by_convection;
                    let taken = output.heat.prescribed["bottom"];
                    assert_close(taken, rest, ITERATION * heat, &format!("{case}: bottom"));
                    assert_balance(output, heat, &case);
                }
                begin = end;
            }
        }
    }
}

/// Follows a uniform body over equal steps and compares every output with the bisection above.
#[track_caller]
fn follow(
    problem: &TransientConduction<'_>,
    start: f64,
    s: f64,
    step: f64,
    steps: usize,
    method: TimeMethod,
) {
    let case = format!("{method:?}, from {start} K in {s} K, steps of {step:.3e} s");
    let loads = Radiator::loads(Value::Uniform(s));
    let found = integrate(problem, start, &loads, &[interval(step * steps as f64, steps)], method)
        .unwrap_or_else(|error| panic!("{case}: {error}"));
    assert_eq!(found.len(), steps + 1, "{case}: outputs");
    let flow = |_: f64, t: f64| BETA * (s.powi(4) - t.powi(4));
    let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: 0.0 };
    let mut expected = start;
    for (i, output) in found.iter().enumerate() {
        if i > 0 {
            let stages = equation.step(method, 0.0, step, expected).expect("above 0 K");
            expected = stages[stages.len() - 1].temperature;
        }
        assert!(output.values.iter().all(|&t| t > 0.0), "{case}: {:?}", output.values);
        Radiator::check(output, expected, start, start.max(s), &case);
    }
}

/// Backward Euler has a positive solution for every step: `T + β Δt T⁴ = T_0 + β Δt T_s⁴`. At 3000 K the body cools with a time constant of
/// 0.009 s. The steps here reach from a tenth of this to 10⁵ times as much, where the first step of Newton's method from 3000 K only gets to
/// 3/4 of that. In the heating from 4 K the tangent of radiation nearly vanishes at the start, and Newton's method from there would jump to
/// `β Δt T_s⁴`, up to 8·10⁷ K.
///
/// Much longer steps would show the rounding of the temperature: with the rate `λ = 4 β T³`, one unit in its last digit changes the heat of a step
/// by `λ Δt ε C T`, which is 2e-11 of `C T` for λ Δt = 10⁵.
#[test]
fn backward_euler_with_steps_of_any_length() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for (start, s) in [(3000.0, 4.0), (4.0, 3000.0), (3000.0, 293.15), (293.15, 3000.0), (4.0, 293.15)] {
        for step in [1e-3, 0.1, 10.0, 1e3] {
            follow(&problem, start, s, step, 5, TimeMethod::BackwardEuler);
        }
        // λ Δt reaches 10⁷: only the temperatures are exact enough here.
        let step = 1e5;
        let flow = |_: f64, t: f64| BETA * (s.powi(4) - t.powi(4));
        let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: 0.0 };
        let expected =
            equation.step(TimeMethod::BackwardEuler, 0.0, step, start).expect("above 0 K")[0].temperature;
        let loads = Radiator::loads(Value::Uniform(s));
        let found = integrate(&problem, start, &loads, &[interval(step, 1)], TimeMethod::BackwardEuler)
            .expect("valid step");
        for value in &found[1].values {
            assert_close(
                *value,
                expected,
                ITERATION * start.max(s),
                &format!("from {start} K in {s} K, {step:e} s"),
            );
        }
    }
}

/// Surroundings that jump while the length of the steps stays the same. What a program keeps from the steps before then belongs to another temperature:
/// from 4 K to 3000 K, the slope of the radiation grows by a factor of 4e8.
#[test]
fn jumps_of_the_surroundings_between_equal_steps() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for (cold, hot) in [(4.0, 3000.0), (4.0, 293.15), (293.15, 3000.0)] {
        for step in [1e-3, 0.1, 10.0, 1e3, 1e5, 1e8] {
            for method in METHODS {
                let case = format!("{method:?}, from {cold} K to {hot} K, steps of {step} s");
                let table = [(0.0, cold), (2.0 * step, cold), (2.0 * step, hot), (4.0 * step, hot)];
                let loads = Radiator::loads(Value::Table(&table));
                let intervals = [interval(2.0 * step, 2), interval(4.0 * step, 2)];
                let found = integrate(&problem, cold, &loads, &intervals, method)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                let flow = |_: f64, t: f64| BETA * (hot.powi(4) - t.powi(4));
                let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: 0.0 };
                let mut expected = cold;
                for (i, output) in found.iter().enumerate() {
                    if i > 2 {
                        let stages = equation.step(method, 0.0, step, expected).expect("above 0 K");
                        expected = stages[stages.len() - 1].temperature;
                    }
                    for value in &output.values {
                        assert_close(*value, expected, ITERATION * hot, &format!("{case}, output {i}"));
                    }
                }
            }
        }
    }
}

/// Steps of a length that was last used when the body was much hotter. Every stage must still be solved to rounding, which the balance of stored and
/// radiated heat shows. The step length takes many values, because the iteration can end too early only if its changes happen to have a certain size.
#[test]
fn steps_of_a_length_used_at_another_temperature() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let mut largest = 0.0_f64;
    for i in 0..100 {
        // `4 β Δt T³` is 0.01 to 1 at 300 K, and 37 times as much at 1000 K.
        let step = 0.1 * 100_f64.powf(f64::from(i) / 100.0);
        let (first, second) = (step, step + 10.0 * (1.0 + 0.1 * f64::from(i % 7)));
        let intervals = [interval(first, 1), interval(second, 20), interval(second + 3.0 * step, 3)];
        let table = [(0.0, 300.0), (second, 300.0), (second, 330.0)];
        let loads = Radiator::loads(Value::Table(&table));
        let found = integrate(&problem, 1000.0, &loads, &intervals, TimeMethod::BackwardEuler)
            .unwrap_or_else(|error| panic!("{step} s: {error}"));
        for output in &found[1..] {
            let missing =
                (output.heat.radiation["skin"] - output.stored).abs() / Radiator::capacity() / 1000.0;
            largest = largest.max(missing);
        }
    }
    println!("largest imbalance {largest:.1e}");
    // Rounding of some hundred operations in each of 24 steps.
    assert!(largest <= 1e-12, "{largest:e}");
}

/// TR-BDF2 when a body is heated, with steps of any length, and when it cools as long as both stages of a step stay above 0 K. This is so for
/// `β Δt T³ < 2.8` in cold surroundings, as the bisection shows.
#[test]
fn tr_bdf2_with_long_steps() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for (start, s) in [(4.0, 3000.0), (293.15, 3000.0), (4.0, 293.15)] {
        for step in [1e-3, 0.1, 10.0, 1e3] {
            follow(&problem, start, s, step, 5, TimeMethod::TrBdf2);
        }
    }
    for step in [1e-3, 1e-2, 0.05, 0.1] {
        follow(&problem, 3000.0, 4.0, step, 5, TimeMethod::TrBdf2);
    }
}

/// The trapezoidal stage of TR-BDF2 extrapolates the heat flow at the start of the step. If the body would lose more heat that way than it has,
/// the equations of the step have no solution above 0 K. That is an error for given steps, not a temperature, while backward Euler and
/// automatic steps have a result.
#[test]
fn steps_that_lead_below_absolute_zero_are_an_error() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let loads = Radiator::loads(Value::Uniform(4.0));
    let flow = |_: f64, t: f64| BETA * (256.0 - t.powi(4));
    let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: 0.0 };
    // Limits: `β Δt T³` = 3, 27, and 2.7e4.
    for step in [3.0 / 27.0, 1.0, 1e3] {
        assert!(equation.step(TimeMethod::TrBdf2, 0.0, step, 3000.0).is_none(), "{step} s");
        let result = integrate(&problem, 3000.0, &loads, &[interval(step, 1)], TimeMethod::TrBdf2);
        assert!(matches!(result, Err(ThermalError::BelowAbsoluteZero { .. })), "{step} s: {result:?}");
        let (outputs, _) =
            adapt(&problem, 3000.0, &loads, &[step], 1.0).unwrap_or_else(|e| panic!("{step} s: {e}"));
        assert!(outputs.iter().all(|o| o.values.iter().all(|&t| (3.9..=3000.0).contains(&t))), "{step} s");
    }
    // The problem remains usable.
    follow(&problem, 3000.0, 4.0, 0.05, 3, TimeMethod::TrBdf2);
}

/// Slow warming after a hot phase with steps of the same length, which are 30 time constants at 20 K and 10⁸ at 3000 K. With the slope of the radiation
/// from then, the temperature would hardly follow. Its changes are then small in every step, which must not count as being solved.
#[test]
fn slow_changes_after_a_hot_phase() {
    const STEP: f64 = 1e6;
    const SLOW: usize = 300;
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let start = 41.0 * STEP;
    let end = start + SLOW as f64 * STEP;
    let table = [(0.0, 3000.0), (STEP, 3000.0), (STEP, 20.0), (start, 20.0), (end, 20.3)];
    let loads = Radiator::loads(Value::Table(&table));
    let intervals = [interval(STEP, 1), interval(start, 20), interval(end, SLOW)];
    let found = integrate(&problem, 3000.0, &loads, &intervals, TimeMethod::BackwardEuler).expect("valid");
    let flow = |time: f64, t: f64| {
        let around: f64 = 20.0 + 0.3 * (time - start) / (end - start);
        BETA * (around.powi(4) - t.powi(4))
    };
    let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: 0.0 };
    let mut expected = found[21].values[0];
    for pair in found[21..].windows(2) {
        let stages =
            equation.step(TimeMethod::BackwardEuler, pair[0].time, STEP, expected).expect("above 0 K");
        expected = stages[0].temperature;
        for value in &pair[1].values {
            assert_close(*value, expected, ITERATION * 20.0, &format!("{} s", pair[1].time));
        }
    }
}

/// While a body cools from 1000 K to 300 K, one factorization serves as long as the slope of the radiation changes by a tenth, which is a change of the temperature by
/// 3 %: ln(1000 / 300) / 0.033 = 36 times, and at least once more than at the start. Automatic steps add a few for their lengths.
#[test]
fn factorizations_serve_many_steps() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let loads = Radiator::loads(Value::Uniform(300.0));
    let (_, statistics) = adapt(&problem, 1000.0, &loads, &[20.0], 1e-4).expect("valid");
    assert!(statistics.accepted > 200, "{statistics:?}");
    assert!((2..=50).contains(&statistics.factorizations), "{statistics:?}");
}

/// A tolerance that is large compared with the temperature lets the error estimate accept steps past 0 K, where shorter ones stay above it.
#[test]
fn automatic_steps_stay_above_absolute_zero_with_any_tolerance() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for start in [10.0, 300.0, 3000.0] {
        for around in [0.1, 4.0] {
            for tolerance in (0..20).map(|i| 10_f64.powf(0.1 + f64::from(i) / 5.0)) {
                for duration in [0.1, 10.0, 1e3] {
                    let case = format!("{start} K, {around} K, tolerance {tolerance} K, {duration} s");
                    let loads = Radiator::loads(Value::Uniform(around));
                    let (outputs, _) = adapt(&problem, start, &loads, &[duration], tolerance)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert!(outputs.iter().all(|o| o.values.iter().all(|&t| t > 0.0)), "{case}");
                }
            }
        }
    }
}

/// A flux that takes more heat than the body has leads to 0 K in finite time: from 300 K at 100 K/s, after about 3 s. There is no state after
/// that, so every method reports an error, and no output has a temperature below 0 K.
#[test]
fn a_body_that_loses_all_heat_is_an_error() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let mut loads = Radiator::loads(Value::Uniform(4.0));
    loads.fluxes.insert("skin".into(), Value::Uniform(-100.0 * Radiator::capacity() / area()));
    let mut lowest = f64::MAX;
    let mut output = |o: &TransientTemperature| lowest = o.values.iter().fold(lowest, |a, &b| a.min(b));
    for method in METHODS {
        let intervals = [interval(10.0, 100)];
        let result = problem.solve(Value::Uniform(300.0), &loads, &intervals, method, &mut output);
        assert!(matches!(result, Err(ThermalError::BelowAbsoluteZero { .. })), "{method:?}: {result:?}");
    }
    let result = problem.solve_adaptive(Value::Uniform(300.0), &loads, &[10.0], 0.1, &mut output);
    // Shorter steps come closer to 0 K, but not past it.
    assert!(
        matches!(result, Err(ThermalError::BelowAbsoluteZero { .. } | ThermalError::StepTooSmall { .. })),
        "{result:?}"
    );
    assert!(lowest > 0.0, "{lowest} K");
    assert!(lowest < 10.0, "the last output at {lowest} K is far from the end");
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

/// Observed order of the error for steps that are halved, from the last pair.
fn order(errors: &[f64]) -> f64 {
    (errors[errors.len() - 2] / errors[errors.len() - 1]).log2()
}

/// Exact cooling and heating curves: the largest error over time decreases with the order of the method, 2 for TR-BDF2 and 1 for backward Euler.
/// In surroundings of 0.01 K, the curve is `(T_0⁻³ + 3 β t)^(-1/3)`.
#[test]
fn exact_curves_with_the_order_of_the_method() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for (start, s) in [(1000.0, 0.01), (1000.0, 300.0), (300.0, 1000.0)] {
        for (method, theory) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
            // The rate at 1000 K is 4 1/s.
            let errors = [40, 80, 160, 320].map(|steps| {
                let loads = Radiator::loads(Value::Uniform(s));
                let found =
                    integrate(&problem, start, &loads, &[interval(2.0, steps)], method).expect("valid loads");
                for output in &found {
                    assert_balance(output, Radiator::capacity() * 1000.0, "cooling");
                }
                let error = |o: &TransientTemperature| (o.values[0] - exact(start, s, o.time)).abs();
                found.iter().map(error).fold(0.0, f64::max) / (start - s).abs()
            });
            let order = order(&errors);
            println!("{method:?}, {start} K in {s} K: {}, order {order:.3}", short(&errors));
            assert!((order - theory).abs() <= 0.15, "{method:?}, {start} K in {s} K: {errors:?}, {order}");
        }
    }
}

/// The body is 0.01 K warmer or colder than its surroundings. The heat radiated is a difference of fourth powers that agree in four digits, and
/// a limit for the iteration that is relative to 293.15 K would be coarse compared with 0.01 K. The change has to keep its relative accuracy.
///
/// The bisection works with the difference `θ = T - T_s` and `T_s⁴ - T⁴ = -θ (2 T_s + θ) (T_s² + (T_s + θ)²)`, which does not cancel. Rounding of
/// absolute temperatures is 6e-14 K, or 6e-12 of the difference.
#[test]
fn small_differences_keep_their_accuracy() {
    const S: f64 = 293.15;
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let flow = |_: f64, theta: f64| -BETA * theta * (2.0 * S + theta) * (S * S + (S + theta).powi(2));
    let equation = Scalar { capacity: 1.0, held: &|_| 0.0, flow: &flow, zero: S };
    for theta in [0.01, -0.01] {
        for method in METHODS {
            let start: f64 = S + theta;
            // The time constant is 9.92 s.
            let intervals = [interval(20.0, 8), interval(60.0, 2)];
            let found = integrate(&problem, start, &Radiator::loads(Value::Uniform(S)), &intervals, method)
                .expect("valid loads");
            let mut expected = start - S;
            for pair in found.windows(2) {
                let step = pair[1].time - pair[0].time;
                let stages = equation.step(method, 0.0, step, expected).expect("above 0 K");
                expected = stages[stages.len() - 1].temperature;
                let case = format!("{method:?}, {theta} K, {} s", pair[1].time);
                for value in &pair[1].values {
                    assert_close(*value - S, expected, ITERATION * theta.abs(), &case);
                }
                let heat = Radiator::capacity() * theta.abs();
                let stored = Radiator::capacity() * (expected - (start - S));
                assert_close(pair[1].stored, stored, ITERATION * heat, &format!("{case}: stored"));
                let radiated = pair[1].heat.radiation["skin"];
                assert_close(radiated, stored, ITERATION * heat, &format!("{case}: radiation"));
                assert_balance(&pair[1], heat, &case);
            }
        }
    }
}

/// Largest ratio of the true error of a step to its estimate that the checks below allow.
///
/// The estimate is the difference from a method of third order, solved once more with the matrix of the step. For `T' = -β T⁴` and errors up to
/// 1e-3 of `T`, the true error is at most 1.05 times this if the matrix is that of the start of the step, and 1.01 times with that of its end
/// (calculated from the formulas of the book with 30 digits). Heating from 4 K gives less than 1.
const MARGIN: f64 = 1.1;

/// Checks every step of an integration with automatic steps against the exact curve through the state at its start, and the result against the
/// exact curve from the initial temperature. `around` gives the constant surroundings in the step that ends at a time.
///
/// Two exact curves never move apart, because radiation increases with the temperature. So the errors of all steps add up at most.
///
/// The steps must not be needlessly small either: half the largest size, and half of that as a reserve that saves factorizations, give an error of
/// 1/64 of the tolerance.
#[track_caller]
fn assert_accurate(
    outputs: &[TransientTemperature],
    around: impl Fn(f64) -> f64,
    tolerance: f64,
    case: &str,
) -> f64 {
    let (mut curve, mut largest, mut total) = (outputs[0].values[0], 0.0_f64, 0.0_f64);
    for (i, pair) in outputs.windows(2).enumerate() {
        let (s, step) = (around(pair[1].time), pair[1].time - pair[0].time);
        let found = pair[1].values[0];
        for value in &pair[1].values {
            assert_close(*value, found, ITERATION * 3000.0, &format!("{case}: uniform"));
        }
        let error = (found - exact(pair[0].values[0], s, step)).abs();
        assert!(
            error <= MARGIN * tolerance,
            "{case}: error {error:e} K in the step of {step} s from {} s",
            pair[0].time
        );
        largest = largest.max(error);
        curve = exact(curve, s, step);
        let sum = MARGIN * tolerance * (i + 1) as f64;
        assert_close(found, curve, sum, &format!("{case}: after {} s", pair[1].time));
        total = total.max((found - curve).abs());
    }
    assert!(largest >= tolerance / 64.0, "{case}: largest error of a step {largest:e} K");
    total
}

/// The surroundings jump from hot to cold and back at the ends of intervals. Each interval is far longer than the first step it allows. In cold
/// surroundings, one step over the whole interval would lead below 0 K.
#[test]
fn automatic_steps_keep_their_error_within_the_tolerance() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let table = [(1.0, 4.0), (1.0, 2000.0), (3.0, 2000.0), (3.0, 293.15), (100.0, 293.15), (100.0, 300.0)];
    let includes = |_: [f64; 3], t: f64| match t {
        t if t <= 1.0 => 4.0,
        t if t <= 3.0 => 2000.0,
        t if t <= 100.0 => 293.15,
        _ => 300.0,
    };
    let around = |end: f64| includes([0.0; 3], end);
    for (value, start) in
        [Value::Table(&table), Value::History(&includes)].into_iter().flat_map(|v| [(v, 3000.0), (v, 4.0)])
    {
        let loads = Radiator::loads(value);
        for tolerance in [1.0, 1e-2] {
            let case = format!("{value:?}, from {start} K, {tolerance} K");
            let (outputs, statistics) = adapt(&problem, start, &loads, &[1.0, 3.0, 100.0, 200.0], tolerance)
                .unwrap_or_else(|error| panic!("{case}: {error}"));
            let total = assert_accurate(&outputs, around, tolerance, &case);
            println!("{case}: error {total:.2e} K, {statistics:?}");
            for output in &outputs {
                assert_balance(output, Radiator::capacity() * 3000.0, &case);
            }
        }
    }
}

/// The error of the cooling curve follows the tolerance as `tolerance^(2/3)`: a step Δt adds an error `∝ Δt³`, and the end needs `1 / Δt` steps. A
/// tolerance 8⁴ = 4096 times smaller makes the error 256 times smaller. Sizes change only by factors of two, so the ratio is
/// uncertain by a factor of 4 (derived in `validation/tests/adaptive.rs`). An error `∝ tolerance` gives 4096, and one of first order at most 64.
#[test]
fn error_of_the_cooling_curve_follows_the_tolerance() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    for (start, s) in [(1000.0, 0.01), (1000.0, 300.0), (300.0, 1000.0)] {
        let errors = [0, 1, 2, 3, 4].map(|i| {
            let tolerance = 0.5 / 8.0_f64.powi(i);
            let case = format!("{start} K in {s} K, {tolerance:.1e} K");
            let (outputs, statistics) =
                adapt(&problem, start, &Radiator::loads(Value::Uniform(s)), &[2.0], tolerance)
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
            let error = assert_accurate(&outputs, |_| s, tolerance, &case);
            println!("{case}: error {error:.2e} K, {statistics:?}");
            error
        });
        let ratio = errors[0] / errors[4];
        assert!((64.0..=1024.0).contains(&ratio), "{start} K in {s} K: {errors:?} K, ratio {ratio}");
    }
}

/// Orbit of 5400 s with 3400 s of sun. Space has 4 K. In the sun, the absorbed flux `q` acts like surroundings with `T⁴ = 4⁴ + q / (ε σ)`, so each part
/// of the orbit has an exact curve. Given once as a flux that jumps, and once as surroundings that jump.
///
/// The exact map from the start of one orbit to the next one contracts. Its fixed point is the start of the periodic course, which the body reaches
/// after a few orbits up to the errors of the steps.
#[test]
fn sun_and_shadow_in_orbit() {
    const ORBIT: f64 = 5400.0;
    const SUN: f64 = 3400.0;
    const ORBITS: usize = 12;
    const TOLERANCE: f64 = 0.01;
    /// Slower than [`Radiator`] by this factor, which gives a time constant of 2500 s at 293 K.
    const SLOWER: f64 = 250.0;
    let warm = 340.0_f64;
    let flux = EMISSIVITY * SIGMA * (warm.powi(4) - 4.0_f64.powi(4));
    let mut radiator = Radiator::new();
    radiator.capacities.insert("body".into(), SLOWER * Radiator::capacity() / VOLUME);
    let problem = radiator.problem();

    // Steps between two values at the start and the end of the sun in each orbit.
    let alternating = |sun: f64, shadow: f64| {
        let mut table = Vec::new();
        for orbit in 0..ORBITS {
            let start = orbit as f64 * ORBIT;
            table.extend([(start, sun), (start + SUN, sun), (start + SUN, shadow), (start + ORBIT, shadow)]);
        }
        table
    };
    let (by_flux, by_surroundings) = (alternating(flux, 0.0), alternating(warm, 4.0));
    let mut sunlit = Radiator::loads(Value::Uniform(4.0));
    sunlit.fluxes.insert("skin".into(), Value::Table(&by_flux));
    let surrounded = Radiator::loads(Value::Table(&by_surroundings));

    let part = |end: f64| if (end - 1e-6) % ORBIT < SUN { warm } else { 4.0 };
    // `exact` belongs to a body that reacts faster.
    let orbit = |t: f64| exact(exact(t, warm, SUN / SLOWER), 4.0, (ORBIT - SUN) / SLOWER);
    let mut periodic = 280.0;
    for _ in 0..100 {
        periodic = orbit(periodic);
    }
    assert_close(orbit(periodic), periodic, 1e-10, "periodic course");
    let hottest = exact(periodic, warm, SUN / SLOWER);
    assert!(hottest - periodic > 20.0, "between {periodic} K and {hottest} K");

    for (loads, case) in [(&sunlit, "flux"), (&surrounded, "surroundings")] {
        let ends = loads.interval_ends(&[ORBITS as f64 * ORBIT]);
        assert_eq!(ends.len(), 2 * ORBITS, "{case}: ends at all jumps, {ends:?}");
        let (outputs, statistics) = adapt(&problem, 293.15, loads, &ends, TOLERANCE)
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        println!("{case}: from {periodic:.3} K to {hottest:.3} K, {statistics:?}");
        // In the time of the faster body.
        let mut scaled = outputs.clone();
        scaled.iter_mut().for_each(|output| output.time /= SLOWER);
        let total = assert_accurate(&scaled, |end| part(end * SLOWER), TOLERANCE, case);
        println!("{case}: largest error {total:.2e} K");
        let at = |time: f64| {
            let found = outputs.iter().find(|o| (o.time - time).abs() < 1e-6);
            found.unwrap_or_else(|| panic!("{case}: no output at {time} s")).values[0]
        };
        // An orbit multiplies differences by about `exp(-5400 / 2500)`, so errors of one orbit count 1.13 times, and those of the start vanish.
        let steps = statistics.accepted.div_ceil(ORBITS);
        let limit = 1.2 * MARGIN * TOLERANCE * steps as f64;
        let last = (ORBITS - 1) as f64 * ORBIT;
        assert_close(at(last), periodic, limit, &format!("{case}: start of the last orbit"));
        assert_close(at(last + SUN), hottest, limit, &format!("{case}: end of the sun"));
        for output in &outputs {
            assert_balance(output, SLOWER * Radiator::capacity() * 340.0, case);
        }
    }
}

/// The body follows `T = 320 + 60 sin(ω t)` exactly in surroundings with `T_s⁴ = T⁴ + T' / β`, a smooth function of time between 251 and 384 K.
///
/// With automatic steps, each step adds an error of at most the tolerance, up to [`MARGIN`]. With equal steps the order is that of the method.
#[test]
fn surroundings_that_change_smoothly() {
    const FREQUENCY: f64 = 0.05;
    const END: f64 = 200.0;
    let course = |t: f64| 320.0 + 60.0 * (FREQUENCY * t).sin();
    let around = |_: [f64; 3], t: f64| {
        let rate = 60.0 * FREQUENCY * (FREQUENCY * t).cos();
        (course(t).powi(4) + rate / BETA).sqrt().sqrt()
    };
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let loads = Radiator::loads(Value::History(&around));
    let error = |outputs: &[TransientTemperature]| {
        let errors = outputs.iter().flat_map(|o| o.values.iter().map(|value| (value - course(o.time)).abs()));
        errors.fold(0.0, f64::max)
    };
    for (method, theory) in [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)] {
        let errors = [50, 100, 200, 400].map(|steps| {
            error(&integrate(&problem, 320.0, &loads, &[interval(END, steps)], method).expect("valid loads"))
        });
        let order = order(&errors);
        println!("{method:?}: {} K, order {order:.3}", short(&errors));
        assert!((order - theory).abs() <= 0.15, "{method:?}: {errors:?}, order {order}");
    }
    for tolerance in [1e-2, 1e-4] {
        let (outputs, statistics) =
            adapt(&problem, 320.0, &loads, &[END], tolerance).expect("smooth surroundings");
        let error = error(&outputs);
        println!("{tolerance} K: error {error:.2e} K, {statistics:?}");
        let sum = MARGIN * tolerance * statistics.accepted as f64;
        assert!(error <= sum, "{tolerance} K: error {error:e} K, {statistics:?}");
        // Not needlessly small steps, as in `assert_accurate`: the errors of steps 4 times as short as possible, which partly cancel over a period.
        assert!(error >= tolerance / 64.0, "{tolerance} K: error {error:e} K, {statistics:?}");
    }
}

/// Surroundings given as a table with a short pulse inside a long interval. The body is in equilibrium before, and steps go only from time to time
/// of a table, so the pulse is not skipped.
///
/// The surroundings rise from 300 K to 900 K within 0.05 s and fall back. With `T_s = 300 + 600 u`, the pulse brings
/// `β 0.1 s (∫ T_s⁴ du - T⁴)` with `∫ T_s⁴ du = (900⁵ - 300⁵) / (5 · 600)`, 18.8 K less what the body radiates in the meantime. That is at most
/// `β (319⁴ - 300⁴) 0.1 s` = 0.23 K, and after the pulse the body returns along the exact curve.
#[test]
fn a_short_pulse_of_the_surroundings_is_not_skipped() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let brought = BETA * 0.1 * ((900.0_f64.powi(5) - 300.0_f64.powi(5)) / 3000.0 - 300.0_f64.powi(4));
    assert_close(brought, 18.8, 0.1, "heat of the pulse");
    for start in [3.0, 700.0, 999.8] {
        let table = [(start, 300.0), (start + 0.05, 900.0), (start + 0.1, 300.0)];
        let loads = Radiator::loads(Value::Table(&table));
        let (outputs, statistics) = adapt(&problem, 300.0, &loads, &[1000.0], 1e-3).expect("a valid table");
        let position = outputs.iter().position(|o| o.time >= start + 0.1).expect("an end after the pulse");
        let after = &outputs[position];
        let latest = exact(300.0 + brought, 300.0, after.time - start - 0.1);
        let earliest = exact(300.0 + brought - 0.23, 300.0, after.time - start - 0.1);
        let sum = MARGIN * 1e-3 * position as f64;
        let found = after.values[0];
        println!("pulse at {start} s: {found:.3} K after {} s, {statistics:?}", after.time);
        assert!((earliest - sum..=latest + sum).contains(&found), "{found} K, not {earliest} to {latest} K");
    }
}

/// Load cases of one problem do not influence each other, also after one that failed.
#[test]
fn load_cases_do_not_influence_each_other() {
    let mesh = one_element();
    let model = ConductionModel {
        conductivities: named([("body", isotropic(120.0))]),
        emissivities: named([("front", 0.9), ("bottom", 0.2)]),
        ..Default::default()
    };
    let capacities = named([("body", 3.6e4)]);
    let new = || {
        TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky).expect("valid model")
    };
    let loads = |front: f64, bottom: f64, source: f64| ThermalLoads {
        surroundings: named([("front", Value::Uniform(front)), ("bottom", Value::Uniform(bottom))]),
        sources: named([("body", Value::Uniform(source))]),
        ..Default::default()
    };
    let cases =
        [(loads(400.0, 300.0, 0.0), 350.0), (loads(1200.0, 900.0, 1e5), 300.0), (loads(4.0, 4.0, 0.0), 80.0)];
    let mut invalid = loads(400.0, 300.0, 0.0);
    invalid.surroundings.insert("front".into(), Value::Table(&[(0.0, 400.0), (3.0, -400.0)]));

    let given = |problem: &TransientConduction<'_>, case: usize, method| {
        let (loads, initial) = &cases[case];
        integrate(problem, *initial, loads, &[interval(50.0, 5)], method).expect("valid loads")
    };
    let automatic = |problem: &TransientConduction<'_>, case: usize| {
        let (loads, initial) = &cases[case];
        adapt(problem, *initial, loads, &[50.0], 0.1).expect("valid loads").0
    };
    let alone = [0, 1, 2].map(|case| {
        let [a, b] = METHODS.map(|method| given(&new(), case, method));
        [a, b, automatic(&new(), case)]
    });
    let end = |case: usize| alone[case][0][5].values[3];
    assert!(end(1) > end(0) + 100.0 && end(2) < end(0) - 100.0, "{} {} {}", end(0), end(1), end(2));

    let problem = new();
    for case in [0, 1, 0, 2, 1, 1, 2, 0] {
        let result = integrate(&problem, 350.0, &invalid, &[interval(50.0, 5)], TimeMethod::TrBdf2);
        assert!(matches!(result, Err(ThermalError::InvalidValue { .. })), "{result:?}");
        let [a, b] = METHODS.map(|method| given(&problem, case, method));
        for (found, expected) in [a, b, automatic(&problem, case)].iter().zip(&alone[case]) {
            assert_eq!(found.len(), expected.len(), "case {case}: steps");
            for (found, expected) in found.iter().zip(expected) {
                assert_close(found.time, expected.time, 0.0, "time");
                for (a, b) in found.values.iter().zip(&expected.values) {
                    assert_close(*a, *b, 1e-12 * b, &format!("case {case}, {} s", found.time));
                }
            }
        }
    }
}

/// Elements 101 and 102 share the face `joint`. `front` and `back` are faces of the first and the second one.
fn two_elements() -> Mesh {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    let data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            surface("bottom", [0, 1, 2]),
            surface("front", [0, 1, 3]),
            surface("back", [1, 2, 4]),
            surface("joint", [1, 2, 3]),
        ],
        node_sets: Vec::new(),
    };
    Mesh::new(data).expect("valid mesh")
}

/// Model that is valid for [`two_elements`], with convection and radiation on `front`.
fn valid_model() -> (ConductionModel, BTreeMap<String, f64>) {
    let model = ConductionModel {
        conductivities: named([("lower", isotropic(2.0)), ("upper", isotropic(8.0))]),
        film_coefficients: named([("front", 5.0)]),
        emissivities: named([("front", 0.5), ("back", 0.9)]),
        prescribed: ["bottom".to_owned()].into(),
        ..Default::default()
    };
    (model, named([("lower", 1000.0), ("upper", 4000.0)]))
}

fn valid_loads() -> ThermalLoads<'static> {
    ThermalLoads {
        temperatures: named([("bottom", Value::Table(&[(0.0, 300.0), (4.0, 340.0)]))]),
        ambient: named([("front", Value::Uniform(290.0))]),
        surroundings: named([("front", Value::Uniform(500.0)), ("back", Value::Uniform(80.0))]),
        ..Default::default()
    }
}

/// Names and values of the model are checked as for steady problems.
#[test]
fn emissivities_are_checked() {
    let mesh = two_elements();
    let error = |name: &str, value: f64| {
        let (mut model, capacities) = valid_model();
        model.emissivities.insert(name.into(), value);
        TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky).err()
    };
    assert_eq!(error("front", 1.0), None);
    for bad in [0.0, -0.5, 1.0 + 1e-12, f64::NAN] {
        let error = error("front", bad);
        assert!(
            matches!(&error, Some(ThermalError::Emissivity { name, .. }) if name == "front"),
            "{bad}: {error:?}"
        );
    }
    assert_eq!(error("joint", 0.5), Some(ThermalError::InternalRadiation("joint".into())));
    let unknown = error("nowhere", 0.5);
    assert!(
        matches!(&unknown, Some(ThermalError::UnknownName { name, .. }) if name == "nowhere"),
        "{unknown:?}"
    );
}

/// Whatever is wrong with the temperature of the surroundings gives the same kind of error as with an ambient temperature: names, tables,
/// jumps inside an interval, and values that become invalid with time.
#[test]
fn surroundings_are_checked_like_ambient_temperatures() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    // Errors for given and for automatic steps with outputs at 2 and 4 s, and the number of outputs.
    let errors = |loads: &ThermalLoads<'_>| {
        let mut outputs = [0; 2];
        let intervals = [interval(2.0, 2), interval(4.0, 2)];
        let start = Value::Uniform(300.0);
        let given = problem.solve(start, loads, &intervals, TimeMethod::TrBdf2, |_| outputs[0] += 1);
        let automatic = problem.solve_adaptive(start, loads, &[2.0, 4.0], 0.1, |_| outputs[1] += 1);
        ([given.err(), automatic.err()], outputs)
    };
    assert_eq!(errors(&valid_loads()).0, [None, None]);

    let late = [f64::NAN, f64::INFINITY, 0.0, -20.0]
        .map(|bad| move |_: [f64; 3], t: f64| if t > 2.5 { bad } else { 300.0 });
    let partly = |x: [f64; 3], t: f64| if t > 2.5 && x[2] > 0.3 { -20.0 } else { 300.0 };
    let mut values = vec![
        // Not in ascending order, empty, not finite, three values at one time.
        (Value::Table(&[(0.0, 300.0), (3.0, 310.0), (1.0, 320.0)]), 0),
        (Value::Table(&[]), 0),
        (Value::Table(&[(0.0, 300.0), (1.0, f64::NAN)]), 0),
        (Value::Table(&[(0.0, f64::INFINITY)]), 0),
        (Value::Table(&[(1.0, 300.0), (1.0, 310.0), (1.0, 320.0)]), 0),
        // A jump inside an interval.
        (Value::Table(&[(1.5, 300.0), (1.5, 320.0)]), 0),
        // Below 0 K from 3 s on.
        (Value::Table(&[(0.0, 300.0), (3.0, 0.0), (4.0, -100.0)]), 1),
        (Value::Uniform(-20.0), 0),
        (Value::Uniform(f64::NAN), 0),
        (Value::History(&partly), 1),
    ];
    values.extend(late.iter().map(|late| (Value::History(late), 1)));
    for (value, fewest) in values {
        let mut surrounded = valid_loads();
        surrounded.surroundings.insert("front".into(), value);
        let mut in_air = valid_loads();
        in_air.ambient.insert("front".into(), value);
        let ((found, outputs), (expected, _)) = (errors(&surrounded), errors(&in_air));
        for (found, expected) in found.iter().zip(&expected) {
            let (Some(found), Some(expected)) = (found, expected) else {
                panic!("{value:?}: {found:?} and {expected:?}")
            };
            assert_eq!(discriminant(found), discriminant(expected), "{value:?}: {found:?} and {expected:?}");
            let (ThermalError::Table { name, .. }
            | ThermalError::Jump { name, .. }
            | ThermalError::InvalidValue { name, .. }) = found
            else {
                panic!("{value:?}: {found:?}")
            };
            assert_eq!(name, "front", "{value:?}");
            // The message tells the quantities apart.
            assert_ne!(found.to_string(), expected.to_string(), "{value:?}");
        }
        assert!(outputs.iter().all(|&n| n >= fewest && (n == 0) == (fewest == 0)), "{value:?}: {outputs:?}");
    }

    let (missing, extra) = ("missing in the load case", "not part of the model");
    let mut without = valid_loads();
    without.surroundings.remove("back");
    let mut more = valid_loads();
    more.surroundings.insert("bottom".into(), Value::Uniform(300.0));
    for (loads, expected) in [(without, ("back", missing)), (more, ("bottom", extra))] {
        let (found, outputs) = errors(&loads);
        assert_eq!(outputs, [0, 0], "{expected:?}");
        for found in found {
            match found {
                Some(ThermalError::Mismatch { name, problem, .. }) => {
                    assert_eq!((name.as_str(), problem), expected);
                }
                other => panic!("{expected:?}: {other:?}"),
            }
        }
    }
}

/// The fourth power of these surroundings is not a number that a computer can hold. That must end in an error, not in a temperature or in endless
/// steps.
#[test]
fn hopeless_surroundings_are_an_error() {
    let radiator = Radiator::new();
    let problem = radiator.problem();
    let loads = Radiator::loads(Value::Uniform(1e100));
    for method in METHODS {
        let result = integrate(&problem, 300.0, &loads, &[interval(1.0, 1)], method);
        assert!(result.is_err(), "{method:?}: {result:?}");
    }
    assert!(adapt(&problem, 300.0, &loads, &[1.0], 1.0).is_err());
}

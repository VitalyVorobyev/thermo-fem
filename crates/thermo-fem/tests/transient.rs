//! Transient conduction on one or two elements: single steps calculated by hand, heat that enters and is stored, loads
//! that depend on time, and invalid input.
//!
//! All cases reduce to a scalar equation, which [`Scalar`] steps with the formulas of the book chapter "Time
//! integration", so the expected values are those of the method and not only close to the exact solution.

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::linsolve::{Analysis, Factorization, LinearSolver, SolveError, SparseCholesky, Structure};
use thermo_fem::material::{Conductivity, HeatCapacity, MaterialError};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, SteadyConduction, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const TOLERANCE: f64 = 1e-10;

const METHODS: [TimeMethod; 2] = [TimeMethod::TrBdf2, TimeMethod::BackwardEuler];

type Pairs = &'static [(f64, f64)];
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
fn assert_close(found: f64, expected: f64, scale: f64, case: &str) {
    assert!((found - expected).abs() <= TOLERANCE * scale, "{case}: {found} instead of {expected}");
}

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn model<const K: usize, const F: usize, const P: usize>(
    conductivities: [(&'static str, f64); K],
    films: [(&'static str, f64); F],
    prescribed: [&'static str; P],
) -> ConductionModel {
    let isotropic = |k| Conductivity::isotropic(k).expect("positive");
    ConductionModel {
        emissivities: BTreeMap::new(),
        conductivities: named(conductivities.map(|(name, k)| (name, isotropic(k)))),
        film_coefficients: named(films),
        prescribed: prescribed.into_iter().map(str::to_owned).collect(),
        conductances: BTreeMap::new(),
        enclosures: BTreeMap::new(),
    }
}

fn interval(end: f64, steps: usize) -> Interval {
    Interval { end, steps }
}

/// Integrates one load case and collects the outputs.
fn integrate(
    problem: &TransientConduction<'_>,
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    intervals: &[Interval],
    method: TimeMethod,
) -> Result<Vec<TransientTemperature>, ThermalError> {
    let mut outputs = Vec::new();
    problem.solve(initial, loads, intervals, method, |output| outputs.push(output.clone()))?;
    Ok(outputs)
}

#[track_caller]
fn assert_times(outputs: &[TransientTemperature], expected: &[f64], case: &str) {
    let times: Vec<_> = outputs.iter().map(|output| output.time).collect();
    let equal = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-12 * b;
    assert!(
        times.len() == expected.len() && times.iter().zip(expected).all(equal),
        "{case}: outputs at {times:?} instead of {expected:?}"
    );
}

/// Sum of all heat entries, which has to be the heat stored.
fn entered(heat: &HeatBalance) -> f64 {
    [&heat.prescribed, &heat.convection, &heat.fluxes, &heat.sources]
        .into_iter()
        .flat_map(|m| m.values())
        .sum()
}

/// `c T' + s' + k T = f` for one temperature `T`. `s` is what the capacity matrix adds from prescribed temperatures.
struct Scalar<'a> {
    capacity: f64,
    conductance: f64,
    load: History<'a>,
    held: History<'a>,
}

/// Time and temperature at which a step evaluates the heat flows, and the duration for which they count.
struct Stage {
    duration: f64,
    time: f64,
    temperature: f64,
}

impl Scalar<'_> {
    /// Stages of the step from `time` with the length `step`. The last one is the end of the step.
    ///
    /// Backward Euler counts the flows at the end for the whole step. The TR-BDF2 formulas of the book count those at
    /// the start and at `t + γ Δt` for `w Δt` each, and those at the end for `d Δt`.
    fn step(&self, method: TimeMethod, time: f64, step: f64, temperature: f64) -> Vec<Stage> {
        let (c, k) = (self.capacity, self.conductance);
        let content = c * temperature + (self.held)(time);
        let end = time + step;
        match method {
            TimeMethod::BackwardEuler => {
                let next = (content - (self.held)(end) + step * (self.load)(end)) / (c + step * k);
                vec![Stage { duration: step, time: end, temperature: next }]
            }
            TimeMethod::TrBdf2 => {
                let (gamma, d, w) = (2.0 - SQRT_2, 1.0 - SQRT_2 / 2.0, SQRT_2 / 4.0);
                let matrix = c + d * step * k;
                let middle = time + gamma * step;
                let flow = (self.load)(time) - k * temperature;
                let load = content - (self.held)(middle) + d * step * (flow + (self.load)(middle));
                let at_middle = load / matrix;
                let flow_at_middle = (self.load)(middle) - k * at_middle;
                let load = content - (self.held)(end)
                    + w * step * (flow + flow_at_middle)
                    + d * step * (self.load)(end);
                vec![
                    Stage { duration: w * step, time, temperature },
                    Stage { duration: w * step, time: middle, temperature: at_middle },
                    Stage { duration: d * step, time: end, temperature: load / matrix },
                ]
            }
            _ => panic!("no formulas for {method:?}"),
        }
    }
}

/// The reference tetrahedron with the volume 1/6 m³. `bottom` is its face at z = 0 (nodes 0, 1, 2), `front` at y = 0
/// (0, 1, 3), `side` at x = 0 (0, 2, 3), each with an area of 1/2 m².
fn one_element() -> Mesh {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    let data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![10, 20, 30, 40],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![surface("bottom", [0, 1, 2]), surface("front", [0, 1, 3]), surface("side", [0, 2, 3])],
        node_sets: Vec::new(),
    };
    Mesh::new(data).expect("valid mesh")
}

/// Two elements with a common face, `lower` with a volume of 1/6 m³ and `upper` with 1/3 m³. The node set `all` holds
/// every node.
fn two_elements() -> Mesh {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    let data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![surface("bottom", [0, 1, 2]), surface("front", [0, 1, 3]), surface("side", [0, 2, 3])],
        node_sets: vec![("all".into(), vec![0, 1, 2, 3, 4])],
    };
    Mesh::new(data).expect("valid mesh")
}

/// Model of [`one_element`] with one free node, number 3, and round matrices.
///
/// The conduction matrix is `k / 6 [3 -1 -1 -1; -1 1 0 0; -1 0 1 0; -1 0 0 1]` with k = 12 W/(m K). Convection on
/// `front` with h = 24 W/(m² K) adds `[2 1 1; 1 2 1; 1 1 2]` W/K for nodes 0, 1, 3 and the load `4 T_∞`. The capacity
/// matrix `ρ c V / 20 (1 + δ_ij)` is `1 + δ_ij` J/K with ρ c = 120 J/(m³ K). A flux q on `side` brings q / 6 to each of
/// its nodes, and a source Q brings Q / 24 to every node. The equation of node 3 is therefore
///
/// ```text
/// 2 T₃' + (T₀ + T₁ + T₂)' + 4 T₃ = q / 6 + Q / 24 + 4 T_∞ + T₀ - T₁ .
/// ```
fn one_free_node() -> (ConductionModel, BTreeMap<String, f64>) {
    (model([("body", 12.0)], [("front", 24.0)], ["bottom"]), named([("body", 120.0)]))
}

/// One step with constant loads, calculated by hand. From 290 K, the bottom jumps to 300, 310, 320 K at nodes 0, 1, 2.
/// With q = 60, Q = 240 and T_∞ = 350, node 3 follows `2 T₃' + 4 T₃ = 1410`, whose steady state is 352.5 K.
///
/// Backward Euler with Δt = 1/2 s: `(2 + 2) T₃ = 2 · 290 + 1410 / 2`, so T₃ = 321.25 K.
///
/// TR-BDF2 with Δt = 1 / γ = 1 + √2/2 s, so that `d Δt = 1/2` and `w Δt = (1 + √2) / 4`:
///
/// ```text
/// (2 + 2) T_γ = 2 · 290 + (250 + 1410) / 2,                             so T_γ = 352.5 K without any heat flow left,
/// (2 + 2) T₃  = 2 · 290 + (1 + √2) / 4 · (250 + 0) + 1410 / 2,          so T₃ = 321.25 + 15.625 (1 + √2) K.
/// ```
///
/// The jump of the bottom brings `Σ C ΔT = 5 (10 + 20 + 30) = 300` J at time 0, and the body has stored
/// `5 (10 + 20 + 30 + T₃ - 290)` J in the end. Flux and source bring 30 W and 40 W.
#[test]
fn one_step_by_hand() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let bottom = |[x, y, _]: [f64; 3]| 300.0 + 10.0 * x + 20.0 * y;
    let loads = ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::Function(&bottom))]),
        ambient: named([("front", Value::Uniform(350.0))]),
        fluxes: named([("side", Value::Uniform(60.0))]),
        sources: named([("body", Value::Uniform(240.0))]),
    };
    // Convection brings 24 · 1/2 · (350 - (300 + 310 + T₃) / 3) = 1760 - 4 T₃ W.
    let convection = |t: f64| 1760.0 - 4.0 * t;
    let by_trapezoid = 0.25 * (1.0 + SQRT_2);
    let after_tr_bdf2 = 321.25 + 15.625 * (1.0 + SQRT_2);
    let cases = [
        (TimeMethod::BackwardEuler, 0.5, 321.25, 0.5 * convection(321.25)),
        (
            TimeMethod::TrBdf2,
            1.0 + 0.5 * SQRT_2,
            after_tr_bdf2,
            by_trapezoid * (convection(290.0) + convection(352.5)) + 0.5 * convection(after_tr_bdf2),
        ),
    ];
    for (method, end, expected, by_convection) in cases {
        let case = format!("{method:?}");
        let found = integrate(&problem, Value::Uniform(290.0), &loads, &[interval(end, 1)], method)
            .expect("valid problem");
        assert_times(&found, &[0.0, end], &case);
        for (output, temperature) in found.iter().zip([290.0, expected]) {
            for (value, expected) in output.values.iter().zip([300.0, 310.0, 320.0, temperature]) {
                assert_close(*value, expected, 350.0, &case);
            }
        }
        let start = &found[0];
        assert_close(start.stored, 300.0, 300.0, &format!("{case}: stored by the jump"));
        assert_close(start.heat.prescribed["bottom"], 300.0, 300.0, &format!("{case}: heat of the jump"));
        assert_close(entered(&start.heat), 300.0, 300.0, &format!("{case}: all heat at the start"));

        let last = &found[1];
        let stored = 5.0 * (60.0 + expected - 290.0);
        let (by_flux, by_source) = (30.0 * end, 40.0 * end);
        let by_bottom = stored - by_flux - by_source - by_convection;
        assert_close(last.stored, stored, 1000.0, &format!("{case}: stored"));
        for (flows, name, expected) in [
            (&last.heat.prescribed, "bottom", by_bottom),
            (&last.heat.convection, "front", by_convection),
            (&last.heat.fluxes, "side", by_flux),
            (&last.heat.sources, "body", by_source),
        ] {
            assert_eq!(flows.keys().collect::<Vec<_>>(), [name], "{case}");
            assert_close(flows[name], expected, 1000.0, &format!("{case}: heat through {name}"));
        }
    }
}

/// The same body with loads that all depend on time and jump at 1 s, over two intervals with different steps.
///
/// The bottom has `T = 300 + 10 x + 20 y + r (1 + x + 2 y)`, where the rise `r` is 6 t² K up to 1 s and
/// 15 + 10 (t - 1) K later. So `T₀ + T₁ + T₂ = 930 + 6 r` and `T₀ - T₁ = -10 - r`. The jump by 9 K brings
/// `5 · 6 · 9 = 270` J at once, which show in the output after the next step, and leaves node 3 as it is.
#[test]
fn loads_that_depend_on_time() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");

    let rise = |t: f64| if t <= 1.0 { 6.0 * t * t } else { 15.0 + 10.0 * (t - 1.0) };
    let bottom =
        move |[x, y, _]: [f64; 3], t: f64| 300.0 + 10.0 * x + 20.0 * y + rise(t) * (1.0 + x + 2.0 * y);
    let flux = |_: [f64; 3], t: f64| 60.0 * t.cos();
    let loads = ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::History(&bottom))]),
        ambient: named([("front", Value::Table(&[(0.0, 350.0), (1.0, 360.0), (1.0, 340.0), (5.0, 380.0)]))]),
        fluxes: named([("side", Value::History(&flux))]),
        sources: named([("body", Value::Table(&[(0.5, 240.0), (1.5, 480.0)]))]),
    };
    let intervals = [interval(1.0, 2), interval(1.9, 3)];
    // The same functions written out for each interval, so that nothing depends on the side of the jump.
    type Loads<'a> = [History<'a>; 2];
    let by_interval: [Loads<'_>; 2] = [
        [&|t| 6.0 * t * t, &|t| 350.0 + 10.0 * t],
        [&|t| 15.0 + 10.0 * (t - 1.0), &|t| 340.0 + 10.0 * (t - 1.0)],
    ];
    let source = |t: f64| 240.0 + 240.0 * (t - 0.5).clamp(0.0, 1.0);

    for method in METHODS {
        let found =
            integrate(&problem, Value::Uniform(290.0), &loads, &intervals, method).expect("valid loads");
        assert_times(&found, &[0.0, 0.5, 1.0, 1.3, 1.6, 1.9], &format!("{method:?}"));
        let mut outputs = found.iter();
        let (mut start, mut free) = (0.0, 290.0);
        // Heat through `front`, `side` and `body`.
        let mut heat = [0.0; 3];
        let mut check = |time: f64, rise: f64, free: f64, heat: [f64; 3]| {
            let output = outputs.next().expect("one output per step");
            let case = format!("{method:?} at {time:.1} s");
            let held = [300.0 + rise, 310.0 + 2.0 * rise, 320.0 + 3.0 * rise];
            for (value, expected) in output.values.iter().zip([held[0], held[1], held[2], free]) {
                assert_close(*value, expected, 400.0, &case);
            }
            let stored = 5.0 * (held.iter().sum::<f64>() + free - 4.0 * 290.0);
            assert_close(output.stored, stored, 2000.0, &format!("{case}: stored"));
            assert_close(entered(&output.heat), stored, 2000.0, &format!("{case}: all heat"));
            assert_close(output.heat.convection["front"], heat[0], 2000.0, &format!("{case}: convection"));
            assert_close(output.heat.fluxes["side"], heat[1], 2000.0, &format!("{case}: flux"));
            assert_close(output.heat.sources["body"], heat[2], 2000.0, &format!("{case}: source"));
        };
        check(0.0, 0.0, free, heat);
        for ([rise, ambient], Interval { end, steps }) in by_interval.into_iter().zip(intervals) {
            let equation = Scalar {
                capacity: 2.0,
                conductance: 4.0,
                load: &|t| 10.0 * t.cos() + source(t) / 24.0 + 4.0 * ambient(t) - 10.0 - rise(t),
                held: &|t| 930.0 + 6.0 * rise(t),
            };
            let step = (end - start) / steps as f64;
            for i in 0..steps {
                let time = start + i as f64 * step;
                let stages = equation.step(method, time, step, free);
                for Stage { duration, time, temperature } in &stages {
                    let mean = (610.0 + 3.0 * rise(*time) + temperature) / 3.0;
                    heat[0] += duration * 12.0 * (ambient(*time) - mean);
                    heat[1] += duration * 30.0 * time.cos();
                    heat[2] += duration * source(*time) / 6.0;
                }
                free = stages[stages.len() - 1].temperature;
                check(time + step, rise(time + step), free, heat);
            }
            start = end;
        }
    }
}

/// An insulated body of two materials, each with a source in proportion to its heat capacity, `Q = ρ c t²` K/s: it warms
/// uniformly at the rate t², whatever the conductivities. No temperature is prescribed and nothing convects, which a
/// steady problem would refuse.
///
/// A step of 2 s from 0 gives a rise of `2 · 2² = 8` K with backward Euler, and with TR-BDF2
/// `Δt³ (w γ² + d) = 8 (√2 - 1)` K. The exact rise of 8/3 K would need an order of 3.
#[test]
fn insulated_body_warms_by_its_sources() {
    let mesh = two_elements();
    let model = model([("lower", 2.0), ("upper", 8.0)], [], []);
    let capacities = named([("lower", 100.0), ("upper", 400.0)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("no support needed");
    let lower = |_: [f64; 3], t: f64| 100.0 * t * t;
    let upper = |_: [f64; 3], t: f64| 400.0 * t * t;
    let loads = ThermalLoads {
        sources: named([("lower", Value::History(&lower)), ("upper", Value::History(&upper))]),
        ..Default::default()
    };
    for (method, rise) in [(TimeMethod::BackwardEuler, 8.0), (TimeMethod::TrBdf2, 8.0 * (SQRT_2 - 1.0))] {
        let case = format!("{method:?}");
        let found = integrate(&problem, Value::Uniform(300.0), &loads, &[interval(2.0, 1)], method)
            .expect("valid problem");
        assert_times(&found, &[0.0, 2.0], &case);
        for (output, rise) in found.iter().zip([0.0, rise]) {
            for value in &output.values {
                assert_close(*value, 300.0 + rise, 300.0, &case);
            }
            // 100/6 and 400/3 J/K.
            let expected = [100.0 / 6.0 * rise, 400.0 / 3.0 * rise];
            assert_close(output.heat.sources["lower"], expected[0], 1200.0, &format!("{case}: lower"));
            assert_close(output.heat.sources["upper"], expected[1], 1200.0, &format!("{case}: upper"));
            assert_close(output.stored, 150.0 * rise, 1200.0, &format!("{case}: stored"));
            assert_close(entered(&output.heat), 150.0 * rise, 1200.0, &format!("{case}: all heat"));
        }
    }
}

/// Regular tetrahedron with convection on all faces and a source. Its symmetry makes the four nodes equal, so the
/// temperature stays uniform for any conductivity and follows
///
/// ```text
/// ρ c V T' = h A (T_∞ - T) + Q V .
/// ```
///
/// The corners (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1) give V = 8/3 m³ and A = 8 √3 m². With ρ c = 3 and
/// h = 1 / (2 √3), the equation is `8 T' = 4 (T_∞ - T) + 8/3 Q`.
///
/// Both loads are tables that jump at 4 s, the end of the first interval. The ambient temperature is constant before 1 s
/// and after 6 s. The source changes only in the jump.
#[test]
fn uniform_body_with_tables() {
    let data = MeshData {
        nodes: vec![[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
        node_tags: vec![1, 2, 3, 4],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![("skin".into(), Triangles::Tri3(vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]))],
        node_sets: Vec::new(),
    };
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = model([("body", 7.0)], [("skin", 0.5 / 3.0_f64.sqrt())], []);
    let capacities = named([("body", 3.0)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let ambient: Pairs = &[(1.0, 300.0), (3.0, 340.0), (4.0, 360.0), (4.0, 310.0), (6.0, 330.0)];
    let loads = ThermalLoads {
        ambient: named([("skin", Value::Table(ambient))]),
        sources: named([("body", Value::Table(&[(4.0, 12.0), (4.0, -6.0)]))]),
        ..Default::default()
    };
    let intervals = [interval(4.0, 4), interval(10.0, 3)];
    let ambient: [History<'_>; 2] =
        [&|t| if t < 3.0 { 300.0 + 20.0 * (t - 1.0).max(0.0) } else { 340.0 + 20.0 * (t - 3.0) }, &|t| {
            310.0 + 10.0 * (t - 4.0).min(2.0)
        }];
    for method in METHODS {
        let found =
            integrate(&problem, Value::Uniform(300.0), &loads, &intervals, method).expect("valid loads");
        assert_times(&found, &[0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0], &format!("{method:?}"));
        if method == TimeMethod::BackwardEuler {
            // By hand: 8 (T - 300) = 4 (300 - T) + 32.
            assert_close(found[1].values[0], 300.0 + 32.0 / 12.0, 300.0, "first step");
        }
        let mut outputs = found.iter();
        let (mut start, mut temperature, mut convected, mut released) = (0.0, 300.0, 0.0, 0.0);
        let mut check = |time: f64, temperature: f64, convected: f64, released: f64| {
            let output = outputs.next().expect("one output per step");
            let case = format!("{method:?} at {time} s");
            for value in &output.values {
                assert_close(*value, temperature, 300.0, &case);
            }
            assert_close(output.heat.convection["skin"], convected, 500.0, &format!("{case}: convection"));
            assert_close(output.heat.sources["body"], released, 500.0, &format!("{case}: source"));
            assert_close(output.stored, 8.0 * (temperature - 300.0), 500.0, &format!("{case}: stored"));
        };
        check(0.0, temperature, convected, released);
        for ((ambient, source), Interval { end, steps }) in
            ambient.into_iter().zip([12.0, -6.0]).zip(intervals)
        {
            let release = 8.0 / 3.0 * source;
            let equation = Scalar {
                capacity: 8.0,
                conductance: 4.0,
                load: &|t| 4.0 * ambient(t) + release,
                held: &|_| 0.0,
            };
            let step = (end - start) / steps as f64;
            for i in 0..steps {
                let time = start + i as f64 * step;
                let stages = equation.step(method, time, step, temperature);
                for stage in &stages {
                    convected += stage.duration * 4.0 * (ambient(stage.time) - stage.temperature);
                    released += stage.duration * release;
                }
                temperature = stages[stages.len() - 1].temperature;
                check(time + step, temperature, convected, released);
            }
            start = end;
        }
    }
}

/// With every temperature prescribed, the body follows the table exactly: linear between the pairs, the value before the
/// jump at the end of the interval, and constant after the last pair. All heat comes with the temperature,
/// `100/6 + 400/3 = 150` J/K. Before time 0 the body had 290 K.
#[test]
fn prescribed_temperature_follows_its_table() {
    let mesh = two_elements();
    let model = model([("lower", 2.0), ("upper", 8.0)], [], ["all"]);
    let capacities = named([("lower", 100.0), ("upper", 400.0)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let table: Pairs = &[(0.0, 310.0), (2.0, 330.0), (2.0, 300.0), (3.0, 320.0)];
    let loads = ThermalLoads { temperatures: named([("all", Value::Table(table))]), ..Default::default() };
    for method in METHODS {
        let intervals = [interval(2.0, 2), interval(4.0, 4)];
        let found =
            integrate(&problem, Value::Uniform(290.0), &loads, &intervals, method).expect("valid loads");
        assert_times(&found, &[0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0], &format!("{method:?}"));
        for (output, expected) in found.iter().zip([310.0, 320.0, 330.0, 310.0, 320.0, 320.0, 320.0]) {
            let case = format!("{method:?} at {} s", output.time);
            for value in &output.values {
                assert_close(*value, expected, 330.0, &case);
            }
            let heat = 150.0 * (expected - 290.0);
            assert_close(output.stored, heat, 6000.0, &format!("{case}: stored"));
            assert_close(output.heat.prescribed["all"], heat, 6000.0, &format!("{case}: heat"));
        }
    }
}

/// Model, capacities and loads that are valid for [`two_elements`], with something in every group.
fn valid_model() -> (ConductionModel, BTreeMap<String, f64>) {
    (
        model([("lower", 2.0), ("upper", 8.0)], [("front", 5.0)], ["bottom"]),
        named([("lower", 100.0), ("upper", 400.0)]),
    )
}

fn valid_loads() -> ThermalLoads<'static> {
    ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::Table(&[(0.0, 300.0), (4.0, 340.0)]))]),
        ambient: named([("front", Value::Uniform(290.0))]),
        fluxes: named([("side", Value::Table(&[(1.0, 0.0), (3.0, 500.0)]))]),
        sources: named([("upper", Value::Uniform(200.0))]),
    }
}

#[track_caller]
fn assert_same(found: &[TransientTemperature], expected: &[TransientTemperature], case: &str) {
    let times: Vec<_> = expected.iter().map(|output| output.time).collect();
    assert_times(found, &times, case);
    for (found, expected) in found.iter().zip(expected) {
        let case = format!("{case} at {} s", expected.time);
        for (a, b) in found.values.iter().zip(&expected.values) {
            assert_close(*a, *b, 300.0, &case);
        }
        // Heat for a change by 300 K of the 150 J/K.
        assert_close(found.stored, expected.stored, 45_000.0, &format!("{case}: stored"));
        for (a, b) in [
            (&found.heat.prescribed, &expected.heat.prescribed),
            (&found.heat.convection, &expected.heat.convection),
            (&found.heat.fluxes, &expected.heat.fluxes),
            (&found.heat.sources, &expected.heat.sources),
        ] {
            assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>(), "{case}");
            for (name, value) in a {
                assert_close(*value, b[name], 45_000.0, &format!("{case}: {name}"));
            }
        }
    }
}

/// Where an interval ends does not matter as long as the steps are the same, and load cases of one problem do not
/// influence each other.
#[test]
fn intervals_and_load_cases_are_independent() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let initial = |x: [f64; 3]| 295.0 + 10.0 * x[2];
    let solve = |loads: &ThermalLoads<'_>, intervals: &[Interval], method| {
        integrate(&problem, Value::Function(&initial), loads, intervals, method).expect("valid loads")
    };
    let whole = [interval(5.0, 10)];
    let mut other = valid_loads();
    other.sources.insert("upper".into(), Value::Uniform(-900.0));
    for method in METHODS {
        let first = solve(&valid_loads(), &whole, method);
        assert_times(&first, &std::array::from_fn::<_, 11, _>(|i| 0.5 * i as f64), &format!("{method:?}"));
        let last = &first[10];
        assert!(
            (last.values[4] - 305.0).abs() > 1.0,
            "{method:?}: the temperature changes, {:?}",
            last.values
        );

        let divided = solve(&valid_loads(), &[interval(2.0, 4), interval(5.0, 6)], method);
        assert_same(&divided, &first, &format!("{method:?}, divided"));

        let cooled = solve(&other, &whole, method);
        assert!(cooled[10].values[4] < last.values[4] - 1.0, "{method:?}: the source has no effect");
        assert_same(&solve(&valid_loads(), &whole, method), &first, &format!("{method:?}, repeated"));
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

/// Ten steps of 2, 1 and again 2 s need two matrices, and both have the same pattern. All step sizes are exact in
/// binary.
#[test]
fn each_step_size_is_factorized_once() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    for method in METHODS {
        let solver = Counting::default();
        let problem =
            TransientConduction::new(&mesh, &model, &constant(&capacities), &solver).expect("valid model");
        let intervals = [interval(8.0, 4), interval(12.0, 4), interval(16.0, 2)];
        let found = integrate(&problem, Value::Uniform(300.0), &valid_loads(), &intervals, method)
            .expect("valid loads");
        assert_eq!(found.len(), 11, "{method:?}: outputs");
        let counts = [&solver.analyses, &*solver.factorizations].map(|c| c.load(Ordering::Relaxed));
        assert_eq!(counts, [1, 2], "{method:?}: analyses and factorizations");
    }
}

fn model_error(mesh: &Mesh, model: &ConductionModel, capacities: &BTreeMap<String, f64>) -> ThermalError {
    match TransientConduction::new(mesh, model, &constant(capacities), &SparseCholesky) {
        Ok(_) => panic!("accepted {model:?} with the capacities {capacities:?}"),
        Err(error) => error,
    }
}

#[test]
fn heat_capacities_are_checked() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let mut missing = capacities.clone();
    missing.remove("upper");
    assert_eq!(model_error(&mesh, &model, &missing), ThermalError::Capacity("upper".into()));
    for bad in [0.0, -400.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(HeatCapacity::constant(bad), Err(MaterialError::NotPositive { .. })), "{bad}");
    }
    let mut unknown = capacities.clone();
    unknown.insert("nowhere".into(), 100.0);
    let error = model_error(&mesh, &model, &unknown);
    assert!(matches!(&error, ThermalError::UnknownName { name, .. } if name == "nowhere"), "{error:?}");
}

/// The rest of the model is checked as for a steady problem, except that it needs no support.
#[test]
fn names_are_checked() {
    let mesh = two_elements();
    let (valid, capacities) = valid_model();
    let mut model = valid.clone();
    model.conductivities.remove("lower");
    let error = model_error(&mesh, &model, &capacities);
    assert_eq!(error, ThermalError::MissingConductivity("lower".into()));
    let mut model = valid.clone();
    model.prescribed.insert("nowhere".into());
    let error = model_error(&mesh, &model, &capacities);
    assert!(matches!(&error, ThermalError::UnknownName { name, .. } if name == "nowhere"), "{error:?}");

    let problem = TransientConduction::new(&mesh, &valid, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let solve = |loads: &ThermalLoads<'_>| {
        integrate(&problem, Value::Uniform(300.0), loads, &[interval(4.0, 2)], TimeMethod::TrBdf2)
    };
    for (missing, name) in [(QUANTITIES[0], "bottom"), (QUANTITIES[1], "front")] {
        let mut loads = valid_loads();
        (missing.0)(&mut loads).clear();
        let result = solve(&loads);
        assert!(
            matches!(&result, Err(ThermalError::Mismatch { name: found, .. }) if found == name),
            "no value for {name}: {result:?}"
        );
    }
    for (extra, name) in [(QUANTITIES[2], "nowhere"), (QUANTITIES[3], "bottom")] {
        let mut loads = valid_loads();
        (extra.0)(&mut loads).insert(name.into(), Value::Uniform(1.0));
        let result = solve(&loads);
        assert!(
            matches!(&result, Err(ThermalError::UnknownName { name: found, .. }) if found == name),
            "a value for {name}: {result:?}"
        );
    }
}

/// Every interval ends later than it starts and has a step. The number in the error tells the intervals apart.
#[test]
fn intervals_are_checked() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let error = |intervals: &[Interval]| match integrate(
        &problem,
        Value::Uniform(300.0),
        &valid_loads(),
        intervals,
        TimeMethod::TrBdf2,
    ) {
        Err(ThermalError::Interval(number)) => number,
        other => panic!("{intervals:?}: {other:?}"),
    };
    // Counted from zero or from one.
    let first = error(&[interval(0.0, 1), interval(4.0, 2)]);
    assert!(first <= 1, "{first}");
    for bad in [interval(-1.0, 1), interval(2.0, 0), interval(f64::NAN, 1), interval(f64::INFINITY, 1)] {
        assert_eq!(error(&[bad, interval(4.0, 2)]), first, "{bad:?}");
        assert_eq!(error(&[interval(3.0, 2), bad, interval(4.0, 2)]), first + 1, "{bad:?}");
    }
    for bad in [interval(3.0, 1), interval(2.5, 1)] {
        assert_eq!(error(&[interval(3.0, 2), bad]), first + 1, "{bad:?}");
    }
}

type Quantity = for<'a, 'b> fn(&'b mut ThermalLoads<'a>) -> &'b mut BTreeMap<String, Value<'a>>;
/// The four groups of a load case, each with a name that [`valid_loads`] contains.
const QUANTITIES: [(Quantity, &str); 4] = [
    (|l| &mut l.temperatures, "bottom"),
    (|l| &mut l.ambient, "front"),
    (|l| &mut l.fluxes, "side"),
    (|l| &mut l.sources, "upper"),
];

/// Result for the valid load case with one value replaced, over the intervals 0 to 2 s and 2 to 4 s.
fn with_value(
    quantity: Quantity,
    name: &str,
    value: Value<'_>,
) -> Result<Vec<TransientTemperature>, ThermalError> {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let mut loads = valid_loads();
    quantity(&mut loads).insert(name.into(), value);
    let intervals = [interval(2.0, 2), interval(4.0, 2)];
    integrate(&problem, Value::Uniform(300.0), &loads, &intervals, TimeMethod::TrBdf2)
}

#[test]
fn tables_are_checked() {
    let bad: [Pairs; 6] = [
        &[(1.0, 300.0), (1.0, 310.0), (1.0, 320.0)],
        &[],
        &[(0.0, 300.0), (3.0, 310.0), (1.0, 320.0)],
        &[(0.0, 300.0), (1.0, f64::NAN)],
        &[(0.0, 300.0), (f64::NAN, 310.0)],
        &[(0.0, f64::INFINITY)],
    ];
    for (quantity, name) in QUANTITIES {
        for table in bad {
            match with_value(quantity, name, Value::Table(table)) {
                Err(ThermalError::Table { name: found, .. }) => assert_eq!(found, name),
                other => panic!("{name}, {table:?}: {other:?}"),
            }
        }
    }
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    for table in bad {
        let mut outputs = 0;
        let intervals = [interval(1.0, 1)];
        let result =
            problem
                .solve(Value::Table(table), &valid_loads(), &intervals, TimeMethod::TrBdf2, |_| outputs += 1);
        assert!(matches!(result, Err(ThermalError::Table { .. })), "initial {table:?}: {result:?}");
        assert_eq!(outputs, 0, "initial {table:?}");
    }
}

/// A step across a jump would smear it, so jumps have to be where an interval ends. A change of slope needs nothing.
#[test]
fn tables_jump_only_between_intervals() {
    for (quantity, name) in QUANTITIES {
        for time in [1.0, 1.5, 3.0] {
            let table = [(0.0, 300.0), (time, 310.0), (time, 320.0), (4.0, 330.0)];
            match with_value(quantity, name, Value::Table(&table)) {
                Err(ThermalError::Jump { name: found, time: at, .. }) => {
                    assert_eq!((found.as_str(), at), (name, time));
                }
                other => panic!("{name}, jump at {time} s: {other:?}"),
            }
        }
        let table = [(0.0, 300.0), (1.5, 310.0), (2.0, 310.0), (2.0, 320.0), (3.3, 330.0)];
        match with_value(quantity, name, Value::Table(&table)) {
            Ok(outputs) => assert_eq!(outputs.len(), 5, "{name}: outputs"),
            Err(error) => panic!("{name}: {error}"),
        }
    }
}

/// Values that turn invalid only after some time are found, and a temperature of zero or less counts as one.
#[test]
fn values_are_checked_at_all_times() {
    for (index, (quantity, name)) in QUANTITIES.into_iter().enumerate() {
        for bad in [f64::NAN, f64::INFINITY, -5.0] {
            let late = move |_: [f64; 3], t: f64| if t > 2.5 { bad } else { 300.0 };
            let result = with_value(quantity, name, Value::History(&late));
            if bad == -5.0 && index >= 2 {
                assert!(result.is_ok_and(|outputs| outputs.len() == 5), "{name}: heat may leave the body");
                continue;
            }
            match result {
                Err(ThermalError::InvalidValue { name: found, value, .. }) => {
                    assert_eq!((found.as_str(), value.to_bits()), (name, bad.to_bits()));
                }
                other => panic!("{name} = {bad}: {other:?}"),
            }
        }
        if index < 2 {
            let result = with_value(quantity, name, Value::Table(&[(0.0, 300.0), (3.0, -5.0)]));
            assert!(
                matches!(&result, Err(ThermalError::InvalidValue { name: found, .. }) if found == name),
                "{name}: {result:?}"
            );
        }
    }

    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    for bad in [f64::NAN, f64::INFINITY, 0.0, -20.0] {
        let result =
            integrate(&problem, Value::Uniform(bad), &valid_loads(), &[interval(4.0, 2)], TimeMethod::TrBdf2);
        match result {
            Err(ThermalError::InvalidValue { value, .. }) => assert_eq!(value.to_bits(), bad.to_bits()),
            other => panic!("initial temperature {bad}: {other:?}"),
        }
    }
}

/// A steady problem has no time at which to evaluate a table or a history, not even a constant one.
#[test]
fn steady_problems_refuse_values_that_depend_on_time() {
    let mesh = two_elements();
    let (model, _) = valid_model();
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let steady = ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(290.0))]),
        fluxes: named([("side", Value::Uniform(10.0))]),
        sources: named([("upper", Value::Uniform(20.0))]),
    };
    assert!(problem.solve(&steady).is_ok());
    let constant = |_: [f64; 3], _: f64| 300.0;
    for (quantity, name) in QUANTITIES {
        for value in [Value::Table(&[(0.0, 300.0)]), Value::History(&constant)] {
            let mut loads = steady.clone();
            quantity(&mut loads).insert(name.into(), value);
            match problem.solve(&loads) {
                Err(ThermalError::TimeDependent { name: found, .. }) => assert_eq!(found, name),
                other => panic!("{name} = {value:?}: {other:?}"),
            }
        }
    }
}

/// Insulated element with ρ c = 1 J/(m³ K), whose uniform temperature changes only through its source.
fn insulated(source: Value<'_>, initial: Value<'_>, intervals: &[Interval]) -> Vec<TransientTemperature> {
    let mesh = one_element();
    let region = mesh.regions()[0].name().to_owned();
    let mut model = ConductionModel::default();
    model.conductivities.insert(region.clone(), Conductivity::isotropic(1.0).expect("positive"));
    let problem = TransientConduction::new(
        &mesh,
        &model,
        &constant(&BTreeMap::from([(region.clone(), 1.0)])),
        &SparseCholesky,
    )
    .expect("valid model");
    let mut loads = ThermalLoads::default();
    loads.sources.insert(region, source);
    integrate(&problem, initial, &loads, intervals, TimeMethod::TrBdf2).expect("valid loads")
}

#[test]
fn jumps_outside_the_intervals_are_allowed() {
    // 1 W/m³ before time 0 and after the end, 2 W/m³ in between.
    let source =
        [(-1.0, 9.0), (-1.0, 1.0), (0.0, 1.0), (0.0, 2.0), (3.0, 2.0), (3.0, 1.0), (4.0, 1.0), (4.0, 9.0)];
    let outputs = insulated(Value::Table(&source), Value::Uniform(300.0), &[interval(3.0, 2)]);
    assert_times(&outputs, &[0.0, 1.5, 3.0], "jumps outside");
    for value in &outputs[2].values {
        assert_close(*value, 306.0, 300.0, "2 K/s for 3 s");
    }
}

#[test]
fn the_initial_temperature_is_that_of_time_zero() {
    let table = [(-1.0, 290.0), (0.0, 300.0), (0.0, 400.0)];
    let history = |_: [f64; 3], t: f64| if t <= 0.0 { 300.0 } else { 400.0 };
    for initial in [Value::Table(&table), Value::History(&history)] {
        // Without intervals, only the initial state is reported.
        let outputs = insulated(Value::Uniform(0.0), initial, &[]);
        assert_times(&outputs, &[0.0], "no intervals");
        assert_eq!(outputs[0].values, [300.0; 4], "{initial:?}");
    }
}

#[test]
fn step_sizes_that_differ_by_rounding_share_a_factorization() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let solver = Counting::default();
    let problem =
        TransientConduction::new(&mesh, &model, &constant(&capacities), &solver).expect("valid model");
    let intervals = [interval(0.1, 1), interval(0.3, 2)];
    assert_ne!((0.3 - 0.1) / 2.0, 0.1, "the sizes differ by rounding");
    integrate(&problem, Value::Uniform(290.0), &valid_loads(), &intervals, TimeMethod::TrBdf2)
        .expect("valid loads");
    assert_eq!(solver.factorizations.load(Ordering::Relaxed), 1);
}

/// Functions often convert the time first. The jump must survive the rounding of that.
#[test]
fn functions_may_convert_the_time_before_they_compare_it() {
    let mesh = one_element();
    let (mut model, capacities) = one_free_node();
    model.film_coefficients.clear();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let name = model.prescribed.first().expect("a prescribed surface").as_str();
    let face = mesh.surface(name).expect("a surface").facets()[0].face;
    let node = mesh.face_nodes(face).next().expect("a prescribed node");
    let hours = |_: [f64; 3], t: f64| if t / 3600.0 <= 0.0 { 290.0 } else { 390.0 };
    let clock = |_: [f64; 3], t: f64| if 28800.0 + t <= 28900.0 { 290.0 } else { 390.0 };
    let loads = ThermalLoads {
        temperatures: BTreeMap::from([(name.to_owned(), Value::History(&hours))]),
        ..Default::default()
    };
    let start =
        integrate(&problem, Value::Uniform(290.0), &loads, &[], TimeMethod::TrBdf2).expect("valid loads");
    assert_eq!(start[0].values[node], 390.0, "without intervals");
    // The output at time 0 shows the state after the jump, the one at the end of an interval the state before it.
    for (function, jump, expected) in [
        (Value::History(&hours), 0.0, [390.0, 390.0, 390.0]),
        (Value::History(&clock), 100.0, [290.0, 290.0, 390.0]),
    ] {
        let loads = ThermalLoads {
            temperatures: BTreeMap::from([(name.to_owned(), function)]),
            ..Default::default()
        };
        let intervals = [interval(100.0, 1), interval(101.0, 1)];
        for method in METHODS {
            let outputs =
                integrate(&problem, Value::Uniform(290.0), &loads, &intervals, method).expect("valid loads");
            let held: Vec<_> = outputs.iter().map(|output| output.values[node]).collect();
            assert_eq!(held, expected, "{method:?}, jump at {jump} s");
            // The free node still has 290 K when the jump happens, so the first step after it starts there; with the old
            // value at its start, TR-BDF2 would heat the node less.
            let table = [(jump, 290.0), (jump, 390.0)];
            let loads = ThermalLoads {
                temperatures: BTreeMap::from([(name.to_owned(), Value::Table(&table))]),
                ..Default::default()
            };
            let same =
                integrate(&problem, Value::Uniform(290.0), &loads, &intervals, method).expect("valid loads");
            for (found, expected) in outputs.iter().zip(&same) {
                assert_same(
                    std::slice::from_ref(found),
                    std::slice::from_ref(expected),
                    "function and table",
                );
            }
        }
    }
}

/// `0.3` and `0.1 + 0.2` are neighbouring numbers. A jump meant for the end of an interval must not depend on which
/// one is written where, nor on the value the function has at exactly this time.
#[test]
fn jumps_of_functions_may_miss_the_end_of_an_interval_by_rounding() {
    let times = [0.3, 0.1 + 0.2];
    assert_ne!(times[0], times[1], "the times differ by rounding");
    for (jump, end) in times.iter().flat_map(|&jump| times.map(|end| (jump, end))) {
        let includes = move |_: [f64; 3], t: f64| if t <= jump { 0.0 } else { 100.0 };
        let excludes = move |_: [f64; 3], t: f64| if t < jump { 0.0 } else { 100.0 };
        for source in [Value::History(&includes), Value::History(&excludes)] {
            let outputs = insulated(source, Value::Uniform(300.0), &[interval(end, 1), interval(1.3, 1)]);
            for value in &outputs[1].values {
                assert_close(*value, 300.0, 300.0, "nothing before the jump");
            }
            for value in &outputs[2].values {
                assert_close(*value, 400.0, 300.0, "100 K/s for 1 s");
            }
        }
    }
}

#[test]
fn step_sizes_that_differ_by_more_than_rounding_do_not_share_a_factorization() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let solver = Counting::default();
    let problem =
        TransientConduction::new(&mesh, &model, &constant(&capacities), &solver).expect("valid model");
    let intervals = [interval(1.0, 1), interval(2.000_001, 1)];
    integrate(&problem, Value::Uniform(290.0), &valid_loads(), &intervals, TimeMethod::TrBdf2)
        .expect("valid loads");
    assert_eq!(solver.factorizations.load(Ordering::Relaxed), 2);
}

/// Near 86400 s, numbers are 1.5e-11 s apart, so a small fraction of a short step cannot be added. A function on a clock
/// in seconds since 1970 rounds the time to 2.4e-7 s, and 333.3334 s is a rounded 1000/3 s. All jumps are far closer to
/// the end of the interval than one step.
#[test]
fn jumps_of_functions_are_found_whatever_the_step() {
    let step_after = |end: f64, jump: f64, clock: f64, step: f64| {
        let source = move |_: [f64; 3], t: f64| if clock + t <= clock + jump { 0.0 } else { 100.0 / step };
        let intervals = [interval(end, 1), interval(end + step, 1)];
        let rise = insulated(Value::History(&source), Value::Uniform(300.0), &intervals)[2].values[0] - 300.0;
        // The interval lasts `step` only up to the rounding of its end.
        let expected = 100.0 * ((end + step) - end) / step;
        assert_close(rise, expected, 300.0, &format!("jump at {jump} s, end {end} s, step {step} s"));
    };
    for step in [1e-6, 3e-6, 4e-6, 5e-6, 7e-6, 1e-5, 1e-3, 1.0, 1e4] {
        step_after(86400.0, 86400.0, 0.0, step);
    }
    step_after(1000.0 / 3.0, 333.3334, 0.0, 51.0);
    step_after(100.0, 100.0, 1.7e9, 0.1);
}

/// The extrapolation to a jump must not leave the range of the function: here it would give -100 K.
#[test]
fn jumps_of_prescribed_functions_stay_valid() {
    let mesh = one_element();
    let (mut model, capacities) = one_free_node();
    model.film_coefficients.clear();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let name = model.prescribed.first().expect("a prescribed surface").as_str();
    let history = |_: [f64; 3], t: f64| if t <= 86400.0 { 300.0 } else { 700.0 };
    let table = [(86400.0, 300.0), (86400.0, 700.0)];
    let intervals = [interval(86400.0, 1), interval(86400.0 + 5e-6, 1)];
    let [found, expected] = [Value::History(&history), Value::Table(&table)].map(|value| {
        let loads =
            ThermalLoads { temperatures: BTreeMap::from([(name.to_owned(), value)]), ..Default::default() };
        integrate(&problem, Value::Uniform(300.0), &loads, &intervals, TimeMethod::TrBdf2)
            .expect("valid loads")
    });
    assert_same(&found, &expected, "function and table");
}

/// The value of a load at exactly time 0 does not matter.
#[test]
fn loads_need_no_value_at_time_zero() {
    let source = |_: [f64; 3], t: f64| t.sin() / t;
    let outputs = insulated(Value::History(&source), Value::Uniform(300.0), &[interval(1e-3, 1)]);
    assert_close(outputs[1].values[0], 300.001, 300.0, "1 K/s for 1 ms, sin(t)/t = 1 - 2e-7");
}

/// After a heat pulse, a body returns to the temperature of its surroundings, where it started. In long steps the
/// difference falls below the smallest number that has full precision, which must not count as a failed solution.
#[test]
fn a_body_may_return_to_equilibrium_completely() {
    let mesh = one_element();
    // Heat capacities that give each node a simple number, so that the mean temperature is exactly 300 K.
    let region = mesh.regions()[0].name().to_owned();
    let surface = mesh.surfaces()[0].name().to_owned();
    let mut model = ConductionModel::default();
    model.conductivities.insert(region.clone(), Conductivity::isotropic(8.0).expect("positive"));
    model.film_coefficients.insert(surface.clone(), 5.0);
    let mut loads = ThermalLoads::default();
    loads.ambient.insert(surface, Value::Uniform(300.0));
    loads.sources.insert(region.clone(), Value::Table(&[(0.0, 200.0), (10.0, 200.0), (10.0, 0.0)]));
    for capacity in [3.0, 6.0, 24.0, 96.0, 100.0, 384.0] {
        let capacities = BTreeMap::from([(region.clone(), capacity)]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        for (method, step) in METHODS.into_iter().flat_map(|m| [1e2, 1e3, 1e4].map(|step| (m, step))) {
            let intervals = [interval(10.0, 1), interval(10.0 + 500.0 * step, 500)];
            let outputs = integrate(&problem, Value::Uniform(300.0), &loads, &intervals, method)
                .unwrap_or_else(|error| panic!("{method:?}, {capacity} J/(m³ K), step {step} s: {error}"));
            assert!(
                outputs[1].values.iter().all(|&value| value > 300.1),
                "{method:?}: the pulse warms the body"
            );
            assert_eq!(outputs[501].values, [300.0; 4], "{method:?}, step {step} s");
        }
    }
}

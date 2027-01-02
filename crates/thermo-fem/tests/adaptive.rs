//! Automatic step sizes on one or two elements: the error of every step, the times of the steps, the heat after rejected
//! steps, the effort, and invalid input.
//!
//! Most cases reduce to a scalar equation, for which the formulas of the book chapter "Time integration" give the error
//! estimate of every step, and an exact solution the true error.

#![allow(clippy::print_stdout, reason = "effort, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::SQRT_2;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::linsolve::{Analysis, Factorization, LinearSolver, SolveError, SparseCholesky, Structure};
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, StepStatistics, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const PRECISION: f64 = 1e-10;

/// More doublings than this between the smallest and the largest step of an interval mean a start with less than a
/// millionth of it, which a problem without any change does not need.
const DOUBLINGS: usize = 20;

/// Far more steps than any case here needs, so that a faulty step size ends in a message and not in a long wait.
const MANY: usize = 20_000;

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn heat_capacities(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
}

/// Keeps an output, unless there are too many.
fn collect(outputs: &mut Vec<TransientTemperature>, output: &TransientTemperature) {
    assert!(outputs.len() < MANY, "still at {} s after {MANY} outputs", output.time);
    outputs.push(output.clone());
}

type Pairs = &'static [(f64, f64)];
/// Function of the time in s.
type History<'a> = &'a dyn Fn(f64) -> f64;

#[track_caller]
fn assert_close(found: f64, expected: f64, tolerance: f64, case: &str) {
    assert!((found - expected).abs() <= tolerance, "{case}: {found} instead of {expected} ± {tolerance:e}");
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

/// Sum of all heat entries, which has to be the heat stored.
fn entered(heat: &HeatBalance) -> f64 {
    [&heat.prescribed, &heat.convection, &heat.fluxes, &heat.sources]
        .into_iter()
        .flat_map(|m| m.values())
        .sum()
}

/// Accepted step: the interval it belongs to, and how often the length of the interval is halved to give its size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Step {
    interval: usize,
    halvings: i32,
}

/// Outputs with the step that led to each one, except the first.
struct Run {
    outputs: Vec<TransientTemperature>,
    steps: Vec<Step>,
    statistics: StepStatistics,
}

impl Run {
    /// Sizes in s of the steps in one interval.
    fn sizes(&self, ends: &[f64], interval: usize) -> Vec<f64> {
        let length = ends[interval] - if interval == 0 { 0.0 } else { ends[interval - 1] };
        let inside = self.steps.iter().filter(|step| step.interval == interval);
        inside.map(|step| length / 2.0_f64.powi(step.halvings)).collect()
    }

    /// Doublings between the smallest and the largest step, summed over the intervals.
    fn doublings(&self) -> usize {
        let mut range = BTreeMap::new();
        for Step { interval, halvings } in &self.steps {
            let (low, high) = range.entry(interval).or_insert((*halvings, *halvings));
            (*low, *high) = ((*low).min(*halvings), (*high).max(*halvings));
        }
        range.values().map(|(low, high)| (high - low) as usize).sum()
    }
}

/// Checks the times of the outputs: 0 first, then ascending, with every end met to the last bit. Each step is the length
/// of its interval divided by a power of two and starts at a multiple of its size.
///
/// The times carry rounding errors of about `ε end`, so in units of a step they are integers up to `ε end / step`.
#[track_caller]
fn steps_of(outputs: &[TransientTemperature], ends: &[f64]) -> Vec<Step> {
    let times: Vec<_> = outputs.iter().map(|output| output.time).collect();
    assert_eq!(times.first(), Some(&0.0), "the first output shows time 0: {times:?}");
    let mut steps = Vec::new();
    let (mut start, mut last) = (0.0, 0);
    for (interval, &end) in ends.iter().enumerate() {
        let position = times.iter().position(|time| time.to_bits() == end.to_bits());
        let Some(reached) = position else { panic!("no output at exactly {end:?} s: {times:?}") };
        for pair in times[last..=reached].windows(2) {
            let size = pair[1] - pair[0];
            assert!(size > 0.0, "{} s follows {} s", pair[1], pair[0]);
            let halvings = ((end - start) / size).log2().round();
            let ideal = (end - start) / halvings.exp2();
            let rounding = 4.0 * f64::EPSILON * end;
            assert!(
                halvings >= 0.0 && (size - ideal).abs() <= rounding,
                "the step from {} s has {size:e} s, the interval {:e} s",
                pair[0],
                end - start
            );
            let number = (pair[0] - start) / ideal;
            assert!(
                (number - number.round()).abs() * ideal <= rounding,
                "the step from {} s begins {number} of its sizes after {start} s",
                pair[0]
            );
            steps.push(Step { interval, halvings: halvings as i32 });
        }
        (start, last) = (end, reached);
    }
    assert_eq!(last + 1, times.len(), "outputs after the last end: {times:?}");
    steps
}

/// Integrates with automatic steps and checks what every result has to satisfy: the times, one output per accepted
/// step, and as much heat stored as entered. `heat` in J is the scale for the precision of the latter.
#[track_caller]
fn adapt(
    problem: &TransientConduction<'_>,
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    ends: &[f64],
    tolerance: f64,
    heat: f64,
) -> Run {
    let mut outputs: Vec<TransientTemperature> = Vec::new();
    let result = problem.solve_adaptive(initial, loads, ends, tolerance, |o| collect(&mut outputs, o));
    let statistics = result.unwrap_or_else(|error| panic!("{error}, after {} outputs", outputs.len()));
    let steps = steps_of(&outputs, ends);
    assert_eq!(outputs.len(), statistics.accepted + 1, "outputs, {statistics:?}");
    for output in &outputs {
        let case = format!("heat entered instead of stored until {} s, {statistics:?}", output.time);
        assert_close(entered(&output.heat), output.stored, PRECISION * heat, &case);
    }
    Run { outputs, steps, statistics }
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

/// Two elements with a common face, `lower` with a volume of 1/6 m³ and `upper` with 1/3 m³.
fn two_elements() -> Mesh {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    let data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![surface("bottom", [0, 1, 2]), surface("front", [0, 1, 3]), surface("side", [0, 2, 3])],
        node_sets: Vec::new(),
    };
    Mesh::new(data).expect("valid mesh")
}

/// Model of [`one_element`] with one free node, number 3, and round matrices.
///
/// The conduction matrix is `k / 6 [3 -1 -1 -1; -1 1 0 0; -1 0 1 0; -1 0 0 1]` with k = 12 W/(m K). Convection on
/// `front` with h = 24 W/(m² K) adds `[2 1 1; 1 2 1; 1 1 2]` W/K for nodes 0, 1, 3 and the load `4 T_∞`. The capacity
/// matrix `ρ c V / 20 (1 + δ_ij)` is `1 + δ_ij` J/K with ρ c = 120 J/(m³ K). A flux q on `side` brings q / 6 to each of
/// its nodes. With a uniform temperature `T_b` of the bottom, the equation of node 3 is therefore
///
/// ```text
/// 2 T' + 3 T_b' + 4 T = q / 6 + 4 T_∞ .
/// ```
fn one_free_node() -> (ConductionModel, BTreeMap<String, f64>) {
    (model([("body", 12.0)], [("front", 24.0)], ["bottom"]), named([("body", 120.0)]))
}

/// Rate λ in 1/s at which node 3 of [`one_free_node`] approaches its steady state.
const RATE: f64 = 2.0;
/// Heat in J for 400 K in the `ρ c V = 20` J/K of [`one_free_node`].
const HEAT: f64 = 20.0 * 400.0;

/// The TR-BDF2 step of the book for `c T' + s' + k T = f`, where `s` is what the capacity matrix adds from prescribed
/// temperatures. Returns the temperature at the end and the error estimate
///
/// ```text
/// (c + d Δt k) E = Δt [(4 w - 1) / 3 r_n - r_γ / 3 + 2 d / 3 r_{n+1}] ,     r = f - k T .
/// ```
///
/// `E` is the difference to an embedded method of third order. That one satisfies the equation for `c T + s` too, so
/// `s` cancels.
fn tr_bdf2(
    [capacity, conductance]: [f64; 2],
    [load, held]: [History<'_>; 2],
    time: f64,
    step: f64,
    temperature: f64,
) -> [f64; 2] {
    let (gamma, d, w) = (2.0 - SQRT_2, 1.0 - SQRT_2 / 2.0, SQRT_2 / 4.0);
    let matrix = capacity + d * step * conductance;
    let content = capacity * temperature + held(time);
    let (middle, end) = (time + gamma * step, time + step);
    let first = load(time) - conductance * temperature;
    let at_middle = (content - held(middle) + d * step * (first + load(middle))) / matrix;
    let second = load(middle) - conductance * at_middle;
    let at_end = (content - held(end) + w * step * (first + second) + d * step * load(end)) / matrix;
    let third = load(end) - conductance * at_end;
    let raw = (4.0 * w - 1.0) / 3.0 * first - second / 3.0 + 2.0 * d / 3.0 * third;
    [at_end, step * raw / matrix]
}

/// `[R(y), E(y)]`: the factor of one step for `T' = -λ T` with `y = λ Δt`, and the magnitude of its error estimate, both
/// for T = 1.
fn decay(y: f64) -> [f64; 2] {
    let [factor, estimate] = tr_bdf2([1.0, y], [&|_| 0.0, &|_| 0.0], 0.0, 1.0, 1.0);
    [factor, estimate.abs()]
}

/// For a decaying mode, the estimate is never below the true error, at any step size, and grows with the step. So a
/// limit for the estimate is one for the true error, and there is one largest step for each tolerance.
///
/// For small steps both are `(√2/2 - 2/3) y³ = 0.0404 y³` in magnitude, from the series
/// `1 - y + y²/2 - (4 d³ + 3 d² (√2 - 1)) y³` of the factor.
///
/// The same holds for `T = t³`, the exact solution of `T' + y T = 3 t² + y t³`, over a step from 0 to 1.
#[test]
fn estimate_bounds_the_error_for_any_rate() {
    let mut last = 0.0;
    for i in -200..=800 {
        let y = 10.0_f64.powf(0.01 * f64::from(i));
        let [factor, estimate] = decay(y);
        let error = (factor - (-y).exp()).abs();
        // Rounding of the factor, which is close to 1 for small steps.
        assert!(error <= estimate + 1e-15, "y = {y}: error {error:e}, estimate {estimate:e}");
        assert!(estimate > last, "y = {y}: estimate {estimate:e} after {last:e}");
        last = estimate;

        let load = |t: f64| 3.0 * t * t + y * t.powi(3);
        let [cube, estimate] = tr_bdf2([1.0, y], [&load, &|_| 0.0], 0.0, 1.0, 0.0);
        let error = (cube - 1.0).abs();
        assert!(error <= estimate.abs() + 1e-15, "t³, y = {y}: error {error:e}, estimate {estimate:e}");
    }
    let leading = decay(1e-2)[1] / 1e-6;
    // The next term of the series is smaller by a factor of the order of y.
    assert_close(leading, SQRT_2 / 2.0 - 2.0 / 3.0, 0.01 * leading, "coefficient of the estimate");
}

/// Fewest steps for a decay from `deviation` K over `duration` time constants, if no estimate exceeds the tolerance and
/// each step is the interval divided by a power of two that starts at a multiple of its size. Then an interval is either
/// one step or consists of two halves of the same kind. The estimate grows with the step and with the deviation, so
/// dividing only what is necessary gives the smallest number.
fn fewest_steps(deviation: f64, duration: f64, tolerance: f64) -> usize {
    if decay(duration)[1] * deviation <= tolerance {
        return 1;
    }
    let half = 0.5 * duration;
    fewest_steps(deviation, half, tolerance) + fewest_steps(deviation * (-half).exp(), half, tolerance)
}

/// Number of steps if an interval is halved until they are not longer than `allowed`.
fn equal_steps(length: f64, allowed: f64) -> usize {
    (length / allowed).log2().ceil().exp2() as usize
}

/// A new size costs a factorization, so a larger step pays off only with some reserve. Halving every step for that gives
/// twice the `fewest` steps. An interval may in addition begin with small steps that double.
#[track_caller]
fn assert_efficient(run: &Run, fewest: usize, case: &str) {
    let (found, allowed) = (run.statistics.accepted, 2 * fewest + run.doublings());
    println!("{case}: {:?}, {fewest} steps without reserve", run.statistics);
    assert!(found <= allowed, "{case}: {:?}, but {allowed} steps suffice", run.statistics);
}

/// The surroundings change at 0 s and jump at the end of the first interval, given as a table and as functions. In each
/// interval, node 3 of [`one_free_node`] approaches the temperature of its surroundings, `T = T_∞ + (T_0 - T_∞) e^(-2 t)`.
///
/// The error of one step is known exactly from the state before it, and so is the estimate, `E(λ Δt) |T - T_∞|`. Both must
/// not exceed the tolerance. The errors of earlier steps shrink with the exact solution, so the error of the result is at
/// most the sum of those of all steps.
///
/// At the end of the first interval, 10 time constants after its start, the deviation of 40 e⁻¹⁰ = 0.002 K is so small that
/// any step has an estimate below the tolerance (`E < 1.61`). After the jump by 60 K, the largest step with an estimate
/// below 0.01 K is 0.08 s.
#[test]
fn each_step_keeps_its_error_within_the_tolerance() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let ends = [5.0, 25.0];
    let surroundings = [340.0, 400.0];
    let table: Pairs = &[(5.0, 340.0), (5.0, 400.0)];
    // The value at exactly 5 s must not matter.
    let includes = |_: [f64; 3], t: f64| if t <= 5.0 { 340.0 } else { 400.0 };
    let excludes = |_: [f64; 3], t: f64| if t < 5.0 { 340.0 } else { 400.0 };
    for ambient in [Value::Table(table), Value::History(&includes), Value::History(&excludes)] {
        for tolerance in [1.0, 1e-2, 1e-4] {
            let case = format!("{ambient:?}, {tolerance} K");
            let loads = ThermalLoads {
                temperatures: named([("bottom", Value::Uniform(300.0))]),
                ambient: named([("front", ambient)]),
                ..Default::default()
            };
            let run = adapt(&problem, Value::Uniform(300.0), &loads, &ends, tolerance, HEAT);
            let mut fewest = 0;
            let (mut start, mut initial, mut first) = (0.0, 300.0, 0);
            for (interval, (&end, target)) in ends.iter().zip(surroundings).enumerate() {
                let sizes = run.sizes(&ends, interval);
                for (i, size) in sizes.iter().enumerate() {
                    let [before, after] = [0, 1].map(|j| &run.outputs[first + i + j]);
                    let deviation = before.values[3] - target;
                    let y = RATE * size;
                    let [factor, estimate] = decay(y);
                    let case = format!("{case}, step of {size} s from {} s", before.time);
                    assert_close(
                        after.values[3],
                        target + factor * deviation,
                        PRECISION * 400.0,
                        &format!("{case}: TR-BDF2"),
                    );
                    let estimate = estimate * deviation.abs();
                    let allowed = tolerance + PRECISION * 400.0;
                    assert!(estimate <= allowed, "{case}: estimated error {estimate:e} K");
                    assert_close(
                        after.values[3],
                        target + (-y).exp() * deviation,
                        allowed,
                        &format!("{case}: exact"),
                    );
                    let exact = target + (initial - target) * (-RATE * (after.time - start)).exp();
                    let sum = (first + i + 1) as f64 * allowed;
                    assert_close(after.values[3], exact, sum, &format!("{case}: since time 0"));
                }
                fewest += fewest_steps((initial - target).abs(), RATE * (end - start), tolerance);
                initial = target + (initial - target) * (-RATE * (end - start)).exp();
                first += sizes.len();
                start = end;
            }
            assert_efficient(&run, fewest, &case);
            if tolerance == 1e-2 {
                let [before, after] = [0, 1].map(|interval| run.sizes(&ends, interval));
                let (last, jump) = (before[before.len() - 1], after[0]);
                // The fewest steps, see `fewest_steps`, end with 1.25 s before the jump and grow to 10 s after it. Half of
                // that is a reserve, and half again a growth that comes one step late.
                assert!(4.0 * last >= 1.25, "{case}: the last step before the jump has {last} s");
                assert!(jump < 0.1, "{case}: the first step after the jump has {jump} s");
                let largest = after.iter().copied().fold(0.0, f64::max);
                assert!(4.0 * largest >= 10.0, "{case}: the steps after the jump grow to {largest} s only");
            }
        }
    }
}

/// Node 3 of [`one_free_node`] follows `T = 330 + 20 sin 1.3 t` while the bottom has `T_b = 310 + 8 cos 0.7 t`. The flux
/// for this is `q = 6 (2 T' + 3 T_b' + 4 T - 4 T_∞)`.
///
/// The equation of node 3 with the same formulas gives the expected temperature and estimate of every step. This fails
/// if a stage of the estimate takes its loads at the wrong time or if the estimate counts the heat for the bottom.
#[test]
fn estimates_include_loads_that_depend_on_time() {
    const AMBIENT: f64 = 320.0;
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let exact = |t: f64| 330.0 + 20.0 * (1.3 * t).sin();
    let held = |t: f64| 310.0 + 8.0 * (0.7 * t).cos();
    let load = |t: f64| 2.0 * 26.0 * (1.3 * t).cos() - 3.0 * 5.6 * (0.7 * t).sin() + 4.0 * exact(t);
    let flux = |_: [f64; 3], t: f64| 6.0 * (load(t) - 4.0 * AMBIENT);
    let bottom = |_: [f64; 3], t: f64| held(t);
    let start = |x: [f64; 3]| if x[2] > 0.5 { exact(0.0) } else { held(0.0) };
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(&bottom))]),
        ambient: named([("front", Value::Uniform(AMBIENT))]),
        fluxes: named([("side", Value::History(&flux))]),
        ..Default::default()
    };
    let ends = [7.0, 12.0];
    for tolerance in [1e-1, 1e-3] {
        let run = adapt(&problem, Value::Function(&start), &loads, &ends, tolerance, HEAT);
        for (i, pair) in run.outputs.windows(2).enumerate() {
            let [time, end] = [&pair[0], &pair[1]].map(|output| output.time);
            let case = format!("{tolerance} K, step from {time} to {end} s");
            let bottom = |t: f64| 3.0 * held(t);
            let [expected, estimate] =
                tr_bdf2([2.0, 4.0], [&load, &bottom], time, end - time, pair[0].values[3]);
            // At the ends of intervals, functions are extrapolated over 1e-6 of a step. The error of that is about
            // the square of this times the change of the load, far below the precision of the solver.
            assert_close(pair[1].values[3], expected, PRECISION * 400.0, &format!("{case}: TR-BDF2"));
            assert!(
                estimate.abs() <= tolerance + PRECISION * 400.0,
                "{case}: estimated error {estimate:e} K"
            );
            // Sum of the errors of all steps, each about its estimate.
            let sum = (i + 1) as f64 * tolerance;
            assert_close(pair[1].values[3], exact(end), sum, &format!("{case}: exact"));
        }
        // The error 0.0404 Δt³ T''' of a step, see `estimate_bounds_the_error_for_any_rate`, with the largest T''' allows
        // this step at any time.
        let allowed = (tolerance / (0.0404 * 20.0 * 1.3_f64.powi(3))).cbrt();
        let enough = equal_steps(7.0, allowed) + equal_steps(5.0, allowed);
        assert_efficient(&run, enough, &format!("oscillation, {tolerance} K"));
    }
}

/// Element with ρ c = 1 J/(m³ K) and no surface load, whose uniform temperature changes only through its source.
fn insulated(
    source: Value<'_>,
    ends: &[f64],
    tolerance: f64,
    mut output: impl FnMut(&TransientTemperature),
) -> Result<StepStatistics, ThermalError> {
    let mesh = one_element();
    let model = model([("body", 1.0)], [], []);
    let problem =
        TransientConduction::new(&mesh, &model, &heat_capacities(&named([("body", 1.0)])), &SparseCholesky)
            .expect("valid model");
    let loads = ThermalLoads { sources: named([("body", source)]), ..Default::default() };
    problem.solve_adaptive(Value::Uniform(300.0), &loads, ends, tolerance, |o| output(o))
}

/// The temperature of an insulated body with the source `n t^(n-1)` rises by `tⁿ`. TR-BDF2 is exact for n = 1 and 2, and
/// the error estimate, whose weights satisfy `Σ e_i = Σ e_i c_i = 0`, vanishes too: no step needs to be small. For n = 3,
/// estimate and error are both
///
/// ```text
/// 3 Δt³ (2 d / 3 - γ² / 3) = Δt³ (3 √2 - 4) ,
/// ```
///
/// the same for all steps of one size. So no step for 1e-3 K may exceed 0.16 s, and 32 steps of 0.125 s are enough.
#[test]
fn only_changes_of_third_order_limit_the_step() {
    for power in [1, 2, 3] {
        let source = move |_: [f64; 3], t: f64| f64::from(power) * t.powi(power - 1);
        let mut outputs = Vec::new();
        let ends = [4.0];
        let tolerance = 1e-3;
        let statistics = insulated(Value::History(&source), &ends, tolerance, |o| collect(&mut outputs, o))
            .expect("valid source");
        let case = format!("rise t^{power}, {statistics:?}");
        let steps = steps_of(&outputs, &ends);
        let mut error = 0.0;
        for (step, output) in steps.iter().zip(&outputs[1..]) {
            let size = ends[0] / 2.0_f64.powi(step.halvings);
            if power == 3 {
                let added = (3.0 * SQRT_2 - 4.0) * size.powi(3);
                assert!(added <= tolerance * (1.0 + 1e-6), "{case}: error {added:e} K in a step of {size} s");
                error += added;
            }
            for value in &output.values {
                let expected = 300.0 + output.time.powi(power) + error;
                assert_close(*value, expected, PRECISION * 400.0, &format!("{case}, {} s", output.time));
            }
        }
        let run = Run { outputs, steps, statistics };
        let fewest = if power == 3 { equal_steps(4.0, (tolerance / (3.0 * SQRT_2 - 4.0)).cbrt()) } else { 1 };
        assert_efficient(&run, fewest, &case);
        if power < 3 {
            assert!(statistics.accepted <= DOUBLINGS + 1 && statistics.rejected == 0, "{case}");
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

/// Heat in J for 400 K in the 150 J/K of [`valid_model`].
const LARGE_HEAT: f64 = 6e4;

/// Ends that are no round numbers, intervals of very different length, and one of 1 ms after a day. [`adapt`] checks the
/// times.
#[test]
fn every_end_is_met_exactly() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let ends = [0.1, 0.1 + 0.2, 1000.0 / 3.0, 333.4, 86400.1, 86400.101];
    for tolerance in [1.0, 1e-3] {
        let run = adapt(&problem, Value::Uniform(290.0), &valid_loads(), &ends, tolerance, LARGE_HEAT);
        let intervals: BTreeSet<_> = run.steps.iter().map(|step| step.interval).collect();
        assert_eq!(intervals.len(), ends.len(), "{tolerance} K: steps in every interval");
    }
}

/// Source in W/m³ that starts without any warning at 6.1 s and stops at 7.3 s, with a continuous slope.
fn pulse(t: f64) -> f64 {
    let s = ((t - 6.1) / 1.2).clamp(0.0, 1.0);
    3e5 * (s * (1.0 - s)).powi(2)
}

/// Solver that counts how often it factorizes.
#[derive(Default)]
struct Counting(Arc<AtomicUsize>);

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
        Ok(Box::new(CountingAnalysis { inner, factorizations: self.0.clone() }))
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

/// A pulse inside a long interval cannot be foreseen, so steps are rejected when it starts. That must leave no trace: the
/// integration with given steps, which knows no rejection, has to reach the same temperatures and the same heat through
/// every surface with the accepted steps.
///
/// The temperatures at the end of an interval come from an extrapolation of the loads over 1e-6 of a step, whose error is
/// about the square of that, relative to the change of the load. This is below the precision of the solver.
#[test]
fn rejected_steps_leave_no_trace() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let solver = Counting::default();
    let problem =
        TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &solver).expect("valid model");
    let source = |_: [f64; 3], t: f64| 200.0 + pulse(t);
    let mut loads = valid_loads();
    loads.sources.insert("upper".into(), Value::History(&source));
    // Jumps at the start and at 16 s.
    let ambient = [(0.0, 290.0), (16.0, 290.0), (16.0, 350.0)];
    loads.ambient.insert("front".into(), Value::Table(&ambient));
    let ends = [16.0, 40.0];
    for tolerance in [1e-1, 1e-3] {
        let before = solver.0.load(Ordering::Relaxed);
        let run = adapt(&problem, Value::Uniform(290.0), &loads, &ends, tolerance, LARGE_HEAT);
        let counted = solver.0.load(Ordering::Relaxed) - before;
        let statistics = run.statistics;
        println!("pulse, {tolerance} K: {statistics:?}");
        assert!(statistics.rejected > 0, "{tolerance} K: nobody can foresee the pulse, {statistics:?}");
        assert_eq!(statistics.factorizations, counted, "{tolerance} K: factorizations");
        assert_few_factorizations(&run, &format!("{tolerance} K"));

        let given: Vec<_> =
            run.outputs[1..].iter().map(|output| Interval { end: output.time, steps: 1 }).collect();
        let mut expected: Vec<TransientTemperature> = Vec::new();
        problem
            .solve(Value::Uniform(290.0), &loads, &given, TimeMethod::TrBdf2, |o| expected.push(o.clone()))
            .expect("valid loads");
        assert_eq!(run.outputs.len(), expected.len());
        for (found, expected) in run.outputs.iter().zip(&expected) {
            let case = format!("{tolerance} K, {} s", expected.time);
            for (a, b) in found.values.iter().zip(&expected.values) {
                assert_close(*a, *b, PRECISION * 400.0, &case);
            }
            assert_close(found.stored, expected.stored, PRECISION * LARGE_HEAT, &format!("{case}: stored"));
            for (a, b) in [
                (&found.heat.prescribed, &expected.heat.prescribed),
                (&found.heat.convection, &expected.heat.convection),
                (&found.heat.fluxes, &expected.heat.fluxes),
                (&found.heat.sources, &expected.heat.sources),
            ] {
                assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>(), "{case}");
                for (name, value) in a {
                    assert_close(*value, b[name], PRECISION * LARGE_HEAT, &format!("{case}: {name}"));
                }
            }
        }
    }
}

/// A matrix is needed only for a step whose size differs from the one tried just before. Among all tries, sizes change as
/// often as among the accepted steps, and at most twice more for each rejected one: to its size and back.
///
/// Each size that occurs needs a matrix.
#[track_caller]
fn assert_few_factorizations(run: &Run, case: &str) {
    let changes = run.steps.windows(2).filter(|pair| pair[0] != pair[1]).count();
    let StepStatistics { rejected, factorizations, .. } = run.statistics;
    let most = 1 + changes + 2 * rejected;
    assert!(factorizations <= most, "{case}: {:?}, but {most} matrices suffice", run.statistics);
    let sizes: BTreeSet<_> = run.steps.iter().map(|step| step.halvings).collect();
    assert!(factorizations >= sizes.len(), "{case}: {:?} for the sizes {sizes:?}", run.statistics);
}

/// A decay by 100 K over 10 time constants with a tolerance of 1e-5 K takes at least 200 steps, but their sizes only have to
/// grow once. If the search for the first step goes through all sizes, from the whole interval down, and each larger size
/// is refused once before it is accepted, that makes 4 factorizations for each doubling between the smallest and
/// the largest step, and one more.
#[test]
fn a_long_decay_needs_few_factorizations() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let solver = Counting::default();
    let problem =
        TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &solver).expect("valid model");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(400.0))]),
        ..Default::default()
    };
    let run = adapt(&problem, Value::Uniform(300.0), &loads, &[5.0], 1e-5, HEAT);
    let statistics = run.statistics;
    assert_eq!(statistics.factorizations, solver.0.load(Ordering::Relaxed), "{statistics:?}");
    let fewest = fewest_steps(100.0, 10.0, 1e-5);
    assert!(fewest >= 200, "{fewest}");
    assert_efficient(&run, fewest, "long decay");
    assert_few_factorizations(&run, "long decay");
    let whole = run.steps.iter().map(|step| step.halvings).max().expect("steps") as usize;
    let most = 4 * whole + 1;
    assert!(statistics.factorizations <= most, "{statistics:?}, but {most} factorizations suffice");
}

/// Without any change, no step has an error, so none is rejected, and even a start with a millionth of the interval
/// reaches its end after 20 doublings.
#[test]
fn equilibrium_takes_few_steps() {
    let mesh = two_elements();
    let (supported, capacities) = valid_model();
    let insulated = model([("lower", 2.0), ("upper", 8.0)], [], []);
    let constant = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Table(&[(1.0, 300.0), (7e5, 300.0)]))]),
        ..Default::default()
    };
    for (case, model, loads) in
        [("supported", &supported, &constant), ("insulated", &insulated, &ThermalLoads::default())]
    {
        let problem = TransientConduction::new(&mesh, model, &heat_capacities(&capacities), &SparseCholesky)
            .expect("valid model");
        for ends in [&[1e-3][..], &[10.0, 1e6]] {
            // The tolerance is still far above rounding errors.
            let run = adapt(&problem, Value::Uniform(300.0), loads, ends, 1e-6, LARGE_HEAT);
            let statistics = run.statistics;
            println!("{case}, {ends:?}: {statistics:?}");
            assert!(statistics.accepted <= (DOUBLINGS + 1) * ends.len(), "{case}, {ends:?}: {statistics:?}");
            assert_eq!(statistics.rejected, 0, "{case}, {ends:?}: {statistics:?}");
            for value in run.outputs.iter().flat_map(|output| &output.values) {
                assert_close(*value, 300.0, PRECISION * 300.0, case);
            }
        }
    }
}

/// Deviations below the tolerance need no small steps, however fast they decay: for steps much longer than the time
/// constant, the estimate `E(λ Δt)` of a deviation of 1 K approaches `4 w / (3 d) = 1.61` K. Here the surroundings are
/// 0.03 K warmer than the body, and the tolerance is 0.1 K, so no step is rejected, although the interval has 2·10⁶ time
/// constants. The estimate before its solution with the matrix of the step would grow like `λ Δt` without limit.
#[test]
fn small_deviations_need_no_small_steps() {
    assert_close(decay(2e6)[1], 4.0 * SQRT_2 / 4.0 / (3.0 - 1.5 * SQRT_2), 1e-5, "limit of the estimate");
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(300.03))]),
        ..Default::default()
    };
    let run = adapt(&problem, Value::Uniform(300.0), &loads, &[1e6], 0.1, HEAT);
    let statistics = run.statistics;
    assert!(statistics.accepted <= DOUBLINGS + 1 && statistics.rejected == 0, "{statistics:?}");
}

/// Without intervals, only the state at time 0 is reported, after the jump of the prescribed temperature.
#[test]
fn without_ends_only_time_zero_is_reported() {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let solver = Counting::default();
    let problem =
        TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &solver).expect("valid model");
    let run = adapt(&problem, Value::Uniform(290.0), &valid_loads(), &[], 1e-2, LARGE_HEAT);
    let mut expected = Vec::new();
    let counted = solver.0.load(Ordering::Relaxed);
    problem
        .solve(Value::Uniform(290.0), &valid_loads(), &[], TimeMethod::TrBdf2, |o| expected.push(o.clone()))
        .expect("valid loads");
    assert_eq!(run.outputs, expected);
    assert_eq!(run.outputs[0].values, [300.0, 300.0, 300.0, 290.0, 290.0]);
    let StepStatistics { accepted, rejected, factorizations, .. } = run.statistics;
    assert_eq!((accepted, rejected, factorizations), (0, 0, counted));
}

/// Result for [`two_elements`] with [`valid_model`], and the number of outputs.
fn failure(
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    ends: &[f64],
    tolerance: f64,
) -> (Result<StepStatistics, ThermalError>, usize) {
    let mesh = two_elements();
    let (model, capacities) = valid_model();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let mut outputs = 0;
    let result = problem.solve_adaptive(initial, loads, ends, tolerance, |o| {
        assert!(outputs < MANY, "still at {} s after {MANY} outputs", o.time);
        outputs += 1;
    });
    (result, outputs)
}

#[test]
fn tolerances_are_checked() {
    for bad in [0.0, -0.0, -1e-3, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match failure(Value::Uniform(300.0), &valid_loads(), &[2.0, 4.0], bad) {
            (Err(ThermalError::Tolerance(value)), 0) => assert_eq!(value.to_bits(), bad.to_bits()),
            other => panic!("tolerance {bad}: {other:?}"),
        }
    }
}

/// The number in the error counts from zero.
#[test]
fn ends_are_checked() {
    let cases: [(&[f64], usize); 9] = [
        (&[0.0], 0),
        (&[-1.0, 4.0], 0),
        (&[f64::NAN, 4.0], 0),
        (&[f64::INFINITY], 0),
        (&[3.0, 3.0], 1),
        (&[3.0, 2.5, 4.0], 1),
        (&[3.0, f64::NAN, 4.0], 1),
        (&[1.0, 2.0, f64::INFINITY], 2),
        (&[1.0, 2.0, -3.0], 2),
    ];
    for (ends, number) in cases {
        match failure(Value::Uniform(300.0), &valid_loads(), ends, 1e-2) {
            (Err(ThermalError::Interval(found)), 0) => assert_eq!(found, number, "{ends:?}"),
            other => panic!("{ends:?}: {other:?}"),
        }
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

/// Names and tables are checked as for given steps, before the first output.
#[test]
fn names_and_tables_are_checked() {
    let fail = |initial: Value<'_>, loads: &ThermalLoads<'_>| failure(initial, loads, &[2.0, 4.0], 1e-2);
    let start = Value::Uniform(300.0);
    for (missing, name) in &QUANTITIES[..2] {
        let mut loads = valid_loads();
        missing(&mut loads).clear();
        let result = fail(start, &loads);
        assert!(
            matches!(&result, (Err(ThermalError::Mismatch { name: found, .. }), 0) if found == name),
            "no value for {name}: {result:?}"
        );
    }
    for (extra, name) in [(QUANTITIES[2].0, "nowhere"), (QUANTITIES[3].0, "bottom")] {
        let mut loads = valid_loads();
        extra(&mut loads).insert(name.into(), Value::Uniform(1.0));
        let result = fail(start, &loads);
        assert!(
            matches!(&result, (Err(ThermalError::UnknownName { name: found, .. }), 0) if found == name),
            "a value for {name}: {result:?}"
        );
    }
    let descending: Pairs = &[(0.0, 300.0), (3.0, 310.0), (1.0, 320.0)];
    for table in [descending, &[], &[(0.0, f64::NAN)]] {
        for (quantity, name) in QUANTITIES {
            let mut loads = valid_loads();
            quantity(&mut loads).insert(name.into(), Value::Table(table));
            let result = fail(start, &loads);
            assert!(
                matches!(&result, (Err(ThermalError::Table { name: found, .. }), 0) if found == name),
                "{name}, {table:?}: {result:?}"
            );
        }
        let result = fail(Value::Table(table), &valid_loads());
        assert!(matches!(result, (Err(ThermalError::Table { .. }), 0)), "initial {table:?}: {result:?}");
    }
}

/// Tables show their jumps, so one inside an interval is refused before the first output, also where a step happens to
/// end, at half of the interval.
#[test]
fn tables_jump_only_between_intervals() {
    for (quantity, name) in QUANTITIES {
        for (time, allowed) in [(1.0, false), (3.3, false), (2.0, true), (0.0, true), (4.0, true)] {
            let table = [(-1.0, 300.0), (time, 310.0), (time, 320.0), (9.0, 330.0)];
            let mut loads = valid_loads();
            quantity(&mut loads).insert(name.into(), Value::Table(&table));
            match failure(Value::Uniform(300.0), &loads, &[2.0, 4.0], 1e-2) {
                (Ok(statistics), outputs) if allowed => assert_eq!(outputs, statistics.accepted + 1),
                (Err(ThermalError::Jump { name: found, time: at, .. }), 0) if !allowed => {
                    assert_eq!((found.as_str(), at), (name, time));
                }
                other => panic!("{name}, jump at {time} s: {other:?}"),
            }
        }
    }
}

/// Values that turn invalid only after some time stop the calculation there, not with a step that is too small.
#[test]
fn values_are_checked_at_all_times() {
    for (index, (quantity, name)) in QUANTITIES.into_iter().enumerate() {
        for bad in [f64::NAN, f64::INFINITY, -5.0] {
            if bad == -5.0 && index >= 2 {
                continue; // Heat may leave the body.
            }
            let late = move |_: [f64; 3], t: f64| if t > 2.5 { bad } else { 300.0 };
            let mut loads = valid_loads();
            quantity(&mut loads).insert(name.into(), Value::History(&late));
            match failure(Value::Uniform(300.0), &loads, &[2.0, 4.0], 1e-2) {
                (Err(ThermalError::InvalidValue { name: found, value, .. }), outputs) => {
                    assert_eq!((found.as_str(), value.to_bits()), (name, bad.to_bits()));
                    assert!(outputs >= 2, "{name} = {bad}: the first interval is valid, {outputs} outputs");
                }
                other => panic!("{name} = {bad}: {other:?}"),
            }
        }
    }
    for bad in [f64::NAN, 0.0, -20.0] {
        match failure(Value::Uniform(bad), &valid_loads(), &[4.0], 1e-2) {
            (Err(ThermalError::InvalidValue { value, .. }), _) => assert_eq!(value.to_bits(), bad.to_bits()),
            other => panic!("initial temperature {bad}: {other:?}"),
        }
    }
}

/// A source that jumps at 0.3 s, inside an interval, by `q` = 100 K/s. This is hidden in a function, so only the error
/// estimate can notice it. One step contains the jump, and in all others TR-BDF2 is exact and the estimate zero.
///
/// The weights of the rates at 0, γ Δt and Δt are w, w, d for the step and `(4 w - 1) / 3, -1/3, 2 d / 3` for the
/// estimate. If the source jumps at the fraction θ of the step,
///
/// ```text
/// θ < γ:  estimate (1 - 2 d) / 3 q Δt = 0.138 q Δt ,   error |w + d - (1 - θ)| q Δt ≤ (1 - w - d) q Δt = 0.354 q Δt ,
/// θ > γ:  estimate       2 d / 3 q Δt = 0.195 q Δt ,   error     |d - (1 - θ)| q Δt ≤            d q Δt = 0.293 q Δt .
/// ```
///
/// With the estimate below the tolerance, the error is at most 2.56 times the tolerance. A step of 2⁻¹¹ s satisfies that
/// for 0.01 K, so the calculation must not give up.
#[test]
fn a_step_can_resolve_a_moderate_jump_of_a_source() {
    let source = |_: [f64; 3], t: f64| if t < 0.3 { 0.0 } else { 100.0 };
    for tolerance in [1.0, 1e-2] {
        let mut outputs = Vec::new();
        let statistics = insulated(Value::History(&source), &[1.0], tolerance, |o| collect(&mut outputs, o))
            .expect("small steps meet the tolerance");
        steps_of(&outputs, &[1.0]);
        println!("jump inside, {tolerance} K: {statistics:?}");
        for output in &outputs {
            let expected = 300.0 + 100.0 * (output.time - 0.3).max(0.0);
            // Slightly more than 2.56 for rounding.
            assert_close(
                output.values[0],
                expected,
                2.6 * tolerance,
                &format!("{tolerance} K, {} s", output.time),
            );
        }
    }
}

/// A prescribed temperature that jumps inside an interval, hidden in a function, is an error that names the time. The
/// estimate cannot see it: in a step across the jump, the capacity matrix lets node 3 move by `-3/2` of the jump whatever
/// the step size.
///
/// The jumps of 100 K and of 1 K, up and down, lie on a course that itself changes by 100 K, and close to both ends.
#[test]
fn a_hidden_jump_of_a_prescribed_temperature_is_an_error() {
    for (jump_time, jump) in
        [(0.3, 100.0), (0.3, -100.0), (7.0, 1.0), (7.0, -1.0), (1e-3, 5.0), (19.999, 5.0)]
    {
        for amplitude in [0.0, 50.0] {
            let history = move |_: [f64; 3], t: f64| {
                400.0 + amplitude * (0.3 * t).sin() + if t < jump_time { 0.0 } else { jump }
            };
            let case = format!("{jump} K at {jump_time} s, amplitude {amplitude} K");
            let (result, outputs) = hold_bottom(&history, 1e-2);
            match result {
                Err(ThermalError::Jump { quantity: "temperature", name, time }) => {
                    assert_eq!(name, "bottom", "{case}");
                    assert!((time - jump_time).abs() <= 1e-12 * jump_time, "{case}: {time} s");
                    let last = outputs.last().expect("an output at time 0").time;
                    assert!(last <= jump_time, "{case}: output at {last} s");
                }
                other => panic!("{case}: {other:?}"),
            }
        }
    }
}

/// A steep change is no jump. The film and the bottom have the same temperature, so node 3 ends there.
#[test]
fn a_steep_ramp_of_a_prescribed_temperature_is_followed() {
    for duration in [1.0, 1e-3, 1e-6] {
        let history = move |_: [f64; 3], t: f64| 300.0 + 100.0 * ((t - 0.3) / duration).clamp(0.0, 1.0);
        let (result, outputs) = hold_bottom(&history, 1e-2);
        let statistics = result.unwrap_or_else(|error| panic!("ramp of {duration} s: {error}"));
        assert!(statistics.rejected > 0, "nobody can foresee the ramp, {statistics:?}");
        let last = outputs.last().expect("outputs");
        assert_close(last.values[3], 400.0, 2.0 * 1e-2, "final temperature");
    }
}

/// The element with one free node for 20 s from its temperature at time 0. The bottom and the surroundings follow `history`.
fn hold_bottom(
    history: &(dyn Fn([f64; 3], f64) -> f64 + Sync),
    tolerance: f64,
) -> (Result<StepStatistics, ThermalError>, Vec<TransientTemperature>) {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(history))]),
        ambient: named([("front", Value::History(history))]),
        ..Default::default()
    };
    let mut outputs = Vec::new();
    let initial = Value::Uniform(history([0.0; 3], 0.0));
    let result = problem.solve_adaptive(initial, &loads, &[20.0], tolerance, |o| collect(&mut outputs, o));
    (result, outputs)
}

/// The same as for the source above with a jump by 1e30 K/s. Times near 0.3 s are at least 5e-17 s apart, so the shortest step across the jump
/// already has an estimate above 1e12 K. The error names the start of this step, where the last output was made.
#[test]
fn a_jump_that_no_step_resolves_is_an_error() {
    let source = |_: [f64; 3], t: f64| if t < 0.3 { 0.0 } else { 1e30 };
    let mut times = Vec::new();
    let result = insulated(Value::History(&source), &[1.0], 1.0, |o| {
        assert!(times.len() < MANY, "still at {} s after {MANY} outputs", o.time);
        times.push(o.time);
    });
    match result {
        Err(ThermalError::StepTooSmall { time }) => {
            assert_eq!(Some(&time), times.last(), "outputs at {times:?}");
            assert!(time <= 0.3, "{time} s");
            // Smaller steps on the way to the jump lead closer to it. The first half of the way is free of any change.
            assert!(time > 0.15, "{time} s");
        }
        other => panic!("{other:?}, outputs at {times:?}"),
    }
}

/// A source that acts only for a short time in a long interval brings `0.1 K/s * 100 s = 10 K`, wherever it lies.
#[test]
fn a_short_pulse_in_a_table_is_not_skipped() {
    for start in [1e-3, 1000.0, 50_000.0, 86_000.0] {
        let pulse = [(start, 0.0), (start + 10.0, 0.1), (start + 100.0, 0.1), (start + 110.0, 0.0)];
        let mut last = 0.0;
        let result = insulated(Value::Table(&pulse), &[86_400.0], 1e-3, |o| last = o.values[0]);
        println!("pulse at {start} s: {result:?}, {last} K");
        assert_close(last, 310.0, 0.05, &format!("pulse at {start} s, {result:?}"));
    }
}

/// A prescribed temperature that starts to change slowly has its initial value at time 0, however long the interval is.
#[test]
fn a_long_interval_does_not_blur_time_zero() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let history = |_: [f64; 3], t: f64| 300.0 + 100.0 * (1.0 - (-t / 10.0).exp());
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(&history))]),
        ambient: named([("front", Value::Uniform(300.0))]),
        ..Default::default()
    };
    let mut outputs = Vec::new();
    let result =
        problem.solve_adaptive(Value::Uniform(300.0), &loads, &[1e6], 1e-3, |o| collect(&mut outputs, o));
    println!("{result:?}, bottom at time 0: {} K", outputs[0].values[0]);
    assert_close(outputs[0].values[0], 300.0, 1e-3, "bottom at time 0");
    result.expect("solvable");
}

/// A node with the rate 2·10⁴ 1/s after a jump of 100 K needs a first step of about 5 µs, also in an interval of a year.
#[test]
fn a_year_may_start_with_microseconds() {
    let mesh = one_element();
    let (model, _) = one_free_node();
    let capacities = named([("body", 0.012)]);
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(400.0))]),
        ..Default::default()
    };
    let mut last = 0.0;
    let result =
        problem.solve_adaptive(Value::Uniform(300.0), &loads, &[3.15e7], 1e-2, |o| last = o.values[3]);
    println!("{result:?}");
    result.expect("solvable");
    // Steady state of `4 T = 4 * 400`; the equation of node 3 has no contribution of a constant bottom.
    assert_close(last, 400.0, 1e-2, "final temperature");
}

/// Short intervals between long ones do not make the steps of the long ones start small again. The body follows a jump at
/// time 0 with a time constant of 0.5 s, so after the first two intervals only one step per interval is needed, with two
/// sizes and thus two matrices.
#[test]
fn short_intervals_do_not_shorten_long_ones() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(400.0))]),
        ..Default::default()
    };
    let run = |intervals: u32| {
        let ends: Vec<f64> = (1..=intervals).map(|i| f64::from(i.div_ceil(2) + i / 2 * 1000)).collect();
        problem.solve_adaptive(Value::Uniform(300.0), &loads, &ends, 1e-2, |_| ()).expect("solvable")
    };
    let [start, all] = [run(4), run(100)];
    println!("{start:?}, {all:?}");
    assert_eq!(all.accepted - start.accepted, 96);
    assert_eq!(all.rejected, start.rejected);
    assert!(all.factorizations <= start.factorizations + 2);
}

/// Without a jump, an interval starts with the step size of the one before. The rise t³ needs steps of 1/8 s for 1e-3 K at all
/// times, see `only_changes_of_third_order_limit_the_step`, so that only the first interval has to search for them.
#[test]
fn step_size_carries_over_to_the_next_interval() {
    let source = |_: [f64; 3], t: f64| 3.0 * t * t;
    let ends = [4.0, 8.0, 12.0, 16.0, 20.0];
    let run = |ends: &[f64]| insulated(Value::History(&source), ends, 1e-3, |_| ()).expect("solvable");
    let [first, all] = [run(&ends[..1]), run(&ends)];
    assert_eq!(first.accepted, 32);
    assert_eq!((all.accepted, all.rejected), (5 * 32, first.rejected));
    assert_eq!(all.factorizations, first.factorizations);
}

/// A pulse of nanoseconds next to an end of an interval of 10 s is not skipped either. The triangle brings
/// `4e9 K/s * 5e-9 s / 2 = 10 K`.
#[test]
fn a_tiny_pulse_at_an_end_is_not_skipped() {
    let pulses = [
        [(0.0, 0.0), (2.5e-9, 4e9), (5e-9, 0.0)],
        [(10.0 - 5e-9, 0.0), (10.0 - 2.5e-9, 4e9), (10.0, 0.0)],
        [(10.0, 0.0), (10.0 + 2.5e-9, 4e9), (10.0 + 5e-9, 0.0)],
    ];
    for pulse in pulses {
        let mut last = 0.0;
        let result = insulated(Value::Table(&pulse), &[10.0, 20.0], 1e-3, |o| last = o.values[0]);
        // Times near 10 s are 1.8e-15 s apart, which shifts the edges of the pulse by up to 1e-6 of its length.
        assert_close(last, 310.0, 0.05, &format!("{pulse:?}, {result:?}"));
    }
}

/// Pairs of a table that repeat a time, or differ from it only by rounding, are one kink, not two.
#[test]
fn repeated_times_of_a_table_do_not_stop_the_calculation() {
    for second in [0.3, 0.1 + 0.2] {
        let table = [(0.0, 0.0), (0.3, 1.0), (second, 1.0), (20.0, 1.0)];
        let mut last = 0.0;
        let result = insulated(Value::Table(&table), &[20.0], 1e-3, |o| last = o.values[0]);
        // The integral of the source: 0.15 + 19.7 K.
        assert_close(last, 319.85, 0.02, &format!("{second:?}, {result:?}"));
        result.expect("solvable");
    }
}

/// A jump is one also if its two times differ by rounding.
#[test]
fn a_jump_with_rounded_times_is_a_jump() {
    let table = [(0.3, 0.0), (0.1 + 0.2, 100.0)];
    let mut last = 0.0;
    match insulated(Value::Table(&table), &[1.0], 1e-3, |_| ()) {
        Err(ThermalError::Jump { quantity: "heat source", time, .. }) => assert_eq!(time, 0.3),
        other => panic!("{other:?}"),
    }
    for end in [0.3, 0.1 + 0.2] {
        insulated(Value::Table(&table), &[end, 1.0], 1e-3, |o| last = o.values[0]).expect("solvable");
        assert_close(last, 370.0, 1e-9, "100 K/s for 0.7 s");
    }
}

/// Pulses that are short compared with the whole interval, directly after its start and before its end. Each brings 10 K. The
/// steps follow its edges, which lie on numbers next to `end` and are rounded by up to 1e-5 of the pulse.
#[test]
fn pulses_beside_the_ends_of_long_intervals_are_not_skipped() {
    for (end, width) in [(100.0, 1e-7), (3600.0, 1e-6), (86_400.0, 1e-5), (3e7, 1e-7), (3e7, 1e-3)] {
        let power = 20.0 / width;
        let at_start = [(0.0, 0.0), (0.5 * width, power), (width, 0.0)];
        let at_end = [(end - width, 0.0), (end - 0.5 * width, power), (end, 0.0)];
        // Times near 3e7 s are 4e-9 s apart, too coarse for the shorter pulse.
        let pulses = if width / end < 1e-13 { vec![at_start] } else { vec![at_start, at_end] };
        for pulse in pulses {
            let mut last = 0.0;
            let result = insulated(Value::Table(&pulse), &[end], 1e-2, |o| last = o.values[0]);
            assert_close(last, 310.0, 0.1, &format!("{pulse:?}, {result:?}"));
        }
    }
}

/// A continuous course is no jump, also if the first steps are shorter than the distance from time 0 at which functions are
/// read. The jump at time 0 and the rate 2·10⁷ 1/s of node 3 need steps of nanoseconds in an interval of a year.
#[test]
fn a_continuous_function_is_no_jump_in_the_shortest_steps() {
    let mesh = one_element();
    let (model, _) = one_free_node();
    let capacities = named([("body", 1.2e-5)]);
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let history = |_: [f64; 3], t: f64| 400.0 + 100.0 * (1.0 - (-t / 1e-3).exp());
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(&history))]),
        ambient: named([("front", Value::History(&history))]),
        ..Default::default()
    };
    let mut last = 0.0;
    let result = problem.solve_adaptive(Value::Uniform(300.0), &loads, &[3e7], 1e-2, |o| last = o.values[3]);
    result.expect("solvable");
    assert_close(last, 500.0, 0.02, "final temperature");
}

/// Time that is a number of spacings of floating-point numbers after 0.3, or before it.
fn after(spacings: i32) -> f64 {
    0.3 + f64::from(spacings) * (0.3_f64.next_up() - 0.3)
}

/// Whatever rounding does to the times of a jump, it is at the end of the interval or an error. The bottom jumps by 100 K,
/// so node 3 must not leave the range between the old and the new temperature: a jump inside an interval would move it by
/// 150 K at once, see `a_hidden_jump_of_a_prescribed_temperature_is_an_error`.
#[test]
fn rounded_jumps_of_prescribed_temperatures_stay_at_the_end() {
    let mesh = one_element();
    // The rate 2·10¹³ 1/s needs steps as short as the time resolves.
    for capacity in [120.0, 1.2e-11] {
        let (model, _) = one_free_node();
        let problem = TransientConduction::new(
            &mesh,
            &model,
            &heat_capacities(&named([("body", capacity)])),
            &SparseCholesky,
        )
        .expect("valid model");
        for times in [[0, 0], [0, 1], [1, 1], [0, 50], [50, 50], [40, 100], [-100, -40], [-30, 30]] {
            let [first, second] = times.map(after);
            let table = [(first, 300.0), (second, 400.0)];
            let loads = ThermalLoads {
                temperatures: named([("bottom", Value::Table(&table))]),
                ambient: named([("front", Value::Table(&table))]),
                ..Default::default()
            };
            let mut outputs = Vec::new();
            let result = problem.solve_adaptive(Value::Uniform(300.0), &loads, &[0.3, 1.0], 1e-2, |o| {
                collect(&mut outputs, o);
            });
            let coldest = outputs.iter().map(|output| output.values[3]).fold(f64::MAX, f64::min);
            assert!(coldest >= 300.0 - 1e-2, "{capacity}, {times:?}: {coldest} K, {result:?}");
            if capacity > 1.0 {
                result.unwrap_or_else(|error| panic!("{times:?}: {error}"));
            }
        }
    }
}

/// The same with fixed steps.
#[test]
fn rounded_jumps_stay_at_the_end_with_fixed_steps() {
    let mesh = one_element();
    let (model, capacities) = one_free_node();
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let run = |times: [i32; 2]| {
        let [first, second] = times.map(after);
        let table = [(first, 300.0), (second, 400.0)];
        let loads = ThermalLoads {
            temperatures: named([("bottom", Value::Table(&table))]),
            ambient: named([("front", Value::Table(&table))]),
            ..Default::default()
        };
        let intervals = [Interval { end: 0.3, steps: 3 }, Interval { end: 1.0, steps: 20 }];
        let mut outputs = Vec::new();
        problem
            .solve(Value::Uniform(300.0), &loads, &intervals, TimeMethod::TrBdf2, |o| {
                outputs.push(o.values[3])
            })
            .expect("valid loads");
        outputs
    };
    let exact = run([0, 0]);
    for times in [[0, 1], [1, 1], [0, 50], [50, 50], [40, 100], [-100, -40], [-30, 30]] {
        assert_eq!(run(times), exact, "{times:?}");
    }
}

/// An interval needs a length that the time can resolve.
#[test]
fn ends_that_differ_only_by_rounding_are_refused() {
    let result = insulated(Value::Uniform(0.0), &[0.3, after(1), 1.0], 1e-3, |_| ());
    assert_eq!(result, Err(ThermalError::Interval(1)));
}

/// A jump of a function that lies after the end of an interval, but before the time at which its start is read, is reported if
/// steps are short enough to see it. The jump at 2·10⁻⁵ s would otherwise be applied at time 0, undone and applied again.
#[test]
fn a_function_that_jumps_just_after_the_start_is_an_error_for_short_steps() {
    let mesh = one_element();
    let (model, _) = one_free_node();
    let capacities = named([("body", 1.2e-5)]);
    let problem = TransientConduction::new(&mesh, &model, &heat_capacities(&capacities), &SparseCholesky)
        .expect("valid model");
    let history = |_: [f64; 3], t: f64| if t < 2e-5 { 300.0 } else { 400.0 };
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::History(&history))]),
        ambient: named([("front", Value::Uniform(400.0))]),
        ..Default::default()
    };
    match problem.solve_adaptive(Value::Uniform(300.0), &loads, &[3e7], 1e-2, |_| ()) {
        Err(ThermalError::Jump { quantity: "temperature", time, .. }) => {
            assert!((time / 2e-5 - 1.0).abs() < 1e-9, "{time} s");
        }
        other => panic!("{other:?}"),
    }
}

/// Output times and the jumps of all tables, without those that differ only by rounding.
#[test]
fn jumps_of_tables_become_ends_of_intervals() {
    let ambient = [(0.0, 300.0), (0.0, 310.0), (10.0, 320.0), (10.0, 330.0), (70.0, 330.0), (70.0, 340.0)];
    let source =
        [(after(1), 0.0), (after(1), 1.0), (5.0, 2.0), (5.0, 2.0), (after(1) + 9.7, 3.0), (10.0, 4.0)];
    let loads = ThermalLoads {
        ambient: named([("front", Value::Table(&ambient))]),
        sources: named([("body", Value::Table(&source))]),
        ..Default::default()
    };
    assert_eq!(loads.interval_ends(&[0.0, 0.3, 60.0]), [0.3, 10.0, 60.0]);
    assert_eq!(loads.interval_ends(&[60.0]), [after(1), 10.0, 60.0]);
    // One of the two times of the jump is that of the output, the other one is further away.
    let ambient = [(after(-100), 300.0), (after(-40), 310.0)];
    let loads = ThermalLoads { ambient: named([("front", Value::Table(&ambient))]), ..Default::default() };
    assert_eq!(loads.interval_ends(&[0.3, 60.0]), [0.3, 60.0]);
    assert!(loads.interval_ends(&[]).is_empty());
}

/// Several nearly equal times are one jump from the first to the last value. Only as many as rounding explains are taken together: a
/// table with times on another clock, too large to resolve its steps of 10 µs, is an error and not a single jump.
#[test]
fn groups_of_nearly_equal_times_are_one_jump() {
    let table = [(0.0, 0.0), (0.3, 0.0), (0.3, 50.0), (after(1), 100.0), (20.0, 100.0)];
    let mut last = 0.0;
    insulated(Value::Table(&table), &[0.3, 1.0], 1e-3, |o| last = o.values[0]).expect("solvable");
    assert_close(last, 370.0, 1e-9, "100 K/s for 0.7 s");

    let clock = 1.7e9;
    let table: Vec<_> = (0..1000).map(|i| (clock + 1e-5 * f64::from(i), f64::from(i))).collect();
    let result = insulated(Value::Table(&table), &[clock, clock + 1.0], 1e-3, |_| ());
    assert!(matches!(result, Err(ThermalError::Jump { .. })), "{result:?}");
}

/// An output function that fails ends the integration at once, and its error is returned.
#[test]
fn an_error_of_the_output_function_ends_the_integration() {
    #[derive(Debug)]
    enum Stop {
        Solver(ThermalError),
        Full(f64),
    }
    impl From<ThermalError> for Stop {
        fn from(error: ThermalError) -> Self {
            Self::Solver(error)
        }
    }
    let mesh = one_element();
    let model = model([("body", 1.0)], [], []);
    let problem =
        TransientConduction::new(&mesh, &model, &heat_capacities(&named([("body", 1.0)])), &SparseCholesky)
            .expect("valid model");
    let loads = ThermalLoads { sources: named([("body", Value::Uniform(1.0))]), ..Default::default() };
    let run = |tolerance: f64, last: f64| {
        let mut times = Vec::new();
        let result =
            problem.try_solve_adaptive(Value::Uniform(300.0), &loads, &[1.0, 2.0, 3.0], tolerance, |o| {
                times.push(o.time);
                if o.time >= last { Err(Stop::Full(o.time)) } else { Ok(()) }
            });
        (result, times)
    };
    for last in [0.0, 1.0, 2.0] {
        let (result, times) = run(1e-3, last);
        assert!(matches!(result, Err(Stop::Full(time)) if time == last), "{result:?}");
        assert_eq!(times.last(), Some(&last), "{times:?}");
    }
    assert!(run(1e-3, 9.0).0.is_ok());
    let (result, times) = run(-1.0, 9.0);
    assert!(
        matches!(result, Err(Stop::Solver(ThermalError::Tolerance(_)))) && times.is_empty(),
        "{result:?}"
    );
}

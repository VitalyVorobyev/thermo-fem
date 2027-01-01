//! Automatic step sizes on meshes: how the error follows the tolerance, a warm-up over many decades of time, and thin
//! layers in equilibrium.
//!
//! All errors are those of the time steps alone: the exact solution either lies in the finite element space, or is
//! replaced by an integration of the same mesh with given, far smaller steps.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::SQRT_2;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, StepStatistics, ThermalLoads, TimeMethod, TransientConduction,
    TransientTemperature, Value,
};
use validation::meshes::{Degree, block, divide, graded, grid};
use validation::quadrature::l2_error;

type Vector = [f64; 3];

/// Precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn constant(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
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

fn model(conductivity: f64, prescribed: &[&str]) -> ConductionModel {
    let conductivity = Conductivity::isotropic(conductivity).expect("positive");
    ConductionModel {
        conductivities: [("body".to_owned(), conductivity)].into(),
        prescribed: prescribed.iter().map(|&name| name.to_owned()).collect(),
        ..Default::default()
    }
}

fn capacities(value: f64) -> BTreeMap<String, f64> {
    [("body".to_owned(), value)].into()
}

/// Far more steps than any case here needs, so that a faulty step size ends in a message and not in a long wait.
const MANY: usize = 5_000;

/// Integrates with automatic steps over `[0, end]`, and checks the number of outputs, the heat and the last time. `heat`
/// in J is the scale for the precision of the heat.
#[track_caller]
fn adapt(
    problem: &TransientConduction<'_>,
    initial: Value<'_>,
    loads: &ThermalLoads<'_>,
    end: f64,
    tolerance: f64,
    heat: f64,
) -> (Vec<TransientTemperature>, StepStatistics) {
    let mut outputs: Vec<TransientTemperature> = Vec::new();
    let statistics = problem
        .solve_adaptive(initial, loads, &[end], tolerance, |o| {
            assert!(outputs.len() < MANY, "still at {} s after {MANY} outputs", o.time);
            outputs.push(o.clone());
        })
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(outputs.len(), statistics.accepted + 1, "outputs, {statistics:?}");
    let last = outputs.last().map(|output| output.time);
    assert_eq!(last, Some(end), "time of the last output, {statistics:?}");
    for output in &outputs {
        let difference = (entered(&output.heat) - output.stored).abs();
        assert!(
            difference <= SOLVER_PRECISION * heat,
            "{} J entered and {} J are stored until {} s",
            entered(&output.heat),
            output.stored,
            output.time
        );
    }
    (outputs, statistics)
}

const SIZE: Vector = [0.1, 0.08, 0.06];
const CONDUCTIVITY: f64 = 5.0;
const CAPACITY: f64 = 2e6;

/// Course of the temperature in K and its rate, and the shape of the field, its gradient and its Laplacian. With
/// `T = 350 + u(t) φ(x)`, the heat equation needs the source `Q = ρ c u' φ - k u Δφ`.
fn course(t: f64) -> [f64; 2] {
    let (phase, fading) = (0.03 * t + 0.4, 10.0 * (-0.02 * t).exp());
    [20.0 * phase.sin() + fading, 0.6 * phase.cos() - 0.02 * fading]
}

fn shape(degree: Degree, [x, y, z]: Vector) -> (f64, Vector, f64) {
    let linear = 1.0 + 6.0 * x - 5.0 * y + 4.0 * z;
    match degree {
        Degree::Linear => (linear, [6.0, -5.0, 4.0], 0.0),
        Degree::Quadratic => (
            linear + 40.0 * x * x - 30.0 * y * y + 50.0 * x * z,
            [6.0 + 80.0 * x + 50.0 * z, -5.0 - 60.0 * y, 4.0 + 50.0 * x],
            20.0,
        ),
    }
}

/// The error follows the tolerance as `tolerance^(2/3)`.
///
/// A step Δt adds the error `c Δt³` of the third order, and the estimate keeps this near the tolerance, so
/// `Δt ∝ tolerance^(1/3)`. The end needs `1 / Δt` steps, whose errors add up to `c Δt² ∝ tolerance^(2/3)`. A tolerance
/// 8⁴ = 4096 times smaller makes all steps 2⁴ times smaller and the error 256 times.
///
/// Sizes change only by factors of two, so a step lies between the largest one allowed and half of it. The error
/// `∝ Δt²` of either calculation is therefore uncertain by a factor of up to 4, and so is the ratio: 64 to 1024. A method of
/// first order, with the error `∝ tolerance^(1/2)`, gives 64 at best, and a limit for the error per second instead of per
/// step gives 4096.
///
/// The field lies in the space of the elements, so all errors come from the steps. The faces `x0` and `z1` have
/// prescribed temperatures that change. The estimate of a step is not below its true error, for modes of any rate that decay
/// or follow a cubic course (checked in `thermo-fem/tests/adaptive.rs`), and errors do not grow afterwards. So the
/// error is at most the tolerance times the number of steps. This holds in the L2 norm, relative to a uniform field of 1 K.
#[test]
fn error_follows_the_tolerance() {
    const END: f64 = 100.0;
    let volume: f64 = SIZE.iter().product();
    let faces: [(&str, usize, f64); 4] = [("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0)];
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(block(degree, SIZE, [3, 2, 2], 0.15)).expect("valid mesh");
        let exact = |x: Vector, t: f64| 350.0 + course(t)[0] * shape(degree, x).0;
        let source = |x: Vector, t: f64| {
            let ([value, rate], (shape, _, laplacian)) = (course(t), shape(degree, x));
            CAPACITY * rate * shape - CONDUCTIVITY * value * laplacian
        };
        let fluxes = faces.map(|(_, axis, sign)| {
            move |x: Vector, t: f64| sign * CONDUCTIVITY * course(t)[0] * shape(degree, x).1[axis]
        });
        let mut loads = ThermalLoads::default();
        for name in ["x0", "z1"] {
            loads.temperatures.insert(name.into(), Value::History(&exact));
        }
        for ((name, ..), flux) in faces.iter().zip(&fluxes) {
            loads.fluxes.insert((*name).into(), Value::History(flux));
        }
        loads.sources.insert("body".into(), Value::History(&source));
        let problem = TransientConduction::new(
            &mesh,
            &model(CONDUCTIVITY, &["x0", "z1"]),
            &constant(&capacities(CAPACITY)),
            &SparseCholesky,
        )
        .expect("valid model");
        let initial = |x: Vector| exact(x, 0.0);
        let errors = [0, 1, 2, 3, 4].map(|i| {
            let tolerance = 0.02 / 8.0_f64.powi(i);
            let heat = CAPACITY * volume * 400.0;
            let (outputs, statistics) =
                adapt(&problem, Value::Function(&initial), &loads, END, tolerance, heat);
            let error = outputs
                .iter()
                .map(|output| l2_error(&mesh, &output.values, |x| exact(x, output.time)) / volume.sqrt())
                .fold(0.0, f64::max);
            println!("{degree:?}, {tolerance:.2e} K: error {error:.2e} K, {statistics:?}");
            let sum = tolerance * statistics.accepted as f64;
            assert!(error <= sum, "{degree:?}, {tolerance:e} K: error {error:e} K, {statistics:?}");
            error
        });
        let ratio = errors[0] / errors[4];
        assert!(
            (64.0..=1024.0).contains(&ratio),
            "{degree:?}: errors {errors:?} K, ratio {ratio} not near 256"
        );
    }
}

const COLD: f64 = 293.15;
const HOT: f64 = 393.15;
const BAR: Vector = [0.1, 0.01, 0.01];
const BAR_CONDUCTIVITY: f64 = 167.0;
const BAR_CAPACITY: f64 = 2.43e6;

/// Cold bar whose end `x0` jumps to the hot temperature at time 0.
fn hot_end() -> (ConductionModel, ThermalLoads<'static>) {
    let mut loads = ThermalLoads::default();
    loads.temperatures.insert("x0".into(), Value::Uniform(HOT));
    (model(BAR_CONDUCTIVITY, &["x0"]), loads)
}

/// Every single step after a jump, measured against the solution of the same mesh from the state at its start, with 64
/// smaller steps. These are 4096 times more accurate if the step resolves the change, and always damp what it does not.
///
/// The loads are constant, so the error is a sum of modes that are orthogonal in the inner product `∫ ρ c u v dV`. For
/// each mode the estimate is not below the true error, whatever the step (checked for the scalar equation in
/// `thermo-fem/tests/adaptive.rs`). So the L2 norm of the error is at most that of the estimate, and this is at most
/// `√V` times its largest value, which on linear elements is one at a node:
///
/// ```text
/// ‖error‖ / √V ≤ ‖E‖ / √V ≤ max |E| ≤ tolerance .
/// ```
///
/// The steps must not be needlessly small either. Half the largest size, and half of that as a reserve that saves
/// factorizations, give an error of 1/64 of the tolerance.
#[test]
fn error_of_each_step_after_a_jump() {
    const TOLERANCE: f64 = 0.1;
    let mesh = Mesh::new(block(Degree::Linear, BAR, [20, 1, 1], 0.15)).expect("valid mesh");
    let (model, loads) = hot_end();
    let problem =
        TransientConduction::new(&mesh, &model, &constant(&capacities(BAR_CAPACITY)), &SparseCholesky)
            .expect("valid model");
    let volume: f64 = BAR.iter().product();
    let heat = BAR_CAPACITY * volume * HOT;
    let (outputs, statistics) = adapt(&problem, Value::Uniform(COLD), &loads, 1000.0, TOLERANCE, heat);
    let key = |x: Vector| x.map(f64::to_bits);
    let nodes: HashMap<_, _> = mesh.nodes().iter().enumerate().map(|(i, &x)| (key(x), i)).collect();
    let (mut largest, mut at_nodes) = (0.0_f64, 0.0_f64);
    for pair in outputs.windows(2) {
        let size = pair[1].time - pair[0].time;
        let start = |x: Vector| pair[0].values[nodes[&key(x)]];
        let mut end = Vec::new();
        problem
            .solve(
                Value::Function(&start),
                &loads,
                &[Interval { end: size, steps: 64 }],
                TimeMethod::TrBdf2,
                |o| end.clone_from(&o.values),
            )
            .expect("valid loads");
        let differences: Vec<_> = pair[1].values.iter().zip(&end).map(|(a, b)| a - b).collect();
        let error = l2_error(&mesh, &differences, |_| 0.0) / volume.sqrt();
        // 1 % for the error of the smaller steps.
        assert!(
            error <= 1.01 * TOLERANCE,
            "error {error:e} K in the step of {size} s from {} s",
            pair[0].time
        );
        largest = largest.max(error);
        at_nodes = at_nodes.max(largest_difference(&pair[1].values, &end));
    }
    println!("{statistics:?}: largest error of a step {largest:.2e} K, at a node {at_nodes:.2e} K");
    assert!(at_nodes >= TOLERANCE / 64.0, "largest error of a step {at_nodes:e} K, {statistics:?}");
}

/// Warm-up from the first 0.01 ms, when the heat reaches the first element of 0.1 mm, to 1000 s, when the bar is hot:
/// eight decades.
///
/// While the heat has not reached the far end, the temperature depends only on `x / √(a t)`, and
/// `max |t³ ∂³T/∂t³| = 0.577 J` for a jump by J, from the exact solution `J erfc(x / √(4 a t))`. A step has the error
/// `0.0404 Δt³ ∂³T/∂t³`, so the largest step for a tolerance is a fixed fraction of the time,
///
/// ```text
/// Δt / t = (tolerance / (0.0404 · 0.577 J))^(1/3) = 0.35      for J = 100 K and 0.1 K ,
/// ```
///
/// which makes `ln(t₂ / t₁) t / Δt` steps from t₁ to t₂. Here t₁ is the end of the first step. Four times as many are
/// allowed: a factor of 2 because sizes change by factors of two, and another one as a reserve that saves factorizations.
///
/// 1024 equal steps of 0.98 s must still be less accurate. The comparison is at the times 1000 s / 2^i, where both have
/// outputs. The reference has 32 steps between each two of these times, with an error of about
/// `0.0404 · 0.577 J / 32² = 2e-3` K.
#[test]
fn a_warm_up_over_decades_takes_few_steps() {
    const END: f64 = 1000.0;
    const TOLERANCE: f64 = 0.1;
    const EQUAL: usize = 1024;
    let layers = graded(BAR[0], 30, 200.0);
    let width = [0.0, BAR[1]];
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(grid(degree, [&layers, &width, &width])).expect("valid mesh");
        let (model, loads) = hot_end();
        let problem =
            TransientConduction::new(&mesh, &model, &constant(&capacities(BAR_CAPACITY)), &SparseCholesky)
                .expect("valid model");
        let volume: f64 = BAR.iter().product();
        let heat = BAR_CAPACITY * volume * HOT;
        let solve = |intervals: &[Interval]| {
            let mut outputs: Vec<TransientTemperature> = Vec::new();
            problem
                .solve(Value::Uniform(COLD), &loads, intervals, TimeMethod::TrBdf2, |o| {
                    outputs.push(o.clone())
                })
                .expect("valid loads");
            outputs
        };
        let (outputs, statistics) = adapt(&problem, Value::Uniform(COLD), &loads, END, TOLERANCE, heat);
        let sizes: Vec<_> = outputs.windows(2).map(|pair| pair[1].time - pair[0].time).collect();
        let equal = solve(&[Interval { end: END, steps: EQUAL }]);

        // Halving the interval 10 times gives the size of the equal steps.
        let times: Vec<_> = (0..=10).rev().map(|i| END / 2.0_f64.powi(i)).collect();
        let earlier = (11..=30).rev().map(|i| END / 2.0_f64.powi(i));
        let reference: Vec<_> =
            earlier.chain(times.iter().copied()).map(|end| Interval { end, steps: 32 }).collect();
        let reference = solve(&reference);
        let at = |outputs: &[TransientTemperature], time: f64| {
            let found = outputs.iter().find(|output| (output.time - time).abs() <= 1e-9 * time);
            found.unwrap_or_else(|| panic!("no output at {time} s")).values.clone()
        };
        let error = |outputs: &[TransientTemperature]| {
            let errors = times.iter().map(|&t| largest_difference(&at(outputs, t), &at(&reference, t)));
            errors.fold(0.0, f64::max)
        };
        let (error, by_equal) = (error(&outputs), error(&equal));
        println!(
            "{degree:?}: {statistics:?}, steps from {:.1e} to {:.1e} s, error {error:.2e} K; {by_equal:.2e} K with {EQUAL} equal steps",
            sizes[0],
            sizes.iter().copied().fold(0.0, f64::max)
        );
        let relative = (TOLERANCE / (0.0404 * 0.577 * (HOT - COLD))).cbrt();
        let allowed = (4.0 * (END / sizes[0]).ln() / relative).ceil() as usize;
        assert!(statistics.accepted <= allowed, "{degree:?}: {statistics:?}, but {allowed} steps suffice");
        assert!(error < by_equal, "{degree:?}: error {error} K, {by_equal} K with {EQUAL} equal steps");
        // The first step is close to the right size: one 16 times longer has an error above the tolerance.
        let longer = 16.0 * sizes[0];
        let [one, many] =
            [1, 64].map(|steps| solve(&[Interval { end: longer, steps }]).pop().expect("outputs"));
        let error = largest_difference(&one.values, &many.values);
        assert!(error > TOLERANCE, "{degree:?}: a first step of {longer} s has an error of only {error} K");
        // Steps grow through all powers of two, and each needs its matrix once.
        let powers = (sizes.iter().copied().fold(0.0, f64::max) / sizes[0]).log2().round() as usize + 1;
        assert!(statistics.rejected <= 2, "{degree:?}: {statistics:?}");
        assert!(statistics.factorizations <= powers + 2, "{degree:?}: {statistics:?}, {powers} sizes");
        // The slowest mode has fallen to exp(-17) of 100 K. What remains are the errors of the last step, up to the
        // tolerance, and of those before, which long steps reduce at least by a factor of 4.8 each.
        let last = &outputs[outputs.len() - 1];
        let missing = largest_difference(&last.values, &vec![HOT; last.values.len()]);
        assert!(missing <= 2.0 * TOLERANCE, "{degree:?}: {missing} K below the final temperature");
        if degree == Degree::Linear {
            // Errors do not grow in the L2 norm, so they add up at most, see `error_of_each_step_after_a_jump`.
            let sum = TOLERANCE * statistics.accepted as f64;
            for &time in &times {
                let (found, expected) = (at(&outputs, time), at(&reference, time));
                let differences: Vec<_> = found.iter().zip(&expected).map(|(a, b)| a - b).collect();
                let error = l2_error(&mesh, &differences, |_| 0.0) / volume.sqrt();
                assert!(error <= sum, "error {error} K at {time} s, {statistics:?}");
            }
        }
    }
}

/// The tolerance holds for every node, also if only a few of them change. One corner of a block has a source with the
/// course t², and the conductivity is so low that no heat leaves it: `C T' = f t²`. So node i warms by `a_i t³`, and
/// a step has the true error and the estimate `(3 √2 - 4) a_i Δt³`, see `thermo-fem/tests/adaptive.rs`. One step of 1 s with
/// given steps shows `a_i`, multiplied by `3 √2 - 3`.
///
/// The tolerance is chosen so that the node with the largest `a_i` allows steps of 1/16 of the interval with 10 %
/// reserve, but not of 1/8, whose error is 8 times larger. A mean over the nodes would allow that, because it is less
/// than 1/8 of the maximum.
#[test]
fn tolerance_holds_for_the_node_with_the_largest_error() {
    const END: f64 = 8.0;
    let corner = |x: Vector| x[0] < 0.125 * SIZE[0] && x[1] < 0.25 * SIZE[1] && x[2] < 0.25 * SIZE[2];
    let whole = block(Degree::Linear, SIZE, [8, 4, 4], 0.0);
    let mesh = Mesh::new(divide(whole, ["cold", "warm"], "joint", corner)).expect("valid mesh");
    let conductivity = Conductivity::isotropic(1e-9).expect("positive");
    let model = ConductionModel {
        conductivities: ["cold", "warm"].map(|name| (name.to_owned(), conductivity.clone())).into(),
        ..Default::default()
    };
    let capacities = ["cold", "warm"].map(|name| (name.to_owned(), CAPACITY)).into();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let source = |_: Vector, t: f64| 3.0 * CAPACITY * t * t;
    let mut loads = ThermalLoads::default();
    loads.sources.insert("warm".into(), Value::History(&source));

    let mut rises = Vec::new();
    problem
        .solve(Value::Uniform(COLD), &loads, &[Interval { end: 1.0, steps: 1 }], TimeMethod::TrBdf2, |o| {
            rises = o.values.iter().map(|value| (value - COLD) / (3.0 * SQRT_2 - 3.0)).collect();
        })
        .expect("valid loads");
    let largest = rises.iter().map(|rise| rise.abs()).fold(0.0, f64::max);
    let mean = (rises.iter().map(|rise| rise * rise).sum::<f64>() / rises.len() as f64).sqrt();
    assert!(mean < largest / 8.0, "root mean square {mean}, maximum {largest}");

    let error = |size: f64| (3.0 * SQRT_2 - 4.0) * largest * size.powi(3);
    let tolerance = 1.1 * error(END / 16.0);
    let heat = CAPACITY * SIZE.iter().product::<f64>() * COLD;
    let (outputs, statistics) = adapt(&problem, Value::Uniform(COLD), &loads, END, tolerance, heat);
    println!("root mean square {mean:.3}, maximum {largest:.3}: {statistics:?}");
    for pair in outputs.windows(2) {
        let size = pair[1].time - pair[0].time;
        assert!(
            error(size) <= tolerance,
            "a step of {size} s has the error {:e} K, tolerance {tolerance:e} K",
            error(size)
        );
    }
}

/// A bar with thin layers in equilibrium, over 500 days. Conductances are so large there that rounding errors could look
/// like a change of the temperature. No step may be rejected for that, and even a start with a millionth of the interval
/// reaches the end after 20 doublings.
#[test]
fn rounding_in_thin_layers_does_not_limit_the_step() {
    const LEVEL: f64 = 300.0;
    let layers = graded(0.02, 16, 2e4);
    let width = [0.0, 0.002];
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(grid(degree, [&layers, &width, &width])).expect("valid mesh");
        let problem = TransientConduction::new(
            &mesh,
            &model(390.0, &[]),
            &constant(&capacities(3.45e6)),
            &SparseCholesky,
        )
        .expect("valid model");
        let heat = 3.45e6 * 0.02 * 0.002 * 0.002 * LEVEL;
        let loads = ThermalLoads::default();
        let (outputs, statistics) =
            adapt(&problem, Value::Uniform(LEVEL), &loads, 500.0 * 86400.0, 1e-3, heat);
        println!("{degree:?}: {statistics:?}");
        assert!(statistics.accepted <= 21 && statistics.rejected == 0, "{degree:?}: {statistics:?}");
        for output in &outputs {
            let drift = largest_difference(&output.values, &vec![LEVEL; output.values.len()]) / LEVEL;
            assert!(
                drift <= SOLVER_PRECISION,
                "{degree:?}: relative drift {drift:e} until {} s",
                output.time
            );
        }
    }
}

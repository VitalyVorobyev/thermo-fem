//! Radiation between surfaces in transient problems, against exact solutions and ordinary differential equations.
//!
//! Bodies that conduct so well that each of them has one temperature turn into a few ordinary differential equations. Octahedra inside each other keep the radiosity
//! uniform, so the exchange between them has a closed form, and the meshes add no error to it. Where the temperature varies inside the parts, the solution is a
//! manufactured one, or the heat of every single part is compared with the radiation that it received.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::SQRT_2;

use thermo_fem::enclosure::{Enclosure, ViewFactors};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::thermal::{
    ConductionModel, InitialTemperature, Interval, STEFAN_BOLTZMANN, SteadyConduction, StepStatistics,
    ThermalLoads, TimeMethod, TransientConduction, TransientTemperature, Value,
};
use validation::meshes::{Degree, add_outer_faces, hollow_sphere, layered};
use validation::ties::{Vector, cuboid, dot, integrals_by_region, join, length, part, unit, without};

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
/// Largest difference between the heat that a part received and the heat stored in it, and largest sum of the heat that the surfaces of a closed enclosure
/// received, relative to the exchanged heat. Both vanish but for rounding, whatever the errors of view factors and time steps.
const BALANCE: f64 = 1e-10;
/// Width in m of the slits between parts that would otherwise touch, because nodes of separate parts must not coincide.
const SLIT: f64 = 1e-6;
/// Conductance in W/(m² K) through each part that has practically one temperature, see [`lumped`].
const ISOTHERMAL: f64 = 1e6;
/// Largest difference in K between a node of such a part and the mean of the part, see [`lumped`].
const SPREAD: f64 = 1.0;
/// Far more steps than any case here needs, so that a faulty step size ends in a message and not in a long wait.
const MANY: usize = 5_000;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const METHODS: [(TimeMethod, f64); 2] = [(TimeMethod::TrBdf2, 2.0), (TimeMethod::BackwardEuler, 1.0)];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn names<'a>(names: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    names.into_iter().map(str::to_owned).collect()
}

fn mesh(data: MeshData) -> Mesh {
    Mesh::new(data).expect("valid mesh")
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn constant(value: f64) -> HeatCapacity {
    HeatCapacity::constant(value).expect("positive")
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b.abs()) })
}

fn range(values: &[f64]) -> f64 {
    let (low, high) = values.iter().fold((f64::MAX, f64::MIN), |(low, high), &v| (low.min(v), high.max(v)));
    high - low
}

/// Emissive power `σ T⁴` in W/m² of a black surface.
fn emission(t: f64) -> f64 {
    STEFAN_BOLTZMANN * t.powi(4)
}

/// A problem with the mesh and the properties that the checks of its results need.
struct Problem<'a> {
    mesh: &'a Mesh,
    model: &'a ConductionModel,
    capacities: BTreeMap<String, HeatCapacity>,
    transient: TransientConduction<'a>,
}

impl<'a> Problem<'a> {
    fn new(mesh: &'a Mesh, model: &'a ConductionModel, capacities: BTreeMap<String, HeatCapacity>) -> Self {
        let transient =
            TransientConduction::new(mesh, model, &capacities, &SparseCholesky).expect("valid model");
        Self { mesh, model, capacities, transient }
    }

    /// Result at the start and after every step, with [checked](Self::check_heat) heat.
    #[track_caller]
    fn fixed(
        &self,
        initial: &[f64],
        loads: &ThermalLoads<'_>,
        intervals: &[Interval],
        method: TimeMethod,
    ) -> Vec<TransientTemperature> {
        let mut outputs = Vec::new();
        self.transient
            .solve(InitialTemperature::Nodal(initial), loads, intervals, method, |o| outputs.push(o.clone()))
            .unwrap_or_else(|error| panic!("{method:?}: {error}"));
        self.check_heat(initial, &outputs);
        outputs
    }

    #[track_caller]
    fn adaptive(
        &self,
        initial: &[f64],
        loads: &ThermalLoads<'_>,
        ends: &[f64],
        tolerance: f64,
    ) -> (Vec<TransientTemperature>, StepStatistics) {
        let mut outputs: Vec<TransientTemperature> = Vec::new();
        let statistics = self
            .transient
            .solve_adaptive(InitialTemperature::Nodal(initial), loads, ends, tolerance, |o| {
                assert!(outputs.len() < MANY, "still at {} s after {MANY} outputs", o.time);
                outputs.push(o.clone());
            })
            .unwrap_or_else(|error| panic!("{tolerance} K: {error}"));
        self.check_heat(initial, &outputs);
        (outputs, statistics)
    }

    /// What holds at every time, for every step size and every view factor:
    ///
    /// - The surfaces of a closed enclosure receive nothing together.
    /// - The heat that entered is the heat stored.
    /// - The same for every part with a constant heat capacity: `Σ Q = ρ c ∫ (T - T_0) dV`, integrated here. The names of the surfaces of a part begin with that of its region. A mistake that
    ///   moves heat from one surface to another one leaves the sum as it is, but not the parts.
    #[track_caller]
    fn check_heat(&self, initial: &[f64], outputs: &[TransientTemperature]) {
        let exchanged = largest(
            outputs
                .iter()
                .map(|o| o.heat.radiation.values().map(|q| q.abs()).sum::<f64>().max(o.stored.abs())),
        );
        let limit = BALANCE * exchanged;
        for TransientTemperature { time, values, heat, stored, .. } in outputs {
            for (name, enclosure) in self.model.enclosures.iter().filter(|(_, e)| !e.is_open) {
                let sum: f64 = enclosure.emissivities.keys().map(|surface| heat.radiation[surface]).sum();
                assert!(sum.abs() <= limit, "{name} keeps {sum:e} of {exchanged} J until {time} s");
            }
            let entered = heat.net_flow();
            assert!(
                (entered - stored).abs() <= limit,
                "{entered} J entered and {stored} J are stored until {time} s, limit {limit:e}"
            );
            let change: Vec<_> = values.iter().zip(initial).map(|(t, start)| t - start).collect();
            let warming = integrals_by_region(self.mesh, &change, |_, _| 1.0);
            for (region, warming) in self.mesh.regions().iter().zip(warming) {
                let capacity = &self.capacities[region.name()];
                let Some(capacity) = capacity.at(1.0).filter(|_| capacity.at(1e6).is_some()) else {
                    continue;
                };
                let own = |surface: &String| {
                    surface.strip_prefix(region.name()).is_some_and(|rest| rest.starts_with('_'))
                };
                let entries =
                    [&heat.prescribed, &heat.convection, &heat.radiation, &heat.fluxes, &heat.sources];
                let all = entries.into_iter().flatten();
                let received: f64 =
                    all.filter(|(name, _)| own(name) || *name == region.name()).map(|(_, q)| q).sum();
                let kept = capacity * warming;
                assert!(
                    (received - kept).abs() <= limit,
                    "{} received {received} J and stores {kept} J until {time} s, limit {limit:e}",
                    region.name()
                );
            }
        }
    }
}

/// Temperature of every node from the index of its region and its position.
fn nodal(mesh: &Mesh, temperature: impl Fn(usize, Vector) -> f64) -> Vec<f64> {
    let mut values = vec![f64::NAN; mesh.nodes().len()];
    for (i, region) in mesh.regions().iter().enumerate() {
        for &e in region.elements() {
            for &n in mesh.elements().nodes(e) {
                values[n] = temperature(i, mesh.nodes()[n]);
            }
        }
    }
    values
}

/// Solution of `y' = f(t, y)` at the ascending `times`, of which the first one belongs to `start`. The classical Runge–Kutta method with twice as many steps until the
/// result no longer changes by 1e-12 of its value. Between two times, `f` must be smooth.
fn follow<const N: usize>(
    start: [f64; N],
    times: &[f64],
    f: impl Fn(f64, [f64; N]) -> [f64; N],
) -> Vec<[f64; N]> {
    let advance = |y: [f64; N], from: f64, to: f64, steps: usize| {
        let h = (to - from) / steps as f64;
        (0..steps).fold(y, |y, i| {
            let t = from + h * i as f64;
            let plus = |k: [f64; N], by: f64| std::array::from_fn(|n| y[n] + by * k[n]);
            let k1 = f(t, y);
            let k2 = f(t + 0.5 * h, plus(k1, 0.5 * h));
            let k3 = f(t + 0.5 * h, plus(k2, 0.5 * h));
            let k4 = f(t + h, plus(k3, h));
            std::array::from_fn(|n| y[n] + h / 6.0 * (k1[n] + 2.0 * k2[n] + 2.0 * k3[n] + k4[n]))
        })
    };
    let mut all = vec![start];
    for pair in times.windows(2) {
        let y = all[all.len() - 1];
        let mut found = advance(y, pair[0], pair[1], 16);
        for doubling in 1.. {
            assert!(doubling < 14, "no solution between {} and {} s", pair[0], pair[1]);
            let before = std::mem::replace(&mut found, advance(y, pair[0], pair[1], 16 << doubling));
            if (0..N).all(|n| (found[n] - before[n]).abs() <= 1e-12 * found[n].abs()) {
                break;
            }
        }
        all.push(found);
    }
    all
}

fn times(outputs: &[TransientTemperature]) -> Vec<f64> {
    outputs.iter().map(|output| output.time).collect()
}

/// Mean temperature of every part, and the largest difference of a node from the mean of its part.
fn means(mesh: &Mesh, values: &[f64]) -> (Vec<f64>, f64) {
    let volumes = integrals_by_region(mesh, &vec![1.0; values.len()], |_, _| 1.0);
    let integrals = integrals_by_region(mesh, values, |_, _| 1.0);
    let means: Vec<_> = integrals.iter().zip(&volumes).map(|(integral, volume)| integral / volume).collect();
    let uniform = nodal(mesh, |region, _| means[region]);
    let spread = largest(values.iter().zip(uniform).map(|(t, mean)| t - mean));
    (means, spread)
}

/// Largest difference in K of the mean temperature of any part at any time from `expected`, after a check that no node differs from this mean by more than [`SPREAD`].
#[track_caller]
fn lumped_error<const N: usize>(mesh: &Mesh, outputs: &[TransientTemperature], expected: &[[f64; N]]) -> f64 {
    assert_eq!(outputs.len(), expected.len(), "one state for each output");
    largest(outputs.iter().zip(expected).map(|(output, state)| {
        let (means, spread) = means(mesh, &output.values);
        assert!(spread <= SPREAD, "temperatures in a part differ by {spread} K at {} s", output.time);
        largest(means.iter().zip(state).map(|(found, exact)| found - exact))
    }))
}

/// Orders of convergence from errors for steps that are halved each time.
fn orders(errors: &[f64]) -> Vec<f64> {
    errors.windows(2).map(|pair| (pair[0] / pair[1]).log2()).collect()
}

/// Octahedral shells `s0`, `s1`, ... around each other, each between two distances of the corners from the centre, with the surfaces `bottom` inside and `top` outside, such as `s0_top`.
fn shells(degree: Degree, radii: &[[f64; 2]]) -> Mesh {
    mesh(join(
        radii.iter().enumerate().map(|(i, &radii)| part(straight_shell(degree, radii), &format!("s{i}"))),
    ))
}

fn straight_shell(degree: Degree, radii: [f64; 2]) -> MeshData {
    let mut shell = hollow_sphere(degree, radii, 0);
    if let Elements::Tet10(elements) = &shell.elements {
        for nodes in elements {
            for (edge, &middle) in [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]].iter().zip(&nodes[4..]) {
                let [a, b] = edge.map(|c: usize| shell.nodes[nodes[c]]);
                shell.nodes[middle] = std::array::from_fn(|d| a[d].midpoint(b[d]));
            }
        }
    }
    shell
}

/// Area in m² of an octahedron whose corners have the distance `r` from the centre: eight triangles with sides of `√2 r`.
fn area(r: f64) -> f64 {
    4.0 * 3.0_f64.sqrt() * r * r
}

/// Volume in m³ between two octahedra, each of which has `4/3 r³`.
fn volume([inner, outer]: [f64; 2]) -> f64 {
    4.0 / 3.0 * (outer.powi(3) - inner.powi(3))
}

/// Conductance `Q / (E_1 - E_2)` in m² of the gap between two octahedra at the distances `radii` with the given emissivities. The inner one does not see itself, so its view factor
/// to the outer one is 1 and that in the other direction the ratio of the areas:
///
/// ```text
/// Q = A_1 (E_1 - E_2) / (1/ε_1 + A_1/A_2 (1/ε_2 - 1)) .
/// ```
fn gap(radii: [f64; 2], emissivities: [f64; 2]) -> f64 {
    let ([a1, a2], [e1, e2]) = (radii.map(area), emissivities);
    a1 / (1.0 / e1 + a1 / a2 * (1.0 / e2 - 1.0))
}

/// Model of octahedral shells between the distances `radii` that conduct so well that each has one temperature.
///
/// The largest flux here is `q` = 20 kW/m². With the conductance `h` from the inside to the outside, the temperature changes by about `q / h` = 0.02 K across a part, and its surface differs from the mean by a third
/// of it. This changes the emission of a body of 1000 K by 3e-5, and its temperature by less than 0.01 K on the way, far less than the errors of the time steps compared here. Along the surface, between the edges and the middle of
/// the triangles, temperatures differ more, up to some tenths of a kelvin. With the mean unchanged, this matters only in second order, `6 (δT / T)²` of the emission or 1e-5 for 1 K.
///
/// A larger conductance would not improve the tests: temperatures of several hundred kelvins have rounding errors of 1e-13 K, and times `h` and the duration, these would become visible in the
/// balance of the heat.
fn lumped<'a>(
    mesh: &Mesh,
    radii: &[[f64; 2]],
    enclosures: impl IntoIterator<Item = (&'a str, Enclosure)>,
) -> ConductionModel {
    let thickness = |[inner, outer]: [f64; 2]| (outer - inner) / 3.0_f64.sqrt();
    let parts = mesh.regions().iter().zip(radii);
    ConductionModel {
        conductivities: parts
            .map(|(region, &radii)| (region.name().to_owned(), isotropic(ISOTHERMAL * thickness(radii))))
            .collect(),
        enclosures: named(enclosures),
        ..Default::default()
    }
}

/// Body in a closed enclosure whose wall has a prescribed temperature. With the conductance `g` of the gap, the body cools or warms as
///
/// ```text
/// ρ c V dT/dt = -g σ (T⁴ - T_w⁴) ,
/// ```
///
/// which has the solution, for `β = g σ / (ρ c V)`,
///
/// ```text
/// β t = F(T) - F(T_0) ,   F(T) = [ln(|T + T_w| / |T - T_w|) / 4 + arctan(T / T_w) / 2] / T_w³ .
/// ```
///
/// This is how a body cools that radiates to surroundings with the emissivity `g / A`. The test fails if the irradiation of a stage belongs to an earlier temperature, which gives
/// order 1 or an error that no step size removes.
#[test]
fn body_cools_along_the_exact_curve() {
    const RADII: [[f64; 2]; 2] = [[0.05, 0.1], [0.12, 0.13]];
    const CAPACITY: f64 = 3e6;
    for degree in DEGREES {
        let mesh = shells(degree, &RADII);
        for (emissivities, [start, wall]) in
            [([0.8, 0.3], [1000.0, 300.0]), ([0.1, 0.9], [300.0, 900.0]), ([1.0, 0.05], [1000.0, 700.0])]
        {
            let around = Enclosure::closed([("s0_top", emissivities[0]), ("s1_bottom", emissivities[1])]);
            let mut model = lumped(&mesh, &RADII, [("gap", around)]);
            model.prescribed = names(["s1_bottom"]);
            let problem =
                Problem::new(&mesh, &model, named([("s0", constant(CAPACITY)), ("s1", constant(CAPACITY))]));
            let loads = ThermalLoads {
                temperatures: named([("s1_bottom", Value::Uniform(wall))]),
                ..Default::default()
            };
            let heat_capacity = CAPACITY * volume(RADII[0]);
            let beta = gap([RADII[0][1], RADII[1][0]], emissivities) * STEFAN_BOLTZMANN / heat_capacity;
            let time = |t: f64| {
                (((t + wall) / (t - wall)).abs().ln() / 4.0 + (t / wall).atan() / 2.0) / (beta * wall.powi(3))
            };
            let curve = |t: f64| {
                // The distance from the wall decreases from that at the start to zero.
                let (mut near, mut far) = (wall, start);
                for _ in 0..200 {
                    let middle = near.midpoint(far);
                    if time(middle) - time(start) > t { near = middle } else { far = middle }
                }
                near.midpoint(far)
            };
            // Until the difference has fallen to about a quarter.
            let end = time(wall + 0.25 * (start - wall)) - time(start);
            let initial = nodal(&mesh, |region, _| if region == 0 { start } else { wall });
            for (method, theory) in METHODS {
                let case = format!("{degree:?}, {method:?}, ε = {emissivities:?}, {start} K in {wall} K");
                let errors = [10, 20, 40].map(|steps| {
                    let outputs = problem.fixed(&initial, &loads, &[Interval { end, steps }], method);
                    for output in &outputs {
                        // What the wall receives leaves through its prescribed temperature.
                        let [received, supplied] =
                            [output.heat.radiation["s1_bottom"], output.heat.prescribed["s1_bottom"]];
                        let limit = BALANCE * heat_capacity * (start - wall).abs();
                        assert!((received + supplied).abs() <= limit, "{case}: {received}, {supplied} J");
                    }
                    let exact: Vec<_> = times(&outputs).into_iter().map(|t| [curve(t), wall]).collect();
                    lumped_error(&mesh, &outputs, &exact) / (start - wall).abs()
                });
                let orders = orders(&errors);
                println!("{case}: {end:.0} s, errors {} of the range, orders {orders:.3?}", short(&errors));
                assert!((orders[1] - theory).abs() <= 0.15, "{case}: orders {orders:?}");
            }
        }
    }
}

/// The same with a shield in the gap that stores heat, and has other emissivities inside than outside:
///
/// ```text
/// C_0 T_0' = -g_0 (E_0 - E_1) ,   C_1 T_1' = g_0 (E_0 - E_1) - g_1 (E_1 - E_w) .
/// ```
///
/// Only radiation connects the shield to anything. It starts as cold as the wall, warms up, and follows the body back. Each side of it belongs to an enclosure of its own.
struct Shielded {
    mesh: Mesh,
    model: ConductionModel,
    initial: Vec<f64>,
}

impl Shielded {
    const RADII: [[f64; 2]; 3] = [[0.05, 0.1], [0.11, 0.115], [0.13, 0.14]];
    const CAPACITIES: [f64; 3] = [3e6, 4e6, 2e6];
    const EMISSIVITIES: [[f64; 2]; 2] = [[0.9, 0.3], [0.1, 0.7]];
    const START: f64 = 1000.0;
    const WALL: f64 = 300.0;
    /// Time in s in which the shield reaches its highest temperature and the body loses most of its heat.
    const END: f64 = 6000.0;

    fn new(degree: Degree) -> Self {
        let mesh = shells(degree, &Self::RADII);
        let [[a, b], [c, d]] = Self::EMISSIVITIES;
        let mut model = lumped(
            &mesh,
            &Self::RADII,
            [
                ("inner", Enclosure::closed([("s0_top", a), ("s1_bottom", b)])),
                ("outer", Enclosure::closed([("s1_top", c), ("s2_bottom", d)])),
            ],
        );
        model.prescribed = names(["s2_bottom"]);
        let initial = nodal(&mesh, |region, _| if region == 0 { Self::START } else { Self::WALL });
        Self { mesh, model, initial }
    }

    fn problem(&self) -> Problem<'_> {
        let capacities = ["s0", "s1", "s2"].into_iter().zip(Self::CAPACITIES.map(constant));
        Problem::new(&self.mesh, &self.model, named(capacities))
    }

    fn loads() -> ThermalLoads<'static> {
        ThermalLoads {
            temperatures: named([("s2_bottom", Value::Uniform(Self::WALL))]),
            ..Default::default()
        }
    }

    fn exact(times: &[f64]) -> Vec<[f64; 3]> {
        let [r0, r1, r2] = Self::RADII;
        let gaps = [gap([r0[1], r1[0]], Self::EMISSIVITIES[0]), gap([r1[1], r2[0]], Self::EMISSIVITIES[1])];
        let heat: [f64; 2] = std::array::from_fn(|i| Self::CAPACITIES[i] * volume(Self::RADII[i]));
        follow([Self::START, Self::WALL, Self::WALL], times, |_, t| {
            let [inner, outer] = [0, 1].map(|i| gaps[i] * (emission(t[i]) - emission(t[i + 1])));
            [-inner / heat[0], (inner - outer) / heat[1], 0.0]
        })
    }
}

#[test]
fn shield_that_stores_heat() {
    let last = Shielded::exact(&[0.0, 1000.0, Shielded::END]);
    assert!(last[1][1] > 600.0 && last[2][1] < last[1][1] - 20.0, "the shield warms and cools: {last:?}");
    for degree in DEGREES {
        let shielded = Shielded::new(degree);
        let problem = shielded.problem();
        for (method, theory) in METHODS {
            let errors = [20, 40, 80].map(|steps| {
                let intervals = [Interval { end: Shielded::END, steps }];
                let outputs = problem.fixed(&shielded.initial, &Shielded::loads(), &intervals, method);
                lumped_error(&shielded.mesh, &outputs, &Shielded::exact(&times(&outputs)))
            });
            let orders = orders(&errors);
            println!("{degree:?}, {method:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[1] - theory).abs() <= 0.15, "{degree:?}, {method:?}: orders {orders:?}");
        }
    }
}

/// Automatic steps on the same problem. The estimate of a step is not below its error, and is kept below the tolerance. An error at one time does not grow afterwards: of two solutions, the heat
/// `Σ C_i |δT_i|` by which they differ cannot increase, because radiation from one part to another one rises with the temperature of the first and falls with that of the second. So the error is at
/// most the tolerance times the number of steps, for the shield times `1 + C_0 / C_1` at worst.
///
/// As in `adaptive.rs`, it follows `tolerance^(2/3)`, so that a tolerance smaller by 8³ = 512 gives an error smaller by 64, uncertain by a factor of 4 in both directions. Calculations with equal
/// steps, whose error against the differential equations is known, differ from the one with automatic steps by no more than both errors.
#[test]
fn automatic_steps_keep_the_tolerance() {
    let [body, shield] = [0, 1].map(|i| Shielded::CAPACITIES[i] * volume(Shielded::RADII[i]));
    for degree in DEGREES {
        let shielded = Shielded::new(degree);
        let problem = shielded.problem();
        let equal = [Interval { end: Shielded::END, steps: 320 }];
        let fixed = problem.fixed(&shielded.initial, &Shielded::loads(), &equal, TimeMethod::TrBdf2);
        let fixed_error = lumped_error(&shielded.mesh, &fixed, &Shielded::exact(&times(&fixed)));
        let errors = [1.0, 1.0 / 512.0].map(|tolerance| {
            let (outputs, statistics) =
                problem.adaptive(&shielded.initial, &Shielded::loads(), &[Shielded::END], tolerance);
            let error = lumped_error(&shielded.mesh, &outputs, &Shielded::exact(&times(&outputs)));
            let limit = tolerance * statistics.accepted as f64 * (1.0 + body / shield);
            println!(
                "{degree:?}, {tolerance:.1e} K: error {error:.2e} K, limit {limit:.1e} K, {statistics:?}"
            );
            assert!(error <= limit, "{degree:?}, {tolerance} K: error {error} K, {statistics:?}");
            let ends = [&outputs, &fixed].map(|all| &all[all.len() - 1].values);
            let difference = largest(ends[0].iter().zip(ends[1]).map(|(a, b)| a - b));
            assert!(difference <= error + fixed_error, "{degree:?}: {difference} K from equal steps");
            error
        });
        let ratio = errors[0] / errors[1];
        assert!((16.0..=256.0).contains(&ratio), "{degree:?}: errors {errors:?} K, ratio {ratio}");
    }
}

/// A result does not depend on how the calculation came there, so one that continues from nodal temperatures is the same as one without a stop. Radiosities that are taken over from the step
/// before would differ. The heat of both parts adds up.
#[test]
fn continuing_changes_nothing() {
    for degree in DEGREES {
        let shielded = Shielded::new(degree);
        let problem = shielded.problem();
        let solve = |initial: &[f64], end: f64, steps: usize| {
            let intervals = [Interval { end, steps }];
            problem.fixed(initial, &Shielded::loads(), &intervals, TimeMethod::TrBdf2).pop().expect("outputs")
        };
        let whole = solve(&shielded.initial, 4000.0, 10);
        let half = solve(&shielded.initial, 1600.0, 4);
        let rest = solve(&half.values, 2400.0, 6);
        let difference = largest(whole.values.iter().zip(&rest.values).map(|(a, b)| a - b));
        println!("{degree:?}: {difference:.1e} K");
        assert!(difference <= SOLVER_PRECISION * (Shielded::START - Shielded::WALL), "{difference} K");
        for (surface, heat) in &whole.heat.radiation {
            let parts = half.heat.radiation[surface] + rest.heat.radiation[surface];
            let limit = BALANCE * whole.heat.radiation["s0_top"].abs();
            assert!((heat - parts).abs() <= limit, "{surface}: {heat} and {parts} J");
        }
    }
}

/// Two bodies that only exchange radiation with each other, and nothing else. Energy is conserved, so they end at the mean of their temperatures weighted with their heat capacities, and on
/// the way there
///
/// ```text
/// C_0 T_0' = -g (E_0 - E_1) = -C_1 T_1' .
/// ```
///
/// Nothing in the input tells the final temperature, and no matrix of the steady problem exists. The time to the end is 30 time constants
/// `τ = 1 / (4 σ T³ g (1/C_0 + 1/C_1))`, after which `e⁻³⁰` = 1e-13 of the difference is left. An output after each `τ` keeps
/// the steps short enough for this.
#[test]
fn two_bodies_alone() {
    const RADII: [[f64; 2]; 2] = [[0.06, 0.1], [0.12, 0.14]];
    const CAPACITIES: [f64; 2] = [3e6, 2e6];
    const EMISSIVITIES: [f64; 2] = [0.6, 0.2];
    const TOLERANCE: f64 = 0.01;
    for degree in DEGREES {
        let mesh = shells(degree, &RADII);
        let [a, b] = EMISSIVITIES;
        let model = lumped(&mesh, &RADII, [("gap", Enclosure::closed([("s0_top", a), ("s1_bottom", b)]))]);
        let problem =
            Problem::new(&mesh, &model, named(["s0", "s1"].into_iter().zip(CAPACITIES.map(constant))));
        let heat: [f64; 2] = std::array::from_fn(|i| CAPACITIES[i] * volume(RADII[i]));
        let conductance = gap([RADII[0][1], RADII[1][0]], EMISSIVITIES);
        for start in [[900.0, 300.0], [200.0, 1100.0]] {
            let case = format!("{degree:?}, {start:?} K");
            let initial = nodal(&mesh, |region, _| start[region]);
            let mean = (heat[0] * start[0] + heat[1] * start[1]) / (heat[0] + heat[1]);
            let constant_time =
                1.0 / (4.0 * emission(mean) / mean * conductance * (1.0 / heat[0] + 1.0 / heat[1]));
            let exact = |times: &[f64]| {
                follow(start, times, |_, t| {
                    let flow = conductance * (emission(t[0]) - emission(t[1]));
                    [-flow / heat[0], flow / heat[1]]
                })
            };
            let loads = ThermalLoads::default();
            let errors = [10, 20, 40].map(|steps| {
                let intervals = [Interval { end: 2.0 * constant_time, steps }];
                let outputs = problem.fixed(&initial, &loads, &intervals, TimeMethod::TrBdf2);
                lumped_error(&mesh, &outputs, &exact(&times(&outputs)))
            });
            let orders = orders(&errors);
            println!("{case}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[1] - 2.0).abs() <= 0.15, "{case}: orders {orders:?}");

            let ends: Vec<_> = (1..=30).map(|i| i as f64 * constant_time).collect();
            let (outputs, statistics) = problem.adaptive(&initial, &loads, &ends, TOLERANCE);
            let last = &outputs[outputs.len() - 1];
            let error = largest(last.values.iter().map(|t| t - mean));
            println!("{case}: {error:.1e} K from the mean {mean:.3} K, {statistics:?}");
            assert!(error <= SOLVER_PRECISION * (start[0] - start[1]).abs(), "{case}: {error} K");
            let moved = heat[0] * (mean - start[0]);
            for (surface, expected) in [("s0_top", moved), ("s1_bottom", -moved)] {
                let found = last.heat.radiation[surface];
                assert!((found - expected).abs() <= BALANCE * moved.abs(), "{case}: {surface} {found} J");
            }
            assert!(last.stored.abs() <= BALANCE * moved.abs(), "{case}: {} J appeared", last.stored);
        }
    }
}

/// Body whose heat capacity depends on the temperature, in a closed enclosure. The time to reach `T` is
///
/// ```text
/// t(T) = V/g ∫_T^T_0 c(T') / (E(T') - E_w) dT' ,
/// ```
///
/// integrated with Gauss points between the entries of the table. With a single line, equal steps show the order. The table with a peak of ten times the value next to it has kinks, where there is no clean order. There,
/// automatic steps have to stay within the sum of their tolerances, and the heat is `V ∫ c dT`.
#[test]
fn heat_capacity_from_a_table() {
    const RADII: [[f64; 2]; 2] = [[0.05, 0.1], [0.12, 0.13]];
    const EMISSIVITIES: [f64; 2] = [0.8, 0.3];
    const START: f64 = 1000.0;
    const WALL: f64 = 300.0;
    const LINE: &[(f64, f64)] = &[(250.0, 1e6), (1100.0, 4.4e6)];
    const PEAK: &[(f64, f64)] = &[(250.0, 2e6), (700.0, 2e6), (720.0, 2e7), (740.0, 3e6), (1100.0, 3e6)];
    for (degree, table) in DEGREES.into_iter().flat_map(|degree| [(degree, LINE), (degree, PEAK)]) {
        let mesh = shells(degree, &RADII);
        let [a, b] = EMISSIVITIES;
        let mut model =
            lumped(&mesh, &RADII, [("gap", Enclosure::closed([("s0_top", a), ("s1_bottom", b)]))]);
        model.prescribed = names(["s1_bottom"]);
        let capacity = HeatCapacity::table(table.iter().copied()).expect("valid table");
        let problem = Problem::new(&mesh, &model, named([("s0", capacity), ("s1", constant(3e6))]));
        let loads =
            ThermalLoads { temperatures: named([("s1_bottom", Value::Uniform(WALL))]), ..Default::default() };
        let initial = nodal(&mesh, |region, _| if region == 0 { START } else { WALL });
        let factor = volume(RADII[0]) / gap([RADII[0][1], RADII[1][0]], EMISSIVITIES);
        // Integral of `c w` from `t` to the start.
        let integral = |t: f64, weight: &dyn Fn(f64) -> f64| -> f64 {
            let segments = table.windows(2).map(|pair| {
                let [(t0, c0), (t1, c1)] = [pair[0], pair[1]];
                let (low, high) = (t0.max(t), t1.min(START));
                if low >= high {
                    return 0.0;
                }
                gauss(low, high, |x| (c0 + (c1 - c0) * (x - t0) / (t1 - t0)) * weight(x))
            });
            segments.sum()
        };
        let time = |t: f64| factor * integral(t, &|x| 1.0 / (emission(x) - emission(WALL)));
        let curve = |at: f64| {
            let (mut low, mut high) = (WALL + 50.0, START);
            for _ in 0..60 {
                let middle = low.midpoint(high);
                if time(middle) > at { low = middle } else { high = middle }
            }
            low.midpoint(high)
        };
        let end = time(450.0);
        let error = |outputs: &[TransientTemperature]| {
            let volume = volume(RADII[0]);
            let slopes = table.windows(2).map(|pair| (pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0));
            // The mean of the enthalpy and that of the mean temperature differ by `c' δ² / 2` at most, where `δ` is the spread.
            let steepest = largest(slopes);
            let all = volume * integral(450.0, &|_| 1.0);
            for output in outputs {
                let (means, spread) = means(&mesh, &output.values);
                let expected = -volume * integral(means[0], &|_| 1.0);
                let found = output.heat.radiation["s0_top"];
                let limit = BALANCE * all + 0.5 * steepest * spread * spread * volume;
                assert!((found - expected).abs() <= limit, "{found} instead of {expected} J, limit {limit}");
            }
            let exact: Vec<_> = times(outputs).into_iter().map(|t| [curve(t), WALL]).collect();
            lumped_error(&mesh, outputs, &exact)
        };
        if table.len() == 2 {
            let errors = [10, 20, 40].map(|steps| {
                let intervals = [Interval { end, steps }];
                error(&problem.fixed(&initial, &loads, &intervals, TimeMethod::TrBdf2))
            });
            let orders = orders(&errors);
            println!("{degree:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[1] - 2.0).abs() <= 0.15, "{degree:?}: orders {orders:?}");
        }
        for tolerance in [0.5, 0.01] {
            let (outputs, statistics) = problem.adaptive(&initial, &loads, &[end], tolerance);
            let error = error(&outputs);
            let limit = tolerance * statistics.accepted as f64;
            println!(
                "{degree:?}, {} entries, {tolerance} K: error {error:.2e} K, {statistics:?}",
                table.len()
            );
            assert!(error <= limit, "{degree:?}, {tolerance} K: error {error} K, {statistics:?}");
        }
    }
}

/// Integral of a smooth function with 5 Gauss points in each of 64 equal parts.
fn gauss(low: f64, high: f64, f: impl Fn(f64) -> f64) -> f64 {
    let (near, far) = (
        (5.0 - 2.0 * (10.0_f64 / 7.0).sqrt()).sqrt() / 3.0,
        (5.0 + 2.0 * (10.0_f64 / 7.0).sqrt()).sqrt() / 3.0,
    );
    let root = 70.0_f64.sqrt();
    let (heavy, light) = ((322.0 + 13.0 * root) / 900.0, (322.0 - 13.0 * root) / 900.0);
    let rule = [(0.0, 128.0 / 225.0), (near, heavy), (-near, heavy), (far, light), (-far, light)];
    let half = (high - low) / 128.0;
    let part = |i: usize| {
        let centre = low + half * (2 * i + 1) as f64;
        rule.iter().map(|&(x, w)| w * f(centre + half * x)).sum::<f64>()
    };
    half * (0..64).map(part).sum::<f64>()
}

/// Cup in surroundings whose temperature changes with time: half of an octahedral shell, open at the top, whose inside is an open enclosure. Each of the four triangles inside sees the surroundings with the share of the opening `2 r²` in the
/// area `A = 2 √3 r²`, `F = 1/√3`, so the radiosity is uniform, and the inside absorbs
///
/// ```text
/// Q = A (E_s - E) / (1/F + 1/ε - 1) .
/// ```
///
/// The surroundings warm up from 300 K to 900 K, stay there, drop to 250 K at once and warm up again. Each time of the table ends an interval of the differential equation, and the jump one of the
/// calculation. The test detects surroundings of a wrong time, which would change the heat of a step next to the ramps and the jump.
#[test]
fn cup_in_changing_surroundings() {
    const RADII: [f64; 2] = [0.1, 0.104];
    const CAPACITY: f64 = 2.5e6;
    const EMISSIVITY: f64 = 0.4;
    const SURROUNDINGS: &[(f64, f64)] =
        &[(0.0, 300.0), (600.0, 900.0), (1500.0, 900.0), (1500.0, 250.0), (4000.0, 500.0)];
    const ENDS: [f64; 3] = [600.0, 1500.0, 4000.0];
    let absorbing = 2.0 * 3.0_f64.sqrt() * RADII[0].powi(2) / (3.0_f64.sqrt() + 1.0 / EMISSIVITY - 1.0);
    let heat_capacity = 0.5 * CAPACITY * volume(RADII);
    for degree in DEGREES {
        let mut data = without(&straight_shell(degree, RADII), |x| x[2] > 0.0);
        add_outer_faces(&mut data, "cavity", |x| length(x) < RADII[0] + 1e-9);
        let mesh = mesh(part(data, "cup"));
        let model = lumped(&mesh, &[RADII], [("inside", Enclosure::open([("cup_cavity", EMISSIVITY)]))]);
        let problem = Problem::new(&mesh, &model, named([("cup", constant(CAPACITY))]));
        let loads = ThermalLoads {
            surroundings: named([("inside", Value::Table(SURROUNDINGS))]),
            ..Default::default()
        };
        let initial = vec![300.0; mesh.nodes().len()];
        // The outputs are in ascending order, and every time of the table is one of them.
        let exact = |times: &[f64]| {
            let mut states = vec![[300.0]];
            for pair in times.windows(2) {
                let middle = pair[0].midpoint(pair[1]);
                let segment = SURROUNDINGS.windows(2).find(|s| s[0].0 < middle && middle < s[1].0);
                let [(t0, s0), (t1, s1)] = segment.map(|s| [s[0], s[1]]).expect("time in the table");
                let rate = |t: f64, [own]: [f64; 1]| {
                    let outside = s0 + (s1 - s0) * (t - t0) / (t1 - t0);
                    [absorbing * (emission(outside) - emission(own)) / heat_capacity]
                };
                states.push(follow(states[states.len() - 1], pair, rate)[1]);
            }
            states
        };
        let check = |outputs: &[TransientTemperature]| {
            for output in outputs {
                let warming =
                    integrals_by_region(&mesh, &output.values, |_, _| 1.0)[0] / (0.5 * volume(RADII)) - 300.0;
                let found = output.heat.radiation["cup_cavity"];
                let limit = BALANCE * heat_capacity * 600.0;
                assert!((found - heat_capacity * warming).abs() <= limit, "{found} J at {} s", output.time);
            }
            lumped_error(&mesh, outputs, &exact(&times(outputs)))
        };
        // The first order needs shorter steps until other terms of the error no longer matter.
        for ((method, theory), steps) in METHODS.into_iter().zip([[10, 20, 40, 80], [20, 40, 80, 160]]) {
            let errors = steps.map(|steps| {
                let intervals = ENDS.map(|end| Interval { end, steps });
                check(&problem.fixed(&initial, &loads, &intervals, method))
            });
            let orders = orders(&errors);
            println!("{degree:?}, {method:?}: errors {} K, orders {orders:.3?}", short(&errors));
            assert!((orders[2] - theory).abs() <= 0.15, "{degree:?}, {method:?}: orders {orders:?}");
        }
        let ends = loads.interval_ends(&[600.0, 4000.0]);
        assert_eq!(ends, ENDS);
        for tolerance in [0.5, 0.01] {
            let (outputs, statistics) = problem.adaptive(&initial, &loads, &ends, tolerance);
            let error = check(&outputs);
            let limit = tolerance * statistics.accepted as f64;
            println!("{degree:?}, {tolerance} K: error {error:.2e} K, {statistics:?}");
            assert!(error <= limit, "{degree:?}, {tolerance} K: error {error} K, {statistics:?}");
        }
    }
}

const TETRAHEDRON: [Vector; 4] = [[0.1, 0.1, 0.1], [0.1, -0.1, -0.1], [-0.1, 0.1, -0.1], [-0.1, -0.1, 0.1]];
/// Area in m² of a side of the [`tetrahedron`]: an equilateral triangle with edges of `0.2 √2`.
const SIDE: f64 = 0.02 * 1.732_050_807_568_877_2;
const WALL: f64 = 0.01;
const PLATES: [&str; 4] = ["p0", "p1", "p2", "p3"];
const INSIDE: [&str; 4] = ["p0_bottom", "p1_bottom", "p2_bottom", "p3_bottom"];
const OUTSIDE: [&str; 4] = ["p0_top", "p1_top", "p2_top", "p3_top"];

/// The space inside a regular tetrahedron, with a separate plate `p0` to `p3` of 10 mm on each side, up to a [`SLIT`]. One triangle `p0_bottom` is the whole side of the plate that faces the inside, and `p0_top` the other one.
fn tetrahedron(degree: Degree) -> Mesh {
    mesh(join((0..4).map(|i| {
        let corners: Vec<Vector> = (0..4).filter(|&c| c != i).map(|c| TETRAHEDRON[c]).collect();
        // The corner opposite to a side points away from it.
        let outwards = unit(TETRAHEDRON[i]).map(|v| -v);
        let levels: Vec<Vec<Vector>> = [SLIT, SLIT + 0.5 * WALL, SLIT + WALL]
            .iter()
            .map(|t| corners.iter().map(|x| std::array::from_fn(|d| x[d] + t * outwards[d])).collect())
            .collect();
        part(layered(degree, &[[0, 1, 2]], &levels), PLATES[i])
    })))
}

/// Value and first derivative of a function of time.
type Course = fn(f64) -> [f64; 2];

/// Manufactured solution in the [`tetrahedron`]. In each plate, with the distance `s` from the side that faces the space inside,
///
/// ```text
/// T(s, t) = L + R f + G (1 + f/2) s + D (1 - f/2) s²/2 ,
/// Q = c ∂T/∂t - ∂/∂s (k ∂T/∂s) ,
/// ```
///
/// where `f` is the course of plates 0 and 2, and `g` in its place that of plates 1 and 3. Every plate is different:
///
/// - `p0` has constant properties, and quadratic elements represent its parabola. With linear ones, `D = 0`.
/// - `p1` has a conductivity `k = a + b T` from a table and a linear temperature (`D = 0`), so that `∂/∂s (k ∂T/∂s) = b (∂T/∂s)²`, and all integrands are polynomials that the rules integrate exactly.
/// - `p2` has a heat capacity `c = a + b T` from a table and a uniform temperature. Instead of the temperature, its enthalpy `H = a T + b T²/2` follows the course: `H = H(L) + R f`.
/// - `p3` is like `p0`, but has a prescribed temperature outside.
///
/// The temperature inside is the same on all of each side, so the radiosities are four numbers, `J_i = ε_i E_i + (1 - ε_i) G_i`. The irradiation is `G_i = Σ F_ij J_j`, with the calculated view
/// factors `F_ij` between two sides, which are input here and have tests of their own. What they lack comes from the side itself, or from surroundings at `T_s = 500 K + 300 K f` if the enclosure is open. In this case `p3` does not belong to it. An additional flux
/// `-k ∂T/∂s - ε (G - E)` into each side then makes `T` the exact solution in space, and only the errors of the time steps remain.
///
/// The solution of the stages is exact as well if the rate of the heat `∂H/∂t` is linear in time (TR-BDF2) or constant (backward Euler). This holds for any nonlinear equation, because
/// the stages only combine such rates.
#[derive(Clone, Copy)]
struct Room {
    degree: Degree,
    is_open: bool,
    f: Course,
    g: Course,
}

impl Room {
    const LEVELS: [f64; 4] = [600.0, 500.0, 700.0, 450.0];
    const RISES: [f64; 4] = [150.0, -80.0, -2.5e8, 200.0];
    const GRADIENTS: [f64; 4] = [6e3, -4e3, 0.0, 8e3];
    const CURVATURES: [f64; 4] = [-5e5, 0.0, 0.0, 4e5];
    const EMISSIVITIES: [f64; 4] = [0.9, 0.3, 0.6, 0.15];
    /// Conductivity `a + b T` in W/(m K).
    const CONDUCTIVITIES: [[f64; 2]; 4] = [[2.0, 0.0], [-0.5, 5e-3], [5.0, 0.0], [1.5, 0.0]];
    /// Heat capacity `a + b T` in J/(m³ K).
    const CAPACITIES: [[f64; 2]; 4] = [[2e6, 0.0], [1.5e6, 0.0], [-5e5, 5e3], [3e6, 0.0]];
    /// Ends of the tables in K.
    const TABLE: [f64; 2] = [300.0, 1000.0];
    /// Duration in s. Radiation alone changes the temperature of a plate within a few hundred seconds.
    const END: f64 = 300.0;

    /// Temperature and its derivatives to `t`, `s`, and twice to `s`.
    fn field(&self, plate: usize, s: f64, t: f64) -> [f64; 4] {
        let [value, rate] = if plate.is_multiple_of(2) { (self.f)(t) } else { (self.g)(t) };
        let (level, rise) = (Self::LEVELS[plate], Self::RISES[plate]);
        if plate == 2 {
            let [a, b] = Self::CAPACITIES[2];
            let enthalpy = a * level + 0.5 * b * level * level + rise * value;
            let temperature = ((a * a + 2.0 * b * enthalpy).sqrt() - a) / b;
            return [temperature, rise * rate / (a + b * temperature), 0.0, 0.0];
        }
        let curvature = if self.degree == Degree::Linear { 0.0 } else { Self::CURVATURES[plate] };
        let gradient = Self::GRADIENTS[plate];
        let bent = curvature * (1.0 - 0.5 * value);
        [
            level + rise * value + gradient * (1.0 + 0.5 * value) * s + 0.5 * bent * s * s,
            rate * (rise + 0.5 * gradient * s - 0.25 * curvature * s * s),
            gradient * (1.0 + 0.5 * value) + bent * s,
            bent,
        ]
    }

    /// Distance from the inner side of a plate.
    fn depth(plate: usize, x: Vector) -> f64 {
        -dot(unit(TETRAHEDRON[plate]), x) - 0.1 / 3.0_f64.sqrt() - SLIT
    }

    /// Heat flux `k ∂T/∂s` in W/m².
    fn conducted(&self, plate: usize, s: f64, t: f64) -> f64 {
        let ([temperature, _, slope, _], [a, b]) = (self.field(plate, s, t), Self::CONDUCTIVITIES[plate]);
        (a + b * temperature) * slope
    }

    fn source(&self, plate: usize, x: Vector, t: f64) -> f64 {
        let [temperature, rate, slope, bent] = self.field(plate, Self::depth(plate, x), t);
        let ([a, b], [c, d]) = (Self::CONDUCTIVITIES[plate], Self::CAPACITIES[plate]);
        (c + d * temperature) * rate - (a + b * temperature) * bent - b * slope * slope
    }

    fn surroundings(&self, t: f64) -> f64 {
        500.0 + 300.0 * (self.f)(t)[0]
    }

    /// Sides that belong to the enclosure.
    fn sides(&self) -> usize {
        if self.is_open { 3 } else { 4 }
    }

    /// View factors between two different sides.
    fn shares(&self, mesh: &Mesh) -> [[f64; 4]; 4] {
        let factors = ViewFactors::new(mesh, &INSIDE[..self.sides()]).expect("valid surfaces");
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i == j { 0.0 } else { factors.between(INSIDE[i], INSIDE[j]).unwrap_or(0.0) }
            })
        })
    }

    /// Net radiation in W/m² into the inner side of each plate.
    fn radiation(&self, shares: &[[f64; 4]; 4], t: f64) -> [f64; 4] {
        let emissions: [f64; 4] = std::array::from_fn(|i| emission(self.field(i, 0.0, t)[0]));
        let mut irradiation = [0.0; 4];
        // Each pass reduces the error at least to 1 - 0.15.
        for _ in 0..400 {
            let radiosities: [f64; 4] = std::array::from_fn(|i| {
                let e = Self::EMISSIVITIES[i];
                e * emissions[i] + (1.0 - e) * irradiation[i]
            });
            irradiation = std::array::from_fn(|i| {
                let rest = if self.is_open { emission(self.surroundings(t)) } else { radiosities[i] };
                let others = 0..self.sides();
                rest + others.map(|j| shares[i][j] * (radiosities[j] - rest)).sum::<f64>()
            });
        }
        std::array::from_fn(|i| {
            if i < self.sides() { Self::EMISSIVITIES[i] * (irradiation[i] - emissions[i]) } else { 0.0 }
        })
    }

    fn exact(&self, mesh: &Mesh, t: f64) -> Vec<f64> {
        nodal(mesh, |plate, x| self.field(plate, Self::depth(plate, x), t)[0])
    }

    /// Largest error of all outputs relative to the range of the temperature.
    #[track_caller]
    fn error(&self, mesh: &Mesh, steps: usize, method: TimeMethod) -> f64 {
        largest(self.solve(mesh, steps, method).iter().map(|output| {
            let exact = self.exact(mesh, output.time);
            largest(output.values.iter().zip(&exact).map(|(t, e)| t - e)) / range(&exact)
        }))
    }

    #[track_caller]
    fn solve(&self, mesh: &Mesh, steps: usize, method: TimeMethod) -> Vec<TransientTemperature> {
        let room = *self;
        let shares = room.shares(mesh);
        let pairs = INSIDE.into_iter().zip(Self::EMISSIVITIES).take(room.sides());
        let enclosure = if room.is_open { Enclosure::open(pairs) } else { Enclosure::closed(pairs) };
        let at = |[a, b]: [f64; 2], t: f64| (t, a + b * t);
        let conductivity = Conductivity::table(Self::TABLE.map(|t| {
            let (t, k) = at(Self::CONDUCTIVITIES[1], t);
            (t, isotropic(k))
        }));
        let capacity = HeatCapacity::table(Self::TABLE.map(|t| at(Self::CAPACITIES[2], t)));
        let mut conductivities = Self::CONDUCTIVITIES.map(|[a, _]| isotropic(a.max(1.0)));
        conductivities[1] = conductivity.expect("valid table");
        let mut capacities = Self::CAPACITIES.map(|[a, _]| constant(a.max(1.0)));
        capacities[2] = capacity.expect("valid table");
        let model = ConductionModel {
            conductivities: named(PLATES.into_iter().zip(conductivities)),
            enclosures: named([("room", enclosure)]),
            prescribed: names(["p3_top"]),
            ..Default::default()
        };
        let inner: [_; 4] = std::array::from_fn(|i| {
            move |_: Vector, t: f64| -room.conducted(i, 0.0, t) - room.radiation(&shares, t)[i]
        });
        let outer: [_; 3] = std::array::from_fn(|i| move |_: Vector, t: f64| room.conducted(i, WALL, t));
        let sources: [_; 4] = std::array::from_fn(|i| move |x: Vector, t: f64| room.source(i, x, t));
        let held = |_: Vector, t: f64| room.field(3, WALL, t)[0];
        let outside = |_: Vector, t: f64| room.surroundings(t);
        let mut loads =
            ThermalLoads { temperatures: named([("p3_top", Value::History(&held))]), ..Default::default() };
        for i in 0..4 {
            loads.fluxes.insert(INSIDE[i].into(), Value::History(&inner[i]));
            loads.sources.insert(PLATES[i].into(), Value::History(&sources[i]));
        }
        for i in 0..3 {
            loads.fluxes.insert(OUTSIDE[i].into(), Value::History(&outer[i]));
        }
        if room.is_open {
            loads.surroundings.insert("room".into(), Value::History(&outside));
        }
        let problem = Problem::new(mesh, &model, named(PLATES.into_iter().zip(capacities)));
        problem.fixed(&room.exact(mesh, 0.0), &loads, &[Interval { end: Self::END, steps }], method)
    }
}

/// Polynomials of a time relative to 300 s. Within it, they change by 1 or a bit more.
const LINEAR: [Course; 2] = [|t| [t / 300.0, 1.0 / 300.0], |t| [0.8 * t / 300.0, 0.8 / 300.0]];
const QUADRATIC: [Course; 2] = [
    |t| [t / 300.0 * (2.2 - t / 300.0), (2.2 - t / 150.0) / 300.0],
    |t| [t / 300.0 * (0.3 + 0.6 * t / 300.0), (0.3 + 1.2 * t / 300.0) / 300.0],
];
/// Smooth functions that no method integrates exactly.
const SMOOTH: [Course; 2] = [
    |t| [(0.008 * t).sin(), 0.008 * (0.008 * t).cos()],
    |t| [1.0 - (-0.009 * t).exp(), 0.009 * (-0.009 * t).exp()],
];

/// The derivation of the manufactured solution against differences: `∂/∂s (k ∂T/∂s)` over 1 mm, which is exact for these polynomials up to rounding, and `∂H/∂t` over 0.02 s, with a relative error of
/// about `(0.01 · 0.01)²` = 1e-8. And the radiation into a closed room adds up to nothing if the factors are all 1/3.
#[test]
fn manufactured_solution_satisfies_the_equations() {
    let room = Room { degree: Degree::Quadratic, is_open: false, f: SMOOTH[0], g: SMOOTH[1] };
    for (plate, corner) in TETRAHEDRON.into_iter().enumerate() {
        for (s, t) in [(0.0, 10.0), (0.003, 120.0), (0.01, 290.0)] {
            let foot = corner.map(|v| -v / 3.0);
            let x: Vector = std::array::from_fn(|d| foot[d] - (s + SLIT) * unit(corner)[d]);
            assert!((Room::depth(plate, x) - s).abs() < 1e-15, "depth of {x:?}");
            let conduction = (room.conducted(plate, s + 5e-4, t) - room.conducted(plate, s - 5e-4, t)) / 1e-3;
            let enthalpy = |t: f64| {
                let ([a, b], temperature) = (Room::CAPACITIES[plate], room.field(plate, s, t)[0]);
                a * temperature + 0.5 * b * temperature * temperature
            };
            let storage = (enthalpy(t + 0.01) - enthalpy(t - 0.01)) / 0.02;
            let source = room.source(plate, x, t);
            assert!((storage - conduction - source).abs() < 1e-6 * 1e7, "p{plate}, {s} m, {t} s: {source}");
        }
    }
    let shares = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 0.0 } else { 1.0 / 3.0 }));
    let flows = room.radiation(&shares, 100.0);
    assert!(largest(flows) > 1e3 && flows.iter().sum::<f64>().abs() < 1e-9, "{flows:?} W/m²");
}

/// Courses that the methods integrate exactly leave only rounding, with one step or several. This detects an irradiation that is not that of the end of its stage, an iteration
/// between the surfaces that ends too early, and surroundings of another time.
#[test]
fn polynomials_in_time_are_exact() {
    for degree in DEGREES {
        let mesh = tetrahedron(degree);
        for is_open in [false, true] {
            for (method, [f, g]) in [(TimeMethod::BackwardEuler, LINEAR), (TimeMethod::TrBdf2, QUADRATIC)] {
                for steps in [1, 3] {
                    let case = format!("{degree:?}, open {is_open}, {method:?}, {steps} steps");
                    let error = Room { degree, is_open, f, g }.error(&mesh, steps, method);
                    println!("{case}: {error:.1e}");
                    assert!(error <= SOLVER_PRECISION, "{case}: error {error:e}");
                }
            }
        }
    }
}

/// Heat through every inner side. With rates that are linear in time, the flux is not: it follows from the fourth powers of the temperatures. The heat of a step is then the sum over the
/// stages, `Δt (w q(t) + w q(t + γ Δt) + d q(t + Δt))`, with the exact flux at these times.
#[test]
fn heat_through_each_side() {
    const STEPS: usize = 3;
    let (gamma, d, w) = (2.0 - SQRT_2, 1.0 - 0.5 * SQRT_2, 0.25 * SQRT_2);
    for (degree, is_open) in DEGREES.into_iter().flat_map(|degree| [(degree, false), (degree, true)]) {
        let mesh = tetrahedron(degree);
        let room = Room { degree, is_open, f: QUADRATIC[0], g: QUADRATIC[1] };
        let shares = room.shares(&mesh);
        let outputs = room.solve(&mesh, STEPS, TimeMethod::TrBdf2);
        let mut expected = [0.0; 4];
        for pair in outputs.windows(2) {
            let (start, step) = (pair[0].time, pair[1].time - pair[0].time);
            for (weight, t) in [(w, start), (w, start + gamma * step), (d, start + step)] {
                let fluxes = room.radiation(&shares, t);
                expected = std::array::from_fn(|i| expected[i] + step * weight * SIDE * fluxes[i]);
            }
            let radiation = &pair[1].heat.radiation;
            assert_eq!(radiation.len(), room.sides());
            for i in 0..room.sides() {
                let found = radiation[INSIDE[i]];
                println!(
                    "{degree:?}, open {is_open}, {}: {found:.3} J, expected {:.3} J",
                    INSIDE[i], expected[i]
                );
                assert!((found - expected[i]).abs() <= SOLVER_PRECISION * largest(expected), "{}", INSIDE[i]);
            }
        }
    }
}

/// With smooth courses, all errors come from the steps.
#[test]
fn time_steps_converge_with_the_order_of_the_method() {
    for degree in DEGREES {
        let mesh = tetrahedron(degree);
        for is_open in [false, true] {
            let room = Room { degree, is_open, f: SMOOTH[0], g: SMOOTH[1] };
            for (method, theory) in METHODS {
                let errors = [4, 8, 16, 32].map(|steps| room.error(&mesh, steps, method));
                let orders = orders(&errors);
                println!(
                    "{degree:?}, open {is_open}, {method:?}: errors {}, orders {orders:.3?}",
                    short(&errors)
                );
                assert!((orders[2] - theory).abs() <= 0.15, "{degree:?}, {method:?}: orders {orders:?}");
            }
        }
    }
}

/// Surfaces of the [`room_with_a_box`] that face its inside, in the order of the walls at x = 0, x = 1, y = 0 and so on. Each wall is a region of its own, from `x0` to `z1`.
const WALLS: [&str; 6] = ["x0_x1", "x1_x0", "y0_y1", "y1_y0", "z0_z1", "z1_z0"];
const BOX: [&str; 6] = ["box_x0", "box_x1", "box_y0", "box_y1", "box_z0", "box_z1"];

/// Room of 1 m x 1 m x 1 m between six separate plates of 0.2 m, and a box of 0.3 m x 0.4 m x 0.5 m that floats in it, nearer to some walls, and casts shadows.
fn room_with_a_box(degree: Degree) -> Mesh {
    let walls = (0..6).map(|wall| {
        let (axis, is_far) = (wall / 2, wall % 2 == 1);
        let (mut low, mut high, mut number) = ([0.0; 3], [1.0; 3], [2; 3]);
        (low[axis], high[axis]) = if is_far { (1.0 + SLIT, 1.2) } else { (-0.2, -SLIT) };
        number[axis] = 1;
        cuboid(degree, &WALLS[wall][..2], low, high, number)
    });
    mesh(join(walls.chain([cuboid(degree, "box", [0.2, 0.3, 0.1], [0.5, 0.7, 0.6], [1; 3])])))
}

fn around_a_box() -> Enclosure {
    let walls = WALLS.into_iter().zip([0.9, 0.3, 0.5, 0.8, 0.2, 0.6]);
    Enclosure::closed(walls.chain(BOX.map(|surface| (surface, 0.4))))
}

/// Seven parts with temperatures that vary inside them, which exchange heat in an arrangement without any symmetry and with shadows. There is no exact solution on the way, but the heat of each part must be what its surfaces received, for
/// any steps, and the sum of all must stay. This is checked for every output. In the end, all parts have the mean temperature weighted with the heat capacities.
///
/// A calculation with equal steps gives the same way within the errors of both: the tolerance times the number of steps for the automatic ones, and for the equal ones the difference from half as many, three times
/// their own error.
#[test]
fn seven_parts_exchange_heat_without_loss() {
    const CAPACITIES: [f64; 7] = [2e6, 3.5e6, 1e6, 2.5e6, 1.5e6, 3e6, 4e6];
    const LEVELS: [f64; 7] = [400.0, 900.0, 600.0, 300.0, 750.0, 500.0, 1000.0];
    const TOLERANCE: f64 = 0.1;
    const TIME: f64 = 40_000.0;
    for degree in DEGREES {
        let mesh = room_with_a_box(degree);
        let parts: Vec<_> = mesh.regions().iter().map(|region| region.name()).collect();
        let model = ConductionModel {
            conductivities: named(
                parts.iter().enumerate().map(|(i, &part)| (part, isotropic(10.0 + 5.0 * i as f64))),
            ),
            enclosures: named([("room", around_a_box())]),
            ..Default::default()
        };
        let problem = Problem::new(&mesh, &model, named(parts.iter().copied().zip(CAPACITIES.map(constant))));
        let initial = nodal(&mesh, |part, [x, y, z]| LEVELS[part] + 60.0 * x - 40.0 * y + 50.0 * z);
        let loads = ThermalLoads::default();

        let (outputs, statistics) = problem.adaptive(&initial, &loads, &[TIME], TOLERANCE);
        let [coarse, fine] = [40, 80].map(|steps| {
            let intervals = [Interval { end: TIME, steps }];
            problem.fixed(&initial, &loads, &intervals, TimeMethod::TrBdf2).pop().expect("outputs").values
        });
        let difference = |a: &[f64], b: &[f64]| largest(a.iter().zip(b).map(|(a, b)| a - b));
        let apart = difference(&outputs[outputs.len() - 1].values, &fine);
        let limit = TOLERANCE * statistics.accepted as f64 + difference(&coarse, &fine);
        println!("{degree:?}: {apart:.2e} K from equal steps, limit {limit:.2e} K, {statistics:?}");
        assert!(apart <= limit, "{degree:?}: {apart} K from equal steps, limit {limit} K");

        let integrals = |values: &[f64]| integrals_by_region(&mesh, values, |_, _| 1.0);
        let weighted = |values: &[f64]| -> f64 {
            integrals(values).iter().zip(CAPACITIES).map(|(integral, c)| c * integral).sum()
        };
        let mean = weighted(&initial) / weighted(&vec![1.0; initial.len()]);
        let (outputs, statistics) = problem.adaptive(&initial, &loads, &[2e8], TOLERANCE);
        let error = largest(outputs[outputs.len() - 1].values.iter().map(|t| t - mean));
        println!("{degree:?}: {error:.1e} K from the mean {mean:.3} K, {statistics:?}");
        assert!(error <= SOLVER_PRECISION * range(&initial), "{degree:?}: {error} K");
    }
}

/// After a long time, a transient reaches the solution of [`SteadyConduction`], whose equations are solved in another way, and the heat of each surface grows at the steady rate. A source in the box that only radiation
/// holds, walls with given temperatures or convection outside, and tables for the conductivity of one part and the heat capacity of another one.
///
/// Starting from 400 K, 1e9 s are more than 1000 time constants of the box, `c L / (4 ε σ T³)` = 4e6 · 0.1 / 10 = 4e4 s, and of the slowest wall, `c L² / k` = 1e5 s.
#[test]
fn long_times_reach_the_steady_solution() {
    for degree in DEGREES {
        let mesh = room_with_a_box(degree);
        let parts: Vec<_> = mesh.regions().iter().map(|region| region.name()).collect();
        let mut conductivities: BTreeMap<_, _> = named(parts.iter().map(|&part| (part, isotropic(4.0))));
        let table = [(200.0, 3.0), (450.0, 8.0), (1500.0, 5.0)].map(|(t, k)| (t, isotropic(k)));
        conductivities.insert("z1".into(), Conductivity::table(table).expect("valid table"));
        let model = ConductionModel {
            conductivities,
            enclosures: named([("room", around_a_box())]),
            film_coefficients: named([("x1_x1", 20.0), ("z1_z1", 5.0)]),
            prescribed: names(["x0_x0", "y0_y0"]),
            ..Default::default()
        };
        let mut capacities: BTreeMap<_, _> = named(parts.iter().map(|&part| (part, constant(2e6))));
        let table = [(200.0, 1e6), (500.0, 4e6), (1500.0, 2e6)];
        capacities.insert("box".into(), HeatCapacity::table(table).expect("valid table"));
        let loads = ThermalLoads {
            temperatures: named([("x0_x0", Value::Uniform(350.0)), ("y0_y0", Value::Uniform(700.0))]),
            ambient: named([("x1_x1", Value::Uniform(300.0)), ("z1_z1", Value::Uniform(320.0))]),
            sources: named([("box", Value::Uniform(5e4))]),
            ..Default::default()
        };
        let steady = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let steady = steady.solve(&loads).expect("solvable");
        let problem = Problem::new(&mesh, &model, capacities);
        let (outputs, statistics) =
            problem.adaptive(&vec![400.0; mesh.nodes().len()], &loads, &[1e9, 1.1e9], 0.5);
        let last = &outputs[outputs.len() - 1];
        let scale = range(&steady.values);
        let error = largest(last.values.iter().zip(&steady.values).map(|(a, b)| a - b)) / scale;
        println!("{degree:?}: {error:.1e} of {scale:.1} K, {statistics:?}");
        assert!(error <= SOLVER_PRECISION, "{degree:?}: {error:e} of the range");
        let before =
            outputs.iter().find(|output| output.time == 1e9).expect("output at the end of an interval");
        for (surface, flow) in &steady.heat.radiation {
            let rate =
                (last.heat.radiation[surface] - before.heat.radiation[surface]) / (last.time - before.time);
            let limit = 1e-9 * steady.heat.total_inflow();
            assert!((rate - flow).abs() <= limit, "{degree:?}, {surface}: {rate} instead of {flow} W");
        }
    }
}
